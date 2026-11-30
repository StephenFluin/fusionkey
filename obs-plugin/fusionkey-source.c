/* FusionKey source for OBS Studio.
 *
 * Shows frames written by the FusionKey keyer (python -m fusionkey.live) as an
 * async video source with a real alpha channel. The keyer does all the work
 * on the GPU; this plugin only copies finished BGRA frames out of shared
 * memory, so it stays tiny and has no dependencies beyond libobs.
 */
#include <obs-module.h>
#include <util/platform.h>
#include <util/threading.h>

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "fusionkey-shm.h"

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("fusionkey", "en-US")

#define blog_fk(level, fmt, ...) blog(level, "[fusionkey] " fmt, ##__VA_ARGS__)

struct fk_source {
	obs_source_t *source;
	pthread_t thread;
	volatile bool running;
	bool thread_started;

	pthread_mutex_t name_lock;
	char name[128];
	bool name_changed;

	/* mapping */
	int fd;
	void *map;
	size_t map_size;
	struct fk_header *hdr;
	uint8_t *buf;
	size_t buf_size;
	uint64_t last_seq;
	uint64_t last_frame_ns;
	bool showing_blank;
};

static void fk_unmap(struct fk_source *s)
{
	if (s->map) {
		munmap(s->map, s->map_size);
		s->map = NULL;
		s->hdr = NULL;
	}
	if (s->fd >= 0) {
		close(s->fd);
		s->fd = -1;
	}
}

static bool fk_map(struct fk_source *s, const char *name)
{
	char path[192];
	snprintf(path, sizeof(path), "/dev/shm/%s", name);
	int fd = open(path, O_RDONLY);
	if (fd < 0)
		return false;
	struct stat st;
	if (fstat(fd, &st) != 0 || (size_t)st.st_size < FK_HEADER_BYTES) {
		close(fd);
		return false;
	}
	void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
	if (map == MAP_FAILED) {
		close(fd);
		return false;
	}
	struct fk_header *h = map;
	size_t frame = (size_t)h->height * h->stride;
	if (h->magic != FK_MAGIC || !h->width || !h->height || h->stride < h->width * 4 ||
	    (size_t)st.st_size < FK_HEADER_BYTES + 2 * frame) {
		munmap(map, (size_t)st.st_size);
		close(fd);
		return false;
	}
	s->fd = fd;
	s->map = map;
	s->map_size = (size_t)st.st_size;
	s->hdr = h;
	s->last_seq = 0;
	if (s->buf_size < frame) {
		bfree(s->buf);
		s->buf = bmalloc(frame);
		s->buf_size = frame;
	}
	blog_fk(LOG_INFO, "connected to %s (%ux%u)", path, h->width, h->height);
	return true;
}

/* Copy the newest complete frame. Returns true if a new frame was copied. */
static bool fk_read(struct fk_source *s, struct obs_source_frame *frame)
{
	struct fk_header *h = s->hdr;
	uint32_t slot = __atomic_load_n(&h->latest, __ATOMIC_ACQUIRE) & 1;
	uint64_t seq1 = __atomic_load_n(&h->seq[slot], __ATOMIC_ACQUIRE);
	if ((seq1 & 1) || seq1 == s->last_seq)
		return false;
	size_t bytes = (size_t)h->height * h->stride;
	const uint8_t *src = (const uint8_t *)s->map + FK_HEADER_BYTES + slot * bytes;
	memcpy(s->buf, src, bytes);
	uint64_t seq2 = __atomic_load_n(&h->seq[slot], __ATOMIC_ACQUIRE);
	if (seq1 != seq2)
		return false; /* torn: the writer lapped us, try again next tick */
	s->last_seq = seq1;

	memset(frame, 0, sizeof(*frame));
	frame->data[0] = s->buf;
	frame->linesize[0] = h->stride;
	frame->width = h->width;
	frame->height = h->height;
	frame->format = VIDEO_FORMAT_BGRA;
	frame->full_range = true;
	frame->timestamp = os_gettime_ns();
	return true;
}

static void *fk_thread(void *data)
{
	struct fk_source *s = data;
	char name[128] = "";
	uint64_t next_retry = 0;
	os_set_thread_name("fusionkey-source");

	while (s->running) {
		pthread_mutex_lock(&s->name_lock);
		if (s->name_changed) {
			snprintf(name, sizeof(name), "%s", s->name);
			s->name_changed = false;
			fk_unmap(s);
			next_retry = 0;
		}
		pthread_mutex_unlock(&s->name_lock);

		uint64_t now = os_gettime_ns();
		if (!s->hdr) {
			if (now >= next_retry && !fk_map(s, name))
				next_retry = now + 500000000ULL; /* 0.5 s */
			if (!s->hdr) {
				os_sleep_ms(50);
				continue;
			}
		}

		/* The keyer restarted with a new file (or size): remap. */
		struct stat st;
		if (fstat(s->fd, &st) != 0 || st.st_nlink == 0 || (size_t)st.st_size != s->map_size) {
			fk_unmap(s);
			continue;
		}

		struct obs_source_frame frame;
		if (fk_read(s, &frame)) {
			obs_source_output_video(s->source, &frame);
			s->last_frame_ns = now;
			s->showing_blank = false;
		} else if (!s->showing_blank && s->last_frame_ns && now - s->last_frame_ns > 2000000000ULL) {
			/* keyer stopped: go transparent rather than freezing on a stale frame */
			obs_source_output_video(s->source, NULL);
			s->showing_blank = true;
		}
		os_sleep_ms(1);
	}
	fk_unmap(s);
	return NULL;
}

static const char *fk_get_name(void *unused)
{
	UNUSED_PARAMETER(unused);
	return "FusionKey (AI green screen)";
}

static void fk_update(void *data, obs_data_t *settings)
{
	struct fk_source *s = data;
	const char *name = obs_data_get_string(settings, "shm_name");
	pthread_mutex_lock(&s->name_lock);
	if (!name || !*name)
		name = "fusionkey";
	if (strcmp(s->name, name) != 0) {
		snprintf(s->name, sizeof(s->name), "%s", name);
		s->name_changed = true;
	}
	pthread_mutex_unlock(&s->name_lock);
}

static void *fk_create(obs_data_t *settings, obs_source_t *source)
{
	struct fk_source *s = bzalloc(sizeof(*s));
	s->source = source;
	s->fd = -1;
	pthread_mutex_init(&s->name_lock, NULL);
	fk_update(s, settings);
	s->running = true;
	if (pthread_create(&s->thread, NULL, fk_thread, s) == 0)
		s->thread_started = true;
	else
		blog_fk(LOG_ERROR, "failed to start reader thread");
	return s;
}

static void fk_destroy(void *data)
{
	struct fk_source *s = data;
	s->running = false;
	if (s->thread_started)
		pthread_join(s->thread, NULL);
	pthread_mutex_destroy(&s->name_lock);
	bfree(s->buf);
	bfree(s);
}

static void fk_defaults(obs_data_t *settings)
{
	obs_data_set_default_string(settings, "shm_name", "fusionkey");
}

static obs_properties_t *fk_properties(void *unused)
{
	UNUSED_PARAMETER(unused);
	obs_properties_t *props = obs_properties_create();
	obs_properties_add_text(props, "shm_name", "Keyer channel name", OBS_TEXT_DEFAULT);
	obs_properties_add_text(props, "help",
				"Start the keyer first:  fusionkey  (it owns the camera, so remove or "
				"disable the plain camera source in OBS).",
				OBS_TEXT_INFO);
	return props;
}

static struct obs_source_info fk_source_info = {
	.id = "fusionkey_source",
	.type = OBS_SOURCE_TYPE_INPUT,
	.output_flags = OBS_SOURCE_ASYNC_VIDEO | OBS_SOURCE_DO_NOT_DUPLICATE,
	.get_name = fk_get_name,
	.create = fk_create,
	.destroy = fk_destroy,
	.update = fk_update,
	.get_defaults = fk_defaults,
	.get_properties = fk_properties,
	.icon_type = OBS_ICON_TYPE_CAMERA,
};

bool obs_module_load(void)
{
	obs_register_source(&fk_source_info);
	blog_fk(LOG_INFO, "loaded");
	return true;
}
