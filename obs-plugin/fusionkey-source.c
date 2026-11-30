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
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/videodev2.h>
#include <stdint.h>
#include <sys/prctl.h>
#include <sys/wait.h>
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

	/* keyer process management (guarded by name_lock) */
	bool auto_start;
	char device[128];
	char mode[16];
	char command[512];
	bool keyer_config_changed;
	volatile bool shown;
	uint64_t hidden_since;
	pid_t keyer_pid;
	uint64_t next_start;
	uint64_t backoff_ns;
	uint64_t started_at;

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

/* ---- keyer process ---------------------------------------------------- */

static void fk_default_command(char *out, size_t n)
{
	const char *home = getenv("HOME");
	snprintf(out, n, "%s/.local/bin/fusionkey", home ? home : "");
}

static void *fk_reap_keyer(void *arg)
{
	pid_t pid = (pid_t)(intptr_t)arg;
	os_set_thread_name("fusionkey-reaper");
	for (int i = 0; i < 100; i++) { /* up to 5 s */
		if (waitpid(pid, NULL, WNOHANG) == pid) {
			blog_fk(LOG_INFO, "keyer stopped");
			return NULL;
		}
		os_sleep_ms(50);
	}
	kill(-pid, SIGKILL);
	waitpid(pid, NULL, 0);
	blog_fk(LOG_WARNING, "keyer did not stop in time; killed");
	return NULL;
}

static void fk_stop_keyer(struct fk_source *s)
{
	if (s->keyer_pid <= 0)
		return;
	pid_t pid = s->keyer_pid;
	/* The keyer runs in its own process group; signal the whole group so its
	 * ffmpeg camera reader goes too. */
	kill(-pid, SIGTERM);
	s->keyer_pid = 0;
	/* Reap in the background so removing the source or quitting OBS never
	 * waits on the keyer (it can take a few seconds to release the GPU). */
	pthread_t reaper;
	if (pthread_create(&reaper, NULL, fk_reap_keyer, (void *)(intptr_t)pid) == 0)
		pthread_detach(reaper);
	else
		kill(-pid, SIGKILL);
}

static void fk_start_keyer(struct fk_source *s, const char *name)
{
	char command[512], device[128], mode[16];
	pthread_mutex_lock(&s->name_lock);
	snprintf(command, sizeof(command), "%s", s->command);
	snprintf(device, sizeof(device), "%s", s->device);
	snprintf(mode, sizeof(mode), "%s", s->mode);
	pthread_mutex_unlock(&s->name_lock);

	if (access(command, X_OK) != 0) {
		blog_fk(LOG_WARNING, "keyer not found at %s (run install.sh, or set the path in the source properties)",
			command);
		return;
	}
	char logdir[512], logpath[600];
	const char *home = getenv("HOME");
	snprintf(logdir, sizeof(logdir), "%s/.cache/fusionkey", home ? home : "/tmp");
	os_mkdirs(logdir);
	snprintf(logpath, sizeof(logpath), "%s/keyer.log", logdir);

	pid_t parent = getpid();
	pid_t pid = fork();
	if (pid < 0) {
		blog_fk(LOG_ERROR, "fork failed: %s", strerror(errno));
		return;
	}
	if (pid == 0) {
		/* child: own process group, die with OBS, log to file */
		setpgid(0, 0);
		prctl(PR_SET_PDEATHSIG, SIGTERM);
		if (getppid() != parent)
			_exit(0);
		int fd = open(logpath, O_WRONLY | O_CREAT | O_APPEND, 0644);
		if (fd >= 0) {
			dup2(fd, STDOUT_FILENO);
			dup2(fd, STDERR_FILENO);
			close(fd);
		}
		int nul = open("/dev/null", O_RDONLY);
		if (nul >= 0) {
			dup2(nul, STDIN_FILENO);
			close(nul);
		}
		execl(command, command, "--device", device, "--name", name, "--mode", mode, (char *)NULL);
		_exit(127);
	}
	setpgid(pid, pid);
	s->keyer_pid = pid;
	s->started_at = os_gettime_ns();
	blog_fk(LOG_INFO, "started keyer (pid %d): %s --device %s --name %s; log: %s", pid, command, device, name,
		logpath);
}

/* Called from the reader thread: keep the keyer running while the source is
 * shown, stop it a few seconds after it's hidden, restart it if it dies. */
static void fk_manage_keyer(struct fk_source *s, const char *name, uint64_t now)
{
	pthread_mutex_lock(&s->name_lock);
	bool auto_start = s->auto_start;
	bool changed = s->keyer_config_changed;
	s->keyer_config_changed = false;
	pthread_mutex_unlock(&s->name_lock);

	if (s->keyer_pid > 0) {
		int status;
		if (waitpid(s->keyer_pid, &status, WNOHANG) == s->keyer_pid) {
			blog_fk(LOG_WARNING, "keyer exited (status %d); see ~/.cache/fusionkey/keyer.log", status);
			s->keyer_pid = 0;
			/* quick crash: back off (camera busy, missing GPU, ...) */
			bool quick = now - s->started_at < 10000000000ULL;
			s->backoff_ns = quick ? (s->backoff_ns ? s->backoff_ns * 2 : 2000000000ULL) : 0;
			if (s->backoff_ns > 60000000000ULL)
				s->backoff_ns = 60000000000ULL;
			s->next_start = now + s->backoff_ns;
		}
	}

	bool want = auto_start && (s->shown || now - s->hidden_since < 3000000000ULL);
	if (changed && s->keyer_pid > 0) {
		fk_stop_keyer(s); /* new camera / command: restart with the new settings */
		s->backoff_ns = 0;
		s->next_start = 0;
	}
	if (want && s->keyer_pid <= 0 && now >= s->next_start)
		fk_start_keyer(s, name);
	else if (!want && s->keyer_pid > 0)
		fk_stop_keyer(s);
}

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
		if (name[0])
			fk_manage_keyer(s, name, now);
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
	fk_stop_keyer(s);
	fk_unmap(s);
	return NULL;
}

static const char *fk_get_name(void *unused)
{
	UNUSED_PARAMETER(unused);
	return "FusionKey (AI green screen)";
}

/* Runtime switches for the keyer: /dev/shm/<name>.control, `key=value` lines.
 * Written atomically; the keyer re-reads it within 0.2 s. Keep in sync with
 * fusionkey/live.py (Control). */
static void fk_write_control(const char *name, bool passthrough)
{
	char path[192], tmp[224];
	snprintf(path, sizeof(path), "/dev/shm/%s.control", name);
	snprintf(tmp, sizeof(tmp), "%s.%d.tmp", path, (int)getpid());
	FILE *f = fopen(tmp, "w");
	if (!f) {
		blog_fk(LOG_WARNING, "can't write %s: %s", tmp, strerror(errno));
		return;
	}
	fprintf(f, "passthrough=%d\n", passthrough ? 1 : 0);
	fclose(f);
	if (rename(tmp, path) != 0)
		blog_fk(LOG_WARNING, "can't write %s: %s", path, strerror(errno));
}

static void fk_update(void *data, obs_data_t *settings)
{
	struct fk_source *s = data;
	{
		const char *n = obs_data_get_string(settings, "shm_name");
		fk_write_control(n && *n ? n : "fusionkey", obs_data_get_bool(settings, "passthrough"));
	}
	const char *name = obs_data_get_string(settings, "shm_name");
	pthread_mutex_lock(&s->name_lock);
	if (!name || !*name)
		name = "fusionkey";
	if (strcmp(s->name, name) != 0) {
		snprintf(s->name, sizeof(s->name), "%s", name);
		s->name_changed = true;
		s->keyer_config_changed = true;
	}
	const char *dev = obs_data_get_string(settings, "device");
	const char *cmd = obs_data_get_string(settings, "command");
	char def_cmd[512];
	fk_default_command(def_cmd, sizeof(def_cmd));
	if (!dev || !*dev)
		dev = "/dev/video0";
	if (!cmd || !*cmd)
		cmd = def_cmd;
	const char *mode = obs_data_get_string(settings, "mode");
	if (!mode || (strcmp(mode, "1080p60") != 0 && strcmp(mode, "4k30") != 0))
		mode = "1080p60";
	if (strcmp(s->device, dev) != 0 || strcmp(s->command, cmd) != 0 || strcmp(s->mode, mode) != 0)
		s->keyer_config_changed = true;
	snprintf(s->device, sizeof(s->device), "%s", dev);
	snprintf(s->command, sizeof(s->command), "%s", cmd);
	snprintf(s->mode, sizeof(s->mode), "%s", mode);
	s->auto_start = obs_data_get_bool(settings, "auto_start");
	pthread_mutex_unlock(&s->name_lock);
}

static void fk_show(void *data)
{
	struct fk_source *s = data;
	s->shown = true;
}

static void fk_hide(void *data)
{
	struct fk_source *s = data;
	s->hidden_since = os_gettime_ns();
	s->shown = false;
}

static void *fk_create(obs_data_t *settings, obs_source_t *source)
{
	struct fk_source *s = bzalloc(sizeof(*s));
	s->source = source;
	s->fd = -1;
	/* Show each frame as soon as it arrives. OBS otherwise buffers async
	 * video against its timestamps, which delays the picture against the
	 * microphone. The keyer already only ever sends the newest frame. */
	obs_source_set_async_unbuffered(source, true);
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
	obs_data_set_default_bool(settings, "auto_start", true);
	obs_data_set_default_bool(settings, "passthrough", false);
	obs_data_set_default_string(settings, "device", "/dev/video0");
	obs_data_set_default_string(settings, "mode", "1080p60");
	char cmd[512];
	fk_default_command(cmd, sizeof(cmd));
	obs_data_set_default_string(settings, "command", cmd);
}

/* Only list nodes that can capture video (UVC devices also expose metadata
 * nodes, which can't). QUERYCAP doesn't disturb a camera that's streaming. */
static bool fk_can_capture(const char *path)
{
	int fd = open(path, O_RDONLY | O_NONBLOCK);
	if (fd < 0)
		return true; /* can't tell (permissions): keep it listed */
	struct v4l2_capability cap;
	memset(&cap, 0, sizeof(cap));
	bool ok = true;
	if (ioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
		uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
		ok = (caps & (V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_VIDEO_CAPTURE_MPLANE)) != 0;
	}
	close(fd);
	return ok;
}

static obs_properties_t *fk_properties(void *unused)
{
	UNUSED_PARAMETER(unused);
	obs_properties_t *props = obs_properties_create();
	obs_properties_add_bool(props, "passthrough", "Pass through raw video (keying off)");
	obs_properties_add_bool(props, "auto_start", "Start the keyer automatically while this source is shown");
	obs_property_t *dev = obs_properties_add_list(props, "device", "Camera", OBS_COMBO_TYPE_EDITABLE,
						      OBS_COMBO_FORMAT_STRING);
	for (int i = 0; i < 16; i++) {
		char path[32], namefile[96], label[160] = "";
		snprintf(path, sizeof(path), "/dev/video%d", i);
		if (access(path, F_OK) != 0 || !fk_can_capture(path))
			continue;
		snprintf(namefile, sizeof(namefile), "/sys/class/video4linux/video%d/name", i);
		FILE *f = fopen(namefile, "r");
		if (f) {
			if (fgets(label, sizeof(label), f))
				label[strcspn(label, "\n")] = 0;
			fclose(f);
		}
		char item[200];
		snprintf(item, sizeof(item), "%s (%s)", path, label[0] ? label : "camera");
		obs_property_list_add_string(dev, item, path);
	}
	obs_property_t *mode = obs_properties_add_list(props, "mode", "Resolution", OBS_COMBO_TYPE_LIST,
						       OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(mode, "1920x1080, 60 fps", "1080p60");
	obs_property_list_add_string(mode, "3840x2160, 30 fps (camera sends NV12)", "4k30");
	obs_properties_add_path(props, "command", "Keyer program", OBS_PATH_FILE, NULL, NULL);
	obs_properties_add_text(props, "shm_name", "Keyer channel name", OBS_TEXT_DEFAULT);
	obs_properties_add_text(props, "help",
				"The keyer needs the camera to itself: hide other sources using the same camera. "
				"It stops a few seconds after this source is hidden. Log: ~/.cache/fusionkey/keyer.log",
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
	.show = fk_show,
	.hide = fk_hide,
	.icon_type = OBS_ICON_TYPE_CAMERA,
};

bool obs_module_load(void)
{
	obs_register_source(&fk_source_info);
	blog_fk(LOG_INFO, "loaded");
	return true;
}
