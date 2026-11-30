/* Headless test for the FusionKey OBS source: runs the real plugin code
 * against the real libobs, intercepting obs_source_output_video so no OBS
 * instance (or GPU) is needed.
 *
 *   ./test_plugin <shm-name> <seconds>
 *
 * Prints how many frames arrived and a checksum of the last one.
 */
#include "fusionkey-source.c"

static int frames_seen;
static uint32_t last_w, last_h;
static uint8_t last_px[4];
static int blanks;
static int first_b = -1, gaps;
static int prev_b = -1;

void __wrap_obs_source_set_async_unbuffered(obs_source_t *source, bool unbuffered)
{
	(void)source;
	(void)unbuffered;
}

void __wrap_obs_source_output_video(obs_source_t *source, const struct obs_source_frame *frame)
{
	(void)source;
	if (!frame) {
		blanks++;
		return;
	}
	frames_seen++;
	last_w = frame->width;
	last_h = frame->height;
	/* centre pixel */
	const uint8_t *p = frame->data[0] + (frame->height / 2) * frame->linesize[0] + (frame->width / 2) * 4;
	memcpy(last_px, p, 4);
	if (first_b < 0) first_b = p[0];
	if (prev_b >= 0 && p[0] != (uint8_t)(prev_b + 1)) gaps++;
	prev_b = p[0];
}

int main(int argc, char **argv)
{
	const char *name = argc > 1 ? argv[1] : "fusionkey-test";
	int seconds = argc > 2 ? atoi(argv[2]) : 3;
	obs_data_t *settings = obs_data_create();
	obs_data_set_string(settings, "shm_name", name);
	void *src = fk_create(settings, (obs_source_t *)0x1);
	os_sleep_ms(seconds * 1000);
	fk_destroy(src);
	obs_data_release(settings);
	printf("frames=%d size=%ux%u centre_bgra=%u,%u,%u,%u blanks=%d first_b=%d gaps=%d\n", frames_seen, last_w, last_h, last_px[0],
	       last_px[1], last_px[2], last_px[3], blanks, first_b, gaps);
	return frames_seen > 0 ? 0 : 1;
}
