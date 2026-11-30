/* Headless test: toggling the "passthrough" setting switches the running
 * keyer between keyed output (some transparent pixels) and raw video
 * (fully opaque) without restarting it.
 *
 *   ./test_passthrough <keyer-command> <shm-name>
 */
#include "fusionkey-source.c"

static volatile int transparent_px, frames_seen;

void __wrap_obs_source_set_async_unbuffered(obs_source_t *source, bool unbuffered)
{
	(void)source;
	(void)unbuffered;
}

void __wrap_obs_source_output_video(obs_source_t *source, const struct obs_source_frame *frame)
{
	(void)source;
	if (!frame)
		return;
	int t = 0;
	for (uint32_t y = 0; y < frame->height; y += 8)
		for (uint32_t x = 0; x < frame->width; x += 8)
			t += frame->data[0][y * frame->linesize[0] + x * 4 + 3] < 128;
	transparent_px = t;
	frames_seen++;
}

static void set_pt(struct fk_source *s, obs_data_t *st, bool on)
{
	obs_data_set_bool(st, "passthrough", on);
	fk_update(s, st);
}

int main(int argc, char **argv)
{
	obs_data_t *st = obs_data_create();
	obs_data_set_string(st, "shm_name", argv[2]);
	obs_data_set_string(st, "command", argv[1]);
	obs_data_set_bool(st, "auto_start", true);
	obs_data_set_bool(st, "passthrough", false);
	struct fk_source *s = fk_create(st, (obs_source_t *)0x1);
	fk_show(s);
	os_sleep_ms(20000);
	pid_t pid = s->keyer_pid;
	int keyed = transparent_px;
	set_pt(s, st, true);
	os_sleep_ms(1500);
	int raw = transparent_px;
	set_pt(s, st, false);
	os_sleep_ms(2500);
	int keyed_again = transparent_px;
	bool same_pid = pid == s->keyer_pid && pid > 0;
	printf("frames=%d transparent samples: keyed=%d passthrough=%d keyed again=%d, same keyer process=%d\n",
	       frames_seen, keyed, raw, keyed_again, same_pid);
	fk_destroy(s);
	obs_data_release(st);
	bool ok = keyed > 1000 && raw == 0 && keyed_again > 1000 && same_pid;
	printf(ok ? "PASS\n" : "FAIL\n");
	return ok ? 0 : 1;
}
