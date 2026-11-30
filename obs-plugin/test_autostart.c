/* Headless test of keyer process management: show -> keyer starts and frames
 * arrive; hide -> keyer stops after the grace period; destroy is clean.
 *
 *   ./test_autostart <keyer-command> <shm-name>
 */
#include "fusionkey-source.c"

static int frames_seen;

void __wrap_obs_source_set_async_unbuffered(obs_source_t *source, bool unbuffered)
{
	(void)source;
	(void)unbuffered;
}

void __wrap_obs_source_output_video(obs_source_t *source, const struct obs_source_frame *frame)
{
	(void)source;
	if (frame)
		frames_seen++;
}

static bool alive(pid_t pid)
{
	return pid > 0 && kill(pid, 0) == 0;
}

int main(int argc, char **argv)
{
	if (argc < 3) {
		fprintf(stderr, "usage: %s <keyer-command> <shm-name>\n", argv[0]);
		return 2;
	}
	obs_data_t *settings = obs_data_create();
	obs_data_set_string(settings, "shm_name", argv[2]);
	obs_data_set_string(settings, "command", argv[1]);
	obs_data_set_bool(settings, "auto_start", true);
	struct fk_source *s = fk_create(settings, (obs_source_t *)0x1);

	os_sleep_ms(1000);
	int ok = 1;
	printf("before show: keyer pid %d (expect 0)\n", s->keyer_pid);
	ok &= s->keyer_pid == 0;

	fk_show(s);
	os_sleep_ms(25000); /* model load + some frames */
	pid_t pid = s->keyer_pid;
	printf("after show: keyer pid %d alive=%d frames=%d\n", pid, alive(pid), frames_seen);
	ok &= alive(pid) && frames_seen > 30;

	fk_hide(s);
	os_sleep_ms(1500);
	printf("1.5 s after hide: still running=%d (expect 1, grace period)\n", alive(pid));
	ok &= alive(pid);
	os_sleep_ms(4500);
	printf("6 s after hide: still running=%d (expect 0)\n", alive(pid) && s->keyer_pid == pid);
	ok &= !(alive(pid) && s->keyer_pid == pid);

	fk_show(s);
	os_sleep_ms(3000);
	pid_t pid2 = s->keyer_pid;
	printf("shown again: new keyer pid %d alive=%d\n", pid2, alive(pid2));
	ok &= alive(pid2);

	uint64_t t0 = os_gettime_ns();
	fk_destroy(s);
	double destroy_ms = (os_gettime_ns() - t0) / 1e6;
	printf("destroy returned in %.0f ms (expect < 200: stopping is asynchronous)\n", destroy_ms);
	ok &= destroy_ms < 200;
	for (int i = 0; i < 120 && alive(pid2); i++)
		os_sleep_ms(50);
	printf("after destroy: keyer alive=%d (expect 0 within 6 s)\n", alive(pid2));
	ok &= !alive(pid2);
	obs_data_release(settings);
	printf(ok ? "PASS\n" : "FAIL\n");
	return ok ? 0 : 1;
}
