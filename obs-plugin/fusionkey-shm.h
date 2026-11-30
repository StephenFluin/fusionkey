/* Shared-memory frame transport between the FusionKey keyer and OBS.
 *
 * File: /dev/shm/<name>  (default name "fusionkey")
 * Layout: a 4096-byte header, then two frame slots of height * stride bytes.
 * Pixels are BGRA, 8 bits per channel, straight (not premultiplied) alpha.
 *
 * Writer: keeps one frame counter n for both slots. For frame n it picks the
 * slot that is not `latest`, sets that slot's seq to 2n-1 (odd = writing),
 * writes pixels and timestamp, sets seq to 2n, then sets `latest` to the slot.
 * Every frame therefore has a unique even seq.
 * Reader: reads seq of `latest`; if even and new, copies the slot and checks
 * that seq did not change during the copy.
 *
 * Keep in sync with fusionkey/shm.py.
 */
#pragma once
#include <stdint.h>

#define FK_MAGIC 0x31594B46u /* "FKY1" little-endian */
#define FK_HEADER_BYTES 4096

struct fk_header {
	uint32_t magic;
	uint32_t width;
	uint32_t height;
	uint32_t stride;
	uint32_t latest;
	uint32_t writer_pid;
	uint64_t seq[2];
	uint64_t timestamp_ns[2];
};
