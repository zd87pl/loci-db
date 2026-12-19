#ifndef PT_HILBERT_H
#define PT_HILBERT_H

#include <stdint.h>

#define PT_HBITS 12   /* finest order: 4096 cells per axis */

typedef struct { uint64_t lo, hi; } pt_range_t;   /* inclusive key range */

/* Hilbert index of a point (Skilling 2004). dims <= 4, dims * bits <= 64.
 * Points sharing the top k bits on every axis share the top dims*k key bits,
 * so a key prefix is the enclosing cell at a coarser resolution. */
uint64_t pt_hilbert_key(const uint32_t *coords, int dims, int bits);

/* Cover an inclusive 3D cell box with sorted, merged key ranges.
 * Over-approximates at the edges (callers filter exactly); never misses a cell.
 * cap must be > 8 * (bits + 1). Returns the number of ranges. */
int pt_box_ranges(const uint32_t lo[3], const uint32_t hi[3], int bits, pt_range_t *out, int cap);

int pt_key_in_ranges(uint64_t key, const pt_range_t *ranges, int n);

#endif
