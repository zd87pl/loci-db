#include <stdlib.h>
#include "pt_hilbert.h"

#ifndef PT_REFINE_DIV
#define PT_REFINE_DIV 1u
#endif

/* Bit i of x -> bit 3i, for the low 10 bits of x (F. Giesen, "Decoding Morton codes"). */
static inline uint32_t part1by2(uint32_t x)
{
    x &= 0x000003ffu;
    x = (x ^ (x << 16)) & 0xff0000ffu;
    x = (x ^ (x << 8)) & 0x0300f00fu;
    x = (x ^ (x << 4)) & 0x030c30c3u;
    x = (x ^ (x << 2)) & 0x09249249u;
    return x;
}

static inline uint64_t spread3(uint32_t x)
{
    return (uint64_t)part1by2(x) | ((uint64_t)part1by2(x >> 10) << 30);
}

/* The general loop below, unrolled for 3 dimensions and with a bit-spreading interleave. Same
 * result for every input (test_core checks it against the original loop): this one is used for
 * every record key and for every cell the box decomposition emits. 1 <= b <= 20. */
static uint64_t hilbert3(const uint32_t c[3], int b)
{
    uint32_t mask = (1u << b) - 1u;
    uint32_t X0 = c[0] & mask, X1 = c[1] & mask, X2 = c[2] & mask;
    uint32_t M = 1u << (b - 1), P, Q, t;
    for (Q = M; Q > 1; Q >>= 1) {
        P = Q - 1;
        if (X0 & Q) X0 ^= P;
        if (X1 & Q) X0 ^= P;
        else { t = (X0 ^ X1) & P; X0 ^= t; X1 ^= t; }
        if (X2 & Q) X0 ^= P;
        else { t = (X0 ^ X2) & P; X0 ^= t; X2 ^= t; }
    }
    X1 ^= X0;
    X2 ^= X1;
    t = 0;
    for (Q = M; Q > 1; Q >>= 1)
        if (X2 & Q) t ^= Q - 1;
    X0 ^= t;
    X1 ^= t;
    X2 ^= t;
    return (spread3(X0) << 2) | (spread3(X1) << 1) | spread3(X2);
}

uint64_t pt_hilbert_key(const uint32_t *coords, int n, int b)
{
    if (n == 3 && b >= 1 && b <= 20) return hilbert3(coords, b);
    uint32_t X[4] = { 0, 0, 0, 0 };
    uint32_t mask = (b >= 32) ? 0xFFFFFFFFu : ((1u << b) - 1u);
    for (int i = 0; i < n; i++) X[i] = coords[i] & mask;

    /* Skilling, "Programming the Hilbert curve" (2004): axes -> transposed index. */
    uint32_t M = 1u << (b - 1), P, Q, t;
    for (Q = M; Q > 1; Q >>= 1) {
        P = Q - 1;
        for (int i = 0; i < n; i++) {
            if (X[i] & Q) {
                X[0] ^= P;
            } else {
                t = (X[0] ^ X[i]) & P;
                X[0] ^= t;
                X[i] ^= t;
            }
        }
    }
    for (int i = 1; i < n; i++) X[i] ^= X[i - 1];
    t = 0;
    for (Q = M; Q > 1; Q >>= 1)
        if (X[n - 1] & Q) t ^= Q - 1;
    for (int i = 0; i < n; i++) X[i] ^= t;

    /* Interleave: the most significant digit holds the top bit of every axis. */
    uint64_t key = 0;
    for (int bit = b - 1; bit >= 0; bit--)
        for (int i = 0; i < n; i++)
            key = (key << 1) | ((X[i] >> bit) & 1u);
    return key;
}

typedef struct {
    const uint32_t *lo, *hi;
    int bits, maxd, cap, n;
    pt_range_t *out;
} walk_t;

static void emit(walk_t *w, const uint32_t org[3], int level)
{
    int shift = 3 * (w->bits - level);
    /* The cell's key prefix is the level-bit key of its coarse coordinates (the curve is the same at
     * every scale; test_core checks every level), which costs a level-bit key, not a full one. */
    const uint32_t cc[3] = { org[0] >> (w->bits - level), org[1] >> (w->bits - level), org[2] >> (w->bits - level) };
    uint64_t pre = level ? hilbert3(cc, level) : 0u;
    w->out[w->n].lo = pre << shift;
    w->out[w->n].hi = (pre << shift) | ((1ull << shift) - 1ull);
    w->n++;
}

static void walk(walk_t *w, const uint32_t org[3], int level)
{
    uint32_t size = 1u << (w->bits - level);
    int inside = 1;
    for (int a = 0; a < 3; a++) {
        uint32_t s = org[a], e = org[a] + size - 1u;
        if (e < w->lo[a] || s > w->hi[a]) return;           /* disjoint */
        if (s < w->lo[a] || e > w->hi[a]) inside = 0;       /* partial */
    }
    /* Stop refining when the cell is inside the box, small enough, or the range budget is nearly
     * used (at most 7 pending siblings per level can still emit, so keep 8*(bits+1) in reserve). */
    if (inside || level >= w->maxd || w->n >= w->cap - 8 * (w->bits + 1)) {
        emit(w, org, level);
        return;
    }
    uint32_t half = size >> 1;
    for (int k = 0; k < 8; k++) {
        uint32_t c[3] = {
            org[0] + ((k & 1) ? half : 0u),
            org[1] + ((k & 2) ? half : 0u),
            org[2] + ((k & 4) ? half : 0u),
        };
        walk(w, c, level + 1);
    }
}

static int cmp_range(const void *a, const void *b)
{
    uint64_t x = ((const pt_range_t *)a)->lo, y = ((const pt_range_t *)b)->lo;
    return (x > y) - (x < y);
}

int pt_box_ranges(const uint32_t lo[3], const uint32_t hi[3], int bits, pt_range_t *out, int cap)
{
    /* Refine down to cells about the size of the box's smallest side divided by PT_REFINE_DIV.
     * Coarser cells mean fewer ranges but more candidates to check exactly. 1 was fastest on a
     * desktop CPU (11 us vs 47 us at 4 for a 1 m box over 120K records); re-tune on the P4,
     * where each extra candidate costs a PSRAM read. */
    uint32_t smin = 0xFFFFFFFFu;
    for (int a = 0; a < 3; a++) {
        uint32_t s = hi[a] - lo[a] + 1u;
        if (s < smin) smin = s;
    }
    uint32_t target = smin / PT_REFINE_DIV;
    if (target < 1u) target = 1u;
    int lg = 0;
    while (lg < bits && (2u << lg) <= target) lg++;

    walk_t w = { lo, hi, bits, bits - lg, cap, 0, out };
    /* A small box: list its cells at the finest level directly instead of walking down from the
     * root. The walk would cover exactly the same cells (a coarser cell it stops at is the union of
     * its finer ones), and the range budget cannot bind for 64 cells, so after the merge below the
     * ranges are identical (test_core checks against the walk). */
    uint32_t c0[3], c1[3];
    uint64_t count = 1;
    for (int a = 0; a < 3; a++) {
        c0[a] = lo[a] >> lg;
        c1[a] = hi[a] >> lg;
        count *= (uint64_t)(c1[a] - c0[a] + 1u);
    }
    if (w.maxd > 0 && count <= 64u && (int)count <= cap) {
        const int shift = 3 * lg;
        uint32_t cc[3];
        for (cc[0] = c0[0]; cc[0] <= c1[0]; cc[0]++)
            for (cc[1] = c0[1]; cc[1] <= c1[1]; cc[1]++)
                for (cc[2] = c0[2]; cc[2] <= c1[2]; cc[2]++) {
                    uint64_t pre = hilbert3(cc, w.maxd);
                    out[w.n].lo = pre << shift;
                    out[w.n].hi = (pre << shift) | ((1ull << shift) - 1ull);
                    w.n++;
                }
    } else {
        const uint32_t org[3] = { 0, 0, 0 };
        walk(&w, org, 0);
    }

    /* Cells are distinct, so the order is total. A small box emits a few dozen cells: insertion sort,
     * which beats qsort's indirect compares at that size. */
    if (w.n <= 64) {
        for (int i = 1; i < w.n; i++) {
            pt_range_t v = out[i];
            int j = i - 1;
            while (j >= 0 && out[j].lo > v.lo) {
                out[j + 1] = out[j];
                j--;
            }
            out[j + 1] = v;
        }
    } else {
        qsort(out, (size_t)w.n, sizeof *out, cmp_range);
    }
    int m = 0;
    for (int i = 0; i < w.n; i++) {
        if (m > 0 && out[i].lo <= out[m - 1].hi + 1u) {
            if (out[i].hi > out[m - 1].hi) out[m - 1].hi = out[i].hi;
        } else {
            out[m++] = out[i];
        }
    }
    return m;
}

int pt_key_in_ranges(uint64_t key, const pt_range_t *r, int n)
{
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (r[mid].hi < key) lo = mid + 1;
        else hi = mid;
    }
    return lo < n && r[lo].lo <= key;
}
