/* Unit tests for pt_core against brute force, plus a benchmark (host CPU, not the ESP32-P4). */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "pt_crc.h"
#include "pt_engine.h"
#include "pt_hilbert.h"
#include "pt_proto.h"
#include "pt_reflex.h"

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)
#define SPAN 25000
#define T0   1700000000000000000ull

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27; return rs * 2685821657736338717ull; }
static int32_t rrange(int32_t lo, int32_t hi) { return lo + (int32_t)(rnd() % (uint64_t)((int64_t)hi - lo + 1)); }
static void *alloc_any(size_t n) { return calloc(1, n); }

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static uint64_t now_us(void) { return now_ns() / 1000u; }

static pt_engine_t *make_engine(uint32_t cap, uint8_t auto_novelty)
{
    pt_config_t cfg = {
        .capacity = cap, .memtable_cap = 1024, .device_id = 7, .auto_novelty = auto_novelty,
        .origin_mm = { -51200, -51200, -51200 }, .cell_mm = 25,
        .t_origin_ns = 0, .t_cell_ns = 60ull * 1000000000ull, .novelty_radius_mm = 300,
        .alloc_big = alloc_any, .alloc_fast = alloc_any, .now_us = now_us,
    };
    pt_engine_t *e = pt_engine_create(&cfg);
    CHECK(e != NULL);
    return e;
}

static void rand_record(pt_record_t *r, uint64_t t, int32_t span)
{
    memset(r, 0, sizeof *r);
    r->head.t_ns = t;
    r->head.pos[0] = rrange(-span, span);
    r->head.pos[1] = rrange(-span, span);
    r->head.pos[2] = rrange(0, 3000);
    r->head.frame_id = (rnd() % 10 == 0) ? 1 : 0;
    r->head.label = (uint16_t)(rnd() % 8);
    r->head.salience = (uint8_t)rnd();
    r->head.valence = (rnd() % 100 == 0) ? -50 : 0;
    for (int i = 0; i < PT_EMB_DIM; i++) r->emb[i] = (int8_t)rrange(-127, 127);
    for (int i = 0; i < PT_SDR_BYTES; i++) r->tail.sdr[i] = (uint8_t)rnd();
    r->tail.traj_id = (uint32_t)(rnd() % 50);
    r->tail.traj_seq = (uint16_t)rnd();
}

static void insert_n(pt_engine_t *e, uint32_t n, uint64_t *t, int32_t span)
{
    pt_record_t r;
    for (uint32_t i = 0; i < n; i++) {
        rand_record(&r, *t, span);
        *t += 1000000000ull;
        uint64_t id;
        uint8_t nov;
        CHECK(pt_remember(e, &r, &id, &nov) == PT_OK);
    }
}

static void rand_query(pt_recall_req_t *q, uint64_t t_lo, uint64_t t_hi, int32_t span)
{
    memset(q, 0, sizeof *q);
    for (int i = 0; i < PT_EMB_DIM; i++) q->q[i] = (int8_t)rrange(-127, 127);
    for (int i = 0; i < PT_SDR_BYTES; i++) q->q_sdr[i] = (uint8_t)rnd();
    q->k = (uint8_t)rrange(1, PT_MAX_K);
    q->mode = (rnd() % 10 == 0) ? PT_SCORE_SDR : PT_SCORE_DENSE;
    if (rnd() % 10 < 7) {
        int32_t h = rrange(200, 6000), cx = rrange(-span, span), cy = rrange(-span, span);
        int32_t cz = rrange(0, 3000), hz = rrange(100, 3000);
        q->filters |= PT_FILTER_BOX;
        q->box.min[0] = cx - h; q->box.max[0] = cx + h;
        q->box.min[1] = cy - h; q->box.max[1] = cy + h;
        q->box.min[2] = cz - hz; q->box.max[2] = cz + hz;
        q->frame_id = (rnd() % 5 == 0) ? 1 : 0;
    }
    if (rnd() % 10 < 3) {
        q->filters |= PT_FILTER_LABEL;
        q->label = (uint16_t)(rnd() % 8);
    }
    if (rnd() % 10 < 3) {
        uint64_t a = t_lo + rnd() % (t_hi - t_lo + 1), b = t_lo + rnd() % (t_hi - t_lo + 1);
        q->filters |= PT_FILTER_TIME;
        q->t_min = a < b ? a : b;
        q->t_max = a < b ? b : a;
    }
}

/* ---- brute force reference ---- */

typedef struct { const pt_recall_req_t *q; int32_t s[PT_MAX_K]; uint8_t n; uint32_t live; } bf_t;

static int bf_pass(const pt_recall_req_t *q, int64_t t, const int32_t pos[3], uint16_t frame, uint16_t label)
{
    if ((q->filters & PT_FILTER_TIME) && ((uint64_t)t < q->t_min || (uint64_t)t > q->t_max)) return 0;
    if (q->filters & PT_FILTER_BOX) {
        if (frame != q->frame_id) return 0;
        for (int a = 0; a < 3; a++)
            if (pos[a] < q->box.min[a] || pos[a] > q->box.max[a]) return 0;
    }
    if ((q->filters & PT_FILTER_LABEL) && label != q->label) return 0;
    return 1;
}

static void bf_cb(const pt_record_t *r, void *ctx)
{
    bf_t *b = ctx;
    const pt_recall_req_t *q = b->q;
    b->live++;
    if (!bf_pass(q, (int64_t)r->head.t_ns, r->head.pos, r->head.frame_id, r->head.label)) return;
    int32_t s = 0;
    if (q->mode == PT_SCORE_SDR) {
        int d = 0;
        for (int i = 0; i < PT_SDR_BYTES; i++) d += __builtin_popcount((unsigned)(r->tail.sdr[i] ^ q->q_sdr[i]));
        s = 256 - d;
    } else {
        for (int i = 0; i < PT_EMB_DIM; i++) s += (int32_t)r->emb[i] * q->q[i];
    }
    if (b->n == q->k && s <= b->s[q->k - 1]) return;
    int i = (b->n < q->k) ? b->n++ : q->k - 1;
    while (i > 0 && b->s[i - 1] < s) { b->s[i] = b->s[i - 1]; i--; }
    b->s[i] = s;
}

static uint32_t check_query(pt_engine_t *e, const pt_recall_req_t *q)
{
    pt_hit_t hits[PT_MAX_K];
    uint8_t n = 0;
    CHECK(pt_recall(e, q, hits, &n) == PT_OK);
    bf_t b;
    memset(&b, 0, sizeof b);
    b.q = q;
    pt_engine_foreach_live(e, bf_cb, &b);
    CHECK(n == b.n);
    for (int i = 0; i < n; i++) {
        int32_t pos[3] = { hits[i].pos[0], hits[i].pos[1], hits[i].pos[2] };
        CHECK(hits[i].score == b.s[i]);
        CHECK(bf_pass(q, (int64_t)hits[i].t_ns, pos, hits[i].frame_id, hits[i].label));
    }
    return n;
}

/* ---- tests ---- */

static void test_layout(void)
{
    CHECK(sizeof(pt_record_t) == 256);
    CHECK(offsetof(pt_record_t, head.flags) == 62);
    CHECK(offsetof(pt_record_t, tail.decay) == 250);
    printf("ok  layout: 256-byte record, 4 cache lines, offsets as specified\n");
}

static void test_hilbert_continuity(int dims, int bits)
{
    uint32_t n = 1u << (dims * bits);
    uint32_t *inv = malloc((size_t)n * (size_t)dims * sizeof(uint32_t));
    char *seen = calloc(n, 1);
    CHECK(inv && seen);
    for (uint32_t idx = 0; idx < n; idx++) {
        uint32_t c[4] = { 0, 0, 0, 0 };
        for (int a = 0; a < dims; a++) c[a] = (idx >> (a * bits)) & ((1u << bits) - 1u);
        uint64_t k = pt_hilbert_key(c, dims, bits);
        CHECK(k < n);
        CHECK(!seen[k]);
        seen[k] = 1;
        for (int a = 0; a < dims; a++) inv[k * (uint32_t)dims + (uint32_t)a] = c[a];
    }
    for (uint32_t k = 1; k < n; k++) {            /* consecutive keys are neighbouring cells */
        uint32_t d = 0;
        for (int a = 0; a < dims; a++) {
            int64_t x = inv[(k - 1) * (uint32_t)dims + (uint32_t)a], y = inv[k * (uint32_t)dims + (uint32_t)a];
            d += (uint32_t)(x > y ? x - y : y - x);
        }
        CHECK(d == 1);
    }
    free(inv);
    free(seen);
    printf("ok  hilbert %dD order %d: bijective and continuous over all %u cells\n", dims, bits, n);
}

static void test_prefix(void)
{
    for (int it = 0; it < 20000; it++) {
        uint32_t p[3], q[3];
        int k = rrange(1, PT_HBITS - 1);
        uint32_t low = (1u << (PT_HBITS - k)) - 1u;
        for (int a = 0; a < 3; a++) {
            p[a] = (uint32_t)rrange(0, 4095);
            q[a] = (p[a] & ~low) | ((uint32_t)rnd() & low);
        }
        int shift = 3 * (PT_HBITS - k);
        CHECK((pt_hilbert_key(p, 3, PT_HBITS) >> shift) == (pt_hilbert_key(q, 3, PT_HBITS) >> shift));
    }
    printf("ok  hilbert prefixes: p=8 and p=4 keys are the top bits of the p=12 key\n");
}

/* ---- references: the Hilbert key and box decomposition exactly as they were before the fast
 * 3D path (generic loop, full-resolution key per emitted cell, qsort) ---- */

static uint64_t ref_hilbert_key(const uint32_t *coords, int n, int b)
{
    uint32_t X[4] = { 0, 0, 0, 0 };
    uint32_t mask = (b >= 32) ? 0xFFFFFFFFu : ((1u << b) - 1u);
    for (int i = 0; i < n; i++) X[i] = coords[i] & mask;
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
    uint64_t key = 0;
    for (int bit = b - 1; bit >= 0; bit--)
        for (int i = 0; i < n; i++)
            key = (key << 1) | ((X[i] >> bit) & 1u);
    return key;
}

typedef struct { const uint32_t *lo, *hi; int bits, maxd, cap, n; pt_range_t *out; } ref_walk_t;

static void ref_walk(ref_walk_t *w, const uint32_t org[3], int level)
{
    uint32_t size = 1u << (w->bits - level);
    int inside = 1;
    for (int a = 0; a < 3; a++) {
        uint32_t s = org[a], e = org[a] + size - 1u;
        if (e < w->lo[a] || s > w->hi[a]) return;
        if (s < w->lo[a] || e > w->hi[a]) inside = 0;
    }
    if (inside || level >= w->maxd || w->n >= w->cap - 8 * (w->bits + 1)) {
        int shift = 3 * (w->bits - level);
        uint64_t pre = ref_hilbert_key(org, 3, w->bits) >> shift;
        w->out[w->n].lo = pre << shift;
        w->out[w->n].hi = (pre << shift) | ((1ull << shift) - 1ull);
        w->n++;
        return;
    }
    uint32_t half = size >> 1;
    for (int k = 0; k < 8; k++) {
        uint32_t c[3] = { org[0] + ((k & 1) ? half : 0u), org[1] + ((k & 2) ? half : 0u), org[2] + ((k & 4) ? half : 0u) };
        ref_walk(w, c, level + 1);
    }
}

static int ref_cmp_range(const void *a, const void *b)
{
    uint64_t x = ((const pt_range_t *)a)->lo, y = ((const pt_range_t *)b)->lo;
    return (x > y) - (x < y);
}

static int ref_box_ranges(const uint32_t lo[3], const uint32_t hi[3], int bits, pt_range_t *out, int cap)
{
    uint32_t smin = 0xFFFFFFFFu;
    for (int a = 0; a < 3; a++) {
        uint32_t s = hi[a] - lo[a] + 1u;
        if (s < smin) smin = s;
    }
    uint32_t target = smin / 1u;                         /* PT_REFINE_DIV = 1 in the simulator build */
    if (target < 1u) target = 1u;
    int lg = 0;
    while (lg < bits && (2u << lg) <= target) lg++;
    ref_walk_t w = { lo, hi, bits, bits - lg, cap, 0, out };
    const uint32_t org[3] = { 0, 0, 0 };
    ref_walk(&w, org, 0);
    qsort(out, (size_t)w.n, sizeof *out, ref_cmp_range);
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

/* The fast 3D key equals the generic one, and a cell's key prefix is the coarse key of its
 * coarse coordinates at every level (what the box decomposition now relies on). */
static void test_hilbert_fast(void)
{
    uint64_t n = 0;
    for (int b = 1; b <= 4; b++)                         /* every cell at the small orders */
        for (uint32_t x = 0; x < (1u << b); x++)
            for (uint32_t y = 0; y < (1u << b); y++)
                for (uint32_t z = 0; z < (1u << b); z++, n++) {
                    const uint32_t c[3] = { x, y, z };
                    CHECK(pt_hilbert_key(c, 3, b) == ref_hilbert_key(c, 3, b));
                }
    for (int b = 5; b <= 20; b++)
        for (int i = 0; i < (b == PT_HBITS ? 300000 : 20000); i++, n++) {
            const uint32_t c[3] = { (uint32_t)rnd(), (uint32_t)rnd(), (uint32_t)rnd() };
            CHECK(pt_hilbert_key(c, 3, b) == ref_hilbert_key(c, 3, b));
        }
    for (int i = 0; i < 100000; i++) {
        const uint32_t p[3] = { (uint32_t)rrange(0, 4095), (uint32_t)rrange(0, 4095), (uint32_t)rrange(0, 4095) };
        uint64_t full = ref_hilbert_key(p, 3, PT_HBITS);
        for (int L = 1; L <= PT_HBITS; L++) {
            const uint32_t q[3] = { p[0] >> (PT_HBITS - L), p[1] >> (PT_HBITS - L), p[2] >> (PT_HBITS - L) };
            CHECK(pt_hilbert_key(q, 3, L) == full >> (3 * (PT_HBITS - L)));
        }
    }
    printf("ok  hilbert 3D fast path: equal to the generic loop on %llu keys (orders 1-20); "
           "the order-L key of the coarse cell is the prefix of the order-12 key at every L\n", (unsigned long long)n);
}

/* The box decomposition gives exactly the ranges it gave before, for boxes from one cell to
 * the whole world. */
static void test_ranges_unchanged(void)
{
    static pt_range_t a[512], b[512];
    uint64_t ranges = 0;
    for (int it = 0; it < 20000; it++) {
        uint32_t lo[3], hi[3];
        int kind = it % 4;
        for (int d = 0; d < 3; d++) {
            uint32_t side = kind == 0 ? (uint32_t)rrange(1, 4) : kind == 1 ? (uint32_t)rrange(5, 80)
                          : kind == 2 ? (uint32_t)rrange(81, 600) : (uint32_t)rrange(1, 4096);
            lo[d] = (uint32_t)rrange(0, (int32_t)(4096 - side));
            hi[d] = lo[d] + side - 1u;
        }
        int na = pt_box_ranges(lo, hi, PT_HBITS, a, 512);
        int nb = ref_box_ranges(lo, hi, PT_HBITS, b, 512);
        CHECK(na == nb);
        for (int i = 0; i < na; i++) CHECK(a[i].lo == b[i].lo && a[i].hi == b[i].hi);
        ranges += (uint64_t)na;
    }
    printf("ok  box -> ranges: 20,000 boxes from 1 cell to the whole world give exactly the old ranges (%llu ranges)\n",
           (unsigned long long)ranges);
}

static void test_ranges(void)
{
    static pt_range_t r[512];
    uint64_t inside_pts = 0, fp = 0, probes = 0;
    int max_ranges = 0;
    for (int it = 0; it < 2000; it++) {
        uint32_t lo[3], hi[3];
        for (int a = 0; a < 3; a++) {
            uint32_t x = (uint32_t)rrange(0, 4095), y = (uint32_t)rrange(0, 4095);
            if (rnd() % 2) {
                uint32_t d = (uint32_t)rrange(0, 200);
                y = x + d > 4095 ? 4095 : x + d;
            }
            lo[a] = x < y ? x : y;
            hi[a] = x < y ? y : x;
        }
        int nr = pt_box_ranges(lo, hi, PT_HBITS, r, 512);
        if (nr > max_ranges) max_ranges = nr;
        for (int i = 1; i < nr; i++) CHECK(r[i].lo > r[i - 1].hi + 1);
        for (int s = 0; s < 64; s++) {           /* no false negatives, ever */
            uint32_t c[3];
            for (int a = 0; a < 3; a++) c[a] = lo[a] + (uint32_t)(rnd() % (hi[a] - lo[a] + 1));
            CHECK(pt_key_in_ranges(pt_hilbert_key(c, 3, PT_HBITS), r, nr));
            inside_pts++;
        }
        for (int s = 0; s < 64; s++) {           /* measure over-approximation just outside */
            uint32_t c[3];
            int out = 0;
            for (int a = 0; a < 3; a++) {
                int64_t v = (int64_t)lo[a] - 8 + (int64_t)(rnd() % (hi[a] - lo[a] + 17));
                c[a] = v < 0 ? 0 : v > 4095 ? 4095 : (uint32_t)v;
                if (c[a] < lo[a] || c[a] > hi[a]) out = 1;
            }
            if (!out) continue;
            probes++;
            if (pt_key_in_ranges(pt_hilbert_key(c, 3, PT_HBITS), r, nr)) fp++;
        }
    }
    printf("ok  box -> ranges: %llu inside points all found; max %d ranges; %.0f%% of near-miss points pass the coarse gate\n",
           (unsigned long long)inside_pts, max_ranges, probes ? 100.0 * (double)fp / (double)probes : 0.0);
}

static void test_recall(void)
{
    pt_engine_t *e = make_engine(32768, 0);
    uint64_t t = T0;
    insert_n(e, 20000, &t, SPAN);
    uint64_t hits = 0;
    for (int i = 0; i < 400; i++) {
        pt_recall_req_t q;
        rand_query(&q, T0, t, SPAN);
        hits += check_query(e, &q);
    }
    printf("ok  recall: 400 random queries over 20,000 records match brute force (%llu hits)\n", (unsigned long long)hits);
}

static void test_eviction(void)
{
    pt_engine_t *e = make_engine(4096, 0);
    uint64_t t = T0;
    insert_n(e, 20000, &t, SPAN);
    pt_stats_resp_t s;
    pt_stats(e, &s);
    CHECK(s.remembers == 20000);
    CHECK(s.live + s.tombstoned <= 4096);
    for (int i = 0; i < 200; i++) {
        pt_recall_req_t q;
        rand_query(&q, T0, t, SPAN);
        check_query(e, &q);
    }
    printf("ok  eviction: 20,000 writes into 4,096 slots, %u live (%u pinned), queries still exact\n", s.live, s.pinned);
}

static void test_forget(void)
{
    pt_engine_t *e = make_engine(8192, 0);
    uint64_t t = T0;
    insert_n(e, 6000, &t, 10000);
    pt_stats_resp_t before, after;
    pt_stats(e, &before);
    pt_forget_req_t f;
    memset(&f, 0, sizeof f);
    f.box.min[0] = -3000; f.box.max[0] = 3000;
    f.box.min[1] = -3000; f.box.max[1] = 3000;
    f.box.min[2] = 0;     f.box.max[2] = 3000;
    f.t_max = UINT64_MAX;
    uint32_t n = 0;
    CHECK(pt_forget(e, &f, &n) == PT_OK);
    CHECK(n > 0);
    pt_stats(e, &after);
    CHECK(after.live == before.live - n);
    pt_recall_req_t q;
    memset(&q, 0, sizeof q);
    q.k = PT_MAX_K;
    q.filters = PT_FILTER_BOX;
    q.box = f.box;
    uint8_t nh = 0;
    pt_hit_t hits[PT_MAX_K];
    CHECK(pt_recall(e, &q, hits, &nh) == PT_OK);
    CHECK(nh == 0);
    for (int i = 0; i < 200; i++) {
        rand_query(&q, T0, t, 10000);
        check_query(e, &q);
    }
    printf("ok  forget: %u records in a 6 m box tombstoned and scrubbed; none come back\n", n);
}

static void test_novelty(void)
{
    pt_engine_t *e = make_engine(4096, 1);
    pt_record_t a;
    rand_record(&a, T0, 1000);
    a.head.frame_id = 0;
    uint64_t id;
    uint8_t nov;
    CHECK(pt_remember(e, &a, &id, &nov) == PT_OK);
    CHECK(nov == 255);                                   /* nothing remembered there before */
    uint8_t same, other, far;
    pt_novelty(e, &a, NULL, &same);
    pt_record_t b = a;
    for (int i = 0; i < PT_EMB_DIM; i++) b.emb[i] = (int8_t)rrange(-127, 127);
    pt_novelty(e, &b, NULL, &other);
    pt_record_t c = a;
    c.head.pos[0] += 5000;
    pt_novelty(e, &c, NULL, &far);
    CHECK(same <= 2);
    CHECK(other > 90 && other < 165);
    CHECK(far == 255);
    printf("ok  novelty: same thing same place %u, different thing %u, empty place %u\n", same, other, far);
}

static void test_traj(void)
{
    pt_engine_t *e = make_engine(4096, 0);
    uint64_t t = T0;
    insert_n(e, 1000, &t, SPAN);
    uint16_t seqs[20];
    for (int i = 0; i < 20; i++) seqs[i] = (uint16_t)i;
    for (int i = 19; i > 0; i--) { int j = (int)(rnd() % (uint64_t)(i + 1)); uint16_t x = seqs[i]; seqs[i] = seqs[j]; seqs[j] = x; }
    for (int i = 0; i < 20; i++) {
        pt_record_t r;
        rand_record(&r, t, SPAN);
        t += 1000000000ull;
        r.tail.traj_id = 999;
        r.tail.traj_seq = seqs[i];
        uint64_t id;
        uint8_t nov;
        CHECK(pt_remember(e, &r, &id, &nov) == PT_OK);
    }
    pt_traj_req_t q = { 999, 0, UINT64_MAX, 0 };
    pt_hit_t hits[PT_MAX_TRAJ];
    uint8_t n = 0;
    CHECK(pt_traj(e, &q, hits, &n) == PT_OK);
    CHECK(n == 20);
    for (int i = 0; i < 20; i++) CHECK(hits[i].score == i);
    printf("ok  trajectory: 20 shuffled points come back in sequence\n");
}

static void test_sleep(void)
{
    pt_engine_t *e = make_engine(16384, 0);
    uint64_t t = T0;
    insert_n(e, 8000, &t, 4000);                         /* dense room: many shared cells */
    pt_stats_resp_t before, after;
    pt_stats(e, &before);
    pt_sleep_req_t q = { 0, 1000 };
    pt_sleep_resp_t r;
    CHECK(pt_sleep(e, &q, &r) == PT_OK);
    pt_stats(e, &after);
    CHECK(r.summaries > 0);
    CHECK(r.merged >= 2 * r.summaries);
    CHECK(after.live == before.live - r.merged + r.summaries);
    CHECK(after.summaries == before.summaries + r.summaries);
    for (int i = 0; i < 200; i++) {
        pt_recall_req_t rq;
        rand_query(&rq, T0, t, 4000);
        check_query(e, &rq);
    }
    printf("ok  sleep: %u old memories consolidated into %u summaries, %u slots freed; queries exact\n",
           r.merged, r.summaries, r.freed);
}

/* Full scans with no box and no time window skip the line-0 gate and trust the dead bitmap. Run each
 * such query twice, once that way and once with a time window that admits every record but forces
 * the gate, after forgets by id and by box, consolidation, eviction and slot reuse have left
 * tombstones everywhere: the answers must be identical, match brute force, and never contain a
 * forgotten id. */
static void test_full_scan_gate(void)
{
    pt_engine_t *e = make_engine(8192, 0);
    uint64_t t = T0;
    static uint64_t ids[7000];
    pt_record_t r;
    for (int i = 0; i < 7000; i++) {
        rand_record(&r, t, 4000);
        t += 1000000000ull;
        uint8_t nov;
        CHECK(pt_remember(e, &r, &ids[i], &nov) == PT_OK);
    }
    for (int i = 0; i < 7000; i += 10) {                 /* scattered tombstones, pinned ones too */
        pt_forget_req_t f;
        memset(&f, 0, sizeof f);
        f.by_id = 1;
        f.id = ids[i];
        uint32_t n = 0;
        CHECK(pt_forget(e, &f, &n) == PT_OK);
        CHECK(n == 1);
    }
    pt_forget_req_t fb;
    memset(&fb, 0, sizeof fb);
    fb.box.min[0] = -1500; fb.box.max[0] = 1500;
    fb.box.min[1] = -1500; fb.box.max[1] = 1500;
    fb.box.min[2] = 0;     fb.box.max[2] = 3000;
    fb.t_max = UINT64_MAX;
    uint32_t n_box = 0;
    CHECK(pt_forget(e, &fb, &n_box) == PT_OK);
    pt_sleep_req_t sq = { 0, 1000 };
    pt_sleep_resp_t sr;
    CHECK(pt_sleep(e, &sq, &sr) == PT_OK);
    insert_n(e, 3000, &t, 4000);                         /* past capacity: eviction and slot reuse */

    for (int i = 0; i < 300; i++) {
        pt_recall_req_t a;
        memset(&a, 0, sizeof a);
        for (int d = 0; d < PT_EMB_DIM; d++) a.q[d] = (int8_t)rrange(-127, 127);
        for (int d = 0; d < PT_SDR_BYTES; d++) a.q_sdr[d] = (uint8_t)rnd();
        a.k = (uint8_t)rrange(1, PT_MAX_K);
        a.mode = (i % 5 == 0) ? PT_SCORE_SDR : PT_SCORE_DENSE;
        if (i % 3 == 0) {
            a.filters |= PT_FILTER_LABEL;
            a.label = (uint16_t)(rnd() % 8);
        }
        if (i % 7 == 0) {                                /* a full window is no window either */
            a.filters |= PT_FILTER_TIME;
            a.t_min = 0;
            a.t_max = UINT64_MAX;
        }
        pt_recall_req_t b = a;
        b.filters |= PT_FILTER_TIME;
        b.t_min = 1;
        b.t_max = UINT64_MAX - 1;
        pt_hit_t ha[PT_MAX_K], hb[PT_MAX_K];
        uint8_t na = 0, nb = 0;
        int where = (i % 4 == 1);
        CHECK((where ? pt_where(e, &a, ha, &na) : pt_recall(e, &a, ha, &na)) == PT_OK);
        CHECK((where ? pt_where(e, &b, hb, &nb) : pt_recall(e, &b, hb, &nb)) == PT_OK);
        CHECK(na == nb);
        CHECK(memcmp(ha, hb, (size_t)na * sizeof ha[0]) == 0);
        for (int h = 0; h < na; h++)
            for (int j = 0; j < 7000; j += 10) CHECK(ha[h].id != ids[j]);
        if (!where) check_query(e, &a);
    }
    for (uint32_t tid = 0; tid < 50; tid += 7) {
        pt_traj_req_t qa = { tid, 0, UINT64_MAX, 0 }, qb = { tid, 1, UINT64_MAX - 1, 0 };
        pt_hit_t ha[PT_MAX_TRAJ], hb[PT_MAX_TRAJ];
        uint8_t na = 0, nb = 0;
        CHECK(pt_traj(e, &qa, ha, &na) == PT_OK);
        CHECK(pt_traj(e, &qb, hb, &nb) == PT_OK);
        CHECK(na == nb && na > 0);
        CHECK(memcmp(ha, hb, (size_t)na * sizeof ha[0]) == 0);
    }
    pt_stats_resp_t st;
    pt_stats(e, &st);
    printf("ok  full scans: 300 recalls/wheres and 8 trajectories without the gate match the gated scan and brute force "
           "(%u live after 700 forgets by id, %u by box, %u merged, eviction)\n", st.live, n_box, sr.merged);
}

static int s_frames;
static uint8_t s_last_op;
static void count_cb(void *u, uint8_t op, uint16_t seq, const uint8_t *pl, uint16_t len)
{
    (void)u; (void)seq; (void)pl; (void)len;
    s_frames++;
    s_last_op = op;
}

static void test_proto(void)
{
    pt_engine_t *e = make_engine(1024, 1);
    static pt_reflex_t rx;
    static pt_proto_t p;
    static uint8_t frame[PT_FRAME_MAX], reply[PT_FRAME_MAX];
    pt_reflex_init(&rx);
    pt_proto_init(&p, e, &rx, NULL);

    pt_record_t r;
    rand_record(&r, T0, 1000);
    memcpy(frame + PT_HDR_BYTES, &r, sizeof r);
    size_t fl = pt_frame_finish(frame, PT_OP_REMEMBER, 42, sizeof r);
    const uint8_t junk[] = { 'x', 'P', 'Q', 'P', 'T', 9, 9 };
    pt_proto_feed(&p, junk, sizeof junk, count_cb, NULL);
    for (size_t i = 0; i < fl; i += 7) pt_proto_feed(&p, frame + i, fl - i < 7 ? fl - i : 7, count_cb, NULL);
    CHECK(s_frames == 1 && s_last_op == PT_OP_REMEMBER);
    frame[PT_HDR_BYTES + 3] ^= 0xFF;                    /* corrupt payload: dropped by CRC */
    pt_proto_feed(&p, frame, fl, count_cb, NULL);
    CHECK(s_frames == 1);
    frame[PT_HDR_BYTES + 3] ^= 0xFF;

    size_t rl = pt_proto_handle(&p, PT_OP_REMEMBER, 42, frame + PT_HDR_BYTES, sizeof r, reply, sizeof reply);
    CHECK(rl == PT_HDR_BYTES + 10 + 2);
    CHECK(reply[3] == (PT_OP_REMEMBER | PT_OP_REPLY) && reply[4] == 42 && reply[PT_HDR_BYTES] == PT_OK);
    rl = pt_proto_handle(&p, 0x7E, 1, NULL, 0, reply, sizeof reply);
    CHECK(reply[PT_HDR_BYTES] == PT_ERR_BAD_OP);
    printf("ok  protocol: resyncs after garbage, drops bad CRC, replies with status\n");
}

/* A frame cut short (or with a corrupted length) must not swallow the frames after it once the
 * transport has reported an idle line. Without pt_proto_reset the parser keeps waiting for the
 * missing bytes and eats the next frame as payload. */
static void test_proto_idle_reset(void)
{
    pt_engine_t *e = make_engine(1024, 1);
    static pt_reflex_t rx;
    static pt_proto_t p;
    static uint8_t big[PT_FRAME_MAX], pose[64];
    pt_reflex_init(&rx);
    pt_proto_init(&p, e, &rx, NULL);

    memset(big + PT_HDR_BYTES, 0x5A, 400);
    pt_frame_finish(big, PT_OP_REMEMBER, 1, 400);
    pt_pose_req_t q;
    memset(&q, 0, sizeof q);
    memcpy(pose + PT_HDR_BYTES, &q, sizeof q);
    size_t pl = pt_frame_finish(pose, PT_OP_POSE, 2, sizeof q);

    s_frames = 0;
    pt_proto_feed(&p, big, 40, count_cb, NULL);          /* header + part of the payload, then silence */
    pt_proto_feed(&p, pose, pl, count_cb, NULL);
    CHECK(s_frames == 0);                                /* the stall: POSE was taken as payload */
    pt_proto_reset(&p);                                  /* what the transport does after an idle gap */
    pt_proto_feed(&p, big, 40, count_cb, NULL);
    pt_proto_reset(&p);
    pt_proto_feed(&p, pose, pl, count_cb, NULL);
    CHECK(s_frames == 1 && s_last_op == PT_OP_POSE);
    printf("ok  protocol: an idle reset drops a truncated frame, the next frame is parsed\n");
}

/* CLEAR_ESTOP must release the line while the reflex lock is held. Released after unlock, it can
 * overwrite an e-stop raised by the trigger interrupt or the watchdog in between: flag latched, line low. */
static int s_lock_depth, s_estop_calls, s_estop_unlocked_release;
static void t_lock(void)   { s_lock_depth++; }
static void t_unlock(void) { s_lock_depth--; }
static void t_estop(int on)
{
    s_estop_calls++;
    if (!on && s_lock_depth == 0) s_estop_unlocked_release++;
}

static void test_clear_estop_locked(void)
{
    pt_engine_t *e = make_engine(1024, 1);
    static pt_reflex_t rx;
    static pt_proto_t p;
    static uint8_t reply[PT_FRAME_MAX];
    pt_reflex_init(&rx);
    pt_proto_hooks_t hooks = { t_lock, t_unlock, t_estop, NULL, NULL, NULL };
    pt_proto_init(&p, e, &rx, &hooks);

    rx.estop = 1;
    pt_reflex_req_t q;
    memset(&q, 0, sizeof q);
    q.action = PT_REFLEX_CLEAR_ESTOP;
    pt_proto_handle(&p, PT_OP_REFLEX_ARM, 1, (const uint8_t *)&q, sizeof q, reply, sizeof reply);
    CHECK(reply[PT_HDR_BYTES] == PT_OK && rx.estop == 0);
    CHECK(s_estop_calls == 1 && s_estop_unlocked_release == 0 && s_lock_depth == 0);
    printf("ok  reflex: CLEAR_ESTOP releases the line under the lock\n");
}

/* A platform dot product installed with pt_engine_set_dot must actually be used (stored records
 * and the query copy are 16-byte aligned), must never see a misaligned pointer, and results must
 * still match brute force. */
static uint32_t s_fast_calls, s_fast_misaligned;
static int32_t fast_dot(const int8_t *a, const int8_t *b)
{
    s_fast_calls++;
    if ((((uintptr_t)a) | ((uintptr_t)b)) & 15u) s_fast_misaligned++;
    int32_t s = 0;
    for (int i = 0; i < PT_EMB_DIM; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}

static void test_fast_dot(void)
{
    pt_engine_t *e = make_engine(8192, 1);
    uint64_t t = T0;
    insert_n(e, 6000, &t, 8000);
    pt_engine_set_dot(fast_dot);
    uint32_t hits = 0;
    for (int i = 0; i < 100; i++) {
        struct { uint8_t pad; pt_recall_req_t q; } __attribute__((packed)) odd;   /* query at an odd address */
        pt_recall_req_t q;
        rand_query(&q, T0, t, 8000);
        q.mode = PT_SCORE_DENSE;
        memcpy(&odd.q, &q, sizeof q);
        pt_hit_t h1[PT_MAX_K], h2[PT_MAX_K];
        uint8_t n1 = 0, n2 = 0;
        CHECK(pt_recall(e, &q, h1, &n1) == PT_OK);
        CHECK(pt_recall(e, (const pt_recall_req_t *)(const void *)&odd.q, h2, &n2) == PT_OK);
        CHECK(n1 == n2);
        for (int k = 0; k < n1; k++) CHECK(h1[k].score == h2[k].score);
        hits += check_query(e, &q);
    }
    pt_engine_set_dot(NULL);
    CHECK(s_fast_calls > 1000 && s_fast_misaligned == 0);
    printf("ok  fast dot hook: %u calls, all 16-byte aligned (query at an odd address too), %u hits exact\n", s_fast_calls, hits);
}

/* ---- benchmark ---- */

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void bench_recall(pt_engine_t *e, const char *name, int iters, int32_t hxy, int32_t hz, int use_box)
{
    uint64_t *lat = malloc((size_t)iters * sizeof(uint64_t));
    uint64_t cand = 0;
    for (int i = 0; i < iters; i++) {
        pt_recall_req_t q;
        memset(&q, 0, sizeof q);
        for (int d = 0; d < PT_EMB_DIM; d++) q.q[d] = (int8_t)rrange(-127, 127);
        q.k = 8;
        if (use_box) {
            int32_t cx = rrange(-SPAN + hxy, SPAN - hxy), cy = rrange(-SPAN + hxy, SPAN - hxy), cz = rrange(hz, 3000 - hz > hz ? 3000 - hz : hz);
            q.filters = PT_FILTER_BOX;
            q.box.min[0] = cx - hxy; q.box.max[0] = cx + hxy;
            q.box.min[1] = cy - hxy; q.box.max[1] = cy + hxy;
            q.box.min[2] = cz - hz;  q.box.max[2] = cz + hz;
        }
        pt_hit_t hits[PT_MAX_K];
        uint8_t n;
        uint64_t t0 = now_ns();
        pt_recall(e, &q, hits, &n);
        lat[i] = now_ns() - t0;
        cand += n;
    }
    (void)cand;   /* newer clang flags a set-but-unused variable */
    qsort(lat, (size_t)iters, sizeof *lat, cmp_u64);
    printf("    %-34s p50 %8.1f us   p99 %8.1f us\n", name, (double)lat[iters / 2] / 1e3, (double)lat[iters * 99 / 100] / 1e3);
    free(lat);
}

static void bench(void)
{
    const uint32_t N = 120000;
    pt_engine_t *e = make_engine(131072, 1);
    pt_record_t r;
    uint64_t t = T0;
    uint64_t t0 = now_ns();
    for (uint32_t i = 0; i < N; i++) {
        rand_record(&r, t, SPAN);
        r.head.frame_id = 0;
        t += 50000000ull;
        uint64_t id;
        uint8_t nov;
        CHECK(pt_remember(e, &r, &id, &nov) == PT_OK);
    }
    double secs = (double)(now_ns() - t0) / 1e9;
    printf("\nbenchmark (this host's CPU, not the ESP32-P4): %u records in a 50 x 50 x 3 m space\n", N);
    printf("    %-34s %8.0f records/s\n", "insert (with automatic novelty)", (double)N / secs);
    bench_recall(e, "recall, 1 m box (~16 candidates)", 2000, 500, 500, 1);
    bench_recall(e, "recall, 5 x 5 x 3 m box (~1,200)", 1000, 2500, 1500, 1);
    bench_recall(e, "recall, whole memory (120,000)", 50, 0, 0, 0);
    uint64_t lat[1000];
    for (int i = 0; i < 1000; i++) {
        rand_record(&r, t, SPAN);
        r.head.frame_id = 0;
        uint8_t nov;
        uint64_t s = now_ns();
        pt_novelty(e, &r, NULL, &nov);
        lat[i] = now_ns() - s;
    }
    qsort(lat, 1000, sizeof lat[0], cmp_u64);
    printf("    %-34s p50 %8.1f us   p99 %8.1f us\n", "novelty (300 mm neighbourhood)", (double)lat[500] / 1e3, (double)lat[990] / 1e3);
    pt_sleep_req_t sq = { 0, 3600 };
    pt_sleep_resp_t sr;
    t0 = now_ns();
    pt_sleep(e, &sq, &sr);
    printf("    %-34s %8.1f ms   (%u merged into %u)\n", "sleep pass over the whole index", (double)(now_ns() - t0) / 1e6, sr.merged, sr.summaries);
}

int main(int argc, char **argv)
{
    int run_bench = !(argc > 1 && strcmp(argv[1], "--no-bench") == 0);
    test_layout();
    test_hilbert_continuity(3, 4);
    test_hilbert_continuity(4, 3);
    test_hilbert_continuity(2, 6);
    test_prefix();
    test_hilbert_fast();
    test_ranges_unchanged();
    test_ranges();
    test_recall();
    test_eviction();
    test_forget();
    test_novelty();
    test_traj();
    test_sleep();
    test_full_scan_gate();
    test_proto();
    test_proto_idle_reset();
    test_clear_estop_locked();
    test_fast_dot();
    printf("all tests passed\n");
    if (run_bench) bench();
    return 0;
}
