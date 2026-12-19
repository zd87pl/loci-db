/* LOCUS Perception Tensor engine: storage, Hilbert index and the PT-ISA operations.
 *
 * Layout on the ESP32-P4:
 *   records     PSRAM   capacity x 256 B
 *   main index  PSRAM   16 B entries sorted by hkey_s (binary search + range scans)
 *   memtable    SRAM    recent inserts, unsorted; merged into main when full (mini LSM)
 *   dead bits   SRAM    1 bit per slot, so scans and compaction skip PSRAM reads
 *
 * A box query turns the box into Hilbert key ranges, scans only those ranges, checks
 * line 0 (64 B) of each candidate, and reads the 128 B embedding only for survivors.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "pt_crc.h"
#include "pt_engine.h"
#include "pt_hilbert.h"

#define RANGE_CAP   512
#define SUMMARY_CAP 64
#define GROUP_MAX   32
#define RUN_MAX     256
#define NS_PER_S    1000000000ull
#define CELL_MAX    ((1u << PT_HBITS) - 1u)
#define P8_SHIFT    (3 * (PT_HBITS - 8))   /* key bits below a p=8 cell (400 mm at 25 mm cells) */
#define SEQ_MASK    0xFFFFFFFFFFFFull
#define FENCE_STEP  32u     /* one main-index key in 32 is copied to fast SRAM; see seek() */

typedef struct { uint64_t hkey; uint32_t slot; uint32_t t_s; } ient_t;
typedef struct { uint32_t slot; uint16_t label, frame; uint8_t model; } runent_t;

struct pt_engine {
    pt_config_t cfg;
    pt_record_t *recs;
    ient_t *main;
    ient_t *mem;
    uint32_t *free_stack;
    uint32_t *dead;
    pt_range_t *ranges;
    pt_record_t *sum_buf;
    runent_t *run;
    uint32_t main_n, mem_n, free_n, high_water;
    uint64_t *fence;                 /* main[k * FENCE_STEP].hkey, fast SRAM; rebuilt after main changes */
    uint32_t fence_n;
    int fence_ok;
    uint32_t live, tomb, summaries, pinned;
    uint64_t seq, t0_ns, latest_t_ns;
    int t0_set;
    uint64_t n_remember, n_recall;
    uint32_t last_recall_us;
    pt_observer_fn obs;
    void *obs_ctx;
};

#ifdef PT_PROFILE
pt_profile_t pt_prof;
#define PROF(stmt) do { stmt; } while (0)
#define PROF_NOW() pt_prof_cycles()
#else
#define PROF(stmt) do { } while (0)
#define PROF_NOW() 0u
#endif

static inline void notify(pt_engine_t *e, int ev, const pt_record_t *r, uint64_t id)
{
    if (e->obs) e->obs(e->obs_ctx, ev, r, id);
}

typedef struct {
    const pt_box_t *box;
    int use_box;
    uint16_t frame_id;
    uint64_t t_min, t_max;
} filt_t;

typedef int (*visit_fn)(pt_engine_t *e, uint32_t slot, pt_record_t *r, void *ctx);

/* ---------- small helpers ---------- */

static inline int is_dead(const pt_engine_t *e, uint32_t s) { return (int)((e->dead[s >> 5] >> (s & 31u)) & 1u); }
static inline void set_dead(pt_engine_t *e, uint32_t s) { e->dead[s >> 5] |= 1u << (s & 31u); }
static inline void clr_dead(pt_engine_t *e, uint32_t s) { e->dead[s >> 5] &= ~(1u << (s & 31u)); }

static int32_t sat32(int64_t v)
{
    return v > INT32_MAX ? INT32_MAX : v < INT32_MIN ? INT32_MIN : (int32_t)v;
}

static uint32_t t_sec(const pt_engine_t *e, uint64_t t_ns)
{
    if (t_ns <= e->t0_ns) return 0;
    /* "No upper bound" (every query without a time window): skip a 64-bit library divide. The
     * divide would saturate too for any time origin before the year 2400. */
    if (t_ns == UINT64_MAX) return 0xFFFFFFFFu;
    uint64_t s = (t_ns - e->t0_ns) / NS_PER_S;
    return s > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)s;
}

static uint32_t to_cell(const pt_engine_t *e, int axis, int32_t v_mm)
{
    int64_t c = (int64_t)v_mm - e->cfg.origin_mm[axis];
    if (c <= 0) return 0;
    /* Both terms are int32, so 0 < c < 2^32 and a 32-bit divide is exact (rv32 has one in
     * hardware; a 64-bit divide is a library call). */
    uint32_t q = (uint32_t)c / e->cfg.cell_mm;
    return q > CELL_MAX ? CELL_MAX : q;
}

static uint8_t phase(int64_t a, int32_t lam)
{
    int64_t r = a % lam;
    if (r < 0) r += lam;
    return (uint8_t)((r * 256) / lam);
}

/* Grid code: 4 modules with periods growing by ~sqrt(2), two axes 60 degrees apart
 * (a hexagonal lattice, like entorhinal grid cells). */
static void grid_code(const int32_t pos[3], uint8_t out[8])
{
    static const int32_t lam_mm[4] = { 300, 424, 600, 849 };
    int64_t u = pos[0];
    int64_t v = ((int64_t)pos[0] * 512 + (int64_t)pos[1] * 887) / 1024;
    for (int m = 0; m < 4; m++) {
        out[2 * m] = phase(u, lam_mm[m]);
        out[2 * m + 1] = phase(v, lam_mm[m]);
    }
}

static void stamp_keys(pt_engine_t *e, pt_record_t *r)
{
    uint32_t c[4];
    for (int a = 0; a < 3; a++) c[a] = to_cell(e, a, r->head.pos[a]);
    r->head.hkey_s = pt_hilbert_key(c, 3, PT_HBITS);
    uint64_t tq = 0;
    if (e->cfg.t_cell_ns && r->head.t_ns > e->t0_ns) tq = (r->head.t_ns - e->t0_ns) / e->cfg.t_cell_ns;
    c[3] = tq > CELL_MAX ? CELL_MAX : (uint32_t)tq;
    r->head.hkey_st = pt_hilbert_key(c, 4, PT_HBITS);
    grid_code(r->head.pos, r->head.grid);
}

/* The reference dot product. A platform can install a faster one with pt_engine_set_dot (the
 * ESP32-P4 PIE kernel in main/pt_dot_pie.S); it is only called with both vectors 16-byte aligned,
 * and must return exactly what this loop returns. */
static int32_t dot_ref(const int8_t *a, const int8_t *b)
{
    int32_t s = 0;
    for (int i = 0; i < PT_EMB_DIM; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}

static pt_dot_fn s_dot_fast;

void pt_engine_set_dot(pt_dot_fn fn) { s_dot_fast = fn; }

static inline int32_t dot_i8(const int8_t *a, const int8_t *b)
{
    if (s_dot_fast && ((((uintptr_t)a) | ((uintptr_t)b)) & 15u) == 0) return s_dot_fast(a, b);
    return dot_ref(a, b);
}

static int32_t sdr_sim(const uint8_t *a, const uint8_t *b)
{
    int d = 0;
    for (int i = 0; i < PT_SDR_BYTES; i++) d += __builtin_popcount((unsigned)(a[i] ^ b[i]));
    return 256 - d;
}

static float cosine_i8(const int8_t *a, const int8_t *b)
{
    int32_t ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < PT_EMB_DIM; i++) {
        ab += (int32_t)a[i] * b[i];
        aa += (int32_t)a[i] * a[i];
        bb += (int32_t)b[i] * b[i];
    }
    if (!aa || !bb) return 0.0f;
    return (float)ab / sqrtf((float)aa * (float)bb);
}

static uint8_t sim_to_novelty(float c)
{
    if (c > 1.0f) c = 1.0f;
    if (c < -1.0f) c = -1.0f;
    return (uint8_t)((1.0f - c) * 127.5f + 0.5f);
}

static void make_hit(pt_hit_t *h, const pt_record_t *r, int32_t score)
{
    h->id = r->head.id;
    h->score = score;
    h->t_ns = r->head.t_ns;
    h->pos[0] = r->head.pos[0];
    h->pos[1] = r->head.pos[1];
    h->pos[2] = r->head.pos[2];
    h->frame_id = r->head.frame_id;
    h->heading = r->head.heading;
    h->label = r->head.label;
    h->valence = r->head.valence;
    h->novelty = r->head.novelty;
}

/* Keep the k best hits in descending score order. */
static void topk_push(pt_hit_t *hits, uint32_t *slots, uint8_t *n, uint8_t k,
                      const pt_record_t *r, uint32_t slot, int32_t score)
{
    if (*n == k && score <= hits[k - 1].score) return;
    int i = (*n < k) ? (*n)++ : k - 1;
    while (i > 0 && hits[i - 1].score < score) {
        hits[i] = hits[i - 1];
        if (slots) slots[i] = slots[i - 1];
        i--;
    }
    make_hit(&hits[i], r, score);
    if (slots) slots[i] = slot;
}

static uint32_t lower_bound(const ient_t *a, uint32_t n, uint64_t key)
{
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        PROF(pt_prof.probes++);
        if (a[mid].hkey < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static void fence_build(pt_engine_t *e)
{
    uint32_t n = 0;
    for (uint32_t i = 0; i < e->main_n; i += FENCE_STEP) e->fence[n++] = e->main[i].hkey;
    e->fence_n = n;
    e->fence_ok = 1;
}

/* Rebuild the fence at the end of whatever changed the main index (a memtable flush or a
 * compaction, which already cost milliseconds), so that no query pays the ~3,000 PSRAM reads. */
static void index_settle(pt_engine_t *e)
{
    if (!e->fence_ok) fence_build(e);
}

/* lower_bound over main[from..main_n): the first index >= from whose key is >= key. The sparse
 * fence in fast SRAM narrows the search to one block of FENCE_STEP entries (512 bytes of PSRAM)
 * instead of a binary search over the whole index, whose probes each miss the cache. */
static uint32_t seek(pt_engine_t *e, uint32_t from, uint64_t key)
{
    if (!e->fence_ok) fence_build(e);
    uint32_t lo = 0, hi = e->fence_n;
    while (lo < hi) {                        /* lo = how many fence keys are < key */
        uint32_t mid = lo + (hi - lo) / 2;
        if (e->fence[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    uint32_t end = lo < e->fence_n ? lo * FENCE_STEP : e->main_n;   /* main[end] >= key, or the end */
    if (from >= end) return from;
    uint32_t start = lo ? (lo - 1u) * FENCE_STEP + 1u : 0u;          /* main[start - 1] < key */
    if (start < from) start = from;
    return start + lower_bound(e->main + start, end - start, key);
}

static uint32_t upper_bound(const ient_t *a, uint32_t n, uint64_t key)
{
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (a[mid].hkey <= key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/* ---------- filtering and scans ---------- */

static int make_filter(int use_box, const pt_box_t *box, uint16_t frame_id,
                       uint64_t t_min, uint64_t t_max, filt_t *f)
{
    f->box = box;
    f->use_box = use_box;
    f->frame_id = frame_id;
    f->t_min = t_min;
    f->t_max = t_max;
    if (t_min > t_max) return PT_ERR_BAD_ARG;
    if (use_box)
        for (int a = 0; a < 3; a++)
            if (box->min[a] > box->max[a]) return PT_ERR_BAD_ARG;
    return PT_OK;
}

/* The line-0 gate: everything here lives in the first 64 bytes of the record. */
static int pass_head(const filt_t *f, const pt_head_t *h)
{
    if (h->flags & PT_FLAG_TOMBSTONE) return 0;
    if (h->t_ns < f->t_min || h->t_ns > f->t_max) return 0;
    if (f->use_box) {
        if (h->frame_id != f->frame_id) return 0;
        for (int a = 0; a < 3; a++)
            if (h->pos[a] < f->box->min[a] || h->pos[a] > f->box->max[a]) return 0;
    }
    return 1;
}

/* A callback, timed when profiling. */
static inline int call_cb(visit_fn fn, pt_engine_t *e, uint32_t slot, pt_record_t *r, void *ctx)
{
#ifdef PT_PROFILE
    uint32_t c = pt_prof_cycles();
    int rc = fn(e, slot, r, ctx);
    pt_prof.cyc_cb += pt_prof_cycles() - c;
    pt_prof.callbacks++;
    return rc;
#else
    return fn(e, slot, r, ctx);
#endif
}

static void visit_box(pt_engine_t *e, const filt_t *f, visit_fn fn, void *ctx)
{
    uint32_t c_start = PROF_NOW();
    (void)c_start;
    uint32_t lo[3], hi[3];
    for (int a = 0; a < 3; a++) {
        lo[a] = to_cell(e, a, f->box->min[a]);
        hi[a] = to_cell(e, a, f->box->max[a]);
    }
    int nr = pt_box_ranges(lo, hi, PT_HBITS, e->ranges, RANGE_CAP);
    uint32_t ts_lo = t_sec(e, f->t_min), ts_hi = t_sec(e, f->t_max);
    PROF(pt_prof.scans++; pt_prof.ranges += (uint64_t)nr; pt_prof.cyc_decompose += PROF_NOW() - c_start);

    uint32_t from = 0;                       /* ranges are sorted: each search starts where the last ended */
    for (int i = 0; i < nr; i++) {
        uint32_t c_seek = PROF_NOW();
        (void)c_seek;
        uint32_t j = seek(e, from, e->ranges[i].lo);
        uint32_t c_run = PROF_NOW();
        (void)c_run;
        PROF(pt_prof.cyc_seek += c_run - c_seek);
        for (; j < e->main_n && e->main[j].hkey <= e->ranges[i].hi; j++) {
            PROF(pt_prof.entries++);
            const ient_t *en = &e->main[j];
            if (en->t_s < ts_lo || en->t_s > ts_hi || is_dead(e, en->slot)) continue;
            pt_record_t *r = &e->recs[en->slot];
            PROF(pt_prof.gates++);
            if (!pass_head(f, &r->head)) continue;
            if (call_cb(fn, e, en->slot, r, ctx)) return;
        }
        PROF(pt_prof.cyc_run += PROF_NOW() - c_run);
        from = j;
    }
    uint32_t c_mem = PROF_NOW();
    (void)c_mem;
    from = 0;                                /* the memtable is sorted too: the same walk, in fast SRAM */
    for (int i = 0; i < nr && from < e->mem_n; i++) {
        uint32_t j = from + lower_bound(e->mem + from, e->mem_n - from, e->ranges[i].lo);
        for (; j < e->mem_n && e->mem[j].hkey <= e->ranges[i].hi; j++) {
            PROF(pt_prof.mem_entries++);
            const ient_t *en = &e->mem[j];
            if (en->t_s < ts_lo || en->t_s > ts_hi || is_dead(e, en->slot)) continue;
            pt_record_t *r = &e->recs[en->slot];
            PROF(pt_prof.gates++);
            if (!pass_head(f, &r->head)) continue;
            if (call_cb(fn, e, en->slot, r, ctx)) return;
        }
        from = j;
    }
    PROF(uint32_t c_end = PROF_NOW(); pt_prof.cyc_mem += c_end - c_mem; pt_prof.cyc_total += c_end - c_start);
}

/* Sequential scan over all slots (global recall, WHERE, trajectories).
 * With no box and no time window the line-0 gate can only reject tombstones, and every tombstoned
 * slot also has its dead bit set (tombstone() sets both, pt_restore clears the flag), so the scan
 * does not touch line 0 at all: one 64-byte PSRAM line fewer per record on the ESP32-P4. Callbacks
 * that need line 0 read it themselves (a label filter, or a hit entering the top k). */
static void visit_all(pt_engine_t *e, const filt_t *f, visit_fn fn, void *ctx)
{
    const int gate = f->use_box || f->t_min != 0 || f->t_max != UINT64_MAX;
    for (uint32_t s = 0; s < e->high_water; s++) {
        if (is_dead(e, s)) continue;
        pt_record_t *r = &e->recs[s];
        if (gate && !pass_head(f, &r->head)) continue;
        if (fn(e, s, r, ctx)) return;
    }
}

/* ---------- storage management ---------- */

static void tombstone(pt_engine_t *e, uint32_t s)
{
    pt_record_t *r = &e->recs[s];
    if (r->head.flags & PT_FLAG_TOMBSTONE) return;
    if (r->head.flags & PT_FLAG_PINNED) {
        e->pinned--;
        notify(e, PT_EV_UNPIN, NULL, r->head.id);
    }
    if (r->head.flags & PT_FLAG_SUMMARY) e->summaries--;
    r->head.flags |= PT_FLAG_TOMBSTONE;
    set_dead(e, s);
    e->live--;
    e->tomb++;
}

/* Merge the memtable (kept sorted, see insert_record_ex) into the sorted main run, backwards and
 * in place. An indexed slot whose dead bit is set was tombstoned, so its entry is dropped and the
 * slot freed. */
static void flush_mem(pt_engine_t *e)
{
    if (!e->mem_n) return;
    uint32_t w = 0;
    for (uint32_t i = 0; i < e->mem_n; i++) {
        if (is_dead(e, e->mem[i].slot)) {
            e->free_stack[e->free_n++] = e->mem[i].slot;
            e->tomb--;
        } else {
            e->mem[w++] = e->mem[i];
        }
    }
    int64_t i = (int64_t)e->main_n - 1, j = (int64_t)w - 1, o = (int64_t)e->main_n + (int64_t)w - 1;
    while (j >= 0) {
        if (i >= 0 && e->main[i].hkey > e->mem[j].hkey) e->main[o--] = e->main[i--];
        else e->main[o--] = e->mem[j--];
    }
    e->main_n += w;
    e->mem_n = 0;
    e->fence_ok = 0;
}

static uint32_t compact(pt_engine_t *e)
{
    uint32_t before = e->free_n;
    flush_mem(e);
    uint32_t w = 0;
    for (uint32_t i = 0; i < e->main_n; i++) {
        uint32_t s = e->main[i].slot;
        if (is_dead(e, s)) {
            e->free_stack[e->free_n++] = s;
            e->tomb--;
        } else {
            e->main[w++] = e->main[i];
        }
    }
    e->main_n = w;
    e->fence_ok = 0;
    return e->free_n - before;
}

/* Forget the weakest ~1.5% of unpinned memories; everyone else fades by the same amount. */
static void evict_batch(pt_engine_t *e)
{
    uint32_t hist[256] = { 0 }, cand = 0;
    for (uint32_t s = 0; s < e->high_water; s++) {
        if (is_dead(e, s) || (e->recs[s].head.flags & PT_FLAG_PINNED)) continue;
        hist[e->recs[s].tail.decay]++;
        cand++;
    }
    if (!cand) return;
    uint32_t want = e->cfg.capacity / 64u;
    if (want < 1) want = 1;
    if (want > cand) want = cand;
    uint32_t acc = 0;
    int T = 0;
    for (; T < 255; T++) {
        acc += hist[T];
        if (acc >= want) break;
    }
    uint32_t got = 0;
    for (uint32_t s = 0; s < e->high_water; s++) {
        if (is_dead(e, s)) continue;
        pt_record_t *r = &e->recs[s];
        if (r->head.flags & PT_FLAG_PINNED) continue;
        if (got < want && r->tail.decay <= T) {
            tombstone(e, s);
            got++;
        } else {
            r->tail.decay = (uint8_t)(r->tail.decay > T ? r->tail.decay - T : 0);
        }
    }
}

static int alloc_slot(pt_engine_t *e, uint32_t *slot)
{
    if (!e->free_n) {
        evict_batch(e);
        compact(e);
    }
    if (!e->free_n) return PT_ERR_FULL;
    *slot = e->free_stack[--e->free_n];
    return PT_OK;
}

/* keep_id: the record is being restored, so it keeps its id and nobody is told. */
static int insert_record_ex(pt_engine_t *e, pt_record_t *r, int keep_id)
{
    uint32_t slot;
    int rc = alloc_slot(e, &slot);
    if (rc) return rc;
    if (keep_id) {
        if ((r->head.id & SEQ_MASK) > e->seq) e->seq = r->head.id & SEQ_MASK;
    } else {
        notify(e, PT_EV_INSERT, NULL, 0);
        r->head.id = ((uint64_t)e->cfg.device_id << 48) | (++e->seq & SEQ_MASK);
    }
    r->tail.crc32 = pt_crc32(r, 252);
    e->recs[slot] = *r;
    clr_dead(e, slot);
    if (slot >= e->high_water) e->high_water = slot + 1;
    /* The memtable is kept sorted by key (equal keys in insertion order), so a box query
     * binary-searches it per range instead of testing every entry: about 110 us per query with 512
     * entries on the ESP32-P4 before. The insert pays a memmove in internal SRAM instead. */
    const ient_t en = { r->head.hkey_s, slot, t_sec(e, r->head.t_ns) };
    uint32_t p = upper_bound(e->mem, e->mem_n, en.hkey);
    memmove(&e->mem[p + 1], &e->mem[p], (size_t)(e->mem_n - p) * sizeof en);
    e->mem[p] = en;
    e->mem_n++;
    e->live++;
    if (r->head.flags & PT_FLAG_PINNED) e->pinned++;
    if (r->head.flags & PT_FLAG_SUMMARY) e->summaries++;
    if (r->head.t_ns > e->latest_t_ns) e->latest_t_ns = r->head.t_ns;
    if (!keep_id && (r->head.flags & PT_FLAG_PINNED)) notify(e, PT_EV_PIN, &e->recs[slot], r->head.id);
    if (e->mem_n == e->cfg.memtable_cap) flush_mem(e);
    return PT_OK;
}

static int insert_record(pt_engine_t *e, pt_record_t *r) { return insert_record_ex(e, r, 0); }

void pt_engine_set_observer(pt_engine_t *e, pt_observer_fn fn, void *ctx)
{
    e->obs = fn;
    e->obs_ctx = ctx;
}

void pt_engine_get_meta(const pt_engine_t *e, uint64_t *seq, uint64_t *t0_ns, int *t0_set)
{
    *seq = e->seq;
    *t0_ns = e->t0_ns;
    *t0_set = e->t0_set;
}

void pt_engine_set_meta(pt_engine_t *e, uint64_t seq, uint64_t t0_ns, int t0_set)
{
    if (seq > e->seq) e->seq = seq & SEQ_MASK;
    if (t0_set) {
        e->t0_ns = t0_ns;
        e->t0_set = 1;
    }
}

static int find_id(pt_engine_t *e, uint64_t id, uint32_t *slot);

int pt_engine_get(pt_engine_t *e, uint64_t id, pt_record_t *out)
{
    uint32_t s;
    if (!find_id(e, id, &s)) return 0;
    *out = e->recs[s];
    return 1;
}

int pt_restore(pt_engine_t *e, const pt_record_t *in)
{
    pt_record_t r = *in;
    if (!e->t0_set) {
        e->t0_ns = r.head.t_ns;
        e->t0_set = 1;
    }
    r.head.flags &= (uint16_t)~PT_FLAG_TOMBSTONE;
    stamp_keys(e, &r);
    int rc = insert_record_ex(e, &r, 1);
    index_settle(e);
    return rc;
}

static int find_id(pt_engine_t *e, uint64_t id, uint32_t *slot)
{
    /* TODO: id -> slot hash map. A linear scan is fine for TAG/FORGET-by-id at prototype rates. */
    for (uint32_t s = 0; s < e->high_water; s++) {
        if (!is_dead(e, s) && e->recs[s].head.id == id) {
            *slot = s;
            return 1;
        }
    }
    return 0;
}

/* ---------- novelty ---------- */

typedef struct { const int8_t *emb; float best; int found; } nctx_t;

static int nov_cb(pt_engine_t *e, uint32_t slot, pt_record_t *r, void *ctx)
{
    (void)e;
    (void)slot;
    nctx_t *x = ctx;
    float c = cosine_i8(r->emb, x->emb);
    if (c > x->best) x->best = c;
    x->found = 1;
    return 0;
}

/* Surprise = how unlike anything remembered near this place it is. 255 = nothing here yet. */
static uint8_t novelty_vs_memory(pt_engine_t *e, const pt_record_t *obs)
{
    int64_t rad = e->cfg.novelty_radius_mm;
    pt_box_t b;
    for (int a = 0; a < 3; a++) {
        b.min[a] = sat32((int64_t)obs->head.pos[a] - rad);
        b.max[a] = sat32((int64_t)obs->head.pos[a] + rad);
    }
    filt_t f;
    make_filter(1, &b, obs->head.frame_id, 0, UINT64_MAX, &f);
    nctx_t x = { obs->emb, -1.0f, 0 };
    visit_box(e, &f, nov_cb, &x);
    return x.found ? sim_to_novelty(x.best) : 255;
}

/* ---------- public API ---------- */

size_t pt_engine_big_bytes(uint32_t capacity, uint32_t memtable_cap)
{
    return (size_t)capacity * sizeof(pt_record_t) + ((size_t)capacity + memtable_cap) * sizeof(ient_t) +
           (size_t)capacity * sizeof(uint32_t) + SUMMARY_CAP * sizeof(pt_record_t);
}

pt_engine_t *pt_engine_create(const pt_config_t *cfg)
{
    if (!cfg || !cfg->capacity || !cfg->memtable_cap || !cfg->cell_mm ||
        !cfg->alloc_big || !cfg->alloc_fast || !cfg->now_us)
        return NULL;
    pt_crc_init();
    pt_engine_t *e = cfg->alloc_fast(sizeof *e);
    if (!e) return NULL;
    memset(e, 0, sizeof *e);
    e->cfg = *cfg;
    uint32_t cap = cfg->capacity;
    e->recs = cfg->alloc_big((size_t)cap * sizeof(pt_record_t));
    e->main = cfg->alloc_big(((size_t)cap + cfg->memtable_cap) * sizeof(ient_t));
    e->free_stack = cfg->alloc_big((size_t)cap * sizeof(uint32_t));
    e->sum_buf = cfg->alloc_big(SUMMARY_CAP * sizeof(pt_record_t));
    e->mem = cfg->alloc_fast((size_t)cfg->memtable_cap * sizeof(ient_t));
    e->dead = cfg->alloc_fast(((size_t)cap + 31u) / 32u * sizeof(uint32_t));
    e->ranges = cfg->alloc_fast(RANGE_CAP * sizeof(pt_range_t));
    e->run = cfg->alloc_fast(RUN_MAX * sizeof(runent_t));
    e->fence = cfg->alloc_fast(((size_t)cap + cfg->memtable_cap) / FENCE_STEP * sizeof(uint64_t) + sizeof(uint64_t));
    if (!e->recs || !e->main || !e->free_stack || !e->sum_buf || !e->mem || !e->dead || !e->ranges || !e->run || !e->fence)
        return NULL;   /* firmware: allocation failure at boot is fatal anyway */
    memset(e->dead, 0xFF, ((size_t)cap + 31u) / 32u * sizeof(uint32_t));
    for (uint32_t i = 0; i < cap; i++) e->free_stack[i] = cap - 1 - i;
    e->free_n = cap;
    if (cfg->t_origin_ns) {
        e->t0_ns = cfg->t_origin_ns;
        e->t0_set = 1;
    }
    return e;
}

int pt_remember(pt_engine_t *e, const pt_record_t *in, uint64_t *id, uint8_t *novelty)
{
    if (!e->t0_set) {
        e->t0_ns = in->head.t_ns;
        e->t0_set = 1;
    }
    pt_record_t r = *in;
    uint16_t keep = r.head.flags & (PT_FLAG_PRIVATE | PT_EMB_FMT_MASK);
    stamp_keys(e, &r);
    r.head.novelty = e->cfg.auto_novelty ? novelty_vs_memory(e, &r) : in->head.novelty;
    r.head.flags = (uint16_t)(keep | PT_TIER_HOT);
    if (r.head.valence < 0) r.head.flags |= PT_FLAG_PINNED;
    r.tail.schema = PT_SCHEMA_VERSION;
    r.tail.replays = 0;
    unsigned d = 64u + r.head.salience / 2u + r.head.novelty / 4u;
    r.tail.decay = (r.head.valence < 0 || d > 255u) ? 255 : (uint8_t)d;

    int rc = insert_record(e, &r);
    index_settle(e);
    if (rc == PT_OK) {
        *id = r.head.id;
        *novelty = r.head.novelty;
        e->n_remember++;
    }
    return rc;
}

typedef struct {
    const pt_recall_req_t *q;
    pt_hit_t *hits;
    uint32_t slots[PT_MAX_TRAJ];
    uint8_t n, k;
    uint32_t traj;
    /* Aligned copy of the query vector: the request struct is packed and arrives at any address,
     * and the fast dot product needs 16-byte alignment. */
    int8_t qv[PT_EMB_DIM] __attribute__((aligned(16)));
} qctx_t;

static int recall_cb(pt_engine_t *e, uint32_t slot, pt_record_t *r, void *ctx)
{
    (void)e;
    qctx_t *c = ctx;
    if ((c->q->filters & PT_FILTER_LABEL) && r->head.label != c->q->label) return 0;
    int32_t s = (c->q->mode == PT_SCORE_SDR) ? sdr_sim(r->tail.sdr, c->q->q_sdr) : dot_i8(r->emb, c->qv);
    topk_push(c->hits, c->slots, &c->n, c->k, r, slot, s);
    return 0;
}

static int run_query(pt_engine_t *e, const pt_recall_req_t *q, pt_hit_t *hits, uint8_t *n)
{
    if (q->k == 0 || q->k > PT_MAX_K || q->mode > PT_SCORE_SDR) return PT_ERR_BAD_ARG;
    int use_time = (q->filters & PT_FILTER_TIME) != 0;
    filt_t f;
    int rc = make_filter((q->filters & PT_FILTER_BOX) != 0, &q->box, q->frame_id,
                         use_time ? q->t_min : 0, use_time ? q->t_max : UINT64_MAX, &f);
    if (rc) return rc;
    qctx_t c;
    c.q = q;
    memcpy(c.qv, q->q, sizeof c.qv);
    c.hits = hits;
    c.n = 0;
    c.k = q->k;
    if (f.use_box) visit_box(e, &f, recall_cb, &c);
    else visit_all(e, &f, recall_cb, &c);
    for (uint8_t i = 0; i < c.n; i++) {      /* recalled memories fade more slowly */
        pt_record_t *r = &e->recs[c.slots[i]];
        unsigned d = r->tail.decay + 16u;
        r->tail.decay = d > 255u ? 255 : (uint8_t)d;
    }
    *n = c.n;
    return PT_OK;
}

int pt_recall(pt_engine_t *e, const pt_recall_req_t *q, pt_hit_t hits[PT_MAX_K], uint8_t *n)
{
    uint64_t t0 = e->cfg.now_us();
    int rc = run_query(e, q, hits, n);
    e->n_recall++;
    e->last_recall_us = (uint32_t)(e->cfg.now_us() - t0);
    return rc;
}

int pt_where(pt_engine_t *e, const pt_recall_req_t *q, pt_hit_t hits[PT_MAX_K], uint8_t *n)
{
    int rc = run_query(e, q, hits, n);
    if (rc) return rc;
    for (int i = 1; i < *n; i++) {           /* best matches, newest first */
        pt_hit_t h = hits[i];
        int j = i;
        while (j > 0 && hits[j - 1].t_ns < h.t_ns) {
            hits[j] = hits[j - 1];
            j--;
        }
        hits[j] = h;
    }
    return PT_OK;
}

int pt_novelty(pt_engine_t *e, const pt_record_t *obs, const int8_t *pred, uint8_t *novelty)
{
    *novelty = pred ? sim_to_novelty(cosine_i8(obs->emb, pred)) : novelty_vs_memory(e, obs);
    return PT_OK;
}

static int traj_cb(pt_engine_t *e, uint32_t slot, pt_record_t *r, void *ctx)
{
    (void)e;
    qctx_t *c = ctx;
    if (r->tail.traj_id != c->traj) return 0;
    topk_push(c->hits, NULL, &c->n, c->k, r, slot, -(int32_t)r->tail.traj_seq);
    return 0;
}

int pt_traj(pt_engine_t *e, const pt_traj_req_t *q, pt_hit_t hits[PT_MAX_TRAJ], uint8_t *n)
{
    filt_t f;
    int rc = make_filter(0, NULL, 0, q->t_min, q->t_max, &f);
    if (rc) return rc;
    qctx_t c;
    c.q = NULL;
    c.hits = hits;
    c.n = 0;
    c.k = (q->max && q->max <= PT_MAX_TRAJ) ? q->max : PT_MAX_TRAJ;
    c.traj = q->traj_id;
    visit_all(e, &f, traj_cb, &c);
    for (uint8_t i = 0; i < c.n; i++) hits[i].score = -hits[i].score;   /* back to traj_seq, ascending */
    *n = c.n;
    return PT_OK;
}

int pt_tag(pt_engine_t *e, const pt_tag_req_t *q, int32_t pos[3], uint16_t *frame_id)
{
    uint32_t s;
    if (!find_id(e, q->id, &s)) return PT_ERR_NOT_FOUND;
    pt_record_t *r = &e->recs[s];
    const int8_t old_valence = r->head.valence;
    const uint16_t old_flags = r->head.flags;
    r->head.valence = q->valence;
    int pin = q->pin || q->valence < 0;
    if (pin && !(r->head.flags & PT_FLAG_PINNED)) {
        r->head.flags |= PT_FLAG_PINNED;
        e->pinned++;
    } else if (!pin && (r->head.flags & PT_FLAG_PINNED)) {
        r->head.flags &= (uint16_t)~PT_FLAG_PINNED;
        e->pinned--;
        notify(e, PT_EV_UNPIN, NULL, r->head.id);
    }
    if (q->reflex) r->head.flags |= PT_FLAG_REFLEX;
    else r->head.flags &= (uint16_t)~PT_FLAG_REFLEX;
    if (pin) r->tail.decay = 255;
    r->tail.crc32 = pt_crc32(r, 252);
    /* Only when something stored changed: a host that re-tags a danger every second must not
     * rewrite flash every second. */
    if (pin && (r->head.valence != old_valence || r->head.flags != old_flags)) notify(e, PT_EV_PIN, r, r->head.id);
    pos[0] = r->head.pos[0];
    pos[1] = r->head.pos[1];
    pos[2] = r->head.pos[2];
    *frame_id = r->head.frame_id;
    return PT_OK;
}

static int forget_cb(pt_engine_t *e, uint32_t slot, pt_record_t *r, void *ctx)
{
    memset(r->emb, 0, sizeof r->emb);           /* scrub now; the slot is reused later */
    memset(r->tail.sdr, 0, sizeof r->tail.sdr);
    tombstone(e, slot);
    (*(uint32_t *)ctx)++;
    return 0;
}

int pt_forget(pt_engine_t *e, const pt_forget_req_t *q, uint32_t *count)
{
    uint32_t n = 0;
    if (q->by_id) {
        uint32_t s;
        if (find_id(e, q->id, &s)) forget_cb(e, s, &e->recs[s], &n);
    } else {
        filt_t f;
        int rc = make_filter(1, &q->box, q->frame_id, q->t_min, q->t_max, &f);
        if (rc) return rc;
        visit_box(e, &f, forget_cb, &n);
    }
    if (e->tomb > e->live / 8u) compact(e);
    index_settle(e);
    *count = n;
    return PT_OK;
}

/* ---------- SLEEP: hippocampal-style consolidation ---------- */

static int cmp_run(const void *a, const void *b)
{
    const runent_t *x = a, *y = b;
    if (x->label != y->label) return x->label < y->label ? -1 : 1;
    if (x->frame != y->frame) return x->frame < y->frame ? -1 : 1;
    if (x->model != y->model) return x->model < y->model ? -1 : 1;
    return (x->slot > y->slot) - (x->slot < y->slot);
}

static void build_summary(pt_engine_t *e, const uint32_t *slots, uint32_t n, uint64_t sid, pt_record_t *out)
{
    float acc[PT_EMB_DIM] = { 0 };
    int64_t p[3] = { 0, 0, 0 };
    uint32_t conf = 0, reps = 1;
    uint8_t sal = 0, nov = 0;
    uint64_t tmax = 0;
    const pt_record_t *first = &e->recs[slots[0]];

    memset(out, 0, sizeof *out);
    for (uint32_t i = 0; i < n; i++) {
        const pt_record_t *r = &e->recs[slots[i]];
        float nn = 0.0f;
        for (int d = 0; d < PT_EMB_DIM; d++) nn += (float)r->emb[d] * (float)r->emb[d];
        nn = sqrtf(nn);
        if (nn > 0.0f)
            for (int d = 0; d < PT_EMB_DIM; d++) acc[d] += (float)r->emb[d] / nn;
        for (int a = 0; a < 3; a++) p[a] += r->head.pos[a];
        conf += r->head.conf;
        if (r->head.salience > sal) sal = r->head.salience;
        if (r->head.novelty > nov) nov = r->head.novelty;
        if (r->head.t_ns > tmax) tmax = r->head.t_ns;
        reps += r->tail.replays;
        if (i < 4) {
            uint64_t delta = sid - r->head.id;
            out->tail.causal[i] = delta <= 0xFFFFFFFFull ? (uint32_t)delta : 0;
        }
    }
    float norm = 0.0f;
    for (int d = 0; d < PT_EMB_DIM; d++) norm += acc[d] * acc[d];
    norm = sqrtf(norm);
    for (int d = 0; d < PT_EMB_DIM; d++) {
        float v = norm > 0.0f ? acc[d] / norm * 127.0f : 0.0f;
        out->emb[d] = (int8_t)(v > 127.0f ? 127 : v < -127.0f ? -127 : lrintf(v));
    }
    for (int a = 0; a < 3; a++) out->head.pos[a] = (int32_t)(p[a] / (int64_t)n);
    out->head.t_ns = tmax;
    out->head.frame_id = first->head.frame_id;
    out->head.heading = first->head.heading;
    out->head.label = first->head.label;
    out->head.conf = (uint8_t)(conf / n);
    out->head.salience = sal;
    out->head.novelty = nov;
    out->head.flags = (uint16_t)(PT_TIER_HOT | PT_FLAG_SUMMARY | (first->head.flags & PT_EMB_FMT_MASK));
    out->tail.emb_model = first->tail.emb_model;
    out->tail.emb_scale = first->tail.emb_scale;
    out->tail.schema = PT_SCHEMA_VERSION;
    out->tail.replays = (uint8_t)(reps > 255u ? 255u : reps);
    out->tail.decay = 192;
    stamp_keys(e, out);
}

static void process_run(pt_engine_t *e, uint32_t rn, uint64_t base_seq, uint32_t *nsum, uint32_t *merged)
{
    runent_t *run = e->run;
    qsort(run, rn, sizeof *run, cmp_run);
    uint32_t i = 0;
    while (i < rn && *nsum < SUMMARY_CAP) {
        uint32_t j = i + 1;
        while (j < rn && j - i < GROUP_MAX && run[j].label == run[i].label &&
               run[j].frame == run[i].frame && run[j].model == run[i].model)
            j++;
        if (j - i >= 2) {
            uint32_t slots[GROUP_MAX];
            for (uint32_t k = i; k < j; k++) slots[k - i] = run[k].slot;
            uint64_t sid = ((uint64_t)e->cfg.device_id << 48) | ((base_seq + 1u + *nsum) & SEQ_MASK);
            build_summary(e, slots, j - i, sid, &e->sum_buf[*nsum]);
            for (uint32_t k = 0; k < j - i; k++) tombstone(e, slots[k]);
            (*nsum)++;
            *merged += j - i;
        }
        i = j;
    }
}

/* Merge old, unpinned memories that share a 400 mm cell, label, frame and embedding model
 * into one summary each (the software version of LOCI-DB's raw -> summary aging). */
int pt_sleep(pt_engine_t *e, const pt_sleep_req_t *q, pt_sleep_resp_t *out)
{
    uint64_t t0 = e->cfg.now_us(), budget_us = (uint64_t)q->budget_ms * 1000u;
    uint64_t age = (uint64_t)q->min_age_s * NS_PER_S;
    uint64_t cutoff = e->latest_t_ns > age ? e->latest_t_ns - age : 0;
    uint32_t nsum = 0, merged = 0, rn = 0;
    uint64_t run_pre = 0;

    flush_mem(e);                        /* everything sorted, so a cell is one contiguous run */
    uint64_t base_seq = e->seq;          /* summaries get ids base_seq+1, +2, ... in order */
    for (uint32_t i = 0; i < e->main_n && nsum < SUMMARY_CAP; i++) {
        if ((i & 255u) == 0 && budget_us && e->cfg.now_us() - t0 > budget_us) break;
        uint32_t s = e->main[i].slot;
        if (is_dead(e, s)) continue;
        const pt_record_t *r = &e->recs[s];
        if ((r->head.flags & (PT_FLAG_PINNED | PT_FLAG_SUMMARY)) || r->head.valence < 0 || r->head.t_ns > cutoff)
            continue;
        uint64_t pre = e->main[i].hkey >> P8_SHIFT;
        if (rn && (pre != run_pre || rn == RUN_MAX)) {
            process_run(e, rn, base_seq, &nsum, &merged);
            rn = 0;
        }
        run_pre = pre;
        e->run[rn].slot = s;
        e->run[rn].label = r->head.label;
        e->run[rn].frame = r->head.frame_id;
        e->run[rn].model = r->tail.emb_model;
        rn++;
    }
    if (rn) process_run(e, rn, base_seq, &nsum, &merged);

    uint32_t freed = compact(e);          /* frees merged slots, so summaries always fit */
    for (uint32_t i = 0; i < nsum; i++) insert_record(e, &e->sum_buf[i]);

    memset(out, 0, sizeof *out);
    out->merged = merged;
    out->summaries = nsum;
    out->freed = freed;
    index_settle(e);
    return PT_OK;
}

void pt_stats(pt_engine_t *e, pt_stats_resp_t *s)
{
    memset(s, 0, sizeof *s);
    s->capacity = e->cfg.capacity;
    s->live = e->live;
    s->tombstoned = e->tomb;
    s->summaries = e->summaries;
    s->pinned = e->pinned;
    s->memtable = e->mem_n;
    s->index_main = e->main_n;
    s->remembers = e->n_remember;
    s->recalls = e->n_recall;
    s->last_recall_us = e->last_recall_us;
}

void pt_engine_foreach_live(pt_engine_t *e, void (*fn)(const pt_record_t *r, void *ctx), void *ctx)
{
    for (uint32_t s = 0; s < e->high_water; s++)
        if (!is_dead(e, s)) fn(&e->recs[s], ctx);
}
