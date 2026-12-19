/* Layer 1 persistence, engine level: pinned records, reflex rules, ids and the time origin survive
 * a "reset" (a new engine opened on the same flash image). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "pt_persist.h"
#include "pt_proto.h"

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)
#define SIZE (64u * PTJ_SECTOR)
#define T0   1700000000000000000ull

static uint8_t s_img[SIZE];
static int f_read(void *c, uint32_t off, void *b, uint32_t n) { (void)c; memcpy(b, s_img + off, n); return 0; }
static int f_prog(void *c, uint32_t off, const void *b, uint32_t n)
{
    (void)c;
    for (uint32_t i = 0; i < n; i++) s_img[off + i] &= ((const uint8_t *)b)[i];
    return 0;
}
static int f_erase(void *c, uint32_t off) { (void)c; memset(s_img + off, 0xFF, PTJ_SECTOR); return 0; }

static int s_gate_open = 1;
static int s_gate(void *c) { (void)c; return s_gate_open; }

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27; return rs * 2685821657736338717ull; }
static void *alloc_any(size_t n) { return calloc(1, n); }
static uint64_t now_us(void) { return (uint64_t)clock(); }

typedef struct { pt_engine_t *e; pt_reflex_t x; pt_persist_t *p; pt_proto_t proto; } unit_t;

/* A boot: new engine, new reflex table, journal replayed from the image. */
static void boot(unit_t *d)
{
    pt_config_t cfg = {
        .capacity = 4096, .memtable_cap = 256, .device_id = 7, .auto_novelty = 1,
        .origin_mm = { -51200, -51200, -51200 }, .cell_mm = 25,
        .t_origin_ns = 0, .t_cell_ns = 60ull * 1000000000ull, .novelty_radius_mm = 300,
        .alloc_big = alloc_any, .alloc_fast = alloc_any, .now_us = now_us,
    };
    memset(d, 0, sizeof *d);
    d->e = pt_engine_create(&cfg);
    CHECK(d->e);
    pt_reflex_init(&d->x);
    pt_store_t st = { NULL, SIZE, f_read, f_prog, f_erase };
    d->p = pt_persist_open(&st, alloc_any, d->e, &d->x, NULL, NULL, s_gate, NULL);
    CHECK(d->p);
    pt_proto_init(&d->proto, d->e, &d->x, NULL);
    pt_proto_set_persist(&d->proto, d->p);
}

static uint64_t remember(unit_t *d, int32_t x, int32_t y, int8_t valence, uint64_t t, int8_t emb0)
{
    pt_record_t r;
    memset(&r, 0, sizeof r);
    r.head.t_ns = t;
    r.head.pos[0] = x; r.head.pos[1] = y; r.head.pos[2] = 500;
    r.head.valence = valence;
    r.head.label = 3;
    for (int i = 0; i < PT_EMB_DIM; i++) r.emb[i] = (int8_t)(rnd() % 200) - 100;
    r.emb[0] = emb0;
    uint64_t id = 0;
    uint8_t nov;
    CHECK(pt_remember(d->e, &r, &id, &nov) == PT_OK);
    return id;
}

typedef struct { uint64_t id; int found; pt_record_t r; } find_t;
static void find_cb(const pt_record_t *r, void *ctx)
{
    find_t *f = ctx;
    if (r->head.id == f->id) { f->found = 1; f->r = *r; }
}
static int find(unit_t *d, uint64_t id, pt_record_t *out)
{
    static find_t f;
    memset(&f, 0, sizeof f);
    f.id = id;
    pt_engine_foreach_live(d->e, find_cb, &f);
    if (f.found && out) *out = f.r;
    return f.found;
}

static int image_has(const void *pat, size_t n)
{
    for (uint32_t i = 0; i + n <= SIZE; i++)
        if (memcmp(s_img + i, pat, n) == 0) return 1;
    return 0;
}

/* The device's rules_changed hook only marks the rules dirty; its engine task writes them later. */
static int s_rules_dirty;
static void mark_dirty(void) { s_rules_dirty = 1; }
static void proto_deferred(unit_t *d)
{
    pt_proto_hooks_t hk = { NULL, NULL, NULL, NULL, mark_dirty, NULL };
    pt_proto_init(&d->proto, d->e, &d->x, &hk);
    pt_proto_set_persist(&d->proto, d->p);
}

static void tag(unit_t *d, uint64_t id, int8_t valence, int pin, int reflex)
{
    uint8_t out[PT_FRAME_MAX];
    pt_tag_req_t q = { id, valence, (uint8_t)pin, (uint8_t)reflex, 400 };
    pt_proto_handle(&d->proto, PT_OP_TAG, 1, (const uint8_t *)&q, sizeof q, out, sizeof out);
    CHECK(out[PT_HDR_BYTES] == PT_OK);
}

/* main/main.c sizes the store to the PSRAM with pt_engine_big_bytes and pt_persist_ram_bytes:
 * they must be exactly what create and open ask for. */
static size_t s_counted;
static void *alloc_counted(size_t n) { s_counted += n; return calloc(1, n); }
static int m_read(void *c, uint32_t off, void *b, uint32_t n) { memcpy(b, (uint8_t *)c + off, n); return 0; }
static int m_prog(void *c, uint32_t off, const void *b, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) ((uint8_t *)c)[off + i] &= ((const uint8_t *)b)[i];
    return 0;
}
static int m_erase(void *c, uint32_t off) { memset((uint8_t *)c + off, 0xFF, PTJ_SECTOR); return 0; }

static void test_ram_bytes(void)
{
    static const uint32_t caps[][2] = { { 4096, 256 }, { 6144, 1024 }, { 98304, 1024 } };
    for (unsigned i = 0; i < sizeof caps / sizeof caps[0]; i++) {
        pt_config_t cfg = {
            .capacity = caps[i][0], .memtable_cap = caps[i][1], .device_id = 7, .auto_novelty = 1,
            .origin_mm = { -51200, -51200, -51200 }, .cell_mm = 25,
            .t_origin_ns = 0, .t_cell_ns = 60ull * 1000000000ull, .novelty_radius_mm = 300,
            .alloc_big = alloc_counted, .alloc_fast = alloc_any, .now_us = now_us,
        };
        s_counted = 0;
        pt_engine_t *e = pt_engine_create(&cfg);
        CHECK(e && s_counted == pt_engine_big_bytes(caps[i][0], caps[i][1]));
        if (i != 1) continue;
        const uint32_t size = 2u << 20;      /* the 2 MiB ptjournal partition, blank as on a new board */
        uint8_t *img = malloc(size);
        CHECK(img);
        memset(img, 0xFF, size);
        pt_store_t st = { img, size, m_read, m_prog, m_erase };
        static pt_reflex_t x;
        pt_reflex_init(&x);
        s_counted = 0;
        CHECK(pt_persist_open(&st, alloc_counted, e, &x, NULL, NULL, NULL, NULL) != NULL);
        CHECK(s_counted == pt_persist_ram_bytes(size));
    }
    printf("ram sizes: create and open allocate exactly pt_engine_big_bytes and pt_persist_ram_bytes\n");
}

int main(void)
{
    static unit_t d;
    test_ram_bytes();
    memset(s_img, 0x5A, SIZE);          /* the partition starts full of unrelated data */
    boot(&d);
    pt_stats_resp_t st;
    pt_stats(d.e, &st);
    CHECK(st.live == 0);

    /* 300 ordinary memories, 3 dangers (negative valence pins them), 2 pinned by TAG. */
    uint64_t t = T0, ids[300];
    for (int i = 0; i < 300; i++, t += 1000000000ull) ids[i] = remember(&d, (int32_t)(rnd() % 8000), (int32_t)(rnd() % 8000), 0, t, 1);
    uint64_t stairs = remember(&d, 1000, 2000, -100, t, 11);
    uint64_t stove = remember(&d, 3000, 500, -50, t + 1, 12);
    uint64_t pool = remember(&d, 6000, 6000, -80, t + 2, 13);
    tag(&d, ids[10], 20, 1, 0);          /* pinned keepsake */
    tag(&d, ids[20], 0, 1, 0);
    tag(&d, stairs, -100, 1, 1);         /* and a stop zone around the stairs */
    pt_reflex_req_t rq = { { { 100, 100, 0 }, { 200, 200, 100 } }, 0, 0xFF, PT_REFLEX_ARM_BOX };
    uint8_t out[PT_FRAME_MAX];
    pt_proto_handle(&d.proto, PT_OP_REFLEX_ARM, 2, (const uint8_t *)&rq, sizeof rq, out, sizeof out);
    CHECK(out[PT_HDR_BYTES] == PT_OK && d.x.armed_count == 2);
    pt_record_t before_stairs, before_keep;
    CHECK(find(&d, stairs, &before_stairs) && find(&d, ids[10], &before_keep));
    uint64_t last_id = remember(&d, 1, 1, 0, t + 3, 1);

    /* Reset. */
    boot(&d);
    pt_persist_resp_t ps;
    pt_persist_status(d.p, &ps);
    pt_stats(d.e, &st);
    CHECK(ps.restored_records == 5 && ps.restored_rules == 2 && ps.errors == 0);
    CHECK(st.live == 5 && st.pinned == 5 && d.x.armed_count == 2);
    pt_record_t r;
    CHECK(find(&d, stairs, &r) && memcmp(&r, &before_stairs, 252) == 0);    /* byte for byte, keys included */
    CHECK(find(&d, ids[10], &r) && memcmp(&r, &before_keep, 252) == 0);
    CHECK(find(&d, stove, NULL) && find(&d, pool, NULL) && find(&d, ids[20], NULL));
    CHECK(!find(&d, ids[0], NULL) && !find(&d, last_id, NULL));             /* ordinary memories are RAM only */
    const int32_t at_stairs[3] = { 1100, 2000, 500 }, in_box[3] = { 150, 150, 50 }, away[3] = { 9000, 9000, 0 };
    CHECK(pt_reflex_hit(&d.x, at_stairs, 0) && pt_reflex_hit(&d.x, in_box, 0) && !pt_reflex_hit(&d.x, away, 0));
    /* A box query finds the restored record, so its index keys were rebuilt. */
    pt_recall_req_t q;
    memset(&q, 0, sizeof q);
    q.k = 4;
    q.filters = PT_FILTER_BOX;
    q.box.min[0] = 900; q.box.max[0] = 1100; q.box.min[1] = 1900; q.box.max[1] = 2100; q.box.min[2] = 0; q.box.max[2] = 1000;
    pt_hit_t hits[PT_MAX_K];
    uint8_t n = 0;
    CHECK(pt_recall(d.e, &q, hits, &n) == PT_OK && n == 1 && hits[0].id == stairs);
    printf("ok  persist: 5 pinned records and 2 stop zones survive a reset, byte for byte; 301 ordinary memories do not\n");

    /* Ids are never issued twice, even though the ordinary records' ids were lost. */
    uint64_t fresh = remember(&d, 2, 2, 0, t + 10, 1);
    CHECK((fresh & 0xFFFFFFFFFFFFull) > (last_id & 0xFFFFFFFFFFFFull));
    for (int i = 0; i < 200000; i++) remember(&d, (int32_t)(rnd() % 8000), (int32_t)(rnd() % 8000), 0, t + 20 + (uint64_t)i, 1);
    uint64_t hi = remember(&d, 3, 3, 0, t + 11, 1);                         /* crosses several id blocks */
    boot(&d);
    uint64_t after = remember(&d, 4, 4, 0, t + 12, 1);
    CHECK((after & 0xFFFFFFFFFFFFull) > (hi & 0xFFFFFFFFFFFFull));
    printf("ok  persist: ids keep rising across resets (last before %llu, first after %llu)\n",
           (unsigned long long)(hi & 0xFFFFFFFFFFFFull), (unsigned long long)(after & 0xFFFFFFFFFFFFull));

    /* Forget a pinned record: gone after a reset, and its embedding is not on flash any more. */
    CHECK(find(&d, stove, &r));
    CHECK(image_has(r.emb, 32));
    pt_forget_req_t fq;
    memset(&fq, 0, sizeof fq);
    fq.by_id = 1;
    fq.id = stove;
    uint32_t cnt = 0;
    CHECK(pt_forget(d.e, &fq, &cnt) == PT_OK && cnt == 1);
    CHECK(!image_has(r.emb, 32));
    /* Unpin one, disarm one rule, re-tag one (its new valence must come back). */
    tag(&d, ids[20], 0, 0, 0);
    tag(&d, ids[10], 77, 1, 0);
    rq.action = PT_REFLEX_DISARM;
    rq.slot = 1;
    pt_proto_handle(&d.proto, PT_OP_REFLEX_ARM, 3, (const uint8_t *)&rq, sizeof rq, out, sizeof out);
    CHECK(out[PT_HDR_BYTES] == PT_OK && d.x.armed_count == 1);
    boot(&d);
    pt_persist_status(d.p, &ps);
    CHECK(ps.restored_records == 3 && ps.restored_rules == 1 && ps.errors == 0);
    CHECK(!find(&d, stove, NULL) && !find(&d, ids[20], NULL));
    CHECK(find(&d, ids[10], &r) && r.head.valence == 77 && find(&d, stairs, NULL) && find(&d, pool, NULL));
    CHECK(pt_reflex_hit(&d.x, at_stairs, 0) && !pt_reflex_hit(&d.x, in_box, 0));
    printf("ok  persist: a forgotten danger stays forgotten and is scrubbed from flash; unpin, re-tag and disarm are kept\n");

    /* Re-tagging with the same values writes nothing. */
    pt_persist_status(d.p, &ps);
    uint32_t prog0 = ps.programs;
    for (int i = 0; i < 50; i++) tag(&d, ids[10], 77, 1, 0);
    pt_persist_status(d.p, &ps);
    CHECK(ps.programs == prog0);
    printf("ok  persist: 50 identical re-tags of a pinned record cause no flash writes\n");

    /* While a stop zone is armed no sector may be erased (an erase freezes the reflex path). Pins
     * use the sectors erased in advance; past that they are owed, reported as unsaved, and written
     * once erasing is allowed again. Nothing is lost in between unless the power fails. */
    for (int i = 0; i < 12; i++) pt_persist_poll(d.p);                   /* idle: build the erased pool */
    pt_persist_status(d.p, &ps);
    CHECK(ps.sectors_ready >= 3 && ps.unsaved == 0);
    uint32_t erases0 = ps.erases, ready0 = ps.sectors_ready;
    s_gate_open = 0;
    uint64_t owed[400];
    for (int i = 0; i < 400; i++) {
        owed[i] = remember(&d, (int32_t)(rnd() % 8000), (int32_t)(rnd() % 8000), -10, t + 100 + (uint64_t)i, 21);
        if (i % 8 == 0) pt_persist_poll(d.p);
    }
    pt_persist_status(d.p, &ps);
    CHECK(ps.erases == erases0);                                         /* not one erase while the gate was closed */
    CHECK(ps.unsaved > 0 && ps.slots_live >= ready0 * PTJ_SLOTS_PER_SEC);
    uint32_t unsaved_closed = ps.unsaved;
    s_gate_open = 1;
    for (int i = 0; i < 400 && ps.unsaved; i++) {
        pt_persist_poll(d.p);
        pt_persist_status(d.p, &ps);
    }
    CHECK(ps.unsaved == 0 && ps.errors == 0);
    boot(&d);
    pt_persist_status(d.p, &ps);
    CHECK(ps.restored_records == 3 + 400);
    for (int i = 0; i < 400; i++) CHECK(find(&d, owed[i], NULL));
    printf("ok  persist: with erasing forbidden, 400 new dangers used %u pre-erased sectors and no erase; "
           "%u+ stayed owed and unsaved, then all 400 reached flash and survived a reset\n", ready0, unsaved_closed);

    /* Wipe through the protocol, then reset: empty. */
    pt_persist_req_t wq = { PT_PERSIST_WIPE };
    pt_proto_handle(&d.proto, PT_OP_PERSIST, 4, (const uint8_t *)&wq, sizeof wq, out, sizeof out);
    CHECK(out[PT_HDR_BYTES] == PT_OK);
    boot(&d);
    pt_persist_status(d.p, &ps);
    pt_stats(d.e, &st);
    CHECK(ps.restored_records == 0 && ps.restored_rules == 0 && st.live == 0 && d.x.armed_count == 0);
    uint64_t again = remember(&d, 5, 5, 0, t + 13, 1);
    CHECK((again & 0xFFFFFFFFFFFFull) > (owed[399] & 0xFFFFFFFFFFFFull));   /* a wipe does not reset the id counter */
    printf("ok  persist: wipe, reset, and the device starts empty\n");

    /* REFLEX_ARM is answered on the fast path; on the device the engine task writes the rule a
     * little later. A reset in between loses it. PERSIST SYNC writes what is owed before it answers. */
    pt_reflex_req_t aq = { { { 300, 300, 0 }, { 400, 400, 100 } }, 0, 0xFF, PT_REFLEX_ARM_BOX };
    pt_persist_req_t sync = { PT_PERSIST_SYNC };
    pt_persist_resp_t sr;
    proto_deferred(&d);
    pt_proto_handle(&d.proto, PT_OP_REFLEX_ARM, 5, (const uint8_t *)&aq, sizeof aq, out, sizeof out);
    CHECK(out[PT_HDR_BYTES] == PT_OK && s_rules_dirty && d.x.armed_count == 1);
    pt_persist_status(d.p, &ps);
    CHECK(ps.unsaved == 1);                                              /* in effect, not on flash */
    boot(&d);                                                            /* reset before the engine task wrote it */
    CHECK(d.x.armed_count == 0);
    proto_deferred(&d);
    pt_proto_handle(&d.proto, PT_OP_REFLEX_ARM, 6, (const uint8_t *)&aq, sizeof aq, out, sizeof out);
    pt_proto_handle(&d.proto, PT_OP_PERSIST, 7, (const uint8_t *)&sync, sizeof sync, out, sizeof out);
    memcpy(&sr, out + PT_HDR_BYTES, sizeof sr);
    CHECK(sr.status == PT_OK && sr.enabled == 1 && sr.unsaved == 0);
    boot(&d);
    CHECK(d.x.armed_count == 1);                                         /* SYNC answered: it survives */
    proto_deferred(&d);
    aq.action = PT_REFLEX_DISARM_ALL;
    pt_proto_handle(&d.proto, PT_OP_REFLEX_ARM, 8, (const uint8_t *)&aq, sizeof aq, out, sizeof out);
    pt_proto_handle(&d.proto, PT_OP_PERSIST, 9, (const uint8_t *)&sync, sizeof sync, out, sizeof out);
    memcpy(&sr, out + PT_HDR_BYTES, sizeof sr);
    CHECK(sr.status == PT_OK && sr.unsaved == 0);
    boot(&d);
    CHECK(d.x.armed_count == 0);                                         /* and so does the disarm */
    pt_proto_t bare;                                                     /* no journal: SYNC is answered, enabled 0 */
    pt_proto_init(&bare, d.e, &d.x, NULL);
    pt_proto_handle(&bare, PT_OP_PERSIST, 10, (const uint8_t *)&sync, sizeof sync, out, sizeof out);
    memcpy(&sr, out + PT_HDR_BYTES, sizeof sr);
    CHECK(sr.status == PT_OK && sr.enabled == 0);
    printf("ok  persist: a stop zone armed on the fast path is lost by a reset before the engine writes it, "
           "and kept (arm and disarm) once PERSIST SYNC has answered\n");
    printf("persistence tests passed\n");
    return 0;
}
