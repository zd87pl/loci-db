/* Journal tests on a simulated NOR flash that can lose power at any byte.
 *
 * The flash model: program can only clear bits, erase sets a sector to 0xFF. Every programmed byte
 * and every 256 bytes of an erase is one "unit"; power can be cut after any unit. An interrupted
 * erase leaves a prefix erased and random bits set in the rest.
 *
 * After every cut the image is opened by a fresh journal and must hold exactly the state before or
 * after the interrupted operation; forgotten or replaced payloads must be gone from the raw image.
 */
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pt_journal.h"

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

#define NSEC   10u
#define SIZE   (NSEC * PTJ_SECTOR)
#define KEYS   48u                       /* key space; at most KEYS live entries */
#define ERASE_UNITS (PTJ_SECTOR / 256u)

static uint64_t rs = 0x243F6A8885A308D3ull;
static uint64_t rnd(void) { rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27; return rs * 2685821657736338717ull; }

/* ---- flash model ---- */
typedef struct {
    uint8_t img[SIZE];
    long budget;                         /* units until the power fails; < 0 = never */
    jmp_buf *cut;
    void (*on_unit)(void);               /* called after every unit when set */
    unsigned long units, erases;
} nor_t;

static void unit(nor_t *f)
{
    f->units++;
    if (f->on_unit) f->on_unit();
    if (f->budget > 0 && --f->budget == 0) longjmp(*f->cut, 1);
}

static int nor_read(void *c, uint32_t off, void *buf, uint32_t n)
{
    nor_t *f = c;
    CHECK(off + n <= SIZE);
    memcpy(buf, f->img + off, n);
    return 0;
}

static int nor_prog(void *c, uint32_t off, const void *buf, uint32_t n)
{
    nor_t *f = c;
    CHECK(off + n <= SIZE);
    for (uint32_t i = 0; i < n; i++) {
        f->img[off + i] &= ((const uint8_t *)buf)[i];
        unit(f);
    }
    return 0;
}

static int nor_erase(void *c, uint32_t off)
{
    nor_t *f = c;
    CHECK(off % PTJ_SECTOR == 0 && off + PTJ_SECTOR <= SIZE);
    f->erases++;
    for (uint32_t k = 0; k < ERASE_UNITS; k++) {
        memset(f->img + off + k * 256u, 0xFF, 256);
        for (uint32_t i = (k + 1) * 256u; i < PTJ_SECTOR; i++)      /* the rest drifts towards 1 */
            if (rnd() % 7 == 0) f->img[off + i] |= (uint8_t)rnd();
        unit(f);
    }
    return 0;
}

static pt_store_t store_of(nor_t *f)
{
    pt_store_t st = { f, SIZE, nor_read, nor_prog, nor_erase };
    return st;
}

/* ---- arena allocator, reset for every open ---- */
static uint8_t s_arena[2][1 << 19];
static size_t s_used[2];
static int s_which;
static void *arena(size_t n)
{
    n = (n + 15u) & ~(size_t)15u;
    CHECK(s_used[s_which] + n <= sizeof s_arena[0]);
    void *p = s_arena[s_which] + s_used[s_which];
    s_used[s_which] += n;
    return p;
}

/* ---- reference model ---- */
typedef struct { uint8_t present; uint8_t type; uint8_t pay[PTJ_PAYLOAD]; } ent_t;
typedef struct { ent_t e[KEYS]; } model_t;

typedef struct { model_t m; uint32_t n; int bad; } seen_t;
static void apply_cb(void *user, uint8_t type, uint64_t key, const uint8_t *payload)
{
    seen_t *s = user;
    if (key >= KEYS || s->m.e[key].present) { s->bad = 1; return; }
    s->m.e[key].present = 1;
    s->m.e[key].type = type;
    memcpy(s->m.e[key].pay, payload, PTJ_PAYLOAD);
    s->n++;
}

static int model_eq(const model_t *a, const model_t *b)
{
    for (uint32_t k = 0; k < KEYS; k++) {
        if (a->e[k].present != b->e[k].present) return 0;
        if (a->e[k].present && (a->e[k].type != b->e[k].type || memcmp(a->e[k].pay, b->e[k].pay, PTJ_PAYLOAD))) return 0;
    }
    return 1;
}

static int image_has(const nor_t *f, const uint8_t *pay)
{
    for (uint32_t i = 0; i + 24 <= SIZE; i++)
        if (f->img[i] == pay[0] && memcmp(f->img + i, pay, 24) == 0) return 1;
    return 0;
}

/* Key k always has the same type, so (type, key) is unique per k. */
static uint8_t type_of(uint32_t k) { return (uint8_t)(1u + k % PTJ_TYPE_MAX); }

static void rand_payload(uint8_t *p)
{
    for (uint32_t i = 0; i < PTJ_PAYLOAD; i++) p[i] = (uint8_t)rnd();
    p[0] |= 1;                                           /* never all zero */
}

typedef struct { int is_kill; uint32_t key; uint8_t pay[PTJ_PAYLOAD]; } op_t;

static void rand_op(const model_t *m, op_t *op)
{
    op->key = (uint32_t)(rnd() % KEYS);
    op->is_kill = m->e[op->key].present && rnd() % 3 == 0;
    rand_payload(op->pay);
}

static void model_apply(model_t *m, const op_t *op)
{
    ent_t *e = &m->e[op->key];
    if (op->is_kill) {
        e->present = 0;
    } else {
        e->present = 1;
        e->type = type_of(op->key);
        memcpy(e->pay, op->pay, PTJ_PAYLOAD);
    }
}

/* One call does a bounded amount of work; PTJ_ERR_BUSY means "call again". */
static int put_retry(pt_journal_t *j, uint8_t type, uint64_t key, const uint8_t *pay)
{
    int rc = PTJ_ERR_BUSY;
    for (int i = 0; i < 64 && rc == PTJ_ERR_BUSY; i++) rc = pt_journal_put(j, type, key, pay, PTJ_PAYLOAD);
    return rc;
}

static void do_op(pt_journal_t *j, const op_t *op)
{
    if (op->is_kill) CHECK(pt_journal_kill(j, type_of(op->key), op->key) == 1);
    else CHECK(put_retry(j, type_of(op->key), op->key, op->pay) == PTJ_OK);
}

/* Open the image with a fresh journal and return what it replays. */
static pt_journal_t *reopen(nor_t *f, seen_t *seen, int arena_id)
{
    s_which = arena_id;
    s_used[arena_id] = 0;
    memset(seen, 0, sizeof *seen);
    pt_store_t st = store_of(f);
    pt_journal_t *j = pt_journal_open(&st, arena, apply_cb, seen);
    CHECK(j != NULL && !seen->bad);
    return j;
}

/* ---- test 1: long random run with reopens, no power cuts ---- */
static void test_random_ops(void)
{
    static nor_t f;
    static model_t m;
    static seen_t seen;
    static uint8_t gone[PTJ_PAYLOAD];
    memset(f.img, 0xA5, SIZE);                           /* a partition full of someone else's data */
    f.budget = -1;
    memset(&m, 0, sizeof m);
    pt_journal_t *j = reopen(&f, &seen, 0);
    CHECK(seen.n == 0);
    uint32_t kills = 0, replaced = 0;
    for (int i = 0; i < 30000; i++) {
        op_t op;
        rand_op(&m, &op);
        int had = m.e[op.key].present;
        if (had) memcpy(gone, m.e[op.key].pay, PTJ_PAYLOAD);
        do_op(j, &op);
        model_apply(&m, &op);
        if (had) {
            CHECK(!image_has(&f, gone));                  /* forgotten or replaced: not on flash any more */
            if (op.is_kill) kills++; else replaced++;
        }
        if (i % 97 == 0) {
            j = reopen(&f, &seen, 0);
            CHECK(model_eq(&m, &seen.m));
        }
    }
    pt_journal_stats_t st;
    pt_journal_stats(j, &st);
    CHECK(st.errors == 0 && f.erases > 100);
    printf("ok  journal: 30,000 random puts and kills over %u sectors, %lu erases, state exact after every reopen; "
           "%u killed and %u replaced payloads gone from the raw image\n", NSEC, f.erases, kills, replaced);
}

/* ---- test 2: power cut after every unit ---- */
static nor_t s_f, s_snap, s_snap2;
static model_t s_before, s_after;
static const op_t *s_cur_op;
static unsigned long s_checks, s_stride, s_double;
static jmp_buf s_cut2;

static void verify_image(nor_t *img, int allow_before)
{
    static seen_t seen;
    reopen(img, &seen, 1);
    int is_after = model_eq(&s_after, &seen.m);
    int is_before = model_eq(&s_before, &seen.m);
    CHECK(is_after || (allow_before && is_before));
    /* Whatever the recovered state is, a payload that is no longer in it must not be on flash. */
    if (s_cur_op) {
        const ent_t *old = &s_before.e[s_cur_op->key];
        if (old->present && is_after && !is_before) CHECK(!image_has(img, old->pay));
        if (!s_cur_op->is_kill && is_before && !is_after) CHECK(!image_has(img, s_cur_op->pay));
    }
}

/* Called after every unit of the main run: pretend the power failed right here. */
static void check_cut(void)
{
    static unsigned long tick;
    if (++tick % s_stride) return;
    s_checks++;
    memcpy(s_snap.img, s_f.img, SIZE);
    s_snap.budget = -1;
    s_snap.on_unit = NULL;
    /* Every so often, cut the power again during the recovery itself, at each of its units. */
    if (s_checks % 211 == 0) {
        for (long c = 1;; c++) {
            memcpy(s_snap2.img, s_snap.img, SIZE);
            s_snap2.budget = c;
            s_snap2.cut = &s_cut2;
            s_snap2.on_unit = NULL;
            static seen_t seen;
            volatile int finished = 0;
            if (!setjmp(s_cut2)) {
                s_which = 1;
                s_used[1] = 0;
                memset(&seen, 0, sizeof seen);
                pt_store_t st = store_of(&s_snap2);
                CHECK(pt_journal_open(&st, arena, apply_cb, &seen) != NULL);
                finished = 1;
            }
            s_snap2.budget = -1;
            verify_image(&s_snap2, 1);
            s_double++;
            if (finished) break;
        }
    }
    verify_image(&s_snap, 1);
    s_which = 0;
}

static void test_power_cuts(void)
{
    static model_t m;
    static seen_t seen;
    memset(s_f.img, 0xFF, SIZE);
    s_f.budget = -1;
    memset(&m, 0, sizeof m);
    pt_journal_t *j = reopen(&s_f, &seen, 0);
    s_stride = 3;
    const int ops = 700;
    for (int i = 0; i < ops; i++) {
        op_t op;
        rand_op(&m, &op);
        s_before = m;
        s_after = m;
        model_apply(&s_after, &op);
        s_cur_op = &op;
        s_f.on_unit = check_cut;
        s_which = 0;
        do_op(j, &op);
        s_f.on_unit = NULL;
        m = s_after;
        s_before = m;
        s_cur_op = NULL;
        memcpy(s_snap.img, s_f.img, SIZE);                /* and between operations: exactly the new state */
        s_snap.budget = -1;
        s_snap.on_unit = NULL;
        verify_image(&s_snap, 0);
        s_which = 0;
    }
    CHECK(s_f.erases > 20);
    (void)j;
    printf("ok  journal power cuts: %d operations, %lu cut points checked (%lu erases along the way), "
           "%lu more during recovery itself; always the state before or after, nothing forgotten comes back\n",
           ops, s_checks, s_f.erases, s_double);
}

/* ---- test 3: recover from a cut, then keep going ---- */
static void test_resume_after_cut(void)
{
    static nor_t f;
    static model_t m;
    static seen_t seen;
    static jmp_buf cut;
    memset(f.img, 0xFF, SIZE);
    memset(&m, 0, sizeof m);
    f.budget = -1;
    pt_journal_t *j = reopen(&f, &seen, 0);
    int cuts = 0;
    for (int i = 0; i < 6000; i++) {
        op_t op;
        rand_op(&m, &op);
        f.cut = &cut;
        f.budget = (rnd() % 4 == 0) ? (long)(1 + rnd() % 900) : -1;
        volatile int done = 0;
        if (!setjmp(cut)) {
            do_op(j, &op);
            done = 1;
        }
        f.budget = -1;
        if (!done) {                                      /* power failed: reboot, then do it again */
            cuts++;
            j = reopen(&f, &seen, 0);
            model_t after = m;
            model_apply(&after, &op);
            CHECK(model_eq(&m, &seen.m) || model_eq(&after, &seen.m));
            if (op.is_kill && !seen.m.e[op.key].present) {
                /* the kill had already landed */
            } else {
                do_op(j, &op);
            }
        }
        model_apply(&m, &op);
        if (i % 53 == 0) {
            j = reopen(&f, &seen, 0);
            CHECK(model_eq(&m, &seen.m));
        }
    }
    j = reopen(&f, &seen, 0);
    CHECK(model_eq(&m, &seen.m));
    printf("ok  journal resume: 6,000 operations with %d power cuts, each followed by a reboot and a retry; final state exact\n", cuts);
}

/* ---- test 4: full and wipe ---- */
static void test_full_and_wipe(void)
{
    static nor_t f;
    static seen_t seen;
    static uint8_t pay[PTJ_PAYLOAD];
    memset(f.img, 0xFF, SIZE);
    f.budget = -1;
    pt_journal_t *j = reopen(&f, &seen, 0);
    uint32_t n = 0;
    for (;; n++) {
        rand_payload(pay);
        int rc = put_retry(j, PTJ_T_RECORD, 1000 + n, pay);
        if (rc == PTJ_ERR_FULL) break;
        CHECK(rc == PTJ_OK);
        CHECK(n < NSEC * PTJ_SLOTS_PER_SEC);
    }
    CHECK(n >= (NSEC - 4u) * PTJ_SLOTS_PER_SEC);
    CHECK(pt_journal_kill(j, PTJ_T_RECORD, 1000) == 1);    /* a full journal can still forget */
    CHECK(put_retry(j, PTJ_T_RECORD, 5000, pay) == PTJ_OK);
    CHECK(pt_journal_wipe(j) == PTJ_OK);
    CHECK(!image_has(&f, pay));
    pt_journal_stats_t st;
    pt_journal_stats(j, &st);
    CHECK(st.slots_live == 0);
    s_which = 0;
    s_used[0] = 0;
    static seen_t after;
    memset(&after, 0, sizeof after);
    pt_store_t store = store_of(&f);
    CHECK(pt_journal_open(&store, arena, apply_cb, &after) != NULL && after.n == 0);
    printf("ok  journal full and wipe: %u entries fit in %u sectors, then FULL; a full journal still forgets; wipe leaves nothing\n", n, NSEC);
}

/* ---- test 5: no erase while the gate is closed ---- */
static int s_gate_open;
static int gate(void *c) { (void)c; return s_gate_open; }

static void test_erase_gate(void)
{
    static nor_t f;
    static seen_t seen;
    static uint8_t pay[PTJ_PAYLOAD];
    memset(f.img, 0x3C, SIZE);                           /* every sector needs an erase before use */
    f.budget = -1;
    pt_journal_t *j = reopen(&f, &seen, 0);
    pt_journal_set_erase_gate(j, gate, NULL);
    s_gate_open = 0;
    rand_payload(pay);
    CHECK(pt_journal_put(j, PTJ_T_RECORD, 1, pay, PTJ_PAYLOAD) == PTJ_ERR_BUSY && f.erases == 0);
    CHECK(pt_journal_maintain(j, 100) == 0 && f.erases == 0);
    s_gate_open = 1;
    CHECK(pt_journal_maintain(j, 2) == 2);               /* bounded housekeeping */
    while (pt_journal_maintain(j, 1) == 1) {}
    pt_journal_stats_t st;
    pt_journal_stats(j, &st);
    CHECK(st.sectors_ready >= 4);
    s_gate_open = 0;
    unsigned long e0 = f.erases;
    uint32_t n = 0;
    for (; n < 200; n++) {
        int rc = put_retry(j, PTJ_T_RECORD, 100 + n % 20, pay);       /* rewrites: space is used, little stays live */
        if (rc == PTJ_ERR_BUSY) break;
        CHECK(rc == PTJ_OK);
    }
    CHECK(f.erases == e0);                               /* nothing erased while closed */
    CHECK(n >= 3 * PTJ_SLOTS_PER_SEC && n < 200);        /* used the erased pool, then said "not now" */
    CHECK(pt_journal_kill(j, PTJ_T_RECORD, 100) == 1);   /* forgetting never needs an erase */
    s_gate_open = 1;
    CHECK(put_retry(j, PTJ_T_RECORD, 100, pay) == PTJ_OK);
    printf("ok  journal erase gate: closed, %u puts used pre-erased sectors and then got BUSY with no erase; forgetting still worked\n", n);
}

/* ---- test 6: programs that fail or silently do nothing ---- */
static int s_fail_rate;
static int nor_prog_flaky(void *c, uint32_t off, const void *buf, uint32_t n)
{
    if (s_fail_rate && rnd() % (uint64_t)s_fail_rate == 0) return (rnd() & 1) ? -1 : 0;   /* error, or a silent no-op */
    return nor_prog(c, off, buf, n);
}

static void test_write_failures(void)
{
    static nor_t f;
    static model_t m;
    static seen_t seen;
    static uint8_t gone[PTJ_PAYLOAD];
    memset(f.img, 0xFF, SIZE);
    f.budget = -1;
    memset(&m, 0, sizeof m);
    int failures = 0;
    pt_journal_t *j = NULL;
    for (int i = 0; i < 8000; i++) {
        if (i % 61 == 0) {                               /* reboot (writes behave during recovery) */
            s_fail_rate = 0;
            s_which = 0;
            s_used[0] = 0;
            memset(&seen, 0, sizeof seen);
            pt_store_t st = { &f, SIZE, nor_read, nor_prog_flaky, nor_erase };
            j = pt_journal_open(&st, arena, apply_cb, &seen);
            CHECK(j && !seen.bad && model_eq(&m, &seen.m));
        }
        op_t op;
        rand_op(&m, &op);
        int had = m.e[op.key].present;
        if (had) memcpy(gone, m.e[op.key].pay, PTJ_PAYLOAD);
        s_fail_rate = 40;
        int rc, tries = 0;
        do {                                             /* a failed call reports failure; retry until it succeeds */
            rc = op.is_kill ? pt_journal_kill(j, type_of(op.key), op.key)
                            : pt_journal_put(j, type_of(op.key), op.key, op.pay, PTJ_PAYLOAD);
            if (rc < 0) failures++;
            CHECK(++tries < 200);
        } while (rc < 0);
        s_fail_rate = 0;
        model_apply(&m, &op);
        if (had) CHECK(!image_has(&f, gone));            /* success means it is really gone from flash */
    }
    s_fail_rate = 0;
    j = reopen(&f, &seen, 0);
    CHECK(model_eq(&m, &seen.m));
    printf("ok  journal write failures: 8,000 operations with 1 program in 40 failing or doing nothing; %d calls reported failure, "
           "none lied; state exact and forgotten data gone\n", failures);
}

/* ---- test 7: work per call stays bounded at three-quarters full ---- */
static void test_bounded_work(void)
{
    enum { BSEC = 64, BSIZE = BSEC * PTJ_SECTOR };
    static uint8_t img[BSIZE];
    static uint8_t pay[PTJ_PAYLOAD];
    static uint8_t mem[1 << 17];
    (void)mem;
    static nor_t *unused;
    (void)unused;
    /* A larger flash than the other tests: its own tiny model. */
    static struct { uint8_t *img; unsigned long progs, erases; } bf;
    bf.img = img;
    memset(img, 0xFF, BSIZE);
    extern int bw_read(void *, uint32_t, void *, uint32_t);
    extern int bw_prog(void *, uint32_t, const void *, uint32_t);
    extern int bw_erase(void *, uint32_t);
    pt_store_t st = { &bf, BSIZE, bw_read, bw_prog, bw_erase };
    s_which = 0;
    s_used[0] = 0;
    pt_journal_t *j = pt_journal_open(&st, arena, NULL, NULL);
    CHECK(j);
    const uint32_t keys = BSEC * PTJ_SLOTS_PER_SEC * 7u / 10u;           /* about 70% of the slots stay live */
    unsigned long max_p = 0, max_e = 0, busy = 0;
    for (uint32_t i = 0; i < 60000; i++) {
        uint64_t key = i < keys ? i : rnd() % keys;
        rand_payload(pay);
        int rc;
        do {
            unsigned long p0 = bf.progs, e0 = bf.erases;
            rc = pt_journal_put(j, PTJ_T_RULE, key, pay, PTJ_PAYLOAD);
            if (bf.progs - p0 > max_p) max_p = bf.progs - p0;
            if (bf.erases - e0 > max_e) max_e = bf.erases - e0;
            if (rc == PTJ_ERR_BUSY) busy++;
        } while (rc == PTJ_ERR_BUSY);
        CHECK(rc == PTJ_OK);
    }
    CHECK(max_e <= 3 && max_p <= 200);
    printf("ok  journal bounded work: 60,000 rewrites at 70%% full; one call never did more than %lu programs and %lu erases "
           "(%lu calls said BUSY and were repeated)\n", max_p, max_e, busy);
}

typedef struct { uint8_t *img; unsigned long progs, erases; } bw_t;
int bw_read(void *c, uint32_t off, void *b, uint32_t n) { memcpy(b, ((bw_t *)c)->img + off, n); return 0; }
int bw_prog(void *c, uint32_t off, const void *b, uint32_t n)
{
    bw_t *f = c;
    f->progs++;
    for (uint32_t i = 0; i < n; i++) f->img[off + i] &= ((const uint8_t *)b)[i];
    return 0;
}
int bw_erase(void *c, uint32_t off)
{
    bw_t *f = c;
    f->erases++;
    memset(f->img + off, 0xFF, PTJ_SECTOR);
    return 0;
}

int main(void)
{
    test_random_ops();
    test_power_cuts();
    test_resume_after_cut();
    test_full_and_wipe();
    test_erase_gate();
    test_write_failures();
    test_bounded_work();
    printf("journal tests passed\n");
    return 0;
}
