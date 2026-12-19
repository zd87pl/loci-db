/* On-device benchmark and self-check (CONFIG_LOCUS_BENCH). Runs once at boot, before the PT-ISA
 * tasks start, and prints to UART0. Every number it prints is a DEVICE number.
 *
 * The synthetic data, the query shapes and the brute-force reference are the ones in
 * sim/test_core.c (same generator, same seed), so the device and host runs are comparable. The
 * device uses N = CAPACITY records; the host benchmark uses 120,000.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "driver/gpio.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_rom_sys.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "bench.h"
#if CONFIG_LOCUS_PIE_DOT
#include "pt_dot_pie.h"
#endif

#define SPAN 25000
#define T0   1700000000000000000ull

#ifdef PT_PROFILE
uint32_t pt_prof_cycles(void) { return esp_cpu_get_cycle_count(); }
static void prof_reset(void) { memset(&pt_prof, 0, sizeof pt_prof); }
static void prof_report(const char *what)
{
    const pt_profile_t p = pt_prof;
    if (!p.scans) return;
    const double n = (double)p.scans, mhz = (double)CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ;
    printf("BENCH   profile %-28s per box scan %6.1f us = decompose %5.1f + seeks %6.1f + run %6.1f + memtable %6.1f us"
           " (callbacks %5.1f us); %.1f ranges, %.1f probes, %.1f index entries, %.1f line-0 reads, %.1f callbacks,"
           " %.1f memtable entries (%" PRIu64 " scans)\n",
           what, p.cyc_total / n / mhz, p.cyc_decompose / n / mhz, p.cyc_seek / n / mhz, p.cyc_run / n / mhz,
           p.cyc_mem / n / mhz, p.cyc_cb / n / mhz, p.ranges / n, p.probes / n, p.entries / n, p.gates / n,
           p.callbacks / n, p.mem_entries / n, p.scans);
}
#else
static void prof_reset(void) { }
static void prof_report(const char *what) { (void)what; }
#endif

/* ---- generator: identical to sim/test_core.c ---- */
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27; return rs * 2685821657736338717ull; }
static int32_t rrange(int32_t lo, int32_t hi) { return lo + (int32_t)(rnd() % (uint64_t)((int64_t)hi - lo + 1)); }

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

/* ---- brute-force reference: identical to sim/test_core.c ---- */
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

/* Returns 0 if pt_recall agrees with brute force. */
static int check_query(pt_engine_t *e, const pt_recall_req_t *q, uint32_t *hits_out)
{
    static pt_hit_t hits[PT_MAX_K];
    static bf_t b;
    uint8_t n = 0;
    if (pt_recall(e, q, hits, &n) != PT_OK) return 1;
    memset(&b, 0, sizeof b);
    b.q = q;
    pt_engine_foreach_live(e, bf_cb, &b);
    if (n != b.n) return 2;
    for (int i = 0; i < n; i++) {
        int32_t pos[3] = { hits[i].pos[0], hits[i].pos[1], hits[i].pos[2] };
        if (hits[i].score != b.s[i]) return 3;
        if (!bf_pass(q, (int64_t)hits[i].t_ns, pos, hits[i].frame_id, hits[i].label)) return 4;
    }
    *hits_out += n;
    return 0;
}

static int cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static uint32_t *s_lat;
#define LAT_MAX 2000

static void report(const char *name, int n)
{
    qsort(s_lat, (size_t)n, sizeof *s_lat, cmp_u32);
    printf("BENCH   %-36s p50 %8" PRIu32 " us   p99 %8" PRIu32 " us   (n=%d)\n", name, s_lat[n / 2], s_lat[n * 99 / 100], n);
}

static void bench_recall(pt_engine_t *e, const char *name, int iters, int32_t hxy, int32_t hz, int use_box)
{
    static pt_hit_t hits[PT_MAX_K];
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
        uint8_t n;
        int64_t t0 = esp_timer_get_time();
        pt_recall(e, &q, hits, &n);
        s_lat[i] = (uint32_t)(esp_timer_get_time() - t0);
        if ((i & 63) == 63) vTaskDelay(1);
    }
    report(name, iters);
}

static void bench_novelty(pt_engine_t *e, const char *name, uint64_t t)
{
    static pt_record_t r;
    for (int i = 0; i < 1000; i++) {
        rand_record(&r, t, SPAN);
        r.head.frame_id = 0;
        uint8_t nov;
        int64_t s = esp_timer_get_time();
        pt_novelty(e, &r, NULL, &nov);
        s_lat[i] = (uint32_t)(esp_timer_get_time() - s);
        if ((i & 63) == 63) vTaskDelay(1);
    }
    report(name, 1000);
}

void locus_bench_run(pt_engine_t *e, uint32_t capacity)
{
    const uint32_t N = capacity;
    static pt_record_t r;
    s_lat = heap_caps_malloc(LAT_MAX * sizeof *s_lat, MALLOC_CAP_INTERNAL);
    if (!s_lat) { printf("BENCH allocation failed\n"); return; }

    printf("BENCH device benchmark (%s, %d MHz, esp_timer): %" PRIu32 " records in a 50 x 50 x 3 m space, PT_REFINE_DIV=%d\n",
           CONFIG_IDF_TARGET, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ, N, CONFIG_LOCUS_REFINE_DIV);

    /* Insert in chunks so the idle task can run; only the time inside the chunks is counted. */
    uint64_t t = T0;
    int64_t busy = 0;
    prof_reset();
    for (uint32_t i = 0; i < N; ) {
        int64_t t0 = esp_timer_get_time();
        for (uint32_t end = i + 1024 < N ? i + 1024 : N; i < end; i++) {
            rand_record(&r, t, SPAN);
            r.head.frame_id = 0;
            t += 50000000ull;
            uint64_t id;
            uint8_t nov;
            if (pt_remember(e, &r, &id, &nov) != PT_OK) { printf("BENCH insert failed at %" PRIu32 "\n", i); return; }
        }
        busy += esp_timer_get_time() - t0;
        vTaskDelay(1);
    }
    printf("BENCH   %-36s %8.0f records/s   (%" PRIu32 " records in %.2f s)\n", "insert (with automatic novelty)",
           (double)N * 1e6 / (double)busy, N, (double)busy / 1e6);
    prof_report("insert (auto novelty)");

    /* Platform self-check before timing anything: random queries against brute force. */
    {
        uint32_t hits = 0;
        int bad = 0;
        int64_t t0 = esp_timer_get_time();
        for (int i = 0; i < 50; i++) {
            pt_recall_req_t q;
            rand_query(&q, T0, t, SPAN);
            int rc = check_query(e, &q, &hits);
            if (rc) { bad++; printf("BENCH   brute-force MISMATCH on query %d (code %d)\n", i, rc); }
            vTaskDelay(1);
        }
        printf("BENCH   %-36s %s: %d/50 match, %" PRIu32 " hits (%.1f s)\n", "recall vs brute force (50 queries)",
               bad ? "FAIL" : "ok", 50 - bad, hits, (double)(esp_timer_get_time() - t0) / 1e6);
    }

    prof_reset();
    bench_recall(e, "recall, 1 m box", 2000, 500, 500, 1);
    prof_report("recall, 1 m box");
    prof_reset();
    bench_recall(e, "recall, 5 x 5 x 3 m box", 1000, 2500, 1500, 1);
    prof_report("recall, 5 x 5 x 3 m box");
    bench_recall(e, "recall, whole memory", 50, 0, 0, 0);

    prof_reset();
    bench_novelty(e, "novelty (300 mm neighbourhood)", t);
    prof_report("novelty");

    /* Where does a candidate's ~4 us go? Three passes over the same memory. */
    {
        static pt_hit_t hits[PT_MAX_K];
        static int8_t rec_ram[PT_EMB_DIM] __attribute__((aligned(16)));
        static int8_t q_ram[PT_EMB_DIM] __attribute__((aligned(16)));
        static pt_recall_req_t q;
        uint8_t n;
        memset(&q, 0, sizeof q);
        for (int d = 0; d < PT_EMB_DIM; d++) { q.q[d] = (int8_t)rrange(-127, 127); rec_ram[d] = (int8_t)rrange(-127, 127); }
        q.k = 8;

        q.filters = PT_FILTER_LABEL;
        q.label = 999;                       /* matches nothing: every record's line 0 is read, no dot product */
        int64_t t0 = esp_timer_get_time();
        pt_recall(e, &q, hits, &n);
        int64_t gate = esp_timer_get_time() - t0;

        q.label = 3;                         /* about 1 record in 8 */
        t0 = esp_timer_get_time();
        pt_recall(e, &q, hits, &n);
        int64_t lab = esp_timer_get_time() - t0;

        q.filters = 0;
        t0 = esp_timer_get_time();
        pt_recall(e, &q, hits, &n);
        int64_t full = esp_timer_get_time() - t0;

        volatile int32_t sink = 0;           /* the same scalar loop, on one record in internal RAM */
        t0 = esp_timer_get_time();
        for (uint32_t i = 0; i < N; i++) {
            int32_t acc = 0;
            const int8_t *a = rec_ram, *bq = q.q;
            for (int d = 0; d < PT_EMB_DIM; d++) acc += (int32_t)a[d] * (int32_t)bq[d];
            sink += acc;
            rec_ram[i & 127] ^= 1;           /* keep the compiler from hoisting the loop */
        }
        int64_t cpu = esp_timer_get_time() - t0;

        printf("BENCH   cost split over %" PRIu32 " records: gate only (label matches nothing) %.1f ms = %.2f us/record;"
               " label filter, 1 in 8 match %.1f ms; full recall %.1f ms = %.2f us/record;"
               " scalar dot product alone, internal RAM %.1f ms = %.2f us each\n",
               N, gate / 1e3, (double)gate / N, lab / 1e3, full / 1e3, (double)full / N, cpu / 1e3, (double)cpu / N);
#if CONFIG_LOCUS_PIE_DOT
        memcpy(q_ram, q.q, sizeof q_ram);
        int32_t mism = 0;
        t0 = esp_timer_get_time();
        for (uint32_t i = 0; i < N; i++) {
            sink += pt_dot_s8_128(rec_ram, q_ram);
            rec_ram[i & 127] ^= 1;
        }
        int64_t pie = esp_timer_get_time() - t0;
        for (uint32_t i = 0; i < 2000; i++) {          /* and once more against the C loop, here */
            int32_t acc = 0;
            for (int d = 0; d < PT_EMB_DIM; d++) acc += (int32_t)rec_ram[d] * (int32_t)q_ram[d];
            if (acc != pt_dot_s8_128(rec_ram, q_ram)) mism++;
            rec_ram[i & 127] = (int8_t)rrange(-128, 127);
        }
        printf("BENCH   PIE dot product alone, internal RAM %.1f ms = %.3f us each (%" PRId32 " mismatches in 2000 checks)\n",
               pie / 1e3, (double)pie / N, mism);
#else
        (void)q_ram;
#endif
        vTaskDelay(1);
    }

    /* Steady state: inserts keep coming, so the memtable is usually part full. The runs above had it
     * empty (N is a multiple of its size). Memory is at capacity, so the first of these inserts
     * evicts the weakest 1.5% once. */
    for (int i = 0; i < 512; i++) {
        rand_record(&r, t, SPAN);
        r.head.frame_id = 0;
        t += 50000000ull;
        uint64_t id;
        uint8_t nov;
        pt_remember(e, &r, &id, &nov);
    }
    {
        pt_stats_resp_t s;
        pt_stats(e, &s);
        printf("BENCH   steady state: %" PRIu32 " live records, %" PRIu32 " in the memtable\n", s.live, s.memtable);
    }
    prof_reset();
    bench_recall(e, "recall, 1 m box, memtable part full", 2000, 500, 500, 1);
    prof_report("recall, 1 m box, memtable");
    prof_reset();
    bench_novelty(e, "novelty, memtable part full", t);
    prof_report("novelty, memtable");

    pt_sleep_req_t sq = { 0, 3600 };
    pt_sleep_resp_t sr;
    int64_t t0 = esp_timer_get_time();
    pt_sleep(e, &sq, &sr);
    printf("BENCH   %-36s %8.1f ms   (%" PRIu32 " merged into %" PRIu32 ")\n", "sleep pass over the whole index",
           (double)(esp_timer_get_time() - t0) / 1e3, sr.merged, sr.summaries);

    pt_stats_resp_t st;
    pt_stats(e, &st);
    printf("BENCH   memory after the benchmark: %" PRIu32 " live records\n", st.live);
    heap_caps_free(s_lat);
}

/* Reflex latency. Each trial raises the trigger line and reads the CPU cycle counter; the trigger ISR
 * stores the cycle counter right after it has driven the e-stop pin. The difference includes the
 * gpio_set_level call that raises the line.
 *
 * With a jumper from bench_out to trigger_in the edge travels over the wire. Without one, the
 * trigger pin is switched to input+output and drives itself: the pad level still raises the same
 * rising-edge interrupt, so the whole interrupt path is timed and only the external wire is left out. */
volatile uint32_t g_bench_isr_cycles;
volatile uint32_t g_bench_isr_seen;

void locus_bench_reflex(pt_reflex_t *x, int pin_bench_out, int pin_trigger_in, int pin_estop_out)
{
    gpio_config_t cfg = { .pin_bit_mask = 1ULL << pin_bench_out, .mode = GPIO_MODE_OUTPUT };
    gpio_config(&cfg);
    gpio_set_level(pin_bench_out, 0);
    esp_rom_delay_us(200);
    int low = gpio_get_level(pin_trigger_in);
    g_bench_isr_seen = 0;
    gpio_set_level(pin_bench_out, 1);
    esp_rom_delay_us(200);
    int high = gpio_get_level(pin_trigger_in);
    gpio_set_level(pin_bench_out, 0);
    esp_rom_delay_us(200);
    int drive = pin_bench_out;
    const char *how = "jumper";
    if (low != 0 || high != 1) {
        gpio_reset_pin(pin_bench_out);
        gpio_set_level(pin_trigger_in, 0);
        gpio_set_direction(pin_trigger_in, GPIO_MODE_INPUT_OUTPUT);
        drive = pin_trigger_in;
        how = "no jumper, trigger pin drives itself";
    }

    /* Level check: a trigger line that is already high when a rule is armed must still stop the
     * robot (the interrupt only sees edges; the 1 ms tick samples the level). */
    {
        const pt_box_t b0 = { { 0, 0, 0 }, { 1, 1, 1 } };
        x->estop = 0;
        gpio_set_level(pin_estop_out, 0);
        gpio_set_level(drive, 1);
        esp_rom_delay_us(200);
        int before = x->estop;
        int64_t t0 = esp_timer_get_time();
        int s0 = pt_reflex_arm(x, -1, &b0, 0);
        while (!x->estop && esp_timer_get_time() - t0 < 20000) { }
        int64_t dt = esp_timer_get_time() - t0;
        printf("BENCH   reflex, line already high when armed: %s (estop %d before arming, %d after %" PRId64 " us)\n",
               (!before && x->estop) ? "ok" : "FAIL", before, (int)x->estop, dt);
        gpio_set_level(drive, 0);
        pt_reflex_disarm(x, s0);
        x->estop = 0;
        gpio_set_level(pin_estop_out, 0);
        esp_rom_delay_us(200);
    }

    enum { TRIALS = 1000 };
    static uint32_t d[TRIALS];
    const pt_box_t box = { { 0, 0, 0 }, { 1, 1, 1 } };
    int slot = pt_reflex_arm(x, -1, &box, 0);
    int missed = 0;
    for (int i = 0; i < TRIALS; i++) {
        x->estop = 0;
        gpio_set_level(pin_estop_out, 0);
        gpio_set_level(drive, 0);
        esp_rom_delay_us(50);
        g_bench_isr_seen = 0;
        uint32_t c0 = esp_cpu_get_cycle_count();
        gpio_set_level(drive, 1);
        uint32_t guard = 0;
        while (!g_bench_isr_seen && ++guard < 1000000u) { }
        if (!g_bench_isr_seen || !x->estop) { missed++; d[i] = 0xFFFFFFFFu; continue; }
        d[i] = g_bench_isr_cycles - c0;
        if ((i & 127) == 127) vTaskDelay(1);
    }
    gpio_set_level(drive, 0);
    pt_reflex_disarm(x, slot);
    if (drive == pin_trigger_in) gpio_set_direction(pin_trigger_in, GPIO_MODE_INPUT);
    else gpio_reset_pin(pin_bench_out);
    esp_rom_delay_us(200);
    x->estop = 0;
    gpio_set_level(pin_estop_out, 0);

    qsort(d, TRIALS, sizeof d[0], cmp_u32);
    const double ns = 1e9 / (double)(CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ * 1000000);
    printf("BENCH   reflex, trigger edge -> e-stop high: min %" PRIu32 "  p50 %" PRIu32 "  p99 %" PRIu32 "  max %" PRIu32
           " CPU cycles (p50 %.2f us, p99 %.2f us at %d MHz; %d trials, %d missed; %s)\n",
           d[0], d[TRIALS / 2], d[TRIALS * 99 / 100], d[TRIALS - 1 - missed], d[TRIALS / 2] * ns / 1e3,
           d[TRIALS * 99 / 100] * ns / 1e3, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ, TRIALS, missed, how);
}
