/* LOCUS simulator: the same engine and protocol as the firmware, over stdin/stdout.
 * Usage: locus_sim [capacity [journal-file]]   (logs go to stderr; stdout carries PT-ISA frames only)
 * With a journal file, pinned records and reflex rules survive a restart, as on the device: the
 * file is a 256 KiB NOR flash image (program clears bits, erase sets a sector to 0xFF). */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include "pt_engine.h"
#include "pt_persist.h"
#include "pt_proto.h"

static pt_proto_t s_proto;
static pt_reflex_t s_reflex;
static uint8_t s_out[PT_FRAME_MAX];

static void *alloc_any(size_t n) { return calloc(1, n); }

static uint64_t now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

/* ---- journal file as a NOR flash image ---- */
#define JSIZE (64u * PTJ_SECTOR)
static uint8_t s_img[JSIZE];
static int s_jfd = -1;

static void img_sync(uint32_t off, uint32_t n)
{
    if (pwrite(s_jfd, s_img + off, n, (off_t)off) != (ssize_t)n) exit(1);
}
static int img_read(void *c, uint32_t off, void *buf, uint32_t n) { (void)c; memcpy(buf, s_img + off, n); return 0; }
static int img_prog(void *c, uint32_t off, const void *buf, uint32_t n)
{
    (void)c;
    for (uint32_t i = 0; i < n; i++) s_img[off + i] &= ((const uint8_t *)buf)[i];
    img_sync(off, n);
    return 0;
}
static int img_erase(void *c, uint32_t off)
{
    (void)c;
    memset(s_img + off, 0xFF, PTJ_SECTOR);
    img_sync(off, PTJ_SECTOR);
    return 0;
}

static void estop(int on) { fprintf(stderr, "[sim] e-stop %s\n", on ? "asserted" : "cleared"); }

static void write_all(const uint8_t *b, size_t n)
{
    while (n) {
        ssize_t w = write(1, b, n);
        if (w <= 0) exit(1);
        b += w;
        n -= (size_t)w;
    }
}

static void on_frame(void *user, uint8_t op, uint16_t seq, const uint8_t *pl, uint16_t len)
{
    (void)user;
    write_all(s_out, pt_proto_handle(&s_proto, op, seq, pl, len, s_out, sizeof s_out));
    if (s_proto.persist) pt_persist_poll(s_proto.persist);
}

int main(int argc, char **argv)
{
    uint32_t cap = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 10) : 65536u;
    pt_config_t cfg = {
        .capacity = cap, .memtable_cap = 1024, .device_id = 1, .auto_novelty = 1,
        .origin_mm = { -51200, -51200, -51200 }, .cell_mm = 25,
        .t_origin_ns = 0, .t_cell_ns = 60ull * 1000000000ull, .novelty_radius_mm = 300,
        .alloc_big = alloc_any, .alloc_fast = alloc_any, .now_us = now_us,
    };
    pt_engine_t *e = pt_engine_create(&cfg);
    if (!e) {
        fprintf(stderr, "[sim] allocation failed\n");
        return 1;
    }
    pt_reflex_init(&s_reflex);
    pt_proto_hooks_t hooks = { NULL, NULL, estop, NULL, NULL, NULL };
    pt_proto_init(&s_proto, e, &s_reflex, &hooks);
    if (argc > 2) {
        memset(s_img, 0xFF, sizeof s_img);
        s_jfd = open(argv[2], O_RDWR | O_CREAT, 0644);
        if (s_jfd < 0) {
            fprintf(stderr, "[sim] cannot open %s\n", argv[2]);
            return 1;
        }
        ssize_t got = pread(s_jfd, s_img, sizeof s_img, 0);
        if (got < (ssize_t)sizeof s_img) img_sync(0, sizeof s_img);       /* new or short file: start blank */
        pt_store_t st = { NULL, JSIZE, img_read, img_prog, img_erase };
        pt_persist_t *ps = pt_persist_open(&st, alloc_any, e, &s_reflex, NULL, NULL, NULL, NULL);
        if (!ps) {
            fprintf(stderr, "[sim] journal failed to open\n");
            return 1;
        }
        pt_proto_set_persist(&s_proto, ps);
        pt_persist_resp_t r;
        pt_persist_status(ps, &r);
        fprintf(stderr, "[sim] journal %s: restored %u records, %u rules\n", argv[2], r.restored_records, r.restored_rules);
    }
    fprintf(stderr, "[sim] LOCUS simulator: %u records x %zu B\n", cap, sizeof(pt_record_t));

    uint8_t buf[4096];
    ssize_t n;
    while ((n = read(0, buf, sizeof buf)) > 0) pt_proto_feed(&s_proto, buf, (size_t)n, on_frame, NULL);
    return 0;
}
