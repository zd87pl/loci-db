/* LOCUS Perception Tensor engine. Portable C11, no platform dependencies.
 * Single-threaded: call every function from one task (core 1 on the ESP32-P4). */
#ifndef PT_ENGINE_H
#define PT_ENGINE_H

#include <stddef.h>
#include <stdint.h>
#include "pt_isa.h"
#include "pt_record.h"

typedef struct {
    uint32_t capacity;           /* records; 98,304 fills 24 MB of PSRAM */
    uint32_t memtable_cap;       /* unsorted insert buffer in fast SRAM, e.g. 1024 */
    uint16_t device_id;          /* top 16 bits of every record id */
    uint8_t  auto_novelty;       /* score surprise against nearby memories on every REMEMBER */
    int32_t  origin_mm[3];       /* corner of the indexed world cube */
    uint32_t cell_mm;            /* finest Hilbert cell; 25 mm x 4096 = 102 m cube */
    uint64_t t_origin_ns;        /* 0 = use the first record's time */
    uint64_t t_cell_ns;          /* time cell for the 4D key; 60 s x 4096 = ~68 h */
    uint32_t novelty_radius_mm;  /* neighbourhood for memory-based novelty */
    void *(*alloc_big)(size_t bytes);   /* PSRAM on the ESP32-P4 */
    void *(*alloc_fast)(size_t bytes);  /* internal SRAM */
    uint64_t (*now_us)(void);
} pt_config_t;

typedef struct pt_engine pt_engine_t;

pt_engine_t *pt_engine_create(const pt_config_t *cfg);

/* What pt_engine_create asks alloc_big for, in bytes, with this capacity and memtable size (four
 * calls: records, main index, free list, summaries). Lets a platform size the store to its PSRAM. */
size_t pt_engine_big_bytes(uint32_t capacity, uint32_t memtable_cap);

int  pt_remember(pt_engine_t *e, const pt_record_t *in, uint64_t *id, uint8_t *novelty);
int  pt_recall(pt_engine_t *e, const pt_recall_req_t *q, pt_hit_t hits[PT_MAX_K], uint8_t *n);
int  pt_where(pt_engine_t *e, const pt_recall_req_t *q, pt_hit_t hits[PT_MAX_K], uint8_t *n);
int  pt_novelty(pt_engine_t *e, const pt_record_t *obs, const int8_t *pred, uint8_t *novelty);
int  pt_traj(pt_engine_t *e, const pt_traj_req_t *q, pt_hit_t hits[PT_MAX_TRAJ], uint8_t *n);
int  pt_tag(pt_engine_t *e, const pt_tag_req_t *q, int32_t pos[3], uint16_t *frame_id);
int  pt_sleep(pt_engine_t *e, const pt_sleep_req_t *q, pt_sleep_resp_t *out);
int  pt_forget(pt_engine_t *e, const pt_forget_req_t *q, uint32_t *count);
void pt_stats(pt_engine_t *e, pt_stats_resp_t *out);

/* Install a faster int8 dot product over PT_EMB_DIM elements (NULL restores the C loop). It is
 * called only when both pointers are 16-byte aligned, which holds for stored records when
 * alloc_big returns 64-byte-aligned memory. It must be bit-exact with the C loop. Process-wide. */
typedef int32_t (*pt_dot_fn)(const int8_t *a, const int8_t *b);
void pt_engine_set_dot(pt_dot_fn fn);

/* ---- persistence hooks (used by pt_persist.c) ---- */

enum {
    PT_EV_INSERT = 1,   /* a record is about to get the next id; r and id are unset */
    PT_EV_PIN    = 2,   /* r is pinned and is new or has changed: it must survive a reset */
    PT_EV_UNPIN  = 3    /* the pinned record `id` was unpinned or forgotten */
};
typedef void (*pt_observer_fn)(void *ctx, int ev, const pt_record_t *r, uint64_t id);
void pt_engine_set_observer(pt_engine_t *e, pt_observer_fn fn, void *ctx);

/* Put a record back as it was stored: id, flags, novelty and decay are kept, the keys are
 * recomputed. The observer is not called. Set the time origin with pt_engine_set_meta first. */
int  pt_restore(pt_engine_t *e, const pt_record_t *r);

/* Copy the live record with this id. Returns 1 if found. Linear scan, like TAG and FORGET by id. */
int  pt_engine_get(pt_engine_t *e, uint64_t id, pt_record_t *out);

/* The id counter (the sequence part of the last id issued) and the time origin. */
void pt_engine_get_meta(const pt_engine_t *e, uint64_t *seq, uint64_t *t0_ns, int *t0_set);
void pt_engine_set_meta(pt_engine_t *e, uint64_t seq, uint64_t t0_ns, int t0_set);

/* Visit every live record (tests, export). */
void pt_engine_foreach_live(pt_engine_t *e, void (*fn)(const pt_record_t *r, void *ctx), void *ctx);

#ifdef PT_PROFILE
/* Where a box scan (box RECALL, novelty, FORGET by box) spends its time. Compiled only with
 * PT_PROFILE (the on-device benchmark build); the platform provides pt_prof_cycles(). Totals since
 * the last memset; callbacks (dot products, top-k) are part of run and memtable. */
typedef struct {
    uint64_t scans, ranges, probes, entries, gates, callbacks, mem_entries;
    uint64_t cyc_total, cyc_decompose, cyc_seek, cyc_run, cyc_mem, cyc_cb;
} pt_profile_t;
extern pt_profile_t pt_prof;
uint32_t pt_prof_cycles(void);
#endif

#endif
