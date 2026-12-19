/* Perception Tensor record, PT-ISA v0.1.
 *
 * 256 bytes = 4 x 64-byte cache lines, ordered by how often hardware reads them:
 *   line 0      where and when   (the spatial/time/label gate reads only this)
 *   lines 1-2   what it looked like (read only for candidates that pass the gate)
 *   line 3      links, model, upkeep
 *
 * Little-endian on the wire and in memory (ESP32-P4, x86-64 and ARM64 hosts).
 */
#ifndef PT_RECORD_H
#define PT_RECORD_H

#include <stddef.h>
#include <stdint.h>

#define PT_EMB_DIM        128
#define PT_SDR_BYTES      32
#define PT_SCHEMA_VERSION 1

/* Line 0: where and when. */
typedef struct {
    uint64_t id;        /*  0 device (16 bits) | sequence (48 bits), assigned by the device */
    uint64_t t_ns;      /*  8 capture time, host clock */
    int32_t  pos[3];    /* 16 x, y, z in millimetres within frame_id */
    uint16_t frame_id;  /* 28 map or sensor reference frame */
    uint16_t heading;   /* 30 yaw in 1/65536 of a turn (head-direction cells) */
    uint64_t hkey_s;    /* 32 3D Hilbert key at p=12 (36 bits); p=8 and p=4 are its top bits */
    uint64_t hkey_st;   /* 40 4D (x, y, z, t) Hilbert key at p=12 (48 bits) */
    uint8_t  grid[8];   /* 48 4 grid modules x 2D phase (grid cells) */
    uint8_t  conf;      /* 56 detection confidence */
    uint8_t  salience;  /* 57 task salience (thalamic gate) */
    int8_t   valence;   /* 58 signed danger/value; negative pins the record (amygdala) */
    uint8_t  novelty;   /* 59 surprise at write time (predictive coding) */
    uint16_t label;     /* 60 class or label id */
    uint16_t flags;     /* 62 see PT_FLAG_* */
} pt_head_t;

/* Line 3: links, model, upkeep. */
typedef struct {
    uint8_t  sdr[PT_SDR_BYTES]; /* 192 256-bit sparse code for Hamming matching */
    uint32_t causal[4];         /* 224 parent links as id deltas (this id - parent id), 0 = none */
    uint32_t traj_id;           /* 240 trajectory */
    uint16_t traj_seq;          /* 244 position within the trajectory */
    uint16_t emb_scale;         /* 246 fp16 dequantisation scale for emb */
    uint8_t  emb_model;         /* 248 embedding model version */
    uint8_t  schema;            /* 249 record format version */
    uint8_t  decay;             /* 250 retention strength (forgetting curve) */
    uint8_t  replays;           /* 251 times replayed during consolidation */
    uint32_t crc32;             /* 252 CRC-32 over bytes 0..251, sealed at write and on TAG */
} pt_tail_t;

typedef struct {
    pt_head_t head;             /*   0..63  */
    int8_t    emb[PT_EMB_DIM];  /*  64..191 int8 embedding, or 128 PQ codes */
    pt_tail_t tail;             /* 192..255 */
} pt_record_t;

_Static_assert(sizeof(pt_head_t) == 64, "line 0 must be 64 bytes");
_Static_assert(sizeof(pt_tail_t) == 64, "line 3 must be 64 bytes");
_Static_assert(sizeof(pt_record_t) == 256, "record must be 256 bytes");
_Static_assert(offsetof(pt_record_t, emb) == 64, "emb starts line 1");
_Static_assert(offsetof(pt_record_t, tail) == 192, "tail starts line 3");
_Static_assert(offsetof(pt_head_t, hkey_s) == 32, "hkey_s at byte 32");
_Static_assert(offsetof(pt_head_t, grid) == 48, "grid at byte 48");
_Static_assert(offsetof(pt_head_t, label) == 60, "label at byte 60");
_Static_assert(offsetof(pt_tail_t, crc32) == 60, "crc32 at byte 252");

/* flags (line 0, byte 62) */
#define PT_TIER_MASK       0x0003u
#define PT_TIER_HOT        0u
#define PT_TIER_WARM       1u
#define PT_TIER_COLD       2u
#define PT_FLAG_PINNED     (1u << 2)   /* protected from eviction and consolidation */
#define PT_FLAG_REFLEX     (1u << 3)   /* armed in the reflex path */
#define PT_FLAG_SUMMARY    (1u << 4)   /* written by SLEEP consolidation */
#define PT_FLAG_TOMBSTONE  (1u << 5)   /* forgotten; slot freed at next compaction */
#define PT_FLAG_PRIVATE    (1u << 6)   /* never leaves the robot (no cloud sync) */
#define PT_EMB_FMT_SHIFT   7
#define PT_EMB_FMT_MASK    (0x7u << PT_EMB_FMT_SHIFT)
#define PT_EMB_INT8        0u
#define PT_EMB_PQ8         1u          /* reserved: needs codebooks, not implemented yet */

#endif
