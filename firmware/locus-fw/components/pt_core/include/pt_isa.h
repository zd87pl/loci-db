/* PT-ISA v0.1: opcodes and wire structs.
 *
 * Frame:  'P' 'T' | ver u8 | op u8 | seq u16 | len u16 | payload[len] | crc16 u16
 *         crc16 = CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over ver..payload.
 * Reply:  same frame, op | 0x80, same seq; payload starts with a status byte.
 * All integers little-endian. Structs below are packed and match the wire exactly.
 */
#ifndef PT_ISA_H
#define PT_ISA_H

#include <stdint.h>
#include "pt_record.h"

#define PT_PROTO_VERSION 1
#define PT_HDR_BYTES     8
#define PT_MAX_REQ       512
#define PT_MAX_RESP      3072
#define PT_MAX_K         32
#define PT_MAX_TRAJ      64

enum {
    PT_OP_REMEMBER   = 0x01,  /* LOCI-DB remember */
    PT_OP_RECALL     = 0x02,  /* LOCI-DB recall */
    PT_OP_NOVELTY    = 0x03,  /* LOCI-DB novelty (predict_and_retrieve) */
    PT_OP_TRAJ       = 0x04,  /* LOCI-DB trajectory */
    PT_OP_WHERE      = 0x05,  /* recall, newest first ("where did I last see X?") */
    PT_OP_TAG        = 0x06,  /* new: valence, pin, arm reflex */
    PT_OP_REFLEX_ARM = 0x07,  /* new: hard real-time rules */
    PT_OP_SLEEP      = 0x08,  /* LOCI-DB raw -> summary aging */
    PT_OP_FORGET     = 0x09,  /* new: tombstone and scrub */
    PT_OP_STATS      = 0x0A,  /* LOCI-DB memory_stats */
    PT_OP_POSE       = 0x0B,  /* new: robot pose + heartbeat for the reflex path */
    PT_OP_PERSIST    = 0x0C,  /* new: persistence status, or wipe what is on flash */
    PT_OP_REPLY      = 0x80
};

enum {
    PT_OK = 0,
    PT_ERR_BAD_OP = 1,
    PT_ERR_BAD_ARG = 2,
    PT_ERR_NOT_FOUND = 3,
    PT_ERR_FULL = 4,
    PT_ERR_BUSY = 5
};

#define PT_FILTER_BOX   0x01u
#define PT_FILTER_LABEL 0x02u
#define PT_FILTER_TIME  0x04u
#define PT_SCORE_DENSE  0u      /* int8 dot product over emb */
#define PT_SCORE_SDR    1u      /* 256 - Hamming distance over sdr */

enum {
    PT_REFLEX_ARM_BOX = 0,
    PT_REFLEX_DISARM = 1,
    PT_REFLEX_DISARM_ALL = 2,
    PT_REFLEX_CLEAR_ESTOP = 3
};

#pragma pack(push, 1)

typedef struct { int32_t min[3]; int32_t max[3]; } pt_box_t;   /* mm, inclusive */

typedef struct {                 /* RECALL and WHERE */
    int8_t   q[PT_EMB_DIM];
    uint8_t  q_sdr[PT_SDR_BYTES];
    pt_box_t box;
    uint64_t t_min, t_max;
    uint16_t frame_id;           /* applies with PT_FILTER_BOX */
    uint16_t label;
    uint8_t  k;                  /* 1..PT_MAX_K */
    uint8_t  mode;               /* PT_SCORE_* */
    uint8_t  filters;            /* PT_FILTER_* */
    uint8_t  reserved;
} pt_recall_req_t;

typedef struct {
    uint64_t id;
    int32_t  score;              /* similarity; traj_seq for TRAJ */
    uint64_t t_ns;
    int32_t  pos[3];
    uint16_t frame_id;
    uint16_t heading;
    uint16_t label;
    int8_t   valence;
    uint8_t  novelty;
} pt_hit_t;

typedef struct { uint8_t status; uint64_t id; uint8_t novelty; } pt_remember_resp_t;

typedef struct {
    uint8_t obs[sizeof(pt_record_t)];  /* observed record (pos, frame, emb used) */
    uint8_t has_pred;
    int8_t  pred[PT_EMB_DIM];          /* world-model prediction, if has_pred */
} pt_novelty_req_t;

typedef struct { uint32_t traj_id; uint64_t t_min, t_max; uint8_t max; } pt_traj_req_t;

typedef struct { uint64_t id; int8_t valence; uint8_t pin; uint8_t reflex; uint16_t radius_mm; } pt_tag_req_t;

typedef struct { pt_box_t box; uint16_t frame_id; uint8_t slot; uint8_t action; } pt_reflex_req_t;

typedef struct { uint32_t budget_ms; uint32_t min_age_s; } pt_sleep_req_t;
typedef struct { uint8_t status; uint32_t merged; uint32_t summaries; uint32_t freed; } pt_sleep_resp_t;

typedef struct {
    uint8_t  by_id;
    uint64_t id;
    pt_box_t box;
    uint64_t t_min, t_max;
    uint16_t frame_id;
} pt_forget_req_t;

typedef struct { int32_t pos[3]; uint16_t frame_id; uint16_t heading; uint64_t t_ns; } pt_pose_req_t;

typedef struct {
    uint8_t  status;
    uint32_t capacity, live, tombstoned, summaries, pinned, memtable, index_main;
    uint64_t remembers, recalls;
    uint32_t last_recall_us, reflex_rules;
} pt_stats_resp_t;

/* PERSIST actions. SYNC writes everything still owed (rule changes, pinned records, forgets)
 * before it answers; unsaved in its reply counts what could not be written. REFLEX_ARM is
 * answered on the fast path before its rule reaches flash, so a host that needs the rule to
 * survive a reset sends SYNC after it. */
enum { PT_PERSIST_STATUS = 0, PT_PERSIST_WIPE = 1, PT_PERSIST_SYNC = 2 };

typedef struct { uint8_t action; } pt_persist_req_t;
typedef struct {
    uint8_t  status;
    uint8_t  enabled;            /* 0: no journal; 1: journalling; 2: wiped, waiting for a reset */
    uint32_t slots_total, slots_live, sectors, sectors_active;
    uint32_t sectors_ready;      /* erased ahead: writes that fit here need no erase */
    uint32_t unsaved;            /* pinned records, forgets and rule changes not on flash yet */
    uint32_t corrupt;            /* entries found damaged (not by a power cut) at the last boot: lost */
    uint32_t programs, erases, errors;
    uint32_t restored_records, restored_rules;   /* at the last boot */
    uint32_t repaired;                           /* torn writes and duplicates cleaned up at the last boot */
    uint32_t stall_max_us;                       /* longest gap between 1 ms watchdog ticks since the last
                                                  * PERSIST call: how long the reflex path was held up */
} pt_persist_resp_t;

#pragma pack(pop)

_Static_assert(sizeof(pt_persist_resp_t) == 58, "persist reply");
_Static_assert(sizeof(pt_box_t) == 24, "box");
_Static_assert(sizeof(pt_recall_req_t) == 208, "recall request");
_Static_assert(sizeof(pt_hit_t) == 40, "hit");
_Static_assert(sizeof(pt_remember_resp_t) == 10, "remember reply");
_Static_assert(sizeof(pt_novelty_req_t) == 385, "novelty request");
_Static_assert(sizeof(pt_traj_req_t) == 21, "traj request");
_Static_assert(sizeof(pt_tag_req_t) == 13, "tag request");
_Static_assert(sizeof(pt_reflex_req_t) == 28, "reflex request");
_Static_assert(sizeof(pt_forget_req_t) == 51, "forget request");
_Static_assert(sizeof(pt_pose_req_t) == 24, "pose request");
_Static_assert(sizeof(pt_stats_resp_t) == 53, "stats reply");

#endif
