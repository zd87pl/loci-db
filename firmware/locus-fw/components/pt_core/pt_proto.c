#include <string.h>
#include "pt_crc.h"
#include "pt_persist.h"
#include "pt_proto.h"

static void lock(pt_proto_t *p)   { if (p->hooks.lock) p->hooks.lock(); }
static void unlock(pt_proto_t *p) { if (p->hooks.unlock) p->hooks.unlock(); }

static int32_t sat32(int64_t v)
{
    return v > INT32_MAX ? INT32_MAX : v < INT32_MIN ? INT32_MIN : (int32_t)v;
}

void pt_proto_init(pt_proto_t *p, pt_engine_t *eng, pt_reflex_t *reflex, const pt_proto_hooks_t *hooks)
{
    memset(p, 0, sizeof *p);
    p->eng = eng;
    p->reflex = reflex;
    if (hooks) p->hooks = *hooks;
    pt_crc_init();
}

void pt_proto_set_persist(pt_proto_t *p, struct pt_persist *persist)
{
    p->persist = persist;
}

static void rules_changed(pt_proto_t *p)
{
    if (p->hooks.rules_changed) p->hooks.rules_changed();
    else if (p->persist) pt_persist_sync_rules(p->persist);
}

int pt_op_is_fast_path(uint8_t op)
{
    return op == PT_OP_POSE || op == PT_OP_REFLEX_ARM;
}

static void drop(pt_proto_t *p, size_t k)
{
    memmove(p->rx, p->rx + k, p->have - k);
    p->have -= k;
}

void pt_proto_reset(pt_proto_t *p)
{
    p->have = 0;
}

void pt_proto_feed(pt_proto_t *p, const uint8_t *d, size_t n, pt_frame_cb cb, void *user)
{
    for (size_t i = 0; i < n; i++) {
        p->rx[p->have++] = d[i];
        for (;;) {                                   /* extract frames, resync on garbage */
            if (p->have >= 1 && p->rx[0] != 'P') { drop(p, 1); continue; }
            if (p->have >= 2 && p->rx[1] != 'T') { drop(p, 1); continue; }
            if (p->have < PT_HDR_BYTES) break;
            uint16_t len = (uint16_t)(p->rx[6] | (p->rx[7] << 8));
            if (p->rx[2] != PT_PROTO_VERSION || len > PT_MAX_REQ) { drop(p, 1); continue; }
            size_t total = PT_HDR_BYTES + (size_t)len + 2;
            if (p->have < total) break;
            uint16_t crc = (uint16_t)(p->rx[total - 2] | (p->rx[total - 1] << 8));
            if (pt_crc16(p->rx + 2, PT_HDR_BYTES - 2 + (size_t)len) != crc) { drop(p, 1); continue; }
            uint16_t seq = (uint16_t)(p->rx[4] | (p->rx[5] << 8));
            cb(user, p->rx[3], seq, p->rx + PT_HDR_BYTES, len);
            drop(p, total);
        }
    }
}

size_t pt_frame_finish(uint8_t *out, uint8_t op, uint16_t seq, uint16_t len)
{
    out[0] = 'P';
    out[1] = 'T';
    out[2] = PT_PROTO_VERSION;
    out[3] = op;
    out[4] = (uint8_t)seq;
    out[5] = (uint8_t)(seq >> 8);
    out[6] = (uint8_t)len;
    out[7] = (uint8_t)(len >> 8);
    uint16_t c = pt_crc16(out + 2, PT_HDR_BYTES - 2 + (size_t)len);
    out[PT_HDR_BYTES + len] = (uint8_t)c;
    out[PT_HDR_BYTES + len + 1] = (uint8_t)(c >> 8);
    return PT_HDR_BYTES + (size_t)len + 2;
}

#define NEED(sz) do { if (len != (sz)) { st = PT_ERR_BAD_ARG; goto done; } } while (0)

size_t pt_proto_handle(pt_proto_t *p, uint8_t op, uint16_t seq, const uint8_t *pl, uint16_t len,
                       uint8_t *out, size_t cap)
{
    if (cap < PT_FRAME_MAX) return 0;
    uint8_t *o = out + PT_HDR_BYTES;
    uint16_t olen = 1;
    int st = PT_OK;

    switch (op) {
    case PT_OP_REMEMBER: {
        NEED(sizeof(pt_record_t));
        pt_record_t r;
        memcpy(&r, pl, sizeof r);
        pt_remember_resp_t rr = { 0, 0, 0 };
        uint64_t id = 0;
        uint8_t nov = 0;
        st = pt_remember(p->eng, &r, &id, &nov);
        rr.id = id;
        rr.novelty = nov;
        memcpy(o, &rr, sizeof rr);
        olen = sizeof rr;
        break;
    }
    case PT_OP_RECALL:
    case PT_OP_WHERE: {
        NEED(sizeof(pt_recall_req_t));
        pt_recall_req_t q;
        memcpy(&q, pl, sizeof q);
        pt_hit_t hits[PT_MAX_K];
        uint8_t n = 0;
        st = (op == PT_OP_RECALL) ? pt_recall(p->eng, &q, hits, &n) : pt_where(p->eng, &q, hits, &n);
        o[1] = n;
        memcpy(o + 2, hits, (size_t)n * sizeof(pt_hit_t));
        olen = (uint16_t)(2 + (size_t)n * sizeof(pt_hit_t));
        break;
    }
    case PT_OP_NOVELTY: {
        NEED(sizeof(pt_novelty_req_t));
        pt_record_t obs;
        int8_t pred[PT_EMB_DIM];
        memcpy(&obs, pl, sizeof obs);
        memcpy(pred, pl + sizeof obs + 1, sizeof pred);
        uint8_t nov = 0;
        st = pt_novelty(p->eng, &obs, pl[sizeof obs] ? pred : NULL, &nov);
        o[1] = nov;
        olen = 2;
        break;
    }
    case PT_OP_TRAJ: {
        NEED(sizeof(pt_traj_req_t));
        pt_traj_req_t q;
        memcpy(&q, pl, sizeof q);
        pt_hit_t hits[PT_MAX_TRAJ];
        uint8_t n = 0;
        st = pt_traj(p->eng, &q, hits, &n);
        o[1] = n;
        memcpy(o + 2, hits, (size_t)n * sizeof(pt_hit_t));
        olen = (uint16_t)(2 + (size_t)n * sizeof(pt_hit_t));
        break;
    }
    case PT_OP_TAG: {
        NEED(sizeof(pt_tag_req_t));
        pt_tag_req_t q;
        memcpy(&q, pl, sizeof q);
        int32_t pos[3] = { 0, 0, 0 };
        uint16_t frame = 0;
        int slot = -1;
        st = pt_tag(p->eng, &q, pos, &frame);
        if (st == PT_OK && q.reflex) {                /* arm a stop zone around the tagged memory */
            int32_t rad = q.radius_mm ? q.radius_mm : 500;
            pt_box_t b;
            for (int a = 0; a < 3; a++) {
                b.min[a] = sat32((int64_t)pos[a] - rad);
                b.max[a] = sat32((int64_t)pos[a] + rad);
            }
            lock(p);
            slot = pt_reflex_arm(p->reflex, -1, &b, frame);
            unlock(p);
            if (slot < 0) st = PT_ERR_FULL;
            else rules_changed(p);
        }
        o[1] = slot < 0 ? 0xFF : (uint8_t)slot;
        olen = 2;
        break;
    }
    case PT_OP_REFLEX_ARM: {
        NEED(sizeof(pt_reflex_req_t));
        pt_reflex_req_t q;
        memcpy(&q, pl, sizeof q);
        int slot = -1;
        lock(p);
        switch (q.action) {
        case PT_REFLEX_ARM_BOX:
            slot = pt_reflex_arm(p->reflex, q.slot == 0xFF ? -1 : q.slot, &q.box, q.frame_id);
            if (slot < 0) st = PT_ERR_BAD_ARG;
            break;
        case PT_REFLEX_DISARM:     pt_reflex_disarm(p->reflex, q.slot); break;
        case PT_REFLEX_DISARM_ALL: pt_reflex_disarm_all(p->reflex); break;
        case PT_REFLEX_CLEAR_ESTOP:
            /* Flag and line change together, under the lock: releasing the line after unlock could
             * overwrite an e-stop that the trigger interrupt or the watchdog raised in between. */
            p->reflex->estop = 0;
            if (p->hooks.estop) p->hooks.estop(0);
            break;
        default: st = PT_ERR_BAD_ARG; break;
        }
        unlock(p);
        if (st == PT_OK && q.action != PT_REFLEX_CLEAR_ESTOP) rules_changed(p);
        o[1] = slot < 0 ? 0xFF : (uint8_t)slot;
        olen = 2;
        break;
    }
    case PT_OP_PERSIST: {
        NEED(sizeof(pt_persist_req_t));
        pt_persist_resp_t r;
        memset(&r, 0, sizeof r);
        if (p->persist) {
            if (pl[0] == PT_PERSIST_WIPE) {
                if (pt_persist_wipe(p->persist) < 0) st = PT_ERR_FULL;
            } else if (pl[0] == PT_PERSIST_SYNC) {
                pt_persist_flush(p->persist);   /* the reply's unsaved says what could not be written */
            } else if (pl[0] != PT_PERSIST_STATUS) {
                st = PT_ERR_BAD_ARG;
            }
            pt_persist_status(p->persist, &r);
        } else if (pl[0] != PT_PERSIST_STATUS && pl[0] != PT_PERSIST_SYNC) {
            st = PT_ERR_NOT_FOUND;              /* no journal: SYNC has nothing to write (enabled = 0) */
        }
        if (p->hooks.stall_us) r.stall_max_us = p->hooks.stall_us();
        memcpy(o, &r, sizeof r);
        olen = sizeof r;
        break;
    }
    case PT_OP_SLEEP: {
        NEED(sizeof(pt_sleep_req_t));
        pt_sleep_req_t q;
        memcpy(&q, pl, sizeof q);
        pt_sleep_resp_t r;
        st = pt_sleep(p->eng, &q, &r);
        memcpy(o, &r, sizeof r);
        olen = sizeof r;
        break;
    }
    case PT_OP_FORGET: {
        NEED(sizeof(pt_forget_req_t));
        pt_forget_req_t q;
        memcpy(&q, pl, sizeof q);
        uint32_t n = 0;
        st = pt_forget(p->eng, &q, &n);
        memcpy(o + 1, &n, sizeof n);
        olen = 5;
        break;
    }
    case PT_OP_STATS: {
        NEED(0);
        pt_stats_resp_t s;
        pt_stats(p->eng, &s);
        s.reflex_rules = p->reflex->armed_count;
        memcpy(o, &s, sizeof s);
        olen = sizeof s;
        break;
    }
    case PT_OP_POSE: {                                /* fast path: reflex state only, no engine */
        NEED(sizeof(pt_pose_req_t));
        pt_pose_req_t q;
        memcpy(&q, pl, sizeof q);
        int32_t pos[3] = { q.pos[0], q.pos[1], q.pos[2] };
        lock(p);
        int hit = pt_reflex_hit(p->reflex, pos, q.frame_id);
        if (hit) p->reflex->estop = 1;
        uint8_t es = p->reflex->estop;
        unlock(p);
        if (hit && p->hooks.estop) p->hooks.estop(1);
        if (p->hooks.pose_seen) p->hooks.pose_seen();
        o[1] = es;
        olen = 2;
        break;
    }
    default:
        st = PT_ERR_BAD_OP;
        break;
    }
done:
    o[0] = (uint8_t)st;
    return pt_frame_finish(out, (uint8_t)(op | PT_OP_REPLY), seq, olen);
}
