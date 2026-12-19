/* Layer 1 persistence glue between the engine, the reflex table and the journal. */
#include <string.h>
#include "pt_persist.h"

#define ID_BLOCK   65536u           /* ids are reserved on flash in blocks of this many */
#define SEQ_MASK   0xFFFFFFFFFFFFull
#define META_VER   1u
#define PENDING    64u

#pragma pack(push, 1)
typedef struct { uint8_t ver; uint8_t t0_set; uint16_t rsv; uint64_t reserve; uint64_t t0_ns; } meta_t;
typedef struct { pt_box_t box; uint16_t frame_id; } rule_pay_t;
#pragma pack(pop)

struct pt_persist {
    pt_journal_t *j;
    pt_engine_t *e;
    pt_reflex_t *x;
    void (*lock)(void);
    void (*unlock)(void);
    pt_rule_t shadow[PT_MAX_RULES];     /* the rules as they are on flash */
    meta_t meta;                        /* the META entry as it is on flash */
    int have_meta, meta_bad, meta_applied;
    int suspended;                      /* after a wipe: nothing more is journalled until the next reset */
    uint64_t put_q[PENDING], kill_q[PENDING];   /* record ids whose write or kill has not reached flash yet */
    uint32_t put_n, kill_n;
    int resync;                         /* put_q overflowed: walk every pinned record */
    uint32_t restored_records, restored_rules, errors;
};

static void q_add(uint64_t *q, uint32_t *n, uint64_t id)
{
    for (uint32_t i = 0; i < *n; i++)
        if (q[i] == id) return;
    if (*n < PENDING) q[(*n)++] = id;
}

static void q_del(uint64_t *q, uint32_t *n, uint64_t id)
{
    for (uint32_t i = 0; i < *n; i++)
        if (q[i] == id) { q[i] = q[--*n]; return; }
}

/* The id reserve on flash must always be ahead of every id issued, and the time origin must be
 * on flash before the first record that depends on it. Two copies: losing the counters to one bad
 * slot would let ids repeat. */
static int sync_meta(pt_persist_t *p)
{
    uint64_t seq, t0;
    int t0_set;
    pt_engine_get_meta(p->e, &seq, &t0, &t0_set);
    int need = !p->have_meta || seq + 1u >= p->meta.reserve ||
               (t0_set && (!p->meta.t0_set || p->meta.t0_ns != t0));
    if (!need) return PTJ_OK;
    meta_t m = { META_VER, (uint8_t)(t0_set ? 1 : 0), 0, (seq + ID_BLOCK) & SEQ_MASK, t0 };
    int rc = pt_journal_put(p->j, PTJ_T_META, 0, &m, sizeof m);
    if (rc == PTJ_OK) {
        p->meta = m;
        p->have_meta = 1;
        pt_journal_put(p->j, PTJ_T_META, 1, &m, sizeof m);        /* the spare copy; best effort */
    } else if (!p->have_meta || seq + 1u >= p->meta.reserve) {
        p->errors++;                    /* ids are now being issued past what flash has reserved */
    }
    return rc;
}

static int put_record(pt_persist_t *p, const pt_record_t *r)
{
    int rc = sync_meta(p);
    if (rc == PTJ_OK) rc = pt_journal_put(p->j, PTJ_T_RECORD, r->head.id, r, sizeof *r);
    if (rc == PTJ_OK) {
        q_del(p->put_q, &p->put_n, r->head.id);
    } else {                            /* busy, full or failed: it stays owed, and is reported as unsaved */
        if (p->put_n == PENDING) p->resync = 1;
        q_add(p->put_q, &p->put_n, r->head.id);
        if (rc == PTJ_ERR_IO) p->errors++;
    }
    return rc;
}

static int kill_record(pt_persist_t *p, uint64_t id)
{
    q_del(p->put_q, &p->put_n, id);
    int rc = pt_journal_kill(p->j, PTJ_T_RECORD, id);
    if (rc >= 0) {
        q_del(p->kill_q, &p->kill_n, id);
    } else {                            /* the entry is still on flash: it must not come back */
        q_add(p->kill_q, &p->kill_n, id);
        p->errors++;
    }
    return rc;
}

static void on_event(void *ctx, int ev, const pt_record_t *r, uint64_t id)
{
    pt_persist_t *p = ctx;
    if (ev == PT_EV_INSERT) {
        sync_meta(p);                   /* even when suspended: ids must keep rising */
        return;
    }
    if (p->suspended) return;
    if (ev == PT_EV_PIN) put_record(p, r);
    else if (ev == PT_EV_UNPIN) kill_record(p, id);
}

static void apply_meta(pt_persist_t *p)
{
    if (p->meta_applied) return;
    p->meta_applied = 1;
    /* Start past everything that may have been issued before the reset. */
    if (p->have_meta && !p->meta_bad) pt_engine_set_meta(p->e, p->meta.reserve, p->meta.t0_ns, p->meta.t0_set);
}

/* The journal replays META entries first (there are two copies), then records, then rules. */
static void on_replay(void *user, uint8_t type, uint64_t key, const uint8_t *payload)
{
    pt_persist_t *p = user;
    if (type == PTJ_T_META) {
        meta_t m;
        memcpy(&m, payload, sizeof m);
        if (m.ver != META_VER) {        /* written by a firmware this one does not understand */
            p->meta_bad = 1;
            return;
        }
        if (!p->have_meta || m.reserve > p->meta.reserve) p->meta = m;
        p->have_meta = 1;
        return;
    }
    apply_meta(p);
    if (p->meta_bad) return;
    if (type == PTJ_T_RECORD) {
        pt_record_t r;
        memcpy(&r, payload, sizeof r);
        if (r.head.id == key && pt_restore(p->e, &r) == PT_OK) p->restored_records++;
        else p->errors++;
    } else if (type == PTJ_T_RULE && key < PT_MAX_RULES) {
        rule_pay_t rp;
        memcpy(&rp, payload, sizeof rp);
        if (pt_reflex_arm(p->x, (int)key, &rp.box, rp.frame_id) == (int)key) {
            p->shadow[key] = p->x->rules[key];
            p->restored_rules++;
        } else {
            p->errors++;
        }
    }
}

size_t pt_persist_ram_bytes(uint32_t store_size)
{
    return sizeof(pt_persist_t) + pt_journal_ram_bytes(store_size);
}

pt_persist_t *pt_persist_open(const pt_store_t *st, void *(*alloc)(size_t), pt_engine_t *e, pt_reflex_t *x,
                              void (*lock)(void), void (*unlock)(void),
                              int (*may_erase)(void *ctx), void *gate_ctx)
{
    if (!st || !alloc || !e || !x) return NULL;
    pt_persist_t *p = alloc(sizeof *p);
    if (!p) return NULL;
    memset(p, 0, sizeof *p);
    p->e = e;
    p->x = x;
    p->lock = lock;
    p->unlock = unlock;
    p->j = pt_journal_open(st, alloc, on_replay, p);
    if (!p->j || p->meta_bad) return NULL;
    apply_meta(p);                      /* no records and no rules on flash: the counters still apply */
    pt_journal_set_erase_gate(p->j, may_erase, gate_ctx);
    sync_meta(p);                       /* reserve the next block of ids before any is issued */
    pt_engine_set_observer(e, on_event, p);
    return p;
}

static void snapshot_rules(const pt_persist_t *p, pt_rule_t *now)
{
    if (p->lock) p->lock();
    memcpy(now, p->x->rules, sizeof(pt_rule_t) * PT_MAX_RULES);
    if (p->unlock) p->unlock();
}

static int rule_differs(const pt_rule_t *a, const pt_rule_t *b)
{
    if (a->armed != b->armed) return 1;
    return a->armed && (memcmp(&a->box, &b->box, sizeof a->box) != 0 || a->frame_id != b->frame_id);
}

void pt_persist_sync_rules(pt_persist_t *p)
{
    pt_rule_t now[PT_MAX_RULES];
    if (p->suspended) return;
    snapshot_rules(p, now);
    for (unsigned s = 0; s < PT_MAX_RULES; s++) {
        const pt_rule_t *a = &now[s];
        if (!rule_differs(a, &p->shadow[s])) continue;
        if (a->armed) {
            rule_pay_t rp = { a->box, a->frame_id };
            int rc = pt_journal_put(p->j, PTJ_T_RULE, s, &rp, sizeof rp);
            if (rc == PTJ_OK) p->shadow[s] = *a;
            else if (rc == PTJ_ERR_IO) p->errors++;
        } else {
            int rc = pt_journal_kill(p->j, PTJ_T_RULE, s);
            if (rc >= 0) p->shadow[s].armed = 0;
            else p->errors++;
        }
    }
}

static uint32_t rules_unsynced(const pt_persist_t *p)
{
    pt_rule_t now[PT_MAX_RULES];
    uint32_t n = 0;
    snapshot_rules(p, now);
    for (unsigned s = 0; s < PT_MAX_RULES; s++) n += (uint32_t)rule_differs(&now[s], &p->shadow[s]);
    return n;
}

static void resync_cb(const pt_record_t *r, void *ctx)
{
    pt_persist_t *p = ctx;
    if ((r->head.flags & PT_FLAG_PINNED) && p->put_n < PENDING && !pt_journal_has(p->j, PTJ_T_RECORD, r->head.id))
        q_add(p->put_q, &p->put_n, r->head.id);
}

void pt_persist_flush(pt_persist_t *p)
{
    if (p->suspended) return;
    /* Kills first: something forgotten must not outlive a reset. Then the stop zones: when the
     * journal is short of erased space they matter more than a pinned record. */
    for (uint32_t i = p->kill_n; i-- > 0;) kill_record(p, p->kill_q[i]);
    if (rules_unsynced(p)) pt_persist_sync_rules(p);
    if (!p->put_n && p->resync) {
        p->resync = 0;
        pt_engine_foreach_live(p->e, resync_cb, p);
        if (p->put_n == PENDING) p->resync = 1;
    }
    for (uint32_t i = p->put_n; i-- > 0;) {
        static pt_record_t r;
        uint64_t id = p->put_q[i];
        if (!pt_engine_get(p->e, id, &r) || !(r.head.flags & PT_FLAG_PINNED)) {
            q_del(p->put_q, &p->put_n, id);       /* gone or unpinned since */
            continue;
        }
        int rc = put_record(p, &r);
        if (rc == PTJ_ERR_BUSY || rc == PTJ_ERR_FULL) break;      /* no point trying the rest now */
    }
    sync_meta(p);
}

void pt_persist_poll(pt_persist_t *p)
{
    if (p->suspended) return;
    pt_persist_flush(p);
    pt_journal_maintain(p->j, 1);       /* at most one sector erase per poll, and only when the gate is open */
}

int pt_persist_wipe(pt_persist_t *p)
{
    int rc = pt_journal_wipe(p->j);
    if (rc < 0) p->errors++;
    memset(p->shadow, 0, sizeof p->shadow);
    p->put_n = p->kill_n = 0;
    p->resync = 0;
    p->have_meta = 0;
    memset(&p->meta, 0, sizeof p->meta);
    p->suspended = 1;                   /* RAM still holds pinned records and rules; do not half re-journal them */
    sync_meta(p);                       /* but ids must keep rising across the reset */
    return rc;
}

void pt_persist_status(const pt_persist_t *p, pt_persist_resp_t *out)
{
    pt_journal_stats_t st;
    pt_journal_stats(p->j, &st);
    memset(out, 0, sizeof *out);
    out->enabled = (uint8_t)(p->suspended ? 2 : 1);
    out->slots_total = st.slots_total;
    out->slots_live = st.slots_live;
    out->sectors = st.sectors;
    out->sectors_active = st.sectors_active;
    out->sectors_ready = st.sectors_ready;
    out->programs = st.programs;
    out->erases = st.erases;
    out->errors = st.errors + p->errors;
    out->restored_records = p->restored_records;
    out->restored_rules = p->restored_rules;
    out->repaired = st.torn_found + st.dups_found;
    out->corrupt = st.corrupt_found;
    out->unsaved = p->put_n + p->kill_n + (p->resync ? 1u : 0u) + (p->suspended ? 0u : rules_unsynced(p));
}
