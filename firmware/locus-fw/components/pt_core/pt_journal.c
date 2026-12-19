/* Journal on raw NOR flash. See pt_journal.h for the format and the guarantees. */
#include <stdlib.h>
#include <string.h>
#include "pt_crc.h"
#include "pt_journal.h"

#define SEC_MAGIC  0x314A5450u    /* "PTJ1": the 1 is the format version */
#define SLOT_MAGIC 0x4A50u
#define SEC_HDR    16u

#define S_FREE   0u   /* header reads blank; checked (and erased if needed) before use */
#define S_ACTIVE 1u
#define S_DIRTY  2u   /* must be erased before use */
#define S_BLANK  3u   /* known to be erased */

#define RESERVE   3u  /* sectors kept out of use; more than one so a power cut during a reclaim cannot strand the ring */
#define POOL      8u  /* sectors pt_journal_maintain keeps erased ahead of the head */
#define MAX_STEPS 2u  /* sectors one put may move through; more work is left for the next call */

#define T_BLANK  0u
#define T_DEAD   0xFEu
#define T_SCRUB  0xFDu   /* dead on flash, but its contents are not zeroed yet */

typedef struct { uint32_t magic, seq, crc, rsv; } sec_hdr_t;
typedef struct { uint16_t magic; uint8_t type; uint8_t state; uint32_t crc; uint64_t key; } slot_hdr_t;

_Static_assert(sizeof(sec_hdr_t) == SEC_HDR, "sector header");
_Static_assert(sizeof(slot_hdr_t) == 16, "slot header");
_Static_assert(SEC_HDR + PTJ_SLOTS_PER_SEC * PTJ_SLOT <= PTJ_SECTOR, "slots fit a sector");
_Static_assert(PTJ_SLOT == sizeof(slot_hdr_t) + PTJ_PAYLOAD, "slot size");

struct pt_journal {
    pt_store_t st;
    int (*may_erase)(void *ctx);
    void *gate_ctx;
    uint32_t nsec, nslots;
    uint8_t *sstate;        /* per sector */
    uint32_t *sseq;         /* per sector, valid when active */
    uint8_t *type;          /* per slot: T_BLANK, T_DEAD or an entry type */
    uint64_t *key;          /* per slot */
    uint32_t *ord;          /* scratch for open: write order of a slot */
    uint8_t *buf;           /* one sector */
    uint32_t head, head_next, maxseq, live, active;
    uint32_t unscrubbed;    /* slots in state T_SCRUB */
    int have_head;
    pt_journal_stats_t stats;
};

/* Not const: on the ESP32 a const array lives in flash, and the flash driver then copies it
 * through a 32-byte buffer, one stall per 32 bytes. */
static uint8_t s_zeros[PTJ_SLOT];

static uint32_t slot_off(uint32_t g)
{
    return (g / PTJ_SLOTS_PER_SEC) * PTJ_SECTOR + SEC_HDR + (g % PTJ_SLOTS_PER_SEC) * PTJ_SLOT;
}

static int is_entry(uint8_t t) { return t != T_BLANK && t < T_SCRUB; }

static int rd(pt_journal_t *j, uint32_t off, void *b, uint32_t n)
{
    if (j->st.read(j->st.ctx, off, b, n)) { j->stats.errors++; return PTJ_ERR_IO; }
    return PTJ_OK;
}

static int pg(pt_journal_t *j, uint32_t off, const void *b, uint32_t n)
{
    j->stats.programs++;
    if (j->st.prog(j->st.ctx, off, b, n)) { j->stats.errors++; return PTJ_ERR_IO; }
    return PTJ_OK;
}

static int all_byte(const uint8_t *p, uint32_t n, uint8_t v)
{
    for (uint32_t i = 0; i < n; i++)
        if (p[i] != v) return 0;
    return 1;
}

static int erase_allowed(const pt_journal_t *j) { return !j->may_erase || j->may_erase(j->gate_ctx); }

/* CRC over the slot with the state byte as written (0xFF) and the CRC field zero. */
static uint32_t slot_crc(const uint8_t *slot)
{
    uint8_t tmp[PTJ_SLOT];
    memcpy(tmp, slot, PTJ_SLOT);
    slot_hdr_t h;
    memcpy(&h, tmp, sizeof h);
    h.state = 0xFF;
    h.crc = 0;
    memcpy(tmp, &h, sizeof h);
    return pt_crc32(tmp, PTJ_SLOT);
}

static uint32_t sec_crc(const sec_hdr_t *h) { return pt_crc32(h, 8); }

/* Dead first (one byte, so the entry is gone the moment it lands), then scrub the contents.
 * Read back: the slot only counts as dead when flash says so, and only counts as scrubbed when
 * flash reads all zero. A slot that is dead but not yet zeroed is remembered and tried again. */
static int kill_slot(pt_journal_t *j, uint32_t g)
{
    uint8_t back[PTJ_SLOT];
    uint32_t off = slot_off(g);
    for (int attempt = 0; attempt < 2; attempt++) {
        pg(j, off + offsetof(slot_hdr_t, state), s_zeros, 1);
        pg(j, off, s_zeros, PTJ_SLOT);
        if (rd(j, off, back, PTJ_SLOT) != PTJ_OK) continue;
        if (back[offsetof(slot_hdr_t, state)] != 0x00) continue;        /* still alive on flash */
        if (is_entry(j->type[g])) j->live--;
        if (j->type[g] == T_SCRUB) j->unscrubbed--;
        j->type[g] = T_DEAD;
        j->key[g] = 0;
        if (all_byte(back, PTJ_SLOT, 0x00)) return PTJ_OK;
        j->type[g] = T_SCRUB;
        j->unscrubbed++;
    }
    j->stats.errors++;
    return PTJ_ERR_IO;
}

/* Finish scrubs that failed earlier. PTJ_OK only when nothing dead is left unscrubbed. */
static int scrub_pending(pt_journal_t *j)
{
    for (uint32_t g = 0; j->unscrubbed && g < j->nslots; g++)
        if (j->type[g] == T_SCRUB) kill_slot(j, g);
    return j->unscrubbed ? PTJ_ERR_IO : PTJ_OK;
}

/* Make sector s known-erased. PTJ_ERR_BUSY if that needs an erase and erasing is not allowed now. */
static int prepare(pt_journal_t *j, uint32_t s)
{
    int rc;
    if (j->sstate[s] == S_BLANK) return PTJ_OK;
    if (j->sstate[s] == S_FREE) {
        if ((rc = rd(j, s * PTJ_SECTOR, j->buf, PTJ_SECTOR)) != PTJ_OK) return rc;
        if (all_byte(j->buf, PTJ_SECTOR, 0xFF)) {
            j->sstate[s] = S_BLANK;
            return PTJ_OK;
        }
        j->sstate[s] = S_DIRTY;
    }
    if (!erase_allowed(j)) return PTJ_ERR_BUSY;
    j->stats.erases++;
    if (j->st.erase(j->st.ctx, s * PTJ_SECTOR)) { j->stats.errors++; return PTJ_ERR_IO; }
    if ((rc = rd(j, s * PTJ_SECTOR, j->buf, PTJ_SECTOR)) != PTJ_OK) return rc;
    if (!all_byte(j->buf, PTJ_SECTOR, 0xFF)) { j->stats.errors++; return PTJ_ERR_IO; }
    j->sstate[s] = S_BLANK;
    return PTJ_OK;
}

/* Make sector s the new head: it must not be active. */
static int activate(pt_journal_t *j, uint32_t s)
{
    int rc = prepare(j, s);
    if (rc != PTJ_OK) return rc;
    j->maxseq++;                         /* used up even if the write fails, so no two sectors share one */
    sec_hdr_t h = { SEC_MAGIC, j->maxseq, 0, 0xFFFFFFFFu }, back;
    h.crc = sec_crc(&h);
    rc = pg(j, s * PTJ_SECTOR, &h, sizeof h);
    if (rc == PTJ_OK) rc = rd(j, s * PTJ_SECTOR, &back, sizeof back);
    if (rc != PTJ_OK || memcmp(&h, &back, sizeof h) != 0) {
        j->sstate[s] = S_DIRTY;
        j->stats.errors++;
        return PTJ_ERR_IO;
    }
    j->sstate[s] = S_ACTIVE;
    j->sseq[s] = j->maxseq;
    j->active++;
    for (uint32_t i = 0; i < PTJ_SLOTS_PER_SEC; i++) {
        j->type[s * PTJ_SLOTS_PER_SEC + i] = T_BLANK;
        j->key[s * PTJ_SLOTS_PER_SEC + i] = 0;
    }
    j->head = s;
    j->head_next = 0;
    j->have_head = 1;
    return PTJ_OK;
}

/* Sectors that are not in use, counted from the one after the head. */
static uint32_t spares(const pt_journal_t *j)
{
    uint32_t c = 0;
    while (c < j->nsec - 1u && j->sstate[(j->head + 1u + c) % j->nsec] != S_ACTIVE) c++;
    return c;
}

/* Keep RESERVE sectors out of use ahead of the head, so there is always somewhere to move to.
 * The oldest sector's live slots are copied to the head while it has room; each original is
 * killed as soon as its copy is on flash, so flash and the RAM index never disagree. A sector
 * with nothing live left is retired, and erased now if that is allowed. A power cut leaves at most
 * one duplicate (the newer copy wins when the journal is opened) or a sector to erase again. */
static int topup(pt_journal_t *j)
{
    uint8_t slot[PTJ_SLOT], back[PTJ_SLOT];
    int rc;
    while (j->have_head) {
        uint32_t c = spares(j);
        if (c >= RESERVE || c == j->nsec - 1u) break;
        uint32_t v = (j->head + 1u + c) % j->nsec;
        for (uint32_t i = 0; i < PTJ_SLOTS_PER_SEC; i++) {
            uint32_t g = v * PTJ_SLOTS_PER_SEC + i;
            if (!is_entry(j->type[g])) continue;
            if (j->head_next >= PTJ_SLOTS_PER_SEC) return PTJ_OK;        /* head full: carry on next time */
            if ((rc = rd(j, slot_off(g), slot, PTJ_SLOT)) != PTJ_OK) return rc;
            uint32_t ng = j->head * PTJ_SLOTS_PER_SEC + j->head_next;
            j->head_next++;
            rc = pg(j, slot_off(ng), slot, PTJ_SLOT);
            if (rc == PTJ_OK) rc = rd(j, slot_off(ng), back, PTJ_SLOT);
            if (rc != PTJ_OK || memcmp(slot, back, PTJ_SLOT) != 0) {     /* bad copy: scrub it, try the next slot */
                j->stats.errors++;
                kill_slot(j, ng);
                i--;
                continue;
            }
            j->type[ng] = j->type[g];
            j->key[ng] = j->key[g];
            j->live++;
            if ((rc = kill_slot(j, g)) != PTJ_OK) return rc;
        }
        j->sstate[v] = S_DIRTY;          /* nothing live in it any more */
        j->active--;
        for (uint32_t i = 0; i < PTJ_SLOTS_PER_SEC; i++) {
            if (j->type[v * PTJ_SLOTS_PER_SEC + i] == T_SCRUB) j->unscrubbed--;   /* the erase will do it */
            j->type[v * PTJ_SLOTS_PER_SEC + i] = T_BLANK;
            j->key[v * PTJ_SLOTS_PER_SEC + i] = 0;
        }
        rc = prepare(j, v);
        if (rc != PTJ_OK && rc != PTJ_ERR_BUSY) return rc;
    }
    return PTJ_OK;
}

/* Returns a blank slot in the head sector, moving the head and reclaiming space as needed.
 * Bounded: at most MAX_STEPS sectors per call; PTJ_ERR_BUSY means "call again later". */
static int next_slot(pt_journal_t *j, uint32_t *g)
{
    int rc;
    if (!j->have_head && (rc = activate(j, 0)) != PTJ_OK) return rc;
    if ((rc = topup(j)) != PTJ_OK) return rc;
    for (uint32_t steps = 0; j->head_next >= PTJ_SLOTS_PER_SEC; steps++) {
        if (j->live >= (j->nsec - RESERVE - 1u) * PTJ_SLOTS_PER_SEC) return PTJ_ERR_FULL;
        if (steps >= MAX_STEPS) return PTJ_ERR_BUSY;
        uint32_t nxt = (j->head + 1u) % j->nsec;
        if (j->sstate[nxt] == S_ACTIVE) return PTJ_ERR_FULL;      /* no spare sector left */
        if ((rc = activate(j, nxt)) != PTJ_OK) return rc;
        if ((rc = topup(j)) != PTJ_OK) return rc;
    }
    *g = j->head * PTJ_SLOTS_PER_SEC + j->head_next;
    j->head_next++;
    return PTJ_OK;
}

int pt_journal_has(const pt_journal_t *j, uint8_t type, uint64_t key)
{
    for (uint32_t i = 0; i < j->nslots; i++)
        if (j->type[i] == type && j->key[i] == key) return 1;
    return 0;
}

int pt_journal_put(pt_journal_t *j, uint8_t type, uint64_t key, const void *payload, uint32_t len)
{
    if (!type || type > PTJ_TYPE_MAX || len > PTJ_PAYLOAD) return PTJ_ERR_ARG;
    /* Records may fill three quarters of the journal. Above that, reclaiming space gets expensive,
     * and the last quarter keeps room for the counters and the stop zones. */
    if (type == PTJ_T_RECORD && j->live >= j->nslots / 4u * 3u && !pt_journal_has(j, type, key)) return PTJ_ERR_FULL;

    uint8_t slot[PTJ_SLOT], back[PTJ_SLOT];
    memset(slot, 0, sizeof slot);
    slot_hdr_t h = { SLOT_MAGIC, type, 0xFF, 0, key };
    memcpy(slot, &h, sizeof h);
    if (len) memcpy(slot + sizeof h, payload, len);
    h.crc = slot_crc(slot);
    memcpy(slot, &h, sizeof h);

    uint32_t g = 0;
    int rc = PTJ_ERR_IO;
    for (int attempt = 0; attempt < 2; attempt++) {       /* one retry in a fresh slot if the write does not verify */
        if ((rc = next_slot(j, &g)) != PTJ_OK) return rc;
        rc = pg(j, slot_off(g), slot, PTJ_SLOT);
        if (rc == PTJ_OK) rc = rd(j, slot_off(g), back, PTJ_SLOT);
        if (rc == PTJ_OK && memcmp(slot, back, PTJ_SLOT) == 0) break;
        j->stats.errors++;
        kill_slot(j, g);
        rc = PTJ_ERR_IO;
    }
    if (rc != PTJ_OK) return rc;
    j->type[g] = type;
    j->key[g] = key;
    j->live++;
    for (uint32_t i = 0; i < j->nslots; i++)              /* now the old version can go */
        if (i != g && j->type[i] == type && j->key[i] == key && (rc = kill_slot(j, i)) != PTJ_OK) return rc;
    return scrub_pending(j);
}

int pt_journal_kill(pt_journal_t *j, uint8_t type, uint64_t key)
{
    int n = 0, rc;
    for (uint32_t i = 0; i < j->nslots; i++) {
        if (j->type[i] != type || j->key[i] != key) continue;
        if ((rc = kill_slot(j, i)) != PTJ_OK) return rc;
        n++;
    }
    if ((rc = scrub_pending(j)) != PTJ_OK) return rc;
    return n;
}

int pt_journal_wipe(pt_journal_t *j)
{
    int rc, worst = PTJ_OK;
    for (uint32_t i = 0; i < j->nslots; i++)
        if (is_entry(j->type[i]) && (rc = kill_slot(j, i)) != PTJ_OK) worst = rc;
    if ((rc = scrub_pending(j)) != PTJ_OK) worst = rc;
    return worst;
}

void pt_journal_set_erase_gate(pt_journal_t *j, int (*may_erase)(void *ctx), void *ctx)
{
    j->may_erase = may_erase;
    j->gate_ctx = ctx;
}

uint32_t pt_journal_ready(const pt_journal_t *j)
{
    uint32_t c = 0, start = j->have_head ? j->head + 1u : 0u;
    while (c < j->nsec - 1u && j->sstate[(start + c) % j->nsec] == S_BLANK) c++;
    return c;
}

int pt_journal_maintain(pt_journal_t *j, uint32_t max_erases)
{
    uint32_t before = j->stats.erases;
    int rc;
    scrub_pending(j);
    if (!erase_allowed(j)) return 0;
    if ((rc = topup(j)) != PTJ_OK) return rc;
    uint32_t start = j->have_head ? j->head + 1u : 0u;
    for (uint32_t c = 0; c < POOL && c < j->nsec - 1u; c++) {
        uint32_t s = (start + c) % j->nsec;
        if (j->sstate[s] == S_ACTIVE) break;
        if (j->sstate[s] == S_BLANK) continue;
        if (j->stats.erases - before >= max_erases) break;
        if ((rc = prepare(j, s)) != PTJ_OK) return rc == PTJ_ERR_BUSY ? (int)(j->stats.erases - before) : rc;
    }
    return (int)(j->stats.erases - before);
}

void pt_journal_stats(const pt_journal_t *j, pt_journal_stats_t *out)
{
    *out = j->stats;
    out->sectors = j->nsec;
    out->sectors_active = j->active;
    out->sectors_ready = pt_journal_ready(j);
    out->slots_total = j->nslots;
    out->slots_live = j->live;
}

/* ---------- open ---------- */

static pt_journal_t *s_sort_j;

static int cmp_sector_seq(const void *a, const void *b)
{
    uint32_t x = s_sort_j->sseq[*(const uint32_t *)a], y = s_sort_j->sseq[*(const uint32_t *)b];
    return (x > y) - (x < y);
}

static int cmp_slot_key(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    const pt_journal_t *j = s_sort_j;
    if (j->type[x] != j->type[y]) return (j->type[x] > j->type[y]) - (j->type[x] < j->type[y]);
    if (j->key[x] != j->key[y]) return (j->key[x] > j->key[y]) - (j->key[x] < j->key[y]);
    return (j->ord[x] > j->ord[y]) - (j->ord[x] < j->ord[y]);
}

static int apply_type(pt_journal_t *j, uint8_t type, pt_journal_apply_fn apply, void *user)
{
    uint8_t slot[PTJ_SLOT];
    int rc;
    for (uint32_t g = 0; g < j->nslots; g++) {
        if (j->type[g] != type) continue;
        if ((rc = rd(j, slot_off(g), slot, PTJ_SLOT)) != PTJ_OK) return rc;
        apply(user, type, j->key[g], slot + sizeof(slot_hdr_t));
    }
    return PTJ_OK;
}

size_t pt_journal_ram_bytes(uint32_t store_size)
{
    size_t nsec = store_size / PTJ_SECTOR, nslots = nsec * PTJ_SLOTS_PER_SEC;
    /* the struct; sstate and sseq per sector; type, key, ord and the opening order per slot; buf */
    return sizeof(pt_journal_t) + nsec * (1u + sizeof(uint32_t)) +
           nslots * (1u + sizeof(uint64_t) + 2u * sizeof(uint32_t)) + PTJ_SECTOR;
}

pt_journal_t *pt_journal_open(const pt_store_t *st, void *(*alloc)(size_t), pt_journal_apply_fn apply, void *user)
{
    if (!st || !alloc || !st->read || !st->prog || !st->erase) return NULL;
    if (st->size % PTJ_SECTOR || st->size / PTJ_SECTOR < RESERVE + 3u) return NULL;
    pt_crc_init();
    pt_journal_t *j = alloc(sizeof *j);
    if (!j) return NULL;
    memset(j, 0, sizeof *j);
    j->st = *st;
    j->nsec = st->size / PTJ_SECTOR;
    j->nslots = j->nsec * PTJ_SLOTS_PER_SEC;
    j->sstate = alloc(j->nsec);
    j->sseq = alloc((size_t)j->nsec * sizeof(uint32_t));
    j->type = alloc(j->nslots);
    j->key = alloc((size_t)j->nslots * sizeof(uint64_t));
    j->ord = alloc((size_t)j->nslots * sizeof(uint32_t));
    j->buf = alloc(PTJ_SECTOR);
    uint32_t *order = alloc((size_t)j->nslots * sizeof(uint32_t));   /* sectors by age, then slots by key */
    if (!j->sstate || !j->sseq || !j->type || !j->key || !j->ord || !j->buf || !order) return NULL;
    memset(j->type, T_BLANK, j->nslots);
    memset(j->key, 0, (size_t)j->nslots * sizeof(uint64_t));

    /* 1. Classify sectors by their header. */
    uint32_t nact = 0;
    for (uint32_t s = 0; s < j->nsec; s++) {
        sec_hdr_t h;
        if (rd(j, s * PTJ_SECTOR, &h, sizeof h) != PTJ_OK) return NULL;
        if (h.magic == SEC_MAGIC && h.seq && h.crc == sec_crc(&h)) {
            j->sstate[s] = S_ACTIVE;
            j->sseq[s] = h.seq;
            order[nact++] = s;
            if (h.seq > j->maxseq) j->maxseq = h.seq;
        } else {
            j->sstate[s] = all_byte((const uint8_t *)&h, sizeof h, 0xFF) ? S_FREE : S_DIRTY;
            j->sseq[s] = 0;
        }
    }
    j->active = nact;
    s_sort_j = j;
    qsort(order, nact, sizeof *order, cmp_sector_seq);

    /* 2. Read every active sector, oldest first. Finish interrupted scrubs; scrub what does not
     * check out. A bad slot at the very end of the newest sector is a write the power cut short;
     * anywhere else it is damage, and is counted separately. An entry of a type this version does
     * not know is kept as it is (a newer firmware wrote it). */
    for (uint32_t r = 0; r < nact; r++) {
        uint32_t s = order[r];
        if (rd(j, s * PTJ_SECTOR, j->buf, PTJ_SECTOR) != PTJ_OK) return NULL;
        uint32_t last_used = 0;
        for (uint32_t i = 0; i < PTJ_SLOTS_PER_SEC; i++)
            if (!all_byte(j->buf + SEC_HDR + i * PTJ_SLOT, PTJ_SLOT, 0xFF)) last_used = i + 1;
        for (uint32_t i = 0; i < last_used; i++) {
            uint32_t g = s * PTJ_SLOTS_PER_SEC + i;
            const uint8_t *p = j->buf + SEC_HDR + i * PTJ_SLOT;
            slot_hdr_t h;
            memcpy(&h, p, sizeof h);
            j->ord[g] = r * PTJ_SLOTS_PER_SEC + i;
            if (all_byte(p, PTJ_SLOT, 0xFF)) {
                j->type[g] = T_DEAD;                     /* a hole below the last used slot: never written to */
                continue;
            }
            if (h.state == 0x00) {
                j->type[g] = T_DEAD;
                if (!all_byte(p, PTJ_SLOT, 0x00)) kill_slot(j, g);
            } else if (h.magic == SLOT_MAGIC && h.state == 0xFF && h.type != T_BLANK && h.type < T_SCRUB &&
                       h.crc == slot_crc(p)) {
                j->type[g] = h.type;
                j->key[g] = h.key;
                j->live++;
            } else {
                if (r == nact - 1 && i == last_used - 1) j->stats.torn_found++;
                else j->stats.corrupt_found++;
                if (kill_slot(j, g) != PTJ_OK && j->type[g] != T_SCRUB) {
                    j->type[g] = T_SCRUB;                /* never replayed; scrubbed when flash allows */
                    j->unscrubbed++;
                }
            }
        }
        if (r == nact - 1) {
            j->head = s;
            j->head_next = last_used;
            j->have_head = 1;
        }
    }

    /* 3. Two live entries with one key: a power cut during a replace or a reclaim. The newer wins. */
    uint32_t n = 0;
    for (uint32_t g = 0; g < j->nslots; g++)
        if (is_entry(j->type[g])) order[n++] = g;
    s_sort_j = j;
    qsort(order, n, sizeof *order, cmp_slot_key);
    for (uint32_t i = 0; i + 1 < n; i++) {
        uint32_t a = order[i], b = order[i + 1];
        if (j->type[a] == j->type[b] && j->key[a] == j->key[b]) {
            j->stats.dups_found++;
            if (kill_slot(j, a) != PTJ_OK && is_entry(j->type[a])) {     /* could not kill it: at least never replay it */
                j->type[a] = T_SCRUB;
                j->unscrubbed++;
                j->live--;
            }
        }
    }

    /* 4. Replay. */
    if (apply) {
        if (apply_type(j, PTJ_T_META, apply, user) != PTJ_OK) return NULL;
        if (apply_type(j, PTJ_T_RECORD, apply, user) != PTJ_OK) return NULL;
        if (apply_type(j, PTJ_T_RULE, apply, user) != PTJ_OK) return NULL;
    }
    return j;
}
