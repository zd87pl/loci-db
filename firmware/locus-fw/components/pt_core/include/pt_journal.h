/* Append-only journal on raw NOR flash, for the memories that must survive a reset.
 *
 * No filesystem. The storage is a run of 4 KiB sectors used as a ring. Each sector holds a
 * 16-byte header and 15 fixed slots of 272 bytes (16-byte header + 256-byte payload). A slot is
 *   blank   all 0xFF
 *   live    header and payload match the slot CRC
 *   dead    state byte programmed to 0x00, then the whole slot programmed to zero (scrubbed)
 *   torn    anything else (power failed during the write); scrubbed when the journal is opened
 * NOR flash lets a program operation clear bits without an erase, which is what makes killing and
 * scrubbing a slot in place possible. An entry is replaced by writing the new version first and
 * killing the old one afterwards, so a power cut leaves either the old or the new version.
 * Three sectors are always kept out of use. To free one, the oldest sector's live slots are copied
 * to the head, each original killed once its copy is on flash, and the emptied sector is erased; a
 * power cut there leaves at most one duplicate, and the newer copy wins when the journal is opened.
 *
 * Single-threaded: call everything from one task (the engine task on the ESP32-P4).
 */
#ifndef PT_JOURNAL_H
#define PT_JOURNAL_H

#include <stddef.h>
#include <stdint.h>

#define PTJ_SECTOR        4096u
#define PTJ_PAYLOAD       256u
#define PTJ_SLOT          272u
#define PTJ_SLOTS_PER_SEC 15u

/* Entry types (1..PTJ_TYPE_MAX). */
#define PTJ_T_RECORD 1u    /* key = record id, payload = pt_record_t */
#define PTJ_T_RULE   2u    /* key = reflex rule slot, payload = box + frame */
#define PTJ_T_META   3u    /* key = 0, payload = id counter reserve and time origin */
#define PTJ_TYPE_MAX 3u

/* PTJ_ERR_BUSY: not now. Either the work for one call is used up, or the next sector needs an
 * erase and the erase gate is closed. Nothing is lost; call again later. */
enum { PTJ_OK = 0, PTJ_ERR_IO = -1, PTJ_ERR_FULL = -2, PTJ_ERR_ARG = -3, PTJ_ERR_BUSY = -4 };

/* Storage: byte offsets from the start of the journal area. prog can only clear bits (NOR);
 * erase sets one whole sector to 0xFF. All return 0 on success. */
typedef struct {
    void *ctx;
    uint32_t size;      /* bytes; a multiple of PTJ_SECTOR, at least 6 sectors */
    int (*read)(void *ctx, uint32_t off, void *buf, uint32_t n);
    int (*prog)(void *ctx, uint32_t off, const void *buf, uint32_t n);
    int (*erase)(void *ctx, uint32_t off);
} pt_store_t;

typedef struct {
    uint32_t sectors, sectors_active;
    uint32_t sectors_ready;              /* erased and waiting ahead of the head: writes need no erase */
    uint32_t slots_total, slots_live;
    uint32_t programs, erases, errors;
    uint32_t torn_found, dups_found;     /* left by a power cut, repaired when the journal was opened */
    uint32_t corrupt_found;              /* entries that failed their CRC anywhere else: lost */
} pt_journal_stats_t;

typedef struct pt_journal pt_journal_t;

/* Called once per live entry while opening: all META entries first, then records, then rules. */
typedef void (*pt_journal_apply_fn)(void *user, uint8_t type, uint64_t key, const uint8_t *payload);

/* Scans the storage, repairs what a power cut left behind and replays live entries.
 * alloc is called a few times and never freed. Returns NULL on allocation or I/O failure. */
pt_journal_t *pt_journal_open(const pt_store_t *st, void *(*alloc)(size_t), pt_journal_apply_fn apply, void *user);

/* What pt_journal_open allocates, in bytes, for storage of this size (eight alloc calls). */
size_t pt_journal_ram_bytes(uint32_t store_size);

/* Write an entry; an older entry with the same type and key is killed afterwards. len <= 256.
 * Bounded work per call. Records may fill three quarters of the journal (PTJ_ERR_FULL beyond). */
int pt_journal_put(pt_journal_t *j, uint8_t type, uint64_t key, const void *payload, uint32_t len);

/* Kill and scrub every entry with this type and key. Returns the number killed, or an error. */
int pt_journal_kill(pt_journal_t *j, uint8_t type, uint64_t key);

/* Kill and scrub everything. */
int pt_journal_wipe(pt_journal_t *j);

int pt_journal_has(const pt_journal_t *j, uint8_t type, uint64_t key);

/* A sector erase can stall the whole system for tens to hundreds of milliseconds (on the ESP32-P4
 * it freezes both cores). The gate says when that is acceptable; while it is closed the journal
 * only programs, using sectors erased earlier, and returns PTJ_ERR_BUSY when it runs out. */
void pt_journal_set_erase_gate(pt_journal_t *j, int (*may_erase)(void *ctx), void *ctx);

/* Housekeeping for idle moments: reclaim space and keep a few sectors erased ahead of the head.
 * Does at most max_erases erases. Returns the number done, or an error. */
int pt_journal_maintain(pt_journal_t *j, uint32_t max_erases);

void pt_journal_stats(const pt_journal_t *j, pt_journal_stats_t *out);

#endif
