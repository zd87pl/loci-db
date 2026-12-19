/* Layer 1 persistence: what must never be forgotten survives a reset.
 *
 * Journalled, through pt_journal on raw flash:
 *   - every pinned record (pinned by TAG, or stored with a negative valence), and its later changes
 *   - the armed reflex rules
 *   - the id counter (in reserved blocks, so an id is never issued twice) and the time origin
 * Unpinning or forgetting a pinned record kills and scrubs its journal entry.
 * Everything else still lives in RAM only.
 *
 * Runs on the engine's task. Reflex rules can change on another task (the fast path), so call
 * pt_persist_sync_rules from the engine's task after they change; it takes the reflex lock briefly.
 */
#ifndef PT_PERSIST_H
#define PT_PERSIST_H

#include "pt_engine.h"
#include "pt_isa.h"
#include "pt_journal.h"
#include "pt_reflex.h"

typedef struct pt_persist pt_persist_t;

/* Opens the journal, restores records, rules and counters into the engine and the reflex table,
 * then starts journalling changes. lock/unlock guard the reflex table and may be NULL.
 * may_erase says when a sector erase is acceptable (see pt_journal_set_erase_gate); NULL = always.
 * Returns NULL if the journal cannot be opened or was written by an unknown version. */
pt_persist_t *pt_persist_open(const pt_store_t *st, void *(*alloc)(size_t), pt_engine_t *e, pt_reflex_t *x,
                              void (*lock)(void), void (*unlock)(void),
                              int (*may_erase)(void *ctx), void *gate_ctx);

/* What pt_persist_open allocates, in bytes, for storage of this size (journal included). */
size_t pt_persist_ram_bytes(uint32_t store_size);

/* Call regularly from the engine's task when it is idle: pt_persist_flush, plus a little
 * housekeeping (at most one sector erase per call). */
void pt_persist_poll(pt_persist_t *p);

/* Write everything still owed now, from the engine's task: kills first, then reflex rules, then
 * pinned records and the counters. Never erases a sector. Afterwards pt_persist_status's unsaved
 * counts only what could not be written (journal busy, full or failing). PT_PERSIST_SYNC. */
void pt_persist_flush(pt_persist_t *p);

/* Write reflex rule changes to the journal. Cheap when nothing changed. */
void pt_persist_sync_rules(pt_persist_t *p);

/* Forget everything on flash. RAM is untouched and nothing more is journalled until the next
 * reset, which starts empty (ids keep rising). */
int  pt_persist_wipe(pt_persist_t *p);

void pt_persist_status(const pt_persist_t *p, pt_persist_resp_t *out);

#endif
