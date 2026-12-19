/* PT-ISA framing and dispatch. pt_proto_feed is used by one reader task;
 * pt_proto_handle is reentrant across tasks as long as engine ops stay on one task
 * and fast-path ops (POSE, REFLEX_ARM) only touch reflex state under the lock hooks. */
#ifndef PT_PROTO_H
#define PT_PROTO_H

#include <stddef.h>
#include <stdint.h>
#include "pt_engine.h"
#include "pt_reflex.h"

typedef struct {
    void (*lock)(void);        /* guards reflex state; may be NULL on single-threaded hosts */
    void (*unlock)(void);
    void (*estop)(int on);     /* drive the e-stop line; estop(0) is called with the lock held */
    void (*pose_seen)(void);   /* feed the host watchdog */
    void (*rules_changed)(void); /* reflex rules changed: persist them from the engine's task.
                                  * NULL: pt_proto does it inline (single-threaded hosts). */
    uint32_t (*stall_us)(void);  /* longest gap between watchdog ticks since the last call, or NULL */
} pt_proto_hooks_t;

typedef void (*pt_frame_cb)(void *user, uint8_t op, uint16_t seq, const uint8_t *payload, uint16_t len);

typedef struct {
    pt_engine_t *eng;
    pt_reflex_t *reflex;
    pt_proto_hooks_t hooks;
    struct pt_persist *persist;   /* optional, see pt_proto_set_persist */
    size_t have;
    uint8_t rx[PT_HDR_BYTES + PT_MAX_REQ + 2];
} pt_proto_t;

#define PT_FRAME_MAX (PT_HDR_BYTES + PT_MAX_RESP + 2)

void   pt_proto_init(pt_proto_t *p, pt_engine_t *eng, pt_reflex_t *reflex, const pt_proto_hooks_t *hooks);
struct pt_persist;
void   pt_proto_set_persist(pt_proto_t *p, struct pt_persist *persist);   /* enables PT_OP_PERSIST */
/* Drop a partly received frame. Call it when the link has been idle for longer than a frame can
 * take: a corrupted length field would otherwise make the parser swallow the following frames. */
void   pt_proto_reset(pt_proto_t *p);
void   pt_proto_feed(pt_proto_t *p, const uint8_t *data, size_t n, pt_frame_cb cb, void *user);
size_t pt_proto_handle(pt_proto_t *p, uint8_t op, uint16_t seq, const uint8_t *payload, uint16_t len,
                       uint8_t *out, size_t cap);
size_t pt_frame_finish(uint8_t *out, uint8_t op, uint16_t seq, uint16_t len);  /* payload already at out + 8 */
int    pt_op_is_fast_path(uint8_t op);   /* never queued behind memory work */

#endif
