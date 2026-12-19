/* Reflex rules: tiny state that the fast path, the GPIO interrupt and the watchdog read.
 * Never blocked by memory work. The caller provides locking (a spinlock on ESP32). */
#ifndef PT_REFLEX_H
#define PT_REFLEX_H

#include <stdint.h>
#include "pt_isa.h"

#define PT_MAX_RULES 16

typedef struct {
    pt_box_t box;
    uint16_t frame_id;
    uint8_t  armed;
} pt_rule_t;

typedef struct {
    pt_rule_t rules[PT_MAX_RULES];
    volatile uint32_t armed_count;
    volatile uint8_t  estop;        /* latched until PT_REFLEX_CLEAR_ESTOP */
} pt_reflex_t;

void pt_reflex_init(pt_reflex_t *x);
int  pt_reflex_arm(pt_reflex_t *x, int slot, const pt_box_t *box, uint16_t frame_id);  /* slot < 0: first free */
void pt_reflex_disarm(pt_reflex_t *x, int slot);
void pt_reflex_disarm_all(pt_reflex_t *x);
int  pt_reflex_hit(const pt_reflex_t *x, const int32_t pos[3], uint16_t frame_id);

#endif
