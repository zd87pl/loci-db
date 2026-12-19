#include <string.h>
#include "pt_reflex.h"

void pt_reflex_init(pt_reflex_t *x)
{
    memset(x, 0, sizeof *x);
}

int pt_reflex_arm(pt_reflex_t *x, int slot, const pt_box_t *b, uint16_t frame_id)
{
    for (int a = 0; a < 3; a++)
        if (b->min[a] > b->max[a]) return -1;
    if (slot < 0)
        for (slot = 0; slot < PT_MAX_RULES && x->rules[slot].armed; slot++) {}
    if (slot >= PT_MAX_RULES) return -1;
    pt_rule_t *r = &x->rules[slot];
    r->box = *b;
    r->frame_id = frame_id;
    if (!r->armed) {          /* publish the rule before the count the interrupt reads */
        r->armed = 1;
        x->armed_count++;
    }
    return slot;
}

void pt_reflex_disarm(pt_reflex_t *x, int slot)
{
    if (slot < 0 || slot >= PT_MAX_RULES || !x->rules[slot].armed) return;
    x->rules[slot].armed = 0;
    x->armed_count--;
}

void pt_reflex_disarm_all(pt_reflex_t *x)
{
    for (int i = 0; i < PT_MAX_RULES; i++) x->rules[i].armed = 0;
    x->armed_count = 0;
}

int pt_reflex_hit(const pt_reflex_t *x, const int32_t pos[3], uint16_t frame_id)
{
    for (int i = 0; i < PT_MAX_RULES; i++) {
        const pt_rule_t *r = &x->rules[i];
        if (!r->armed || r->frame_id != frame_id) continue;
        if (pos[0] >= r->box.min[0] && pos[0] <= r->box.max[0] &&
            pos[1] >= r->box.min[1] && pos[1] <= r->box.max[1] &&
            pos[2] >= r->box.min[2] && pos[2] <= r->box.max[2])
            return 1;
    }
    return 0;
}
