/* On-device benchmark, built only with CONFIG_LOCUS_BENCH. */
#ifndef LOCUS_BENCH_H
#define LOCUS_BENCH_H

#include <stdint.h>
#include "pt_engine.h"
#include "pt_reflex.h"

void locus_bench_run(pt_engine_t *e, uint32_t capacity);
void locus_bench_reflex(pt_reflex_t *x, int pin_bench_out, int pin_trigger_in, int pin_estop_out);

extern volatile uint32_t g_bench_isr_cycles;   /* written by the trigger ISR */
extern volatile uint32_t g_bench_isr_seen;

#endif
