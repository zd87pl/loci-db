/* ESP32-P4 PIE (rev >= 3, xespv) int8 dot product over 128 elements. Task context only: never
 * call it from an interrupt handler. Both pointers must be 16-byte aligned. Clobbers q0, q1, XACC. */
#ifndef PT_DOT_PIE_H
#define PT_DOT_PIE_H

#include <stdint.h>

int32_t pt_dot_s8_128(const int8_t *a, const int8_t *b);
int     pt_dot_s8_128_selftest(void);   /* mismatches against the C loop; 0 = pass */

#endif
