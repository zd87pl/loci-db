/* Self-test for the ESP32-P4 PIE dot product in pt_dot_pie.S. The kernel is only installed in the
 * engine if this returns 0 on the actual chip. */
#include "pt_dot_pie.h"

/* Returns the number of mismatches versus the scalar loop (0 = pass).
 * Plain C, no I/O. Call from a task (not an ISR). ~300 bytes of stack. */
int pt_dot_s8_128_selftest(void)
{
    int8_t a[128] __attribute__((aligned(16)));
    int8_t b[128] __attribute__((aligned(16)));
    int bad = 0;
    uint32_t rng = 0x9E3779B9u;
    int i, j, t;

#define PT_FILL(arr, expr) do { for (j = 0; j < 128; j++) (arr)[j] = (int8_t)(expr); } while (0)
#define PT_CHECK() do { \
        int32_t ref_ = 0; \
        for (j = 0; j < 128; j++) ref_ += (int32_t)a[j] * (int32_t)b[j]; \
        if (pt_dot_s8_128(a, b) != ref_) bad++; \
    } while (0)
#define PT_RAND() (rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5, rng)

    /* 1. extremes: +2097152, +2064512, -2080768 (both orders), then zeros
     *    right after a large negative result (stale XACC high bits). */
    PT_FILL(a, -128); PT_FILL(b, -128); PT_CHECK();
    PT_FILL(a,  127); PT_FILL(b,  127); PT_CHECK();
    PT_FILL(a, -128); PT_FILL(b,  127); PT_CHECK();
    PT_FILL(a,    0); PT_FILL(b,    0); PT_CHECK();
    PT_FILL(a,  127); PT_FILL(b, -128); PT_CHECK();
    PT_FILL(a,    0); PT_FILL(b,   -1); PT_CHECK();
    PT_FILL(a,   -1); PT_FILL(b,   -1); PT_CHECK();   /* +128 */
    PT_FILL(a,   -1); PT_FILL(b,    1); PT_CHECK();   /* -128 */

    /* 2. mixed extremes: alternating signs, per lane and per 16-byte block */
    PT_FILL(a, (j & 1) ? 127 : -128);        PT_FILL(b, -128);                        PT_CHECK();
    PT_FILL(a, (j & 1) ? 127 : -128);        PT_FILL(b, (j & 1) ? -128 : 127);        PT_CHECK();
    PT_FILL(a, (j & 1) ? 127 : -128);        PT_FILL(b, (j & 2) ? -128 : 127);        PT_CHECK();
    PT_FILL(a, ((j >> 4) & 1) ? 127 : -128); PT_FILL(b, 127);                         PT_CHECK();
    PT_FILL(a, ((j >> 4) & 1) ? 127 : -128); PT_FILL(b, ((j >> 5) & 1) ? -128 : 127); PT_CHECK();
    PT_FILL(a, (j < 64) ? -128 : 127);       PT_FILL(b, (j % 3) ? -128 : 127);        PT_CHECK();

    /* 3. one-hot at each of the 128 positions. The dense operand has a
     *    different value at every index (37*j+11 is injective mod 256), so a
     *    wrong lane pairing, a swapped/dropped/duplicated block or a load
     *    off by one block changes the result. Both operand roles, both signs. */
    for (i = 0; i < 128; i++) {
        PT_FILL(a, 0); PT_FILL(b, 37 * j + 11);
        a[i] = -128; PT_CHECK();
        a[i] =  127; PT_CHECK();
        a[i] =    1; PT_CHECK();
        PT_FILL(b, 0); PT_FILL(a, 37 * j + 11);
        b[i] = -128; PT_CHECK();
        b[i] =  127; PT_CHECK();
        b[i] =   -1; PT_CHECK();
        /* one-hot against all -128: +16384 / -16256 */
        PT_FILL(a, 0); PT_FILL(b, -128);
        a[i] = -128; PT_CHECK();
        a[i] =  127; PT_CHECK();
    }

    /* 4. random data: full range, then extremes-only */
    for (t = 0; t < 2000; t++) {
        PT_FILL(a, PT_RAND() >> 24); PT_FILL(b, PT_RAND() >> 24); PT_CHECK();
    }
    for (t = 0; t < 500; t++) {
        PT_FILL(a, (PT_RAND() & 0x100) ? 127 : -128);
        PT_FILL(b, (PT_RAND() & 0x100) ? 127 : -128);
        PT_CHECK();
    }

#undef PT_FILL
#undef PT_CHECK
#undef PT_RAND
    return bad;
}
