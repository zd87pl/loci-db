/*
 * int32_t pt_dot_s8_128(const int8_t *a, const int8_t *b);
 *
 * Exact signed dot product of two 128-element int8 vectors, ESP32-P4 rev >= 3
 * (-march=rv32imafc_zicsr_zifencei_xesploop_xespv -mabi=ilp32f), PIE vector extension.
 *
 *   a0 = a, a1 = b : each MUST be 16-byte aligned with 128 readable bytes.
 *   returns a0 = sum_{i<128} (int32_t)a[i] * b[i]     (|sum| <= 2,097,152)
 *
 * Software-pipelined exactly like esp-dsp dspi_dotprod_s8_arp4.S and
 * esp-nn fc_dot_s8_pie(): the fused form
 *     esp.vmulas.s8.xacc.ld.ip  qu, rs1, imm, qx, qy
 * does XACC += sum_{k<16} s8(qx[k])*s8(qy[k]) using the OLD qx, then
 * qu = mem128[rs1], rs1 += imm. qu == qx == q0 is the form both libraries ship.
 * Straight-line: 8 MACs, 8 loads per pointer, no loop, no branch, no stack,
 * no store, no read past a[127] / b[127].
 *
 * Clobbers: a0 (result), a1, PIE q0, q1, XACC. Nothing else (q2..q7, QACC, SAR,
 * CFG, FPU, callee-saved x registers untouched). Leaf.
 * Task context only: never from an ISR (FreeRTOS enables PIE lazily per task).
 * Do not build for chip rev < 3 (xesppie uses different encodings).
 */

    .section .text.pt_dot_s8_128, "ax", @progbits
    .option push
    .option norelax
    .balign 4
    .option pop
    .global pt_dot_s8_128
    .type   pt_dot_s8_128, @function

pt_dot_s8_128:
    esp.zero.xacc                                       /* XACC = 0                        */
    esp.vld.128.ip              q0, a0, 16              /* q0 = a[0..15]     a0 += 16      */
    esp.vld.128.ip              q1, a1, 16              /* q1 = b[0..15]     a1 += 16      */

    esp.vmulas.s8.xacc.ld.ip    q0, a0, 16, q0, q1      /* MAC blk 0; q0 = a[16..31]       */
    esp.vld.128.ip              q1, a1, 16              /* q1 = b[16..31]                  */
    esp.vmulas.s8.xacc.ld.ip    q0, a0, 16, q0, q1      /* MAC blk 1; q0 = a[32..47]       */
    esp.vld.128.ip              q1, a1, 16              /* q1 = b[32..47]                  */
    esp.vmulas.s8.xacc.ld.ip    q0, a0, 16, q0, q1      /* MAC blk 2; q0 = a[48..63]       */
    esp.vld.128.ip              q1, a1, 16              /* q1 = b[48..63]                  */
    esp.vmulas.s8.xacc.ld.ip    q0, a0, 16, q0, q1      /* MAC blk 3; q0 = a[64..79]       */
    esp.vld.128.ip              q1, a1, 16              /* q1 = b[64..79]                  */
    esp.vmulas.s8.xacc.ld.ip    q0, a0, 16, q0, q1      /* MAC blk 4; q0 = a[80..95]       */
    esp.vld.128.ip              q1, a1, 16              /* q1 = b[80..95]                  */
    esp.vmulas.s8.xacc.ld.ip    q0, a0, 16, q0, q1      /* MAC blk 5; q0 = a[96..111]      */
    esp.vld.128.ip              q1, a1, 16              /* q1 = b[96..111]                 */
    esp.vmulas.s8.xacc.ld.ip    q0, a0, 16, q0, q1      /* MAC blk 6; q0 = a[112..127]     */
    esp.vld.128.ip              q1, a1, 16              /* q1 = b[112..127]                */

    esp.vmulas.s8.xacc          q0, q1                  /* MAC blk 7, no further load      */

    esp.movx.r.xacc.l           a0                      /* a0 = XACC[31:0], no shift       */
    ret

    .size   pt_dot_s8_128, . - pt_dot_s8_128
