#ifndef PT_CRC_H
#define PT_CRC_H

#include <stddef.h>
#include <stdint.h>

void     pt_crc_init(void);                          /* call once before use from multiple tasks */
uint32_t pt_crc32(const void *data, size_t n);       /* standard CRC-32 (same as zlib.crc32) */
uint16_t pt_crc16(const void *data, size_t n);       /* CRC-16/CCITT-FALSE */

#endif
