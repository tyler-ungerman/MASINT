#pragma once

#include <stdint.h>

#define OTA_MAGIC           0x43534931U  // "CSI1"
#define UART_SYNC_0         0xAA
#define UART_SYNC_1         0x55

#define MSG_TYPE_PING       0x01
#define MSG_TYPE_CTRL       0x02

#define DEFAULT_CHANNEL     6
#define DEFAULT_RATE_HZ     100
#define MAX_CSI_BYTES       512

// Over-the-air ESP-NOW payload (TX <-> RX)
typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint8_t  msg_type;
    uint32_t seq_num;
    int64_t  tx_timestamp_us;
    uint16_t ctrl_rate_hz;
    uint8_t  ctrl_channel;
} ota_packet_t;

// Serial frame header streamed from RX ESP32 -> Laptop
typedef struct __attribute__((packed)) {
    uint8_t  sync[4];          // 0xAA, 0x55, 0xAA, 0x55
    uint32_t seq_num;
    int64_t  rx_timestamp_us;
    int8_t   rssi;
    int8_t   noise_floor;
    uint8_t  channel;
    uint16_t csi_len;          // Number of int8_t I/Q bytes immediately following
} uart_csi_header_t;

static inline uint16_t crc16_ccitt(const uint8_t *data, uint16_t len) {
    uint16_t crc = 0xFFFF;
    for (uint16_t i = 0; i < len; i++) {
        crc ^= (uint16_t)data[i] << 8;
        for (uint8_t j = 0; j < 8; j++) {
            crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : (crc << 1);
        }
    }
    return crc;
}
