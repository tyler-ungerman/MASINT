#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "nvs_flash.h"
#include "driver/uart.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "protocol.h"

#define UART_PORT       UART_NUM_0
#define UART_BAUD       921600
#define CSI_QUEUE_LEN   32

typedef struct {
    uart_csi_header_t hdr;
    int8_t            buf[MAX_CSI_BYTES];
} csi_queue_item_t;

static QueueHandle_t s_csi_queue = NULL;
static uint8_t       s_tx_mac[ESP_NOW_ETH_ALEN] = {0};
static atomic_bool   s_tx_locked = false;
static atomic_uint   s_latest_seq = 0;
static uint8_t       s_channel = DEFAULT_CHANNEL;
static uint16_t      s_rate_hz = DEFAULT_RATE_HZ;

static void espnow_recv_cb(const esp_now_recv_info_t *recv_info, const uint8_t *data, int len) {
    if (len != sizeof(ota_packet_t)) return;
    const ota_packet_t *pkt = (const ota_packet_t *)data;
    if (pkt->magic != OTA_MAGIC || pkt->msg_type != MSG_TYPE_PING) return;

    // Auto-lock onto the first valid CSI1 transmitter MAC
    if (!atomic_load(&s_tx_locked)) {
        memcpy(s_tx_mac, recv_info->src_addr, ESP_NOW_ETH_ALEN);
        esp_now_peer_info_t peer = {
            .channel = 0,
            .ifidx   = WIFI_IF_STA,
            .encrypt = false,
        };
        memcpy(peer.peer_addr, s_tx_mac, ESP_NOW_ETH_ALEN);
        if (esp_now_add_peer(&peer) == ESP_OK) {
            atomic_store(&s_tx_locked, true);
        }
    }

    if (memcmp(recv_info->src_addr, s_tx_mac, ESP_NOW_ETH_ALEN) == 0) {
        atomic_store(&s_latest_seq, pkt->seq_num);
    }
}

static void wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info) {
    if (!info || !info->buf || info->len <= 0 || info->len > MAX_CSI_BYTES) return;
    if (!atomic_load(&s_tx_locked)) return;
    if (memcmp(info->mac, s_tx_mac, ESP_NOW_ETH_ALEN) != 0) return;

    csi_queue_item_t item;
    item.hdr.sync[0]         = UART_SYNC_0;
    item.hdr.sync[1]         = UART_SYNC_1;
    item.hdr.sync[2]         = UART_SYNC_0;
    item.hdr.sync[3]         = UART_SYNC_1;
    item.hdr.seq_num         = atomic_load(&s_latest_seq);
    item.hdr.rx_timestamp_us = esp_timer_get_time();
    item.hdr.rssi            = info->rx_ctrl.rssi;
    item.hdr.noise_floor     = info->rx_ctrl.noise_floor;
    item.hdr.channel         = info->rx_ctrl.channel;
    item.hdr.csi_len         = (uint16_t)info->len;

    memcpy(item.buf, info->buf, info->len);

    // Non-blocking push: drop frame rather than stalling the Wi-Fi task if host lags
    xQueueSend(s_csi_queue, &item, 0);
}

static void uart_tx_task(void *arg) {
    csi_queue_item_t item;
    while (1) {
        if (xQueueReceive(s_csi_queue, &item, portMAX_DELAY) == pdTRUE) {
            uint16_t crc = crc16_ccitt((const uint8_t *)&item.hdr.seq_num,
                                       sizeof(uart_csi_header_t) - 4);
            // Fold CSI payload into CRC
            uint8_t *payload = (uint8_t *)item.buf;
            for (uint16_t i = 0; i < item.hdr.csi_len; i++) {
                crc ^= (uint16_t)payload[i] << 8;
                for (uint8_t j = 0; j < 8; j++) {
                    crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : (crc << 1);
                }
            }

            uart_write_bytes(UART_PORT, (const char *)&item.hdr, sizeof(uart_csi_header_t));
            uart_write_bytes(UART_PORT, (const char *)item.buf, item.hdr.csi_len);
            uart_write_bytes(UART_PORT, (const char *)&crc, sizeof(crc));
        }
    }
}

static void uart_cmd_task(void *arg) {
    char line[64];
    int idx = 0;
    uint8_t ch_byte;

    while (1) {
        int len = uart_read_bytes(UART_PORT, &ch_byte, 1, pdMS_TO_TICKS(50));
        if (len <= 0) continue;

        if (ch_byte == '\n' || ch_byte == '\r') {
            if (idx == 0) continue;
            line[idx] = '\0';
            idx = 0;

            bool send_ctrl = false;
            if (strncmp(line, "RATE ", 5) == 0) {
                int hz = atoi(line + 5);
                if (hz >= 10 && hz <= 500) {
                    s_rate_hz = (uint16_t)hz;
                    send_ctrl = true;
                }
            } else if (strncmp(line, "CHAN ", 5) == 0) {
                int ch = atoi(line + 5);
                if (ch >= 1 && ch <= 13) {
                    // Command TX to switch first, then switch RX channel
                    s_channel = (uint8_t)ch;
                    send_ctrl = true;
                }
            }

            if (send_ctrl && atomic_load(&s_tx_locked)) {
                ota_packet_t ctrl = {
                    .magic           = OTA_MAGIC,
                    .msg_type        = MSG_TYPE_CTRL,
                    .seq_num         = 0,
                    .tx_timestamp_us = esp_timer_get_time(),
                    .ctrl_rate_hz    = s_rate_hz,
                    .ctrl_channel    = s_channel,
                };
                esp_now_send(s_tx_mac, (const uint8_t *)&ctrl, sizeof(ctrl));
                vTaskDelay(pdMS_TO_TICKS(20));
                esp_wifi_set_channel(s_channel, WIFI_SECOND_CHAN_NONE);
            }
        } else if (idx < (int)sizeof(line) - 1) {
            line[idx++] = (char)ch_byte;
        }
    }
}

void app_main(void) {
    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    uart_config_t uart_cfg = {
        .baud_rate  = UART_BAUD,
        .data_bits  = UART_DATA_8_BITS,
        .parity     = UART_PARITY_DISABLE,
        .stop_bits  = UART_STOP_BITS_1,
        .flow_ctrl  = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_ERROR_CHECK(uart_driver_install(UART_PORT, 1024, 4096, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(UART_PORT, &uart_cfg));

    s_csi_queue = xQueueCreate(CSI_QUEUE_LEN, sizeof(csi_queue_item_t));

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_protocol(WIFI_IF_STA, WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N));
    ESP_ERROR_CHECK(esp_wifi_start());

    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(s_channel, WIFI_SECOND_CHAN_NONE));

    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_recv_cb(espnow_recv_cb));

    wifi_csi_config_t csi_cfg = {
        .lltf_en           = true,
        .htltf_en          = true,
        .stbc_htltf2_en    = true,
        .ltf_merge_en      = true,
        .channel_filter_en = false,
        .manu_scale        = false,
        .shift             = false,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_rx_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));

    xTaskCreatePinnedToCore(uart_tx_task, "uart_tx", 4096, NULL, 10, NULL, 1);
    xTaskCreatePinnedToCore(uart_cmd_task, "uart_cmd", 3072, NULL, 5, NULL, 1);
}
