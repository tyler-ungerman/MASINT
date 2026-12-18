#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "nvs_flash.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "protocol.h"

static const char *TAG = "CSI_TX";
static const uint8_t BROADCAST_MAC[ESP_NOW_ETH_ALEN] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

static esp_timer_handle_t s_tx_timer = NULL;
static uint32_t s_seq_num = 0;
static uint16_t s_rate_hz = DEFAULT_RATE_HZ;
static uint8_t  s_channel = DEFAULT_CHANNEL;

static void tx_timer_callback(void *arg) {
    ota_packet_t pkt = {
        .magic           = OTA_MAGIC,
        .msg_type        = MSG_TYPE_PING,
        .seq_num         = s_seq_num++,
        .tx_timestamp_us = esp_timer_get_time(),
        .ctrl_rate_hz    = s_rate_hz,
        .ctrl_channel    = s_channel,
    };
    esp_now_send(BROADCAST_MAC, (const uint8_t *)&pkt, sizeof(pkt));
}

static void espnow_recv_cb(const esp_now_recv_info_t *recv_info, const uint8_t *data, int len) {
    if (len != sizeof(ota_packet_t)) return;

    const ota_packet_t *pkt = (const ota_packet_t *)data;
    if (pkt->magic != OTA_MAGIC || pkt->msg_type != MSG_TYPE_CTRL) return;

    if (pkt->ctrl_rate_hz >= 10 && pkt->ctrl_rate_hz <= 500 && pkt->ctrl_rate_hz != s_rate_hz) {
        s_rate_hz = pkt->ctrl_rate_hz;
        uint64_t period_us = 1000000ULL / s_rate_hz;
        esp_timer_stop(s_tx_timer);
        esp_timer_start_periodic(s_tx_timer, period_us);
        ESP_LOGI(TAG, "Updated TX rate -> %u Hz (%llu us)", s_rate_hz, (unsigned long long)period_us);
    }

    if (pkt->ctrl_channel >= 1 && pkt->ctrl_channel <= 13 && pkt->ctrl_channel != s_channel) {
        s_channel = pkt->ctrl_channel;
        esp_wifi_set_channel(s_channel, WIFI_SECOND_CHAN_NONE);
        ESP_LOGI(TAG, "Updated TX channel -> %u", s_channel);
    }
}

void app_main(void) {
    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_protocol(WIFI_IF_STA, WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N));
    ESP_ERROR_CHECK(esp_wifi_start());

    // Lock channel, disable modem sleep, and max out TX power for stable Fresnel illumination
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(s_channel, WIFI_SECOND_CHAN_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_max_tx_power(80)); // 20 dBm

    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_recv_cb(espnow_recv_cb));

    esp_now_peer_info_t peer = {
        .channel = 0, // Follow current radio channel
        .ifidx   = WIFI_IF_STA,
        .encrypt = false,
    };
    memcpy(peer.peer_addr, BROADCAST_MAC, ESP_NOW_ETH_ALEN);
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));

    // Force HT20 MCS0 OFDM PHY rate so every ESP-NOW frame carries full HT-LTF subcarriers
    esp_now_rate_config_t rate_cfg = {
        .phymode = WIFI_PHY_MODE_HT20,
        .rate    = WIFI_PHY_RATE_MCS0_LGI,
        .ersu    = false,
        .dcm     = false,
    };
    ESP_ERROR_CHECK(esp_now_set_peer_rate_config(BROADCAST_MAC, &rate_cfg));

    const esp_timer_create_args_t timer_args = {
        .callback        = &tx_timer_callback,
        .dispatch_method = ESP_TIMER_TASK,
        .name            = "csi_tx_timer",
    };
    ESP_ERROR_CHECK(esp_timer_create(&timer_args, &s_tx_timer));
    ESP_ERROR_CHECK(esp_timer_start_periodic(s_tx_timer, 1000000ULL / s_rate_hz));

    uint8_t mac[6];
    esp_wifi_get_mac(WIFI_IF_STA, mac);
    ESP_LOGI(TAG, "TX Active | MAC: %02X:%02X:%02X:%02X:%02X:%02X | Ch: %u | Rate: %u Hz",
             mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], s_channel, s_rate_hz);
}
