idf_component_register(
    SRCS "rx_main.c"
    INCLUDE_DIRS "."
    PRIV_REQUIRES esp_wifi esp_timer nvs_flash driver esp_netif esp_event
)
