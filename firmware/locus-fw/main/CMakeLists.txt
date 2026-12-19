set(srcs "main.c")
if(CONFIG_LOCUS_PIE_DOT)
    list(APPEND srcs "pt_dot_pie.S" "pt_dot_pie.c")
endif()
if(CONFIG_LOCUS_BENCH)
    list(APPEND srcs "bench.c")
endif()
idf_component_register(SRCS ${srcs}
                       INCLUDE_DIRS "."
                       REQUIRES pt_core esp_driver_gpio esp_driver_uart esp_driver_usb_serial_jtag esp_timer
                                esp_psram esp_partition)
