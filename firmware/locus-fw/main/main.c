/* LOCUS dev kit firmware: a Perception Tensor co-processor next to a Pi or Jetson. Targets: the
 * ESP32-P4 (Waveshare ESP32-P4-WIFI6) and the ESP32-S3 (ESP32-S3FH4R2 boards such as the Waveshare
 * ESP32-S3-Zero).
 *
 *   core 0  pt_comm    reads PT-ISA frames from the link; POSE and REFLEX_ARM are handled right here
 *   core 1  pt_engine  every memory operation (REMEMBER, RECALL, SLEEP, ...), one at a time
 *   GPIO ISR           hardware trigger -> e-stop line in microseconds if any rule is armed
 *   esp_timer (1 ms)   host watchdog: no POSE for WATCHDOG_MS while rules are armed -> e-stop
 *
 * The reflex path never waits behind memory work, and keeps working if the host's Linux hangs.
 *
 * The link is the console port, shared: the boot log (and the optional benchmark) print as text, the
 * last line is "LOCUS dev kit ready ... PT-ISA baud <n>", then logging is silenced and the port
 * carries PT-ISA frames only.
 *   ESP32-P4-WIFI6: the board's only USB-C port is a CH343 bridge on UART0 (GPIO37 TX, GPIO38 RX); the
 *     USB-Serial/JTAG pins reach the pin header only. UART0 then switches to CONFIG_LOCUS_UART_BAUD.
 *   ESP32-S3: the USB-C port is the chip's own USB Serial/JTAG. USB has no line rate, so nothing
 *     switches: the ready line names the console rate, 115200, and the host stays there. USB also
 *     has flow control, so while a flash write holds the USB interrupt off the host's packets wait.
 */
#include <string.h>
#include "driver/gpio.h"
#include "driver/uart.h"
#include "esp_heap_caps.h"
#include "esp_intr_alloc.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "esp_psram.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "pt_engine.h"
#include "pt_persist.h"
#include "pt_proto.h"
#include "pt_reflex.h"
#if CONFIG_LOCUS_PIE_DOT
#include "pt_dot_pie.h"
#endif
#if CONFIG_LOCUS_BENCH
#include "esp_cpu.h"
#include "bench.h"
#endif
#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
#include "driver/usb_serial_jtag.h"
#endif

/* Pins (main/Kconfig.projbuild).
 * Waveshare ESP32-P4-WIFI6, GPIO20/21/22: header-only nets (pins 35, 34, 32), clear of audio (9-13, 53),
 * C6 SDIO/wake/reset (14-19, 6, 54), SD (39-45), I2C (7, 8), strapping (34-38), JTAG (2-5) and USB
 * (24-27). GND is next to them on pin 33.
 * ESP32-S3, GPIO4/5/6: clear of USB (19, 20), the in-package flash and PSRAM (26-32), strapping
 * (0, 3, 45, 46), UART0 (43, 44) and the ESP32-S3-Zero's RGB LED (21).
 * Neither board has a pull resistor on the e-stop line, so it floats while the chip is in reset: a
 * real installation needs an external pull-up (high = stop). */
#define PIN_ESTOP_OUT   ((gpio_num_t)CONFIG_LOCUS_PIN_ESTOP_OUT)   /* high = stop; to the motor driver's e-stop input */
#define PIN_TRIGGER_IN  ((gpio_num_t)CONFIG_LOCUS_PIN_TRIGGER_IN)  /* rising edge = danger (bumper, ToF, event camera) */
#define PIN_BENCH_OUT   ((gpio_num_t)CONFIG_LOCUS_PIN_BENCH_OUT)   /* bench mode only: jumper to PIN_TRIGGER_IN */
#define WATCHDOG_MS     100
#define FRAME_IDLE_MS   50             /* the longest frame takes under 6 ms even at 921600 baud */
#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
#define LINK_NAME       "USB Serial/JTAG"
#define LINK_BAUD       115200         /* USB has no line rate; the host keeps its boot-log setting */
#define LINK_TX_WAIT_MS 200            /* nobody reading (port closed): drop the rest of the reply */
#else
#define PT_UART         UART_NUM_0
#define LINK_NAME       "UART0"
#define LINK_BAUD       CONFIG_LOCUS_UART_BAUD
#endif

/* CONFIG_LOCUS_CAPACITY records, or with 0 as many as fit (pick_capacity). 98,304 x 256 B = 24 MB
 * of records needs the P4's 32 MB PSRAM part (ESP32-P4NRW32X); on a 16 MB part use 40960. */
#define MEMTABLE        1024
#define JOB_QUEUE_DEPTH 4
#define PSRAM_SLACK     (32u * 1024u)  /* kept free when sizing: heap headers, alignment, small allocations */
static uint32_t s_capacity;

static const char *TAG = "locus";

typedef struct {
    uint8_t op;
    uint16_t seq;
    uint16_t len;
    uint8_t payload[PT_MAX_REQ];
} job_t;

static pt_engine_t *s_eng;
static pt_reflex_t s_reflex;
static pt_proto_t s_proto;
static portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
static SemaphoreHandle_t s_tx_lock;
static QueueHandle_t s_jobs;
static int64_t s_last_pose_us;          /* guarded by s_mux: a 64-bit store is two writes on rv32 */

/* heap_caps_malloc only guarantees 4-byte alignment. Records are 4 x 64 B lines and the query gate
 * reads line 0 only, so the record array must start on a cache-line boundary or every gate check
 * costs two PSRAM line fetches. */
static void *alloc_big(size_t n)  { return heap_caps_aligned_alloc(64, n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT); }
static pt_persist_t *s_persist;
static volatile bool s_rules_dirty;     /* set on the fast path, written to flash by the engine task */
static volatile uint32_t s_tick_gap_max_us;

static void *alloc_fast(size_t n) { return heap_caps_aligned_alloc(8, n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT); }
static uint64_t now_us(void)      { return (uint64_t)esp_timer_get_time(); }

static void reflex_lock(void)   { portENTER_CRITICAL(&s_mux); }
static void reflex_unlock(void) { portEXIT_CRITICAL(&s_mux); }
static void estop(int on)       { gpio_set_level(PIN_ESTOP_OUT, on ? 1 : 0); }
static void pose_seen(void)
{
    int64_t t = esp_timer_get_time();
    portENTER_CRITICAL(&s_mux);
    s_last_pose_us = t;
    portEXIT_CRITICAL(&s_mux);
}

/* Needs CONFIG_GPIO_CTRL_FUNC_IN_IRAM=y so gpio_set_level is safe here. */
static void IRAM_ATTR trigger_isr(void *arg)
{
    (void)arg;
    if (s_reflex.armed_count) {
        gpio_set_level(PIN_ESTOP_OUT, 1);
        s_reflex.estop = 1;
    }
#if CONFIG_LOCUS_BENCH
    g_bench_isr_cycles = esp_cpu_get_cycle_count();
    g_bench_isr_seen = 1;
#endif
}

#if CONFIG_LOCUS_BENCH
static TaskHandle_t s_bench_waiter;
static void bench_task(void *arg)
{
    (void)arg;
    locus_bench_run(s_eng, s_capacity);
    xTaskNotifyGive(s_bench_waiter);
    vTaskDelete(NULL);
}
#endif

/* Runs in interrupt context from IRAM (ESP_TIMER_ISR), so it keeps its own time while a flash
 * write or erase has both cores' tasks frozen. Nothing in here may touch flash or PSRAM. */
static void IRAM_ATTR watchdog_cb(void *arg)
{
    (void)arg;
    /* The silence window starts at the last POSE or at the moment a rule was first armed, whichever
     * is later. So the watchdog is live from arming on (a host that arms and then hangs is caught),
     * and arming long after the last POSE does not trip it at once. */
    static int64_t s_idle_us;                 /* last tick with nothing armed */
    int64_t now = esp_timer_get_time();
    if (!s_reflex.armed_count) {
        s_idle_us = now;
        return;
    }
    portENTER_CRITICAL(&s_mux);
    int64_t last = s_last_pose_us;
    portEXIT_CRITICAL(&s_mux);
    if (last < s_idle_us) last = s_idle_us;
    /* The interrupt only sees rising edges: catch a trigger line that was already high when the
     * rule was armed, or that is still high after CLEAR_ESTOP. */
    if (now - last > (int64_t)WATCHDOG_MS * 1000 || gpio_get_level(PIN_TRIGGER_IN)) {
        s_reflex.estop = 1;
        gpio_set_level(PIN_ESTOP_OUT, 1);     /* directly: estop() is not in IRAM */
    }
}

static TaskHandle_t s_engine_task;

/* Reflex rules changed (REFLEX_ARM on the fast path, or TAG on the engine task). The engine task
 * writes them to flash. From the fast path, wake it now instead of at its next 20 ms timeout, so
 * an idle engine starts the write right after the reply: a job with op 0 carries no request.
 * If jobs are already queued it is busy and syncs after each one anyway. The reply still comes
 * before the write; a host that needs the rule on flash sends PERSIST SYNC (pt_isa.h). */
static void rules_changed(void)
{
    s_rules_dirty = true;
    if (s_jobs && xTaskGetCurrentTaskHandle() != s_engine_task && uxQueueMessagesWaiting(s_jobs) == 0) {
        static const job_t wake = { 0 };
        xQueueSend(s_jobs, &wake, 0);
    }
}

/* A 1 ms timer dispatched from the esp_timer task: the longest gap between two ticks is how long
 * tasks were held up (by a flash operation, for instance). Reported through PERSIST status. */
static void stall_probe_cb(void *arg)
{
    (void)arg;
    static int64_t s_prev_us;
    int64_t now = esp_timer_get_time();
    if (s_prev_us && now - s_prev_us > (int64_t)s_tick_gap_max_us) s_tick_gap_max_us = (uint32_t)(now - s_prev_us);
    s_prev_us = now;
}

#if CONFIG_LOCUS_PERSIST
/* A sector erase freezes both cores for tens to hundreds of milliseconds: never while a stop
 * zone is armed. The journal then lives off sectors erased earlier. */
static int may_erase(void *ctx)
{
    (void)ctx;
    return s_reflex.armed_count == 0;
}
#endif

static uint32_t stall_us(void)
{
    uint32_t v = s_tick_gap_max_us;
    s_tick_gap_max_us = 0;
    return v;
}

#if CONFIG_LOCUS_PERSIST
/* The journal's storage: the raw ptjournal partition. */
static int jp_read(void *c, uint32_t off, void *buf, uint32_t n)        { return esp_partition_read(c, off, buf, n) != ESP_OK; }
static int jp_prog(void *c, uint32_t off, const void *buf, uint32_t n)  { return esp_partition_write(c, off, buf, n) != ESP_OK; }
static int jp_erase(void *c, uint32_t off)                              { return esp_partition_erase_range(c, off, PTJ_SECTOR) != ESP_OK; }
#endif

/* ---- the link: the console port, once the boot log is done ---- */

static void link_start(void)
{
#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
    usb_serial_jtag_driver_config_t c = { .tx_buffer_size = 16384, .rx_buffer_size = 8192 };
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&c));
#else
    ESP_ERROR_CHECK(uart_driver_install(PT_UART, 8192, 8192, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_wait_tx_done(PT_UART, pdMS_TO_TICKS(200)));
    ESP_ERROR_CHECK(uart_set_baudrate(PT_UART, LINK_BAUD));
    uart_flush_input(PT_UART);
#endif
}

/* Blocks up to `wait` for the first byte, then takes whatever else has already arrived (up to cap). */
static int link_read(uint8_t *buf, size_t cap, TickType_t wait)
{
#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
    return usb_serial_jtag_read_bytes(buf, cap, wait);
#else
    /* uart_read_bytes would otherwise wait for a full buffer or the timeout before returning a short frame */
    int n = uart_read_bytes(PT_UART, buf, 1, wait);
    if (n <= 0) return n;
    size_t more = 0;
    uart_get_buffered_data_len(PT_UART, &more);
    if (more > cap - 1) more = cap - 1;
    if (more) {
        int m = uart_read_bytes(PT_UART, buf + 1, more, 0);
        if (m > 0) n += m;
    }
    return n;
#endif
}

static void link_write(const uint8_t *buf, size_t n)
{
#if CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
    /* usb_serial_jtag_write_bytes is all or nothing and must fit the TX ring buffer: send in
     * chunks. If nobody reads (port closed) give up on the rest of the reply, don't block. */
    while (n) {
        size_t k = n < 4096 ? n : 4096;
        if (usb_serial_jtag_write_bytes(buf, k, pdMS_TO_TICKS(LINK_TX_WAIT_MS)) <= 0) return;
        buf += k;
        n -= k;
    }
#else
    uart_write_bytes(PT_UART, buf, n);
#endif
}

static void tx(const uint8_t *buf, size_t n)
{
    if (!n) return;
    xSemaphoreTake(s_tx_lock, portMAX_DELAY);
    link_write(buf, n);
    xSemaphoreGive(s_tx_lock);
}

static uint8_t s_fast_out[PT_FRAME_MAX];
static job_t s_job_in;

static void on_frame(void *user, uint8_t op, uint16_t seq, const uint8_t *payload, uint16_t len)
{
    (void)user;
    if (pt_op_is_fast_path(op)) {
        tx(s_fast_out, pt_proto_handle(&s_proto, op, seq, payload, len, s_fast_out, sizeof s_fast_out));
        return;
    }
    s_job_in.op = op;
    s_job_in.seq = seq;
    s_job_in.len = len;
    memcpy(s_job_in.payload, payload, len);
    if (xQueueSend(s_jobs, &s_job_in, 0) != pdTRUE) {
        s_fast_out[PT_HDR_BYTES] = PT_ERR_BUSY;
        tx(s_fast_out, pt_frame_finish(s_fast_out, (uint8_t)(op | PT_OP_REPLY), seq, 1));
    }
}

static void comm_task(void *arg)
{
    (void)arg;
    static uint8_t buf[512];
    for (;;) {
        int n = link_read(buf, sizeof buf, pdMS_TO_TICKS(FRAME_IDLE_MS));
        if (n <= 0) {                         /* line idle: a half-received frame is a broken frame */
            pt_proto_reset(&s_proto);
            continue;
        }
        pt_proto_feed(&s_proto, buf, (size_t)n, on_frame, NULL);
    }
}

static void engine_task(void *arg)
{
    (void)arg;
    static job_t job;
    static uint8_t out[PT_FRAME_MAX];
    for (;;) {
        if (xQueueReceive(s_jobs, &job, pdMS_TO_TICKS(20)) == pdTRUE) {
            if (job.op)                       /* op 0: a wake-up from rules_changed, no request */
                tx(out, pt_proto_handle(&s_proto, job.op, job.seq, job.payload, job.len, out, sizeof out));
        } else if (s_persist)
            pt_persist_poll(s_persist);       /* idle: retry what is owed, a little housekeeping */
        if (s_rules_dirty && s_persist) {     /* flash writes belong here, never on the fast path */
            s_rules_dirty = false;
            pt_persist_sync_rules(s_persist);
        }
    }
}

/* CONFIG_LOCUS_CAPACITY, or with 0 the most records, in steps of MEMTABLE, whose engine arrays fit
 * the free PSRAM after the journal's share (kept even in the bench build, which runs without a
 * journal, so both builds hold the same number of records). */
static uint32_t pick_capacity(const esp_partition_t *jpart)
{
    if (CONFIG_LOCUS_CAPACITY) return CONFIG_LOCUS_CAPACITY;
    size_t avail = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    size_t keep = PSRAM_SLACK + (jpart ? pt_persist_ram_bytes(jpart->size) : 0);
    uint32_t cap = 0;
    while (pt_engine_big_bytes(cap + MEMTABLE, MEMTABLE) + keep <= avail) cap += MEMTABLE;
    return cap;
}

void app_main(void)
{
    gpio_config_t out_cfg = {
        .pin_bit_mask = 1ULL << PIN_ESTOP_OUT,
        .mode = GPIO_MODE_OUTPUT,
    };
    ESP_ERROR_CHECK(gpio_config(&out_cfg));
    /* Stop first. A reset must never release a stop: the line stays high until memory is back and
     * it is known that no stop zone was armed before the reset. */
    gpio_set_level(PIN_ESTOP_OUT, 1);

    gpio_config_t in_cfg = {
        .pin_bit_mask = 1ULL << PIN_TRIGGER_IN,
        .mode = GPIO_MODE_INPUT,
        .pull_down_en = GPIO_PULLDOWN_ENABLE,
        .intr_type = GPIO_INTR_POSEDGE,
    };
    ESP_ERROR_CHECK(gpio_config(&in_cfg));
    ESP_ERROR_CHECK(gpio_install_isr_service(ESP_INTR_FLAG_IRAM));
    ESP_ERROR_CHECK(gpio_isr_handler_add(PIN_TRIGGER_IN, trigger_isr, NULL));

    const esp_partition_t *jpart = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "ptjournal");
    size_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    s_capacity = pick_capacity(jpart);
    ESP_LOGI(TAG, "PSRAM: %u MB, %u KB free; capacity %u records (%s)", (unsigned)(esp_psram_get_size() >> 20),
             (unsigned)(psram_free >> 10), (unsigned)s_capacity,
             CONFIG_LOCUS_CAPACITY ? "CONFIG_LOCUS_CAPACITY" : "sized to the free PSRAM");

    pt_config_t cfg = {
        .capacity = s_capacity,
        .memtable_cap = MEMTABLE,
        .device_id = 1,
        .auto_novelty = 1,
        .origin_mm = { -51200, -51200, -51200 },    /* 102 m cube centred on the start pose */
        .cell_mm = 25,
        .t_origin_ns = 0,
        .t_cell_ns = 60ull * 1000000000ull,
        .novelty_radius_mm = 300,
        .alloc_big = alloc_big,
        .alloc_fast = alloc_fast,
        .now_us = now_us,
    };
    s_eng = pt_engine_create(&cfg);
    if (!s_eng) {
        ESP_LOGE(TAG, "engine allocation failed: is PSRAM enabled, and is CONFIG_LOCUS_CAPACITY right for its size?");
        return;
    }
#if CONFIG_LOCUS_PIE_DOT
    int dot_bad = pt_dot_s8_128_selftest();
    if (dot_bad == 0) {
        pt_engine_set_dot(pt_dot_s8_128);
        ESP_LOGI(TAG, "PIE dot product: self-test passed, installed");
    } else {
        ESP_LOGE(TAG, "PIE dot product: self-test FAILED (%d mismatches), using the C loop", dot_bad);
    }
#endif
    pt_reflex_init(&s_reflex);
    pt_proto_hooks_t hooks = { reflex_lock, reflex_unlock, estop, pose_seen, rules_changed, stall_us };
    pt_proto_init(&s_proto, s_eng, &s_reflex, &hooks);
#if CONFIG_LOCUS_PERSIST
    if (jpart) {
        int64_t t_open = esp_timer_get_time();
        pt_store_t st = { (void *)jpart, jpart->size, jp_read, jp_prog, jp_erase };
        s_persist = pt_persist_open(&st, alloc_big, s_eng, &s_reflex, reflex_lock, reflex_unlock, may_erase, NULL);
        if (s_persist) {
            pt_persist_resp_t ps;
            pt_persist_status(s_persist, &ps);
            pt_proto_set_persist(&s_proto, s_persist);
            ESP_LOGI(TAG, "journal: %u slots in %u sectors, %u live; restored %u records and %u rules in %d ms "
                     "(%u repaired, %u damaged, %u errors)",
                     (unsigned)ps.slots_total, (unsigned)ps.sectors, (unsigned)ps.slots_live, (unsigned)ps.restored_records,
                     (unsigned)ps.restored_rules, (int)((esp_timer_get_time() - t_open) / 1000), (unsigned)ps.repaired,
                     (unsigned)ps.corrupt, (unsigned)ps.errors);
        } else {
            ESP_LOGE(TAG, "journal: could not be opened, running without persistence");
        }
    } else {
        ESP_LOGE(TAG, "journal: no ptjournal partition, running without persistence");
    }
#endif

    /* Stop zones that were armed before the reset are armed again: come up stopped, and stay
     * stopped until the host is back and sends CLEAR_ESTOP. Otherwise release the line now. */
    if (s_reflex.armed_count) {
        s_reflex.estop = 1;
        ESP_LOGW(TAG, "%u stop zone(s) restored: e-stop held until the host clears it", (unsigned)s_reflex.armed_count);
    } else {
        gpio_set_level(PIN_ESTOP_OUT, 0);
    }

    s_tx_lock = xSemaphoreCreateMutex();
    s_jobs = xQueueCreate(JOB_QUEUE_DEPTH, sizeof(job_t));

    const esp_timer_create_args_t wd = { .callback = watchdog_cb, .name = "pt_watchdog", .dispatch_method = ESP_TIMER_ISR };
    esp_timer_handle_t wd_timer;
    ESP_ERROR_CHECK(esp_timer_create(&wd, &wd_timer));
    ESP_ERROR_CHECK(esp_timer_start_periodic(wd_timer, 1000));
    const esp_timer_create_args_t probe = { .callback = stall_probe_cb, .name = "pt_stall" };
    esp_timer_handle_t probe_timer;
    ESP_ERROR_CHECK(esp_timer_create(&probe, &probe_timer));
    ESP_ERROR_CHECK(esp_timer_start_periodic(probe_timer, 1000));

#if CONFIG_LOCUS_BENCH
    /* Memory benchmark on core 1 with the engine task's stack size, then the reflex timing here on
     * core 0, where the GPIO interrupt is serviced. The benchmark's records stay in memory. */
    s_bench_waiter = xTaskGetCurrentTaskHandle();
    xTaskCreatePinnedToCore(bench_task, "pt_bench", 12288, NULL, 10, NULL, 1);
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    locus_bench_reflex(&s_reflex, PIN_BENCH_OUT, PIN_TRIGGER_IN, PIN_ESTOP_OUT);
#endif

    ESP_LOGI(TAG, "LOCUS dev kit ready: %u records x %u B, PT-ISA v%d over %s, PT-ISA baud %d",
             (unsigned)s_capacity, (unsigned)sizeof(pt_record_t), PT_PROTO_VERSION, LINK_NAME, LINK_BAUD);

    /* Hand the console port over to PT-ISA: let the host read the line above, silence the log, then
     * start the link (on UART0 that changes the baud rate). */
    vTaskDelay(pdMS_TO_TICKS(100));
    esp_log_level_set("*", ESP_LOG_NONE);
    link_start();

    xTaskCreatePinnedToCore(engine_task, "pt_engine", 12288, NULL, 10, &s_engine_task, 1);
    xTaskCreatePinnedToCore(comm_task, "pt_comm", 6144, NULL, 12, NULL, 0);
}
