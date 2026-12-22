// ESP32-S3 firmware for the sensorimotor stroke rehabilitation glove
//
//   timer ISR 1 kHz -> emgTask -> dspTask (20 Hz decisions) -> controlTask (100 Hz) -> servo
//                         |                                        |
//                         +--------------> loop(): Wi-Fi + haptics <-+
//
//   - emgTask:     reads the EMG ADC pins (the ADC driver must not be called from an ISR).
//   - dspTask:     continuous 50 Hz notch + 20-450 Hz filter, 5 features/channel, calibration, LDA, debounce.
//   - controlTask: FSR, angle, E-STOP, bounded shared control, servo. Does not wait for any other task, so it
//                  still releases the hand when EMG stops. The chip resets if this task itself hangs.
//   - loop():      UDP telemetry/commands and DRV2605L haptics, lowest priority.
//
// BATTERY ONLY while worn. NEVER connect USB or wall power to the glove on a person.

#ifdef ARDUINO
#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include <esp_task_wdt.h>

#include <atomic>
#include <cstring>

#include "calibration.h"
#include "command.h"
#include "config.h"
#include "dsp_filters.h"
#include "emg_features.h"
#include "intent_classifier.h"
#include "lda_weights.h"
#include "secrets.h"  // not in git, see README: constexpr char kWifiPass[] = "...";
#include "sensors.h"
#include "shared_control.h"
#include "telemetry_logger.h"

using namespace rehab_glove;

static_assert(sizeof(kWifiPass) > 8, "WPA2 needs a password of at least 8 characters");

namespace {

struct IntentMsg {
    uint32_t timestamp_ms = 0;
    HandIntent intent = HandIntent::REST;
    float confidence = 0.0f;
    CoactivationMetrics emg{};
    PatientCalibrator::Status cal_status = PatientCalibrator::Status::IDLE;
    HandIntent cal_cue = HandIntent::REST;
};

TaskHandle_t g_emg_task = nullptr;
QueueHandle_t g_dsp_queue;        // EmgChunk
QueueHandle_t g_net_queue;        // EmgChunk
QueueHandle_t g_intent_mailbox;   // IntentMsg, latest only
QueueHandle_t g_telemetry_mailbox;// TelemetryFrame, latest only
QueueHandle_t g_command_queue;    // Command
std::atomic<bool> g_cal_request{false};

void IRAM_ATTR onEmgTimerIsr() {
    BaseType_t woken = pdFALSE;
    vTaskNotifyGiveFromISR(g_emg_task, &woken);
    portYIELD_FROM_ISR(woken);
}

void emgTask(void* /*pvParameters*/) {
    EmgChunk chunk{};
    uint32_t tick_ms = 0;
    int n = 0;
    for (;;) {
        tick_ms += ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        if (n == 0) {
            chunk.ts_ms = tick_ms;
        }
        for (int c = 0; c < kEmgNumChannels; ++c) {
            chunk.mv[n][c] = emgInputMv(static_cast<float>(analogReadMilliVolts(kEmgPins[c])));
        }
        if (++n == kEmgChunkSamples) {
            n = 0;
            xQueueSend(g_dsp_queue, &chunk, 0);
            xQueueSend(g_net_queue, &chunk, 0);
        }
    }
}

void dspTask(void* /*pvParameters*/) {
    // Filter state is never reset, same as in training
    static EmgFilterChain filters[kEmgNumChannels];
    static float window[kEmgNumChannels][kEmgWindowSamples] = {};
    static PatientCalibrator calibrator;
    LdaIntentClassifier classifier;
    IntentDebouncer debouncer(2);
    int new_samples = 0;

    for (;;) {
        EmgChunk chunk;
        xQueueReceive(g_dsp_queue, &chunk, portMAX_DELAY);
        for (int c = 0; c < kEmgNumChannels; ++c) {
            constexpr int kKeep = kEmgWindowSamples - kEmgChunkSamples;
            std::memmove(window[c], window[c] + kEmgChunkSamples, kKeep * sizeof(float));
            for (int i = 0; i < kEmgChunkSamples; ++i) {
                window[c][kKeep + i] = filters[c].processSample(chunk.mv[i][c]);
            }
        }
        new_samples += kEmgChunkSamples;
        if (new_samples < kEmgStepSamples) {
            continue;
        }
        new_samples = 0;

        float features[kNumFeatures];
        extractFeatureVector(window, features, kZcSscThresholdMv);

        if (g_cal_request.exchange(false)) {
            calibrator.start();
        }
        const bool was_collecting = calibrator.status() == PatientCalibrator::Status::COLLECTING;
        if (calibrator.addWindow(features) == PatientCalibrator::Status::DONE && was_collecting) {
            classifier.setPatientNormalization(calibrator.result().mean, calibrator.result().std_dev);
        }

        const PatientCalibration& cal = calibrator.result();
        const IntentPrediction pred = classifier.predict(features);
        IntentMsg msg;
        msg.timestamp_ms = millis();
        msg.intent = debouncer.update(confidentIntent(pred));
        msg.confidence = pred.confidence;
        msg.emg = computeCoactivation(
            features, cal.flex_rest_rms, cal.flex_peak_rms, cal.ext_rest_rms, cal.ext_peak_rms);
        msg.cal_status = calibrator.status();
        msg.cal_cue = calibrator.phase();
        xQueueOverwrite(g_intent_mailbox, &msg);
    }
}

void controlTask(void* /*pvParameters*/) {
    BoundedSharedController controller;
    esp_task_wdt_add(nullptr);
    TickType_t last_wake = xTaskGetTickCount();
    for (uint32_t tick = 0;; ++tick) {
        IntentMsg msg;  // Defaults (uncalibrated) until the DSP task publishes
        xQueuePeek(g_intent_mailbox, &msg, 0);
        const float angle_mv = static_cast<float>(analogReadMilliVolts(kPinAngleSensor));

        ControlInputs in{};
        in.timestamp_ms = millis();
        in.last_intent_update_ms = msg.timestamp_ms;
        in.intent = msg.intent;
        in.coactivation_ci = msg.emg.ci_falconer_winter;
        in.fsr_force_n = contactForceN(
            static_cast<float>(analogReadMilliVolts(kPinFsrThumb)),
            static_cast<float>(analogReadMilliVolts(kPinFsrIndex)));
        in.hand_angle_deg = handAngleDeg(angle_mv);
        in.angle_sensor_fault = angleSensorFault(angle_mv);
        in.kill_switch_triggered = digitalRead(kPinKillSwitch) == HIGH;

        const bool calibrated = msg.cal_status == PatientCalibrator::Status::DONE;
        Command cmd;
        while (xQueueReceive(g_command_queue, &cmd, 0) == pdTRUE) {
            if (cmd.type == CommandType::CAL) {
                g_cal_request = true;
            }
            applyCommand(cmd, controller, calibrated, in.kill_switch_triggered);
        }
        if (!calibrated) {
            controller.stop();
        }

        const ControlOutputs out = controller.step(in, 1.0f / static_cast<float>(kControlRateHz));
        ledcWrite(kPinServoExt, static_cast<uint32_t>(out.servo_us * (1 << 14) / 20000.0f));  // 14 bit, 20 ms
        esp_task_wdt_reset();

        if (tick % 5 == 0) {  // 20 Hz
            TelemetryFrame tf{};
            tf.timestamp_ms = in.timestamp_ms;
            tf.emg_flex_rms = msg.emg.flexor_rms;
            tf.emg_ext_rms = msg.emg.extensor_rms;
            tf.coactivation_idx = in.coactivation_ci;
            tf.fsr_force_n = in.fsr_force_n;
            tf.hand_angle_deg = in.hand_angle_deg;
            tf.ai_state = static_cast<uint8_t>(msg.intent);
            tf.ai_conf = msg.confidence;
            tf.f_max_n = out.f_max_effective_n;
            tf.f_target_n = out.f_target_n;
            tf.servo_us = out.servo_us;
            tf.vib_tactile = out.vib_tactile;
            tf.vib_prop = out.vib_prop;
            tf.fading_gain = out.fading_gain;
            tf.estop = out.estop_latched ? 1 : 0;
            tf.cal_status = static_cast<uint8_t>(msg.cal_status);
            tf.cal_cue = static_cast<uint8_t>(msg.cal_cue);
            xQueueOverwrite(g_telemetry_mailbox, &tf);
        }
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(1000 / kControlRateHz));
    }
}

// ---------------- DRV2605L haptic drivers (register map: TI datasheet SLOS854) ----------------
constexpr uint8_t kDrvAddress = 0x5A;
constexpr uint8_t kDrvStatus = 0x00, kDrvMode = 0x01, kDrvRtpInput = 0x02, kDrvGo = 0x0C;
constexpr uint8_t kDrvRatedVoltage = 0x16, kDrvClampVoltage = 0x17, kDrvFeedback = 0x1A;

void drvWrite(TwoWire& bus, uint8_t reg, uint8_t value) {
    bus.beginTransmission(kDrvAddress);
    bus.write(reg);
    bus.write(value);
    bus.endTransmission();
}

int drvRead(TwoWire& bus, uint8_t reg) {
    bus.beginTransmission(kDrvAddress);
    bus.write(reg);
    bus.endTransmission(false);
    return bus.requestFrom(kDrvAddress, static_cast<uint8_t>(1)) == 1 ? bus.read() : -1;
}

// Auto-calibrates to the mounted LRA, then switches to real-time amplitude mode
bool startHaptic(TwoWire& bus, int sda, int scl) {
    bus.begin(sda, scl, 400000);
    drvWrite(bus, kDrvMode, 0x07);          // out of standby, auto-calibration
    // PLACEHOLDERS (chip defaults): compute both from the LRA datasheet with the formulas in SLOS854
    drvWrite(bus, kDrvRatedVoltage, 0x3E);
    drvWrite(bus, kDrvClampVoltage, 0x8C);
    drvWrite(bus, kDrvFeedback, 0xB6);      // LRA instead of ERM, other bits at default
    drvWrite(bus, kDrvGo, 1);
    int go = 1;
    for (int waited_ms = 0; go == 1 && waited_ms < 1500; waited_ms += 10) {
        delay(10);
        go = drvRead(bus, kDrvGo);
    }
    const int status = drvRead(bus, kDrvStatus);
    drvWrite(bus, kDrvRtpInput, 0);
    drvWrite(bus, kDrvMode, 0x05);          // real-time playback
    return go == 0 && status >= 0 && (status & 0x08) == 0;  // bit 3: calibration failed
}

WiFiUDP g_udp;
IPAddress g_pc(192, 168, 4, 2);  // first Wi-Fi client; replaced by whoever sends a command

void sendPacket(const char* text, int len, size_t buf_size) {
    if (len <= 0 || static_cast<size_t>(len) >= buf_size || WiFi.softAPgetStationNum() == 0) {
        return;
    }
    g_udp.beginPacket(g_pc, kTelemetryUdpPort);
    g_udp.write(reinterpret_cast<const uint8_t*>(text), static_cast<size_t>(len));
    g_udp.endPacket();
}

}  // namespace

void setup() {
    Serial.begin(115200);
    pinMode(kPinKillSwitch, INPUT_PULLUP);
    ledcAttach(kPinServoExt, 50, 14);  // no pulses until controlTask writes the slack position

    // The first read of a pin sets up the shared ADC driver: do it here, before two tasks can race for it
    for (int pin : kEmgPins) {
        analogReadMilliVolts(pin);
    }
    for (int pin : {kPinFsrThumb, kPinFsrIndex, kPinAngleSensor}) {
        analogReadMilliVolts(pin);
    }

    g_dsp_queue = xQueueCreate(8, sizeof(EmgChunk));
    g_net_queue = xQueueCreate(16, sizeof(EmgChunk));
    g_intent_mailbox = xQueueCreate(1, sizeof(IntentMsg));
    g_telemetry_mailbox = xQueueCreate(1, sizeof(TelemetryFrame));
    g_command_queue = xQueueCreate(8, sizeof(Command));

    // Reset the chip if controlTask stops running: nothing else would release the servo
    const esp_task_wdt_config_t wdt = {.timeout_ms = 1000, .idle_core_mask = 0, .trigger_panic = true};
    ESP_ERROR_CHECK(esp_task_wdt_reconfigure(&wdt));

    xTaskCreatePinnedToCore(emgTask, "emg", 4096, nullptr, 5, &g_emg_task, 1);
    xTaskCreatePinnedToCore(controlTask, "control", 6144, nullptr, 4, nullptr, 1);
    xTaskCreatePinnedToCore(dspTask, "dsp", 8192, nullptr, 3, nullptr, 1);

    hw_timer_t* timer = timerBegin(1000000);  // 1 MHz tick
    timerAttachInterrupt(timer, &onEmgTimerIsr);
    timerAlarm(timer, 1000000 / kEmgSampleRateHz, true, 0);

    if (!startHaptic(Wire, kPinI2cTactileSda, kPinI2cTactileScl)) {
        Serial.println("Tactile DRV2605L: missing or LRA calibration failed");
    }
    if (!startHaptic(Wire1, kPinI2cPropSda, kPinI2cPropScl)) {
        Serial.println("Proprioceptive DRV2605L: missing or LRA calibration failed");
    }

    WiFi.softAP("REHAB_GLOVE_AP", kWifiPass);
    g_udp.begin(kCommandUdpPort);
}

void loop() {
    static char buf[1024];

    if (g_udp.parsePacket() > 0) {
        const int n = g_udp.read(buf, sizeof(buf) - 1);
        buf[n > 0 ? n : 0] = '\0';
        const Command cmd = parseCommand(buf);
        if (cmd.type != CommandType::NONE) {
            g_pc = g_udp.remoteIP();
            xQueueSend(g_command_queue, &cmd, 0);
        }
    }

    EmgChunk chunk;
    while (xQueueReceive(g_net_queue, &chunk, 0) == pdTRUE) {
        sendPacket(buf, formatEmgChunkJson(chunk, buf, sizeof(buf)), sizeof(buf));
    }

    TelemetryFrame tf;
    if (xQueueReceive(g_telemetry_mailbox, &tf, 0) == pdTRUE) {
        drvWrite(Wire, kDrvRtpInput, tf.vib_tactile);
        drvWrite(Wire1, kDrvRtpInput, tf.vib_prop);
        sendPacket(buf, formatTelemetryJson(tf, buf, sizeof(buf)), sizeof(buf));
    }
    delay(1);
}
#endif  // ARDUINO
