#pragma once
// Heap-free JSON packets sent to the PC: "telemetry" (control state) and "emg_chunk" (raw EMG).
// The PC tool tools/live_diagnostics.py turns them into CSV files.

#include <cstddef>
#include <cstdint>
#include "config.h"

namespace rehab_glove {

struct TelemetryFrame {
    uint32_t timestamp_ms;
    float emg_flex_rms;
    float emg_ext_rms;
    float coactivation_idx;
    float fsr_force_n;
    float hand_angle_deg;
    uint8_t ai_state;        // Debounced intent: 0=Rest, 1=Grasp, 2=Extension
    float ai_conf;           // Confidence of the latest raw prediction
    float f_max_n;
    float f_target_n;
    float servo_us;
    uint8_t vib_tactile;
    uint8_t vib_prop;
    float fading_gain;
    uint8_t estop;
    uint8_t cal_status;      // 0=none, 1=collecting, 2=done, 3=failed
    uint8_t cal_cue;         // While collecting: what the patient must do (same codes as ai_state)
};

struct EmgChunk {
    uint32_t ts_ms;          // Counts every 1 ms tick, so a jump on the PC side means lost samples
    float mv[kEmgChunkSamples][kEmgNumChannels];  // input-referred
};

// Both return the full length like snprintf: a value >= buf_size means the text was cut
int formatTelemetryJson(const TelemetryFrame& frame, char* buf, size_t buf_size);
int formatEmgChunkJson(const EmgChunk& chunk, char* buf, size_t buf_size);

}  // namespace rehab_glove
