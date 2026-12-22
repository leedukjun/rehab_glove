#include "telemetry_logger.h"

#include <cstdio>

namespace rehab_glove {

int formatTelemetryJson(const TelemetryFrame& f, char* buf, size_t buf_size) {
    return std::snprintf(
        buf,
        buf_size,
        "{\"type\":\"telemetry\",\"ts_ms\":%u,\"emg_flex_rms\":%.5f,\"emg_ext_rms\":%.5f,\"ci\":%.4f,"
        "\"fsr_n\":%.3f,\"angle_deg\":%.2f,\"ai_state\":%u,\"ai_conf\":%.3f,"
        "\"f_max_n\":%.2f,\"f_target_n\":%.2f,\"servo_us\":%.0f,"
        "\"vib_tactile\":%u,\"vib_prop\":%u,\"fading_gain\":%.3f,\"estop\":%u,"
        "\"cal_status\":%u,\"cal_cue\":%u}",
        static_cast<unsigned>(f.timestamp_ms),
        f.emg_flex_rms,
        f.emg_ext_rms,
        f.coactivation_idx,
        f.fsr_force_n,
        f.hand_angle_deg,
        static_cast<unsigned>(f.ai_state),
        f.ai_conf,
        f.f_max_n,
        f.f_target_n,
        f.servo_us,
        static_cast<unsigned>(f.vib_tactile),
        static_cast<unsigned>(f.vib_prop),
        f.fading_gain,
        static_cast<unsigned>(f.estop),
        static_cast<unsigned>(f.cal_status),
        static_cast<unsigned>(f.cal_cue));
}

int formatEmgChunkJson(const EmgChunk& chunk, char* buf, size_t buf_size) {
    size_t len = 0;
    const auto append = [&](const char* fmt, auto... args) {
        const bool room = len < buf_size;
        len += static_cast<size_t>(std::snprintf(room ? buf + len : nullptr, room ? buf_size - len : 0, fmt, args...));
    };
    append("{\"type\":\"emg_chunk\",\"fs_hz\":%u,\"ts_ms\":%u,\"samples_uv\":",
           static_cast<unsigned>(kEmgSampleRateHz), static_cast<unsigned>(chunk.ts_ms));
    for (int i = 0; i < kEmgChunkSamples; ++i) {
        for (int c = 0; c < kEmgNumChannels; ++c) {
            append("%s%.0f", c > 0 ? "," : (i > 0 ? "],[" : "[["), chunk.mv[i][c] * 1000.0f);
        }
    }
    append("%s", "]]}");
    return static_cast<int>(len);
}

}  // namespace rehab_glove
