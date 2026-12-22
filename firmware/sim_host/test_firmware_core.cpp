// Host-PC C++ verification suite for ESP32-S3 firmware core (compiles with g++ on Linux).
// Built once with GLOVE_EMG_CHANNELS=2 and once with 4 (see tests/test_firmware.py). Verifies filters,
// features, calibration, debounce, the safety rules of the shared controller, commands and JSON packets.
// Equality with the Python training code is checked by sim_host/parity.cpp + tests/test_firmware.py.

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>

#include "calibration.h"
#include "command.h"
#include "config.h"
#include "dsp_filters.h"
#include "emg_features.h"
#include "intent_classifier.h"
#include "lda_weights.h"
#include "sensors.h"
#include "shared_control.h"
#include "telemetry_logger.h"
#include "tiny_emg_1dcnn_4ch_model_data.h"

using namespace rehab_glove;

namespace {

constexpr double kPi = 3.14159265358979323846;

double measureRmsAfterTransient(EmgFilterChain& chain, double freq_hz, double dc_offset = 0.0) {
    chain.reset();
    const int n_total = 1500;  // 1.5 s at 1000 Hz
    const int skip = 500;
    double sum_sq = 0.0;
    int count = 0;
    for (int i = 0; i < n_total; ++i) {
        const float x = static_cast<float>(
            dc_offset + std::sin(2.0 * kPi * freq_hz * static_cast<double>(i) / 1000.0));
        const float y = chain.processSample(x);
        if (i >= skip) {
            sum_sq += static_cast<double>(y) * static_cast<double>(y);
            ++count;
        }
    }
    return std::sqrt(sum_sq / static_cast<double>(count));
}

void testDspFilters() {
    EmgFilterChain f;
    const double rms_dc = measureRmsAfterTransient(f, 0.5, 5.0);     // DC + 0.5 Hz drift
    const double rms_50 = measureRmsAfterTransient(f, 50.0, 0.0);    // 50 Hz mains interference
    const double rms_120 = measureRmsAfterTransient(f, 120.0, 0.0);  // In-band EMG (passband)
    const double rms_480 = measureRmsAfterTransient(f, 480.0, 0.0);  // Above 450 Hz cutoff

    std::printf(
        "[TEST DSP] RMS(DC/0.5Hz)=%.5f, RMS(50Hz)=%.5f, RMS(120Hz)=%.5f, RMS(480Hz)=%.5f\n",
        rms_dc, rms_50, rms_120, rms_480);

    // Expected unit-amplitude sine RMS = 0.7071
    assert(rms_dc < 0.01);
    assert(rms_50 < 0.02);                     // > 30 dB rejection at 50 Hz
    assert(rms_120 > 0.65 && rms_120 < 0.75);  // Clean passband unity gain
    assert(rms_480 < 0.25);                    // High-frequency roll-off above 450 Hz
}

void testFeaturesAndCoactivation() {
    float win[kEmgNumChannels][kEmgWindowSamples];
    for (int i = 0; i < kEmgWindowSamples; ++i) {
        const float s_flex = 0.05f * std::sin(2.0f * static_cast<float>(kPi) * 100.0f * i / 1000.0f);
        const float s_ext = 0.15f * std::sin(2.0f * static_cast<float>(kPi) * 150.0f * i / 1000.0f);
        for (int c = 0; c < kEmgNumChannels; ++c) {
            win[c][i] = c < kEmgNumChannels / 2 ? s_flex : s_ext;
        }
    }

    const ChannelTdFeatures f0 = extractChannelTdFeatures(win[0], kEmgWindowSamples, 0.0f);
    assert(std::fabs(f0.rms - (0.05f / std::sqrt(2.0f))) < 0.003f);
    assert(f0.zc >= 35.0f && f0.zc <= 45.0f);  // 100 Hz over 0.2 s -> ~40 zero crossings

    // The deadband must hide a signal smaller than itself
    assert(extractChannelTdFeatures(win[0], kEmgWindowSamples, 0.2f).zc == 0.0f);

    float feat_vec[kNumFeatures];
    extractFeatureVector(win, feat_vec, 0.0f);
    const CoactivationMetrics ci = computeCoactivation(feat_vec, 0.01f, 0.12f, 0.01f, 0.12f);
    assert(std::fabs(ci.flexor_rms - 0.05f / std::sqrt(2.0f)) < 0.003f);
    assert(std::fabs(ci.extensor_rms - 0.15f / std::sqrt(2.0f)) < 0.003f);
    assert(ci.ci_falconer_winter > 0.0f && ci.ci_falconer_winter < 0.50f);

    // Without a patient calibration the classifier must never ask for assistance
    LdaIntentClassifier clf;
    const IntentPrediction p = clf.predict(feat_vec);
    assert(p.intent == HandIntent::REST && p.confidence == 0.0f);

    std::printf("[TEST FEATURES] ch0_RMS=%.4f, ZC=%.0f, CI_FW=%.3f\n", f0.rms, f0.zc, ci.ci_falconer_winter);
}

void testDebounce() {
    using H = HandIntent;
    IntentDebouncer db(2);
    assert(db.update(H::EXTENSION) == H::REST);
    assert(db.update(H::EXTENSION) == H::EXTENSION);
    assert(db.update(H::GRASP) == H::EXTENSION);     // one odd window does not drop assistance
    assert(db.update(H::EXTENSION) == H::EXTENSION);
    assert(db.update(H::GRASP) == H::EXTENSION);
    assert(db.update(H::REST) == H::REST);           // two windows without EXTENSION always do
    assert(db.update(H::GRASP) == H::REST);
    assert(db.update(H::EXTENSION) == H::REST);      // entering needs the SAME intent twice

    assert(confidentIntent({H::EXTENSION, 0.54f, {}}) == H::REST);
    assert(confidentIntent({H::EXTENSION, 0.56f, {}}) == H::EXTENSION);
    std::printf("[TEST DEBOUNCE] OK\n");
}

// Feeds a full calibration where RMS is rest_mv at rest and active_mv in the muscle that contracts
PatientCalibrator::Status runCalibration(PatientCalibrator& cal, float rest_mv, float active_mv) {
    cal.start();
    for (int phase = 0; phase < kNumClasses; ++phase) {
        for (int w = 0; w < kCalSkipWindows + kCalWindows; ++w) {
            assert(cal.status() == PatientCalibrator::Status::COLLECTING);
            assert(static_cast<int>(cal.phase()) == phase);
            float feat[kNumFeatures] = {};
            for (int c = 0; c < kEmgNumChannels; ++c) {
                const bool flexor = c < kEmgNumChannels / 2;
                const bool active = (phase == 1 && flexor) || (phase == 2 && !flexor);
                // The skipped first second holds garbage that must not reach the statistics
                const float rms = w < kCalSkipWindows ? 50.0f : (active ? active_mv : rest_mv);
                feat[c * 5 + 1] = std::log(rms + 1e-6f);
            }
            cal.addWindow(feat);
        }
    }
    return cal.status();
}

void testCalibration() {
    static PatientCalibrator cal;
    assert(runCalibration(cal, 0.01f, 0.10f) == PatientCalibrator::Status::DONE);
    const PatientCalibration& r = cal.result();
    assert(std::fabs(r.flex_rest_rms - 0.01f) < 1e-4f && std::fabs(r.flex_peak_rms - 0.10f) < 1e-4f);
    assert(std::fabs(r.ext_rest_rms - 0.01f) < 1e-4f && std::fabs(r.ext_peak_rms - 0.10f) < 1e-4f);
    const float lo = std::log(0.01f);
    const float hi = std::log(0.10f);
    assert(std::fabs(r.mean[1] - (2.0f * lo + hi) / 3.0f) < 1e-3f);
    assert(std::fabs(r.std_dev[1] - (hi - lo) * std::sqrt(2.0f) / 3.0f) < 1e-3f);

    // Electrodes off or no contraction: must not be accepted
    assert(runCalibration(cal, 0.01f, 0.012f) == PatientCalibrator::Status::FAILED);
    std::printf("[TEST CALIBRATION] mean/std/rest/peak OK, weak signal rejected\n");
}

void testSensorConversion() {
    assert(std::fabs(emgInputMv(1500.0f)) < 1e-6f);
    assert(std::fabs(emgInputMv(1600.0f) - 0.1f) < 1e-5f);
    assert(angleSensorFault(0.0f) && angleSensorFault(3200.0f) && angleSensorFault(NAN));
    assert(!angleSensorFault(kAngleMvClosed) && !angleSensorFault(kAngleMvOpen));
    assert(std::fabs(handAngleDeg(kAngleMvOpen) - kAngleMaxAbsHardLimitDeg) < 1e-3f);
    // One overloaded finger must not be hidden by the other
    assert(std::fabs(contactForceN(0.0f, 3100.0f) - 12.0f) < 1e-3f);
    std::printf("[TEST SENSORS] OK\n");
}

void testBoundedSharedControlSafety() {
    BoundedControlConfig cfg;
    cfg.f_max_user_n = 6.0f;
    cfg.angle_target_ext_deg = 70.0f;
    cfg.angle_max_user_deg = 75.0f;
    BoundedSharedController ctrl(cfg);

    // 1) Attempting to set absurd user ceiling (50 N) must clamp to kForceMaxAbsHardLimitN (15 N)
    ctrl.setUserForceCeiling(50.0f);
    assert(std::fabs(ctrl.effectiveForceCeiling() - kForceMaxAbsHardLimitN) < 1e-5f);

    // Restore comfortable patient ceiling of 6.0 N
    ctrl.setUserForceCeiling(6.0f);
    assert(std::fabs(ctrl.effectiveForceCeiling() - 6.0f) < 1e-5f);

    // A bad packet must not change the ceiling
    ctrl.setUserForceCeiling(NAN);
    assert(std::fabs(ctrl.effectiveForceCeiling() - 6.0f) < 1e-5f);

    // 2) Stress test: sustained Extension intent with huge angle error for 3 seconds at 100 Hz
    constexpr float kDt = 0.01f;
    ControlInputs in{};
    in.intent = HandIntent::EXTENSION;
    in.coactivation_ci = 0.25f;
    in.fsr_force_n = 1.0f;
    in.hand_angle_deg = 0.0f;

    const auto run = [&](int steps) {
        ControlOutputs out{};
        for (int i = 0; i < steps; ++i) {
            in.timestamp_ms += 10;
            in.last_intent_update_ms = in.timestamp_ms;
            const float before = out.f_target_n;
            out = ctrl.step(in, kDt);
            // INVARIANTS: force ceiling, slow rise, angle ceiling
            assert(out.f_target_n <= ctrl.effectiveForceCeiling() + 1e-6f);
            assert(i == 0 || out.f_target_n - before <= kForceRateLimitNPerSec * kDt + 1e-5f);
            assert(out.servo_angle_deg <= 75.0f + 1e-4f);
            assert(out.servo_us >= kServoUsClosed && out.servo_us <= kServoUsOpen);
        }
        return out;
    };

    ControlOutputs last = run(1);
    assert(last.f_target_n <= kForceRateLimitNPerSec * kDt + 1e-5f);  // no jump on the first step
    last = run(300);
    assert(last.state == ControllerState::ASSIST_EXTENSION);
    assert(std::fabs(last.f_target_n - 6.0f) < 1e-4f);  // Saturated safely at F_max = 6.0 N
    // The servo leads the hand by exactly the angle that produces F_target
    assert(std::fabs(last.servo_angle_deg - 6.0f / kCableStiffnessNPerDeg) < 1e-3f);

    // 3) Every reason to let go must act within ONE step, and only Extension may pull
    const auto assertSlack = [&](const ControlOutputs& out) {
        assert(out.f_target_n == 0.0f && out.servo_angle_deg == 0.0f && out.servo_us == kServoUsClosed);
    };
    in.fsr_force_n = 6.0f;                 // contact force at the ceiling
    assertSlack(run(1));
    in.fsr_force_n = 1.0f;
    assert(run(100).f_target_n > 5.0f);
    in.intent = HandIntent::REST;
    assertSlack(run(1));
    in.intent = HandIntent::GRASP;
    last = run(100);
    assertSlack(last);
    assert(last.state == ControllerState::ACTIVE_GRASP_MONITOR);
    in.intent = HandIntent::EXTENSION;

    // Assist-as-Needed: no force near the target, and the servo never passes the therapist's angle ceiling
    in.hand_angle_deg = 69.0f;
    assert(run(100).f_target_n == 0.0f);
    in.hand_angle_deg = 84.0f;
    last = run(100);
    assert(last.f_target_n == 0.0f && last.servo_angle_deg <= 75.0f);
    ctrl.setUserAngleCeiling(30.0f);
    in.hand_angle_deg = 27.0f;
    assert(run(100).servo_angle_deg <= 30.0f);
    ctrl.setUserAngleCeiling(75.0f);

    // 4) Co-activation guard: high CI (0.98) reduces target assistance force
    in.hand_angle_deg = 40.0f;
    in.coactivation_ci = 0.20f;
    const float force_low_ci = run(100).f_target_n;
    in.coactivation_ci = 0.98f;
    const float force_high_ci = run(100).f_target_n;
    assert(force_high_ci > 0.0f && force_high_ci < force_low_ci);
    in.coactivation_ci = 0.20f;

    // 5) Fading feedback: decreases across successful reps and recovers on failure
    const float g0 = ctrl.fadingGain();
    ctrl.recordRepetitionOutcome(true);
    ctrl.recordRepetitionOutcome(true);
    const float g_faded = ctrl.fadingGain();
    assert(g_faded < g0);
    ctrl.recordRepetitionOutcome(false);
    assert(ctrl.fadingGain() > g_faded);

    // 6) Every fault latches the E-STOP, releases the cable and survives until an explicit reset
    const auto assertLatches = [&](const char* name, ControlInputs bad) {
        assert(ctrl.resetEstop(false));
        assert(run(100).f_target_n > 1.0f);
        if (bad.timestamp_ms == 0) {  // keep the clock unless the fault is about time
            bad.timestamp_ms = bad.last_intent_update_ms = in.timestamp_ms;
        }
        const ControlOutputs out = ctrl.step(bad, kDt);
        assertSlack(out);
        assert(out.state == ControllerState::FAULT_ESTOP && out.estop_latched);
        assert(out.vib_tactile == 0 && out.vib_prop == 0);
        assert(run(5).estop_latched);     // the fault is gone, the latch stays
        std::printf("[TEST E-STOP] %s OK\n", name);
    };
    ControlInputs bad = in;
    bad.timestamp_ms = 0;
    bad.kill_switch_triggered = true;
    assertLatches("kill switch", bad);
    assert(!ctrl.resetEstop(true));       // still pressed
    bad.kill_switch_triggered = false;
    bad.angle_sensor_fault = true;
    assertLatches("angle sensor", bad);
    bad.angle_sensor_fault = false;
    bad.hand_angle_deg = NAN;
    assertLatches("NaN angle", bad);
    bad.hand_angle_deg = 40.0f;
    bad.fsr_force_n = NAN;
    assertLatches("NaN force", bad);
    bad.fsr_force_n = 1.0f;
    bad.timestamp_ms = 100000;
    bad.last_intent_update_ms = 100000 - kIntentWatchdogTimeoutMs - 1;
    assertLatches("EMG watchdog", bad);

    // millis() wraps to 0 after 49 days: 20 ms of delay is not a fault, 300 ms is
    assert(ctrl.resetEstop(false));
    bad.timestamp_ms = 10;
    bad.last_intent_update_ms = 0xFFFFFFFFu - 9;
    assert(!ctrl.step(bad, kDt).estop_latched);
    bad.last_intent_update_ms = 0xFFFFFFFFu - 289;
    assert(ctrl.step(bad, kDt).estop_latched);

    std::printf(
        "[TEST SHARED CONTROL] F_max lock=6.0N OK, AAN drop OK, CI guard (%.2fN -> %.2fN) OK, "
        "Fading (%.2f -> %.2f) OK, E-STOP & Watchdog OK\n",
        force_low_ci, force_high_ci, g0, g_faded);
}

void testCommands() {
    assert(parseCommand("FMAX 6.5").type == CommandType::FMAX);
    assert(std::fabs(parseCommand("FMAX 6.5\n").value - 6.5f) < 1e-6f);
    assert(parseCommand("STOP").type == CommandType::STOP);
    for (const char* junk : {"", "FMAX", "FMAX nan", "FMAX inf", "FMAX 6 7", "STOP 1", "fmax 6", "RUNRUNRUNRUN", "{\"a\":1}"}) {
        assert(parseCommand(junk).type == CommandType::NONE);
    }

    BoundedSharedController ctrl;
    applyCommand(parseCommand("FMAX 99"), ctrl, false, false);
    assert(ctrl.effectiveForceCeiling() == kForceMaxAbsHardLimitN);
    applyCommand(parseCommand("CAL"), ctrl, true, false);
    assert(ctrl.isEstopLatched());
    applyCommand(parseCommand("RUN"), ctrl, false, false);  // not calibrated
    assert(ctrl.isEstopLatched());
    applyCommand(parseCommand("RUN"), ctrl, true, true);    // E-STOP still pressed
    assert(ctrl.isEstopLatched());
    applyCommand(parseCommand("RUN"), ctrl, true, false);
    assert(!ctrl.isEstopLatched());
    applyCommand(parseCommand("STOP"), ctrl, true, false);
    assert(ctrl.isEstopLatched());
    applyCommand(parseCommand("REP 1"), ctrl, true, false);
    assert(ctrl.fadingGain() < 1.0f);
    std::printf("[TEST COMMANDS] OK\n");
}

void testTelemetryFormatting() {
    // Largest values the firmware can produce must still fit the 1024-byte buffer of loop()
    char buf[1024];
    TelemetryFrame tf{};
    tf.timestamp_ms = 0xFFFFFFFFu;
    tf.f_target_n = 3.45f;
    tf.cal_status = 2;
    int n = formatTelemetryJson(tf, buf, sizeof(buf));
    assert(n == static_cast<int>(std::strlen(buf)) && n < static_cast<int>(sizeof(buf)));
    assert(std::strstr(buf, "\"type\":\"telemetry\"") && std::strstr(buf, "\"f_target_n\":3.45"));

    EmgChunk chunk{};
    chunk.ts_ms = 0xFFFFFFFFu;
    for (auto& sample : chunk.mv) {
        for (float& v : sample) {
            v = emgInputMv(0.0f);
        }
    }
    n = formatEmgChunkJson(chunk, buf, sizeof(buf));
    assert(n == static_cast<int>(std::strlen(buf)) && n < static_cast<int>(sizeof(buf)));
    assert(std::strstr(buf, "\"samples_uv\":[[-1500,-1500") && std::strcmp(buf + n - 3, "]]}") == 0);
    char small[40];
    assert(formatEmgChunkJson(chunk, small, sizeof(small)) == n);  // reports the full length when cut
    std::printf("[TEST TELEMETRY] emg_chunk = %d bytes OK\n", n);

    // Verify embedded TFLite Micro int8 C byte array compiles and is < 50 KB
    assert(g_tiny_emg_4ch_model_data_len > 1024);
    assert(g_tiny_emg_4ch_model_data_len < 50 * 1024);
    assert(kCnnInputLen == 200 && kCnnInputChannels == 4);
    std::printf(
        "[TEST TFLM HEADER] tiny_emg_1dcnn_4ch_model_data: %zu bytes (%.2f KB < 50 KB OK)\n",
        g_tiny_emg_4ch_model_data_len,
        static_cast<double>(g_tiny_emg_4ch_model_data_len) / 1024.0);
}

}  // namespace

int main() {
    testDspFilters();
    testFeaturesAndCoactivation();
    testDebounce();
    testCalibration();
    testSensorConversion();
    testBoundedSharedControlSafety();
    testCommands();
    testTelemetryFormatting();
    std::printf("ALL FIRMWARE CORE HOST TESTS PASSED.\n");
    return 0;
}
