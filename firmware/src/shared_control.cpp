#include "shared_control.h"

#include <algorithm>
#include <cmath>

namespace rehab_glove {

namespace {
// 127 = full scale of the DRV2605L signed real-time input
inline uint8_t normToVib(float v) {
    return static_cast<uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 127.0f));
}
}  // namespace

BoundedSharedController::BoundedSharedController(const BoundedControlConfig& cfg)
    : cfg_(cfg),
      f_max_effective_n_(kForceMinSafeN),
      angle_max_effective_deg_(kAngleMaxAbsHardLimitDeg),
      prev_f_target_n_(0.0f),
      fading_gain_(1.0f),
      estop_latched_(false) {
    setUserForceCeiling(cfg.f_max_user_n);
    setUserAngleCeiling(cfg.angle_max_user_deg);
}

void BoundedSharedController::setUserForceCeiling(float f_max_user_n) {
    if (!std::isfinite(f_max_user_n)) {
        return;
    }
    // Hard clamp user/therapist setting within safe physical envelope
    f_max_effective_n_ = std::clamp(f_max_user_n, kForceMinSafeN, kForceMaxAbsHardLimitN);
    cfg_.f_max_user_n = f_max_effective_n_;
}

void BoundedSharedController::setUserAngleCeiling(float angle_max_user_deg) {
    if (!std::isfinite(angle_max_user_deg)) {
        return;
    }
    angle_max_effective_deg_ =
        std::clamp(angle_max_user_deg, kAngleMinDeg + 10.0f, kAngleMaxAbsHardLimitDeg);
    cfg_.angle_max_user_deg = angle_max_effective_deg_;
}

void BoundedSharedController::recordRepetitionOutcome(bool success) {
    if (success) {
        fading_gain_ = std::max(
            cfg_.fading_min_gain,
            fading_gain_ - cfg_.fading_decay_per_success);
    } else {
        fading_gain_ = std::min(1.0f, fading_gain_ + cfg_.fading_recovery_on_error);
    }
}

bool BoundedSharedController::resetEstop(bool kill_switch_triggered) {
    if (kill_switch_triggered) {
        return false;  // Cannot clear E-STOP while physical switch is still pressed
    }
    estop_latched_ = false;
    prev_f_target_n_ = 0.0f;
    return true;
}

ControlOutputs BoundedSharedController::step(const ControlInputs& in, float dt_sec) {
    ControlOutputs out{};
    out.f_max_effective_n = f_max_effective_n_;
    out.fading_gain = fading_gain_;

    // 1. Hardware E-STOP, EMG watchdog & bad input check (highest priority)
    // Signed difference: stays correct when millis() wraps after 49 days
    const bool watchdog_expired =
        static_cast<int32_t>(in.timestamp_ms - in.last_intent_update_ms) >
        static_cast<int32_t>(kIntentWatchdogTimeoutMs);
    const bool bad_input = in.angle_sensor_fault || !std::isfinite(in.hand_angle_deg) ||
                           !std::isfinite(in.fsr_force_n) || !std::isfinite(in.coactivation_ci) ||
                           !std::isfinite(dt_sec);

    if (in.kill_switch_triggered || watchdog_expired || bad_input || estop_latched_) {
        estop_latched_ = true;
        prev_f_target_n_ = 0.0f;
        out.state = ControllerState::FAULT_ESTOP;  // other outputs keep their safe defaults
        out.estop_latched = true;
        return out;
    }

    const float safe_dt = std::clamp(dt_sec, 0.001f, 0.5f);
    float desired_f_target = 0.0f;
    bool follow_hand = false;  // false = leave the cable fully slack

    // 2. State machine: EMG-triggered Assist-as-Needed (priority on finger Extension)
    if (in.intent == HandIntent::EXTENSION) {
        out.state = ControllerState::ASSIST_EXTENSION;
        const float target_angle =
            std::min(cfg_.angle_target_ext_deg, angle_max_effective_deg_);
        const float angle_err_deg = std::max(0.0f, target_angle - in.hand_angle_deg);

        // Assist-as-Needed: scales smoothly with remaining angle error; shrinks as patient opens hand
        float aan_force = (angle_err_deg > 2.0f)
                              ? (cfg_.aan_min_assist_n + cfg_.aan_kp_n_per_deg * angle_err_deg)
                              : 0.0f;

        // Co-activation / spasticity guard: if abnormal flexor co-contraction is high, reduce assist
        // to avoid pulling forcefully against a spastic flexor reflex
        if (in.coactivation_ci > cfg_.coactivation_guard_thr) {
            const float excess = std::clamp(
                (in.coactivation_ci - cfg_.coactivation_guard_thr) /
                    std::max(1.0f - cfg_.coactivation_guard_thr, 0.05f),
                0.0f,
                1.0f);
            aan_force *= (1.0f - 0.5f * excess);
        }

        // If external FSR contact/resistance force already approaches user ceiling, back off immediately
        follow_hand = in.fsr_force_n < f_max_effective_n_;
        desired_f_target = follow_hand ? aan_force : 0.0f;
    } else if (in.intent == HandIntent::GRASP) {
        // Grasp is patient-driven (stroke patients typically already have flexor tone);
        // actuator stays passive (F_target = 0) while dual sensory feedback guides grip force.
        out.state = ControllerState::ACTIVE_GRASP_MONITOR;
    } else {
        out.state = ControllerState::IDLE_REST;
    }

    // 3. Ramp the force up slowly (anti-spasticity), but let go at once
    float ramped_f = std::min(desired_f_target, prev_f_target_n_ + kForceRateLimitNPerSec * safe_dt);

    // 4. HARD SAFETY BARRIER (NON-NEGOTIABLE): F_target <= F_max_effective <= kForceMaxAbsHardLimitN
    ramped_f = std::clamp(ramped_f, 0.0f, std::min(f_max_effective_n_, kForceMaxAbsHardLimitN));

    prev_f_target_n_ = ramped_f;
    out.f_target_n = ramped_f;
    if (follow_hand) {
        out.servo_angle_deg = std::clamp(
            in.hand_angle_deg + ramped_f / kCableStiffnessNPerDeg, kAngleMinDeg, angle_max_effective_deg_);
    }
    out.servo_us = kServoUsClosed + (kServoUsOpen - kServoUsClosed) * out.servo_angle_deg / kAngleMaxAbsHardLimitDeg;

    // 5. Dual Sensory Feedback with Fading Feedback Schedule
    // 5a) Tactile actuator (FSR contact force normalized to user ceiling, scaled by fading_gain)
    const float tactile_norm =
        std::clamp(in.fsr_force_n / std::max(f_max_effective_n_, 0.5f), 0.0f, 1.0f);
    out.vib_tactile = normToVib(tactile_norm * fading_gain_);

    // 5b) Proprioceptive actuator (opening progress / distance from target angle during active tasks)
    float prop_norm = 0.0f;
    if (out.state == ControllerState::ASSIST_EXTENSION ||
        out.state == ControllerState::ACTIVE_GRASP_MONITOR) {
        const float target_a = std::min(cfg_.angle_target_ext_deg, angle_max_effective_deg_);
        const float err_norm =
            std::clamp(std::fabs(target_a - in.hand_angle_deg) / std::max(target_a, 10.0f), 0.0f, 1.0f);
        // Stronger cue when farther from target, fades cleanly as error shrinks and across successful reps
        prop_norm = err_norm * fading_gain_;
    }
    out.vib_prop = normToVib(prop_norm);
    return out;
}

}  // namespace rehab_glove
