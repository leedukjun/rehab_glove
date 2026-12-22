#pragma once
// Bounded Shared Control for Sensorimotor Stroke Rehabilitation Glove.
//
// Core architectural guarantees:
//  1. Hard force ceiling: F_target <= F_max_user <= kForceMaxAbsHardLimitN (ALWAYS enforced).
//     F_target is a COMMAND turned into a servo position; the real force must be measured on the bench.
//  2. Hard extension angle ceiling: servo angle <= angle_max_user <= kAngleMaxAbsHardLimitDeg.
//  3. EMG-triggered Assist-as-Needed (AAN): assistance activates ONLY on confirmed Extension intent,
//     modulated by angle error and guarded against excessive flexor co-activation / spasticity.
//  4. Dual sensory feedback with Fading Feedback schedule:
//     - Tactile vibration proportional to fingertip/palm FSR force
//     - Proprioceptive vibration encoding hand opening angle / target error
//     - Fading gain gradually decreases across successful reps and re-engages if error increases.
//  5. Kill-switch, EMG watchdog, angle sensor fault or a non-finite input latch the E-STOP: the cable
//     goes slack and haptics stop. Digital servos may hold position without pulses, so the slack
//     position is commanded and the physical E-STOP must ALSO cut servo power.

#include <cstdint>
#include "config.h"
#include "intent_classifier.h"

namespace rehab_glove {

enum class ControllerState : uint8_t {
    IDLE_REST = 0,
    ACTIVE_GRASP_MONITOR = 1,
    ASSIST_EXTENSION = 2,
    FAULT_ESTOP = 3
};

struct BoundedControlConfig {
    float f_max_user_n = 8.0f;           // Patient/therapist comfort ceiling (N)
    float angle_target_ext_deg = 65.0f;  // Target hand opening angle for exercise (deg)
    float angle_max_user_deg = 75.0f;    // Therapist safe ROM ceiling (deg)
    float aan_kp_n_per_deg = 0.14f;      // Assist-as-needed proportional gain (N/deg)
    float aan_min_assist_n = 0.5f;       // Gentle assist floor when patient initiates extension
    float coactivation_guard_thr = 0.78f;// High CI -> damp assistance ramp to avoid fighting spasticity
    float fading_min_gain = 0.20f;       // Never fade below 20% floor unless therapist disables
    float fading_decay_per_success = 0.10f;
    float fading_recovery_on_error = 0.15f;
};

struct ControlInputs {
    uint32_t timestamp_ms = 0;
    uint32_t last_intent_update_ms = 0;  // When the EMG pipeline last produced a decision
    HandIntent intent = HandIntent::REST;// Debounced intent
    float coactivation_ci = 0.0f;        // [0, 1] Falconer-Winter CI
    float fsr_force_n = 0.0f;            // Measured fingertip/palm contact force (N)
    float hand_angle_deg = 0.0f;         // Measured hand opening angle (0=closed, 85=open)
    bool kill_switch_triggered = false;  // Physical E-STOP button state
    bool angle_sensor_fault = false;     // Broken wire or short on the angle sensor
};

struct ControlOutputs {
    ControllerState state = ControllerState::IDLE_REST;
    float f_max_effective_n = 0.0f;      // Clamped comfort ceiling actually in force
    float f_target_n = 0.0f;             // Commanded assistive force (GUARANTEED <= f_max_effective_n)
    float servo_angle_deg = 0.0f;        // Commanded servo position in hand degrees (0 = cable slack)
    float servo_us = kServoUsClosed;     // Same command as a servo pulse width
    uint8_t vib_tactile = 0;             // 0..127 tactile vibration (FSR)
    uint8_t vib_prop = 0;                // 0..127 proprioceptive vibration (angle)
    float fading_gain = 1.0f;            // Current fading feedback multiplier [fading_min_gain, 1.0]
    bool estop_latched = false;
};

class BoundedSharedController {
public:
    explicit BoundedSharedController(const BoundedControlConfig& cfg = BoundedControlConfig{});

    // Update user/therapist ceiling dynamically (strictly clamped to absolute hardware limits).
    // A non-finite value is ignored.
    void setUserForceCeiling(float f_max_user_n);
    void setUserAngleCeiling(float angle_max_user_deg);

    // Notify completion of a repetition to update Fading Feedback gain
    void recordRepetitionOutcome(bool success);

    // Latch the E-STOP state from software
    void stop() { estop_latched_ = true; }

    // Clear latched E-STOP ONLY when kill_switch is physically released
    bool resetEstop(bool kill_switch_triggered);

    // Execute one bounded control step
    ControlOutputs step(const ControlInputs& in, float dt_sec);

    float effectiveForceCeiling() const { return f_max_effective_n_; }
    float fadingGain() const { return fading_gain_; }
    bool isEstopLatched() const { return estop_latched_; }

private:
    BoundedControlConfig cfg_;
    float f_max_effective_n_;
    float angle_max_effective_deg_;
    float prev_f_target_n_;
    float fading_gain_;
    bool estop_latched_;
};

}  // namespace rehab_glove
