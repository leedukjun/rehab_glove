#pragma once
// Hardware & control configuration for the ESP32-S3 sensorimotor rehab glove (R&D batch 1).
// Safety note: battery-powered ONLY when worn on a human (NO wall charger / NO laptop USB!).

#include <cstdint>

// 2 = one flexor + one extensor SEN0240 (batch 1). 4 = two of each.
#ifndef GLOVE_EMG_CHANNELS
#define GLOVE_EMG_CHANNELS 2
#endif

namespace rehab_glove {

// ---------------- Sampling & Windowing ----------------
constexpr uint32_t kEmgSampleRateHz = 1000;
constexpr uint32_t kControlRateHz = 100;         // FSR, angle, E-STOP and servo update (10 ms)

constexpr int kEmgNumChannels = GLOVE_EMG_CHANNELS;
constexpr int kNumFeatures = kEmgNumChannels * 5;
constexpr int kEmgWindowSamples = 200;           // 200 ms @ 1000 Hz
constexpr int kEmgStepSamples = 50;              // 50 ms hop -> 20 intent decisions per second
constexpr int kEmgChunkSamples = 25;             // samples per queue item and per UDP packet
constexpr int kNumClasses = 3;                   // 0=Rest, 1=Grasp, 2=Extension
constexpr float kMinIntentConfidence = 0.55f;    // below this the prediction counts as Rest
static_assert(kEmgStepSamples % kEmgChunkSamples == 0, "hop must be a whole number of chunks");

// ---------------- GPIO Pin Map (ESP32-S3 DevKitC-1, ADC1 only to avoid Wi-Fi conflict) ----------------
#if GLOVE_EMG_CHANNELS == 4
constexpr int kEmgPins[kEmgNumChannels] = {1, 2, 3, 4};  // flexor, flexor, extensor, extensor
#else
constexpr int kEmgPins[kEmgNumChannels] = {1, 2};        // flexor (FDS/FCR), extensor (EDC)
#endif
constexpr int kPinFsrThumb    = 5;
constexpr int kPinFsrIndex    = 6;
constexpr int kPinAngleSensor = 7;               // Pot wiper + external 100k pull-down, so an open wire reads 0 mV

// DRV2605L has a fixed I2C address (0x5A): one driver per bus
constexpr int kPinI2cTactileSda = 8;
constexpr int kPinI2cTactileScl = 9;
constexpr int kPinI2cPropSda    = 13;
constexpr int kPinI2cPropScl    = 14;

constexpr int kPinServoExt    = 12;
constexpr int kPinKillSwitch  = 15;              // NC contact to GND, internal pull-up: pressed OR broken wire = HIGH

// ---------------- Sensor conversion (PLACEHOLDERS: replace with bench calibration) ----------------
constexpr float kEmgOffsetMv = 1500.0f;          // SEN0240 output is centred on 1.5 V
constexpr float kEmgGain = 1000.0f;              // SEN0240 amplification

constexpr float kAngleMvClosed = 400.0f;         // Sensor output at 0 deg (hand closed)
constexpr float kAngleMvOpen = 2800.0f;          // Sensor output at 85 deg (hand open)
constexpr float kAngleMvValidMin = 150.0f;       // Outside this range = broken wire or short -> E-STOP
constexpr float kAngleMvValidMax = 3000.0f;

constexpr float kFsrNewtonPerMv = 12.0f / 3100.0f;

// The servo is a POSITION actuator: assistive force = cable stiffness * (servo angle - hand angle).
// Set this at or above the measured stiffness: too high only gives less force than commanded.
constexpr float kCableStiffnessNPerDeg = 1.0f;
constexpr float kServoUsClosed = 1000.0f;        // Pulse that leaves the cable slack at 0 deg
constexpr float kServoUsOpen = 2000.0f;          // Pulse for 85 deg

// ---------------- Hard Safety Bounds (NON-NEGOTIABLE) ----------------
constexpr float kForceMinSafeN = 0.5f;           // Minimum selectable F_max (Newtons)
constexpr float kForceMaxAbsHardLimitN = 15.0f;  // Absolute firmware ceiling regardless of UI input
constexpr float kAngleMinDeg = 0.0f;             // Closed hand reference (0 deg)
constexpr float kAngleMaxAbsHardLimitDeg = 85.0f;// Physiological dorsal extension cap (must match mechanical stop!)
constexpr float kForceRateLimitNPerSec = 10.0f;  // Rise only; release is always immediate
constexpr uint32_t kIntentWatchdogTimeoutMs = 250;

// ---------------- Wi-Fi (the glove is the access point, 192.168.4.1) ----------------
constexpr uint16_t kTelemetryUdpPort = 5055;     // glove -> PC
constexpr uint16_t kCommandUdpPort = 5056;       // PC -> glove

}  // namespace rehab_glove
