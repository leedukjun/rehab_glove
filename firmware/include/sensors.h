#pragma once
// Raw millivolts -> physical units. Pure functions so they can be tested on a PC.

#include <algorithm>
#include "config.h"

namespace rehab_glove {

// Input-referred mV, the unit of the PhysioMio training data
inline float emgInputMv(float adc_mv) { return (adc_mv - kEmgOffsetMv) / kEmgGain; }

inline bool angleSensorFault(float adc_mv) {
    return !(adc_mv >= kAngleMvValidMin && adc_mv <= kAngleMvValidMax);
}

// Not clamped: the controller must be able to see an angle beyond its limit
inline float handAngleDeg(float adc_mv) {
    return (adc_mv - kAngleMvClosed) / (kAngleMvOpen - kAngleMvClosed) * kAngleMaxAbsHardLimitDeg;
}

// Highest finger, not the mean: one overloaded finger must be enough to back off.
// shortcut: an unplugged FSR reads 0 N like "no contact", add a series check if FSRs prove unreliable
inline float contactForceN(float thumb_mv, float index_mv) {
    return std::max(thumb_mv, index_mv) * kFsrNewtonPerMv;
}

}  // namespace rehab_glove
