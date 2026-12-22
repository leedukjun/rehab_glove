#pragma once
// Continuous-state IIR Biquad cascade (Direct Form II Transposed) for 1000 Hz sEMG.
// Exact 1:1 coefficients from scipy.signal (fs=1000 Hz):
//   - Section 0: 50 Hz IIR Notch (Q=30)
//   - Sections 1..4: Butterworth bandpass 20 - 450 Hz, butter(4) = 8th order overall
// Filter state persists continuously across windows (NEVER reset between windows/gestures).

#include <cstddef>

namespace rehab_glove {

struct BiquadSection {
    float b0, b1, b2;
    float a1, a2;  // normalized to a0 = 1.0
    float z1 = 0.0f;
    float z2 = 0.0f;

    inline float process(float x) {
        const float y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }

    inline void reset() {
        z1 = 0.0f;
        z2 = 0.0f;
    }
};

constexpr size_t kNumEmgFilterSections = 5;

class EmgFilterChain {
public:
    EmgFilterChain();

    // Process one raw sample at 1000 Hz -> filtered sample (bandpass 20-450 Hz + 50 Hz notch)
    float processSample(float raw_sample);

    // Call ONLY on system startup (NOT between sliding windows)
    void reset();

private:
    BiquadSection sections_[kNumEmgFilterSections];
};

}  // namespace rehab_glove
