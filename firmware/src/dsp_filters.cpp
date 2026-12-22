#include "dsp_filters.h"

namespace rehab_glove {

namespace {
// Exact coefficients generated from research.preprocess.design_emg_sos_filters(fs=1000 Hz):
//   Section 0: iirnotch(50 Hz, Q=30, fs=1000 Hz)
//   Sections 1..4: butter(4, [20, 450], btype='bandpass', fs=1000 Hz, output='sos')
constexpr float kSosCoeffs[kNumEmgFilterSections][5] = {
    {0.9947912377f, -1.8922053779f, 0.9947912377f, -1.8922053779f, 0.9895824753f},
    {0.5597939754f,  1.1195879507f, 0.5597939754f,  1.4727072982f, 0.5512194162f},
    {1.0000000000f, -2.0000000000f, 1.0000000000f, -1.7752257071f, 0.7898310129f},
    {1.0000000000f,  2.0000000000f, 1.0000000000f,  1.7030669044f, 0.7912205716f},
    {1.0000000000f, -2.0000000000f, 1.0000000000f, -1.8945661106f, 0.9097098295f},
};
}  // namespace

EmgFilterChain::EmgFilterChain() {
    for (size_t i = 0; i < kNumEmgFilterSections; ++i) {
        sections_[i].b0 = kSosCoeffs[i][0];
        sections_[i].b1 = kSosCoeffs[i][1];
        sections_[i].b2 = kSosCoeffs[i][2];
        sections_[i].a1 = kSosCoeffs[i][3];
        sections_[i].a2 = kSosCoeffs[i][4];
        sections_[i].reset();
    }
}

float EmgFilterChain::processSample(float raw_sample) {
    float x = raw_sample;
    for (size_t i = 0; i < kNumEmgFilterSections; ++i) {
        x = sections_[i].process(x);
    }
    return x;
}

void EmgFilterChain::reset() {
    for (size_t i = 0; i < kNumEmgFilterSections; ++i) {
        sections_[i].reset();
    }
}

}  // namespace rehab_glove
