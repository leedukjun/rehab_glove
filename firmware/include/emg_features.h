#pragma once
// Real-time 5 time-domain sEMG feature extractor (MAV, RMS, WL, ZC, SSC) + Co-activation Index.
// Exact numerical parity with research/features.py.

#include <cstddef>
#include "config.h"

namespace rehab_glove {

struct ChannelTdFeatures {
    float mav;
    float rms;
    float wl;
    float zc;
    float ssc;
};

struct CoactivationMetrics {
    float flexor_rms;
    float extensor_rms;
    float raw_flex_ratio;     // RMS_flex / (RMS_flex + RMS_ext)
    float ci_falconer_winter; // 2*min(a_flex, a_ext) / (a_flex + a_ext)
};

// Extract raw TD features for a single channel window of length `len`.
ChannelTdFeatures extractChannelTdFeatures(
    const float* window,
    size_t len,
    float zc_ssc_threshold);

// Pack [ch0(MAV..SSC), ch1(MAV..SSC), ...] into the flat ML vector (length = kNumFeatures).
// MAV/RMS/WL are transformed via logf(v + 1e-6f).
void extractFeatureVector(
    const float windows[kEmgNumChannels][kEmgWindowSamples],
    float* out_features,
    float zc_ssc_threshold);

// Mean flexor and extensor RMS recovered from a log feature vector (the CI fields stay 0)
CoactivationMetrics groupRms(const float* log_features);

// Compute real-time flexor-extensor co-activation metrics from 4ch (0,1=flex; 2,3=ext)
// or 2ch (0=flex; 1=ext) features and calibrated baseline/peak references.
CoactivationMetrics computeCoactivation(
    const float* log_features,
    float flex_rest_rms,
    float flex_peak_rms,
    float ext_rest_rms,
    float ext_peak_rms);

}  // namespace rehab_glove
