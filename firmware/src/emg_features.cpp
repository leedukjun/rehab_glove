#include "emg_features.h"

#include <algorithm>
#include <cmath>

namespace rehab_glove {

namespace {
constexpr float kLogEps = 1e-6f;
}  // namespace

ChannelTdFeatures extractChannelTdFeatures(
    const float* window,
    size_t len,
    float zc_ssc_threshold) {
    ChannelTdFeatures out{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (window == nullptr || len < 3) {
        return out;
    }

    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double sum_wl = 0.0;
    int zc_count = 0;
    int ssc_count = 0;

    for (size_t i = 0; i < len; ++i) {
        const double x = static_cast<double>(window[i]);
        sum_abs += std::fabs(x);
        sum_sq += x * x;

        if (i + 1 < len) {
            const double x_next = static_cast<double>(window[i + 1]);
            const double diff = x_next - x;
            sum_wl += std::fabs(diff);
            if ((x * x_next < 0.0) && (std::fabs(diff) > static_cast<double>(zc_ssc_threshold))) {
                ++zc_count;
            }
        }
        if (i >= 1 && i + 1 < len) {
            const double d_prev = static_cast<double>(window[i]) - static_cast<double>(window[i - 1]);
            const double d_next = static_cast<double>(window[i + 1]) - static_cast<double>(window[i]);
            if ((d_prev * d_next < 0.0) &&
                ((std::fabs(d_prev) > static_cast<double>(zc_ssc_threshold)) ||
                 (std::fabs(d_next) > static_cast<double>(zc_ssc_threshold)))) {
                ++ssc_count;
            }
        }
    }

    out.mav = static_cast<float>(sum_abs / static_cast<double>(len));
    out.rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(len)));
    out.wl = static_cast<float>(sum_wl);
    out.zc = static_cast<float>(zc_count);
    out.ssc = static_cast<float>(ssc_count);
    return out;
}

void extractFeatureVector(
    const float windows[kEmgNumChannels][kEmgWindowSamples],
    float* out_features,
    float zc_ssc_threshold) {
    for (int c = 0; c < kEmgNumChannels; ++c) {
        const ChannelTdFeatures f =
            extractChannelTdFeatures(windows[c], kEmgWindowSamples, zc_ssc_threshold);
        const int base = c * 5;
        out_features[base + 0] = std::log(f.mav + kLogEps);
        out_features[base + 1] = std::log(f.rms + kLogEps);
        out_features[base + 2] = std::log(f.wl + kLogEps);
        out_features[base + 3] = f.zc;
        out_features[base + 4] = f.ssc;
    }
}

CoactivationMetrics groupRms(const float* log_features) {
    CoactivationMetrics m{0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int kHalf = kEmgNumChannels / 2;  // first half flexors, second half extensors
    for (int c = 0; c < kHalf; ++c) {
        m.flexor_rms += (std::exp(log_features[c * 5 + 1]) - kLogEps) / kHalf;
        m.extensor_rms += (std::exp(log_features[(c + kHalf) * 5 + 1]) - kLogEps) / kHalf;
    }
    return m;
}

CoactivationMetrics computeCoactivation(
    const float* log_features,
    float flex_rest_rms,
    float flex_peak_rms,
    float ext_rest_rms,
    float ext_peak_rms) {
    CoactivationMetrics m = groupRms(log_features);

    constexpr float kEps = 1e-9f;
    m.raw_flex_ratio = m.flexor_rms / (m.flexor_rms + m.extensor_rms + kEps);

    const float denom_f = std::max(flex_peak_rms - flex_rest_rms, kEps);
    const float denom_e = std::max(ext_peak_rms - ext_rest_rms, kEps);
    const float a_flex = std::clamp((m.flexor_rms - flex_rest_rms) / denom_f, 0.0f, 1.5f);
    const float a_ext = std::clamp((m.extensor_rms - ext_rest_rms) / denom_e, 0.0f, 1.5f);

    m.ci_falconer_winter = (2.0f * std::min(a_flex, a_ext)) / (a_flex + a_ext + kEps);
    return m;
}

}  // namespace rehab_glove
