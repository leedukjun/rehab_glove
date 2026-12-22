#include "calibration.h"

#include <algorithm>
#include <cmath>
#include "emg_features.h"

namespace rehab_glove {

namespace {
// Linear interpolation, same as numpy.percentile. Sorts v in place.
float percentile(float* v, int n, float q) {
    std::sort(v, v + n);
    const float pos = q / 100.0f * static_cast<float>(n - 1);
    const int lo = static_cast<int>(pos);
    const int hi = std::min(lo + 1, n - 1);
    return v[lo] + (pos - static_cast<float>(lo)) * (v[hi] - v[lo]);
}
}  // namespace

void PatientCalibrator::start() {
    status_ = Status::COLLECTING;
    phase_ = 0;
    count_ = 0;
}

PatientCalibrator::Status PatientCalibrator::addWindow(const float* log_features) {
    if (status_ != Status::COLLECTING) {
        return status_;
    }
    if (count_ >= kCalSkipWindows) {
        float* dst = features_[phase_ * kCalWindows + count_ - kCalSkipWindows];
        std::copy(log_features, log_features + kNumFeatures, dst);
    }
    if (++count_ == kCalSkipWindows + kCalWindows) {
        count_ = 0;
        if (++phase_ == kNumClasses) {
            phase_ = 0;
            status_ = finish();
        }
    }
    return status_;
}

PatientCalibrator::Status PatientCalibrator::finish() {
    constexpr int kTotal = kNumClasses * kCalWindows;
    for (int f = 0; f < kNumFeatures; ++f) {
        double sum = 0.0;
        double sum_sq = 0.0;
        for (const auto& w : features_) {
            sum += w[f];
        }
        const double mean = sum / kTotal;
        for (const auto& w : features_) {
            sum_sq += (w[f] - mean) * (w[f] - mean);
        }
        result_.mean[f] = static_cast<float>(mean);
        result_.std_dev[f] = static_cast<float>(std::sqrt(sum_sq / kTotal));
    }

    static float flex[kTotal];
    static float ext[kTotal];
    for (int w = 0; w < kTotal; ++w) {
        const CoactivationMetrics rms = groupRms(features_[w]);
        flex[w] = rms.flexor_rms;
        ext[w] = rms.extensor_rms;
    }
    result_.flex_rest_rms = percentile(flex, kCalWindows, 50.0f);
    result_.ext_rest_rms = percentile(ext, kCalWindows, 50.0f);
    result_.flex_peak_rms = percentile(flex + kCalWindows, kTotal - kCalWindows, 95.0f);
    result_.ext_peak_rms = percentile(ext + kCalWindows, kTotal - kCalWindows, 95.0f);

    const bool ok = result_.flex_peak_rms > kCalMinActiveToRest * result_.flex_rest_rms &&
                    result_.ext_peak_rms > kCalMinActiveToRest * result_.ext_rest_rms;
    return ok ? Status::DONE : Status::FAILED;
}

}  // namespace rehab_glove
