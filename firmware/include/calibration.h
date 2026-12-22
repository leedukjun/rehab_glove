#pragma once
// On-glove patient calibration: 5 s each of Rest, Grasp, Extension (first second of each is skipped).
// Produces the per-patient normalization the LDA needs and the RMS references for the co-activation index.
// Same statistics as research/ (mean, std, Rest median, active 95th percentile).

#include "config.h"
#include "intent_classifier.h"

namespace rehab_glove {

constexpr int kCalSkipWindows = 20;   // 1 s: reaction time + window still holding the previous phase
constexpr int kCalWindows = 80;       // 4 s, like one PhysioMio segment
// Active / Rest RMS must exceed this, else electrodes are off or the patient did not contract.
// 0.4% of the PhysioMio impaired-arm recordings fall below it.
constexpr float kCalMinActiveToRest = 1.5f;

struct PatientCalibration {
    float mean[kNumFeatures];
    float std_dev[kNumFeatures];
    float flex_rest_rms, flex_peak_rms;
    float ext_rest_rms, ext_peak_rms;
};

class PatientCalibrator {
public:
    enum class Status : uint8_t { IDLE, COLLECTING, DONE, FAILED };

    void start();
    Status addWindow(const float* log_features);  // one feature vector per 50 ms hop
    Status status() const { return status_; }
    HandIntent phase() const { return static_cast<HandIntent>(phase_); }  // what the patient must do now
    const PatientCalibration& result() const { return result_; }

private:
    Status finish();

    Status status_ = Status::IDLE;
    int phase_ = 0;
    int count_ = 0;
    float features_[kNumClasses * kCalWindows][kNumFeatures];
    PatientCalibration result_{};
};

}  // namespace rehab_glove
