#pragma once
// Unified lightweight sEMG intent classifier interface (Rest / Grasp / Extension).
// Supports:
//  1) Shrinkage-LDA on 5 TD features/ch (default; needs the patient calibration in calibration.h)
//  2) Optional TFLite Micro int8 1D-CNN backend (#ifdef USE_TFLITE_MICRO, < 20 KB flatbuffer)

#include <cstdint>
#include "config.h"

namespace rehab_glove {

enum class HandIntent : uint8_t {
    REST = 0,
    GRASP = 1,
    EXTENSION = 2
};

struct IntentPrediction {
    HandIntent intent;
    float confidence;                  // Max softmax probability in [0, 1]
    float probs[kNumClasses];          // [Rest, Grasp, Extension]
};

class LdaIntentClassifier {
public:
    // Per-patient z-score statistics (kNumFeatures each) from the short calibration
    void setPatientNormalization(const float* mean, const float* std_dev);

    // Class probabilities from a log-TD feature vector (length = kNumFeatures).
    // Always REST with confidence 0 until setPatientNormalization() was called.
    IntentPrediction predict(const float* features) const;

private:
    bool calibrated_ = false;
    float mean_[kNumFeatures] = {};
    float std_[kNumFeatures] = {};
};

// An unsure prediction counts as REST, so it can never start or prolong assistance
inline HandIntent confidentIntent(const IntentPrediction& p) {
    return p.confidence >= kMinIntentConfidence ? p.intent : HandIntent::REST;
}

// Causal debounce filter against single-window chatter. Entering a state needs the same new intent N
// times in a row; leaving EXTENSION (the only state that pulls) needs any N non-EXTENSION windows.
class IntentDebouncer {
public:
    explicit IntentDebouncer(int required_consecutive = 2);
    HandIntent update(HandIntent raw_intent);
    void reset();

private:
    int required_consecutive_;
    HandIntent stable_intent_;
    HandIntent candidate_intent_;
    int candidate_count_;
};

}  // namespace rehab_glove
