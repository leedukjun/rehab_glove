#include "intent_classifier.h"

#include <algorithm>
#include <cmath>
#include "lda_weights.h"

namespace rehab_glove {

void LdaIntentClassifier::setPatientNormalization(const float* mean, const float* std_dev) {
    for (int i = 0; i < kNumFeatures; ++i) {
        mean_[i] = mean[i];
        std_[i] = (std_dev[i] > 1e-6f) ? std_dev[i] : 1.0f;
    }
    calibrated_ = true;
}

IntentPrediction LdaIntentClassifier::predict(const float* features) const {
    IntentPrediction pred{HandIntent::REST, 0.0f, {1.0f, 0.0f, 0.0f}};
    if (!calibrated_) {
        return pred;
    }

    float logits[kNumClasses];
    float max_logit = -1e30f;
    for (int c = 0; c < kNumClasses; ++c) {
        logits[c] = kLdaBias[c];
        for (int f = 0; f < kNumFeatures; ++f) {
            logits[c] += kLdaWeights[c][f] * (features[f] - mean_[f]) / std_[f];
        }
        max_logit = std::max(max_logit, logits[c]);
    }

    float exp_sum = 0.0f;
    for (int c = 0; c < kNumClasses; ++c) {
        pred.probs[c] = std::exp(logits[c] - max_logit);
        exp_sum += pred.probs[c];
    }

    int best_c = 0;
    float best_p = -1.0f;
    for (int c = 0; c < kNumClasses; ++c) {
        pred.probs[c] /= (exp_sum > 1e-9f ? exp_sum : 1.0f);
        if (pred.probs[c] > best_p) {
            best_p = pred.probs[c];
            best_c = c;
        }
    }

    pred.intent = static_cast<HandIntent>(best_c);
    pred.confidence = best_p;
    return pred;
}

IntentDebouncer::IntentDebouncer(int required_consecutive)
    : required_consecutive_(std::max(1, required_consecutive)),
      stable_intent_(HandIntent::REST),
      candidate_intent_(HandIntent::REST),
      candidate_count_(0) {}

HandIntent IntentDebouncer::update(HandIntent raw_intent) {
    if (raw_intent == stable_intent_) {
        candidate_intent_ = raw_intent;
        candidate_count_ = 0;
        return stable_intent_;
    }
    const bool leaving_extension = stable_intent_ == HandIntent::EXTENSION && candidate_count_ > 0;
    if (raw_intent == candidate_intent_ || leaving_extension) {
        candidate_intent_ = raw_intent;
        ++candidate_count_;
    } else {
        candidate_intent_ = raw_intent;
        candidate_count_ = 1;
    }
    if (candidate_count_ >= required_consecutive_) {
        stable_intent_ = candidate_intent_;
        candidate_count_ = 0;
    }
    return stable_intent_;
}

void IntentDebouncer::reset() {
    stable_intent_ = HandIntent::REST;
    candidate_intent_ = HandIntent::REST;
    candidate_count_ = 0;
}

}  // namespace rehab_glove
