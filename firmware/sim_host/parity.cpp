// Runs the real firmware chain on EMG read from stdin, for comparison with the Python training code
// (tests/test_firmware.py). Input: text, first the patient mean and std (kNumFeatures each), then one
// sample per channel, repeated. Output per 50 ms hop: features, class probabilities, intent code.

#include <cstdio>
#include <cstring>

#include "dsp_filters.h"
#include "emg_features.h"
#include "intent_classifier.h"
#include "lda_weights.h"

using namespace rehab_glove;

int main() {
    float mean[kNumFeatures];
    float std_dev[kNumFeatures];
    for (float& v : mean) if (std::scanf("%f", &v) != 1) return 1;
    for (float& v : std_dev) if (std::scanf("%f", &v) != 1) return 1;
    LdaIntentClassifier classifier;
    classifier.setPatientNormalization(mean, std_dev);

    static EmgFilterChain filters[kEmgNumChannels];
    static float window[kEmgNumChannels][kEmgWindowSamples] = {};
    for (int n = 1;; ++n) {
        for (int c = 0; c < kEmgNumChannels; ++c) {
            float x;
            if (std::scanf("%f", &x) != 1) return 0;
            std::memmove(window[c], window[c] + 1, (kEmgWindowSamples - 1) * sizeof(float));
            window[c][kEmgWindowSamples - 1] = filters[c].processSample(x);
        }
        if (n < kEmgWindowSamples || n % kEmgStepSamples != 0) continue;
        float feat[kNumFeatures];
        extractFeatureVector(window, feat, kZcSscThresholdMv);
        const IntentPrediction p = classifier.predict(feat);
        for (float v : feat) std::printf("%.8g ", v);
        std::printf("%.8g %.8g %.8g %d\n", p.probs[0], p.probs[1], p.probs[2], static_cast<int>(p.intent));
    }
}
