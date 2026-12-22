#pragma once
// Auto-generated from PhysioMio (48 stroke patients, impaired arm, 1000 Hz, 20-450 Hz + 50 Hz notch).
// 4 bipolar channels (flexor cols 2,3 + extensor cols 15,16), 5 TD features/ch = 20 features:
// [log(MAV+1e-6), log(RMS+1e-6), log(WL+1e-6), ZC, SSC] per channel.
// Classes: 0 = Rest, 1 = Grasp (MassFlexion), 2 = Extension (MassExtension).
// Trained on per-recording z-scored features, so inputs MUST be normalized with the mean/std of
// the patient's own calibration (calibration.h). There is no population scaler on purpose.

namespace rehab_glove {

constexpr int kLdaNumClasses = 3;
constexpr int kLdaNumFeatures = 20;

// ZC/SSC deadband (mV, input-referred) used in training
constexpr float kZcSscThresholdMv = 0.005000f;

constexpr float kLdaWeights[kLdaNumClasses][kLdaNumFeatures] = {
    {-1.922804f, -0.930346f, -0.339799f, -0.086269f, -0.214887f, -2.481280f, -2.158687f, 1.689616f, -0.163771f, -0.228266f, -0.491835f, -1.489106f, -0.179575f, -0.222165f, -0.226342f, -1.508894f, -1.045855f, 1.117573f, -0.039578f, -0.181023f},
    {2.732625f, -0.602802f, 0.888786f, -0.054485f, 0.118842f, 7.548977f, -4.163434f, -0.489727f, -0.077939f, -0.030953f, 0.504923f, -0.494578f, 0.418183f, 0.188294f, 0.206991f, 0.729038f, 0.583473f, -0.813486f, 0.006813f, 0.198784f},
    {-0.806632f, 1.532444f, -0.547950f, 0.140689f, 0.096183f, -5.058887f, 6.317261f, -1.200460f, 0.241619f, 0.259183f, -0.012498f, 1.983106f, -0.238119f, 0.034091f, 0.019593f, 0.780707f, 0.463063f, -0.305037f, 0.032773f, -0.017529f}
};

constexpr float kLdaBias[kLdaNumClasses] = {
    -7.239421f, -4.461258f, -2.211831f
};

}  // namespace rehab_glove
