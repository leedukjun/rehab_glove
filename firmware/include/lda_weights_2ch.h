#pragma once
// Auto-generated from PhysioMio (48 stroke patients, impaired arm, 1000 Hz, 20-450 Hz + 50 Hz notch).
// 2 bipolar channels (flexor col 3 + extensor col 15), 5 TD features/ch = 10 features:
// [log(MAV+1e-6), log(RMS+1e-6), log(WL+1e-6), ZC, SSC] per channel.
// Classes: 0 = Rest, 1 = Grasp (MassFlexion), 2 = Extension (MassExtension).
// Trained on per-recording z-scored features, so inputs MUST be normalized with the mean/std of
// the patient's own calibration (calibration.h). There is no population scaler on purpose.

namespace rehab_glove {

constexpr int kLdaNumClasses = 3;
constexpr int kLdaNumFeatures = 10;

// ZC/SSC deadband (mV, input-referred) used in training
constexpr float kZcSscThresholdMv = 0.005000f;

constexpr float kLdaWeights[kLdaNumClasses][kLdaNumFeatures] = {
    {-6.118454f, 0.226348f, 0.954741f, -0.240061f, -0.245284f, -1.768105f, -1.431928f, -0.058783f, -0.303349f, -0.356241f},
    {10.877466f, -6.387898f, 0.310763f, -0.053889f, -0.036267f, 1.422776f, -0.819573f, 0.269229f, 0.246203f, 0.313656f},
    {-4.746317f, 6.154094f, -1.265141f, 0.293888f, 0.281509f, 0.346989f, 2.250544f, -0.210132f, 0.057433f, 0.042951f}
};

constexpr float kLdaBias[kLdaNumClasses] = {
    -6.268228f, -3.884374f, -2.100462f
};

}  // namespace rehab_glove
