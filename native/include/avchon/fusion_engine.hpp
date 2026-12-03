#ifndef AVCHON_FUSION_ENGINE_HPP
#define AVCHON_FUSION_ENGINE_HPP

#include "avchon/audio_analyzer.h"
#include "avchon/conditions.h"
#include "avchon/json.hpp"
#include "avchon/random_forest.hpp"
#include "avchon/touch_analyzer.h"
#include "avchon/video_analyzer.h"

#include <array>
#include <map>
#include <string>
#include <vector>

namespace avchon {

constexpr int kSamplesPerClass = 500;
constexpr int kTotalFeatures = AVCHON_AUDIO_FEATURES + AVCHON_TOUCH_FEATURES + AVCHON_VIDEO_FEATURES; // 31

struct DifferentialEntry {
    std::string condition;
    std::string key;
    double confidence = 0.0;
};

struct DiagnosticReport {
    std::string primary_condition;
    std::string primary_key;
    double primary_confidence = 0.0;
    std::string description;
    int severity = 0;
    std::string severity_label;
    std::vector<std::string> recommendations;
    std::vector<DifferentialEntry> differential;
    AvchonAudioFindings audio_findings{};
    AvchonTouchFindings touch_findings{};
    AvchonVideoFindings video_findings{};
    std::vector<std::pair<std::string, double>> probabilities; // sorted descending
    double inference_ms = 0.0;

    JsonValue to_json() const;
};

class FusionEngine {
public:
    explicit FusionEngine(std::string model_path = "model.bin",
                          std::string data_dir = "data",
                          int n_estimators = 300);

    bool save() const;
    bool load();

    void train(bool verbose = true);
    bool is_trained() const { return rf_.is_trained(); }

    std::map<std::string, double> predict(
        const std::array<float, AVCHON_AUDIO_FEATURES> &audio_feat,
        const std::array<float, AVCHON_TOUCH_FEATURES> &touch_feat,
        const std::array<float, AVCHON_VIDEO_FEATURES> &video_feat) const;

    DiagnosticReport diagnose(
        const std::array<float, AVCHON_AUDIO_FEATURES> &audio_feat,
        const std::array<float, AVCHON_TOUCH_FEATURES> &touch_feat,
        const std::array<float, AVCHON_VIDEO_FEATURES> &video_feat,
        const AvchonAudioFindings &audio_findings,
        const AvchonTouchFindings &touch_findings,
        const AvchonVideoFindings &video_findings) const;

    ClassificationReport evaluate_synthetic(int samples_per_class = 100, uint64_t seed = 42) const;

    const std::string &model_path() const { return model_path_; }

private:
    std::string model_path_;
    std::string data_dir_;
    RandomForestClassifier rf_;
};

} // namespace avchon

#endif // AVCHON_FUSION_ENGINE_HPP
