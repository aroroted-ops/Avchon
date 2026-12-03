#include "avchon/fusion_engine.hpp"
#include "avchon/common.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace avchon {

namespace {

std::vector<float> concat_features(
    const std::array<float, AVCHON_AUDIO_FEATURES> &a,
    const std::array<float, AVCHON_TOUCH_FEATURES> &t,
    const std::array<float, AVCHON_VIDEO_FEATURES> &v) {
    std::vector<float> out;
    out.reserve(kTotalFeatures);
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), t.begin(), t.end());
    out.insert(out.end(), v.begin(), v.end());
    return out;
}

std::string trim_copy(const std::string &s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

AvchonConditionId map_kaggle_diag(const std::string &diag) {
    if (diag == "COPD") return AVCHON_COND_COPD;
    if (diag == "Healthy") return AVCHON_COND_NORMAL;
    if (diag == "Pneumonia") return AVCHON_COND_PNEUMONIA;
    if (diag == "Asthma") return AVCHON_COND_ASTHMA;
    if (diag == "Bronchiectasis" || diag == "Bronchiolitis" ||
        diag == "URTI" || diag == "LRTI") {
        return AVCHON_COND_BRONCHITIS;
    }
    return AVCHON_COND_NORMAL;
}

} // namespace

JsonValue DiagnosticReport::to_json() const {
    JsonValue root = JsonValue::object();
    root["primary_condition"] = primary_condition;
    root["primary_key"] = primary_key;
    root["primary_confidence"] = primary_confidence;
    root["severity"] = severity;
    root["severity_label"] = severity_label;
    root["description"] = description;

    JsonValue recs = JsonValue::array();
    for (const auto &r : recommendations) recs.push_back(r);
    root["recommendations"] = std::move(recs);

    JsonValue diff = JsonValue::array();
    for (const auto &d : differential) {
        JsonValue item = JsonValue::object();
        item["condition"] = d.condition;
        item["key"] = d.key;
        item["confidence"] = d.confidence;
        diff.push_back(std::move(item));
    }
    root["differential"] = std::move(diff);

    JsonValue af = JsonValue::object();
    af["breath_sounds"] = std::string(audio_findings.breath_sounds);
    JsonValue adv = JsonValue::array();
    for (size_t i = 0; i < audio_findings.num_adventitious; ++i) {
        adv.push_back(std::string(audio_findings.adventitious[i]));
    }
    af["adventitious"] = std::move(adv);
    af["intensity"] = std::string(audio_findings.intensity);
    af["wheeze_score"] = audio_findings.wheeze_score;
    af["crackle_score"] = audio_findings.crackle_score;
    af["ie_ratio"] = audio_findings.ie_ratio;
    root["audio_findings"] = std::move(af);

    JsonValue tf = JsonValue::object();
    tf["percussion_left"] = std::string(touch_findings.percussion_left);
    tf["percussion_right"] = std::string(touch_findings.percussion_right);
    tf["fremitus_left"] = std::string(touch_findings.fremitus_left);
    tf["fremitus_right"] = std::string(touch_findings.fremitus_right);
    tf["expansion"] = std::string(touch_findings.expansion);
    tf["trachea"] = std::string(touch_findings.trachea);
    tf["chest_rigidity"] = touch_findings.chest_rigidity;
    root["touch_findings"] = std::move(tf);

    JsonValue vf = JsonValue::object();
    vf["respiratory_rate"] = std::string(video_findings.respiratory_rate);
    vf["ie_ratio"] = std::string(video_findings.ie_ratio);
    vf["regularity"] = std::string(video_findings.regularity);
    vf["chest_symmetry"] = std::string(video_findings.chest_symmetry);
    vf["accessory_muscles"] = std::string(video_findings.accessory_muscles);
    vf["cyanosis"] = std::string(video_findings.cyanosis);
    vf["breathing_effort"] = std::string(video_findings.breathing_effort);
    vf["breathing_pattern"] = std::string(video_findings.breathing_pattern);
    root["video_findings"] = std::move(vf);

    JsonValue probs = JsonValue::object();
    for (const auto &kv : probabilities) {
        probs[kv.first] = kv.second;
    }
    root["probabilities"] = std::move(probs);
    root["inference_ms"] = inference_ms;
    return root;
}

FusionEngine::FusionEngine(std::string model_path, std::string data_dir, int n_estimators)
    : model_path_(std::move(model_path)),
      data_dir_(std::move(data_dir)),
      rf_(n_estimators, 4, true, 42) {}

bool FusionEngine::save() const {
    if (!rf_.is_trained()) return false;
    return rf_.save_file(model_path_);
}

bool FusionEngine::load() {
    return rf_.load_file(model_path_);
}

void FusionEngine::train(bool verbose) {
    if (verbose) {
        std::cout << "  Generating training data ...\n" << std::flush;
    }

    AvchonRng rng;
    avchon_rng_seed(&rng, 100);

    std::vector<std::vector<float>> X;
    std::vector<int> y;

    fs::path kaggle_dir = fs::path(data_dir_) / "Respiratory_Sound_Database" / "Respiratory_Sound_Database";
    fs::path diagnosis_csv = kaggle_dir / "patient_diagnosis.csv";
    fs::path audio_dir = kaggle_dir / "audio_and_txt_files";

    bool used_kaggle = false;
    if (fs::exists(diagnosis_csv) && fs::exists(audio_dir)) {
        std::map<int, AvchonConditionId> diag_map;
        std::ifstream csv(diagnosis_csv);
        std::string line;
        while (std::getline(csv, line)) {
            std::istringstream iss(line);
            std::string pid_s, diag_s;
            if (std::getline(iss, pid_s, ',') && std::getline(iss, diag_s)) {
                try {
                    int pid = std::stoi(trim_copy(pid_s));
                    diag_map[pid] = map_kaggle_diag(trim_copy(diag_s));
                } catch (...) {
                }
            }
        }
        if (!diag_map.empty()) {
            if (verbose) {
                std::cout << "  Found Kaggle dataset. Parsing real audio features ...\n" << std::flush;
            }
            for (const auto &entry : fs::directory_iterator(audio_dir)) {
                if (!entry.is_regular_file() || entry.path().extension() != ".wav") continue;
                std::string fname = entry.path().filename().string();
                auto us = fname.find('_');
                if (us == std::string::npos) continue;
                int pid = 0;
                try {
                    pid = std::stoi(fname.substr(0, us));
                } catch (...) {
                    continue;
                }
                AvchonConditionId cond = AVCHON_COND_NORMAL;
                auto it = diag_map.find(pid);
                if (it != diag_map.end()) cond = it->second;

                std::array<float, AVCHON_AUDIO_FEATURES> af{};
                if (avchon_audio_analyze_file(entry.path().string().c_str(), cond, &rng, af.data(), nullptr) != AVCHON_OK) {
                    continue;
                }
                std::array<float, AVCHON_TOUCH_FEATURES> tf{};
                std::array<float, AVCHON_VIDEO_FEATURES> vf{};
                avchon_touch_simulate_features(cond, &rng, tf.data());
                avchon_video_simulate_features(cond, &rng, vf.data());
                X.push_back(concat_features(af, tf, vf));
                y.push_back(static_cast<int>(cond));
            }
            used_kaggle = !X.empty();
        }
    }

    if (!used_kaggle) {
        if (verbose) {
            std::cout << "  No Kaggle dataset found. Generating synthetic data ...\n" << std::flush;
        }
        X.reserve(static_cast<size_t>(AVCHON_NUM_CONDITIONS * kSamplesPerClass));
        y.reserve(static_cast<size_t>(AVCHON_NUM_CONDITIONS * kSamplesPerClass));
        for (int c = 0; c < AVCHON_NUM_CONDITIONS; ++c) {
            auto cond = static_cast<AvchonConditionId>(c);
            for (int s = 0; s < kSamplesPerClass; ++s) {
                std::array<float, AVCHON_AUDIO_FEATURES> af{};
                std::array<float, AVCHON_TOUCH_FEATURES> tf{};
                std::array<float, AVCHON_VIDEO_FEATURES> vf{};
                avchon_audio_simulate_features(cond, &rng, af.data());
                avchon_touch_simulate_features(cond, &rng, tf.data());
                avchon_video_simulate_features(cond, &rng, vf.data());
                X.push_back(concat_features(af, tf, vf));
                y.push_back(c);
            }
        }
    }

    if (verbose) {
        std::cout << "  Training on " << y.size() << " samples x " << kTotalFeatures << " features ...\n" << std::flush;
    }

    rf_.fit(X, y, AVCHON_NUM_CONDITIONS);
    save();

    if (verbose) {
        std::cout << "  Classifier ready.\n\n" << std::flush;
    }
}

std::map<std::string, double> FusionEngine::predict(
    const std::array<float, AVCHON_AUDIO_FEATURES> &audio_feat,
    const std::array<float, AVCHON_TOUCH_FEATURES> &touch_feat,
    const std::array<float, AVCHON_VIDEO_FEATURES> &video_feat) const {
    if (!rf_.is_trained()) {
        throw std::runtime_error("FusionEngine: call train() or load() before predict().");
    }
    auto combined = concat_features(audio_feat, touch_feat, video_feat);
    auto probs = rf_.predict_proba_row(combined);
    std::map<std::string, double> res;
    for (int c = 0; c < AVCHON_NUM_CONDITIONS; ++c) {
        const auto *info = avchon_condition_by_id(static_cast<AvchonConditionId>(c));
        res[info->key] = probs[static_cast<size_t>(c)];
    }
    return res;
}

DiagnosticReport FusionEngine::diagnose(
    const std::array<float, AVCHON_AUDIO_FEATURES> &audio_feat,
    const std::array<float, AVCHON_TOUCH_FEATURES> &touch_feat,
    const std::array<float, AVCHON_VIDEO_FEATURES> &video_feat,
    const AvchonAudioFindings &audio_findings,
    const AvchonTouchFindings &touch_findings,
    const AvchonVideoFindings &video_findings) const {
    auto probs_map = predict(audio_feat, touch_feat, video_feat);

    std::vector<std::pair<std::string, double>> ranked(probs_map.begin(), probs_map.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) {
        return a.second > b.second;
    });

    const std::string &primary_key = ranked[0].first;
    double primary_conf = ranked[0].second;
    const AvchonConditionInfo *primary = avchon_condition_by_key(primary_key.c_str());

    DiagnosticReport rep;
    rep.primary_condition = primary->name;
    rep.primary_key = primary_key;
    rep.primary_confidence = primary_conf;
    rep.description = primary->description;
    rep.severity = primary->severity;
    rep.severity_label = avchon_severity_label(primary->severity);
    for (size_t i = 0; i < primary->num_recommendations; ++i) {
        rep.recommendations.emplace_back(primary->recommendations[i]);
    }

    for (size_t i = 1; i < ranked.size() && i < 4; ++i) {
        if (ranked[i].second > 0.05) {
            const AvchonConditionInfo *info = avchon_condition_by_key(ranked[i].first.c_str());
            rep.differential.push_back(DifferentialEntry{
                info->name, ranked[i].first, ranked[i].second
            });
        }
    }

    rep.audio_findings = audio_findings;
    rep.touch_findings = touch_findings;
    rep.video_findings = video_findings;
    rep.probabilities = std::move(ranked);
    return rep;
}

ClassificationReport FusionEngine::evaluate_synthetic(int samples_per_class, uint64_t seed) const {
    AvchonRng rng;
    avchon_rng_seed(&rng, seed);

    std::vector<std::vector<float>> X;
    std::vector<int> y_true;
    X.reserve(static_cast<size_t>(AVCHON_NUM_CONDITIONS * samples_per_class));
    y_true.reserve(static_cast<size_t>(AVCHON_NUM_CONDITIONS * samples_per_class));

    for (int c = 0; c < AVCHON_NUM_CONDITIONS; ++c) {
        auto cond = static_cast<AvchonConditionId>(c);
        for (int s = 0; s < samples_per_class; ++s) {
            std::array<float, AVCHON_AUDIO_FEATURES> af{};
            std::array<float, AVCHON_TOUCH_FEATURES> tf{};
            std::array<float, AVCHON_VIDEO_FEATURES> vf{};
            avchon_audio_simulate_features(cond, &rng, af.data());
            avchon_touch_simulate_features(cond, &rng, tf.data());
            avchon_video_simulate_features(cond, &rng, vf.data());
            X.push_back(concat_features(af, tf, vf));
            y_true.push_back(c);
        }
    }

    auto y_pred = rf_.predict(X);
    std::vector<std::string> names;
    for (int c = 0; c < AVCHON_NUM_CONDITIONS; ++c) {
        names.emplace_back(avchon_condition_by_id(static_cast<AvchonConditionId>(c))->name);
    }
    return compute_classification_report(y_true, y_pred, names);
}

} // namespace avchon
