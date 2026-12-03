#include "avchon/audio_analyzer.h"
#include "avchon/common.h"
#include "avchon/conditions.h"
#include "avchon/fusion_engine.hpp"
#include "avchon/touch_analyzer.h"
#include "avchon/video_analyzer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kWidth = 72;

void banner(const std::string &title) {
    int pad = std::max(0, (kWidth - static_cast<int>(title.size()) - 2) / 2);
    std::cout << "\n" << std::string(kWidth, '=') << "\n"
              << std::string(static_cast<size_t>(pad), ' ') << " " << title << " \n"
              << std::string(kWidth, '=') << "\n";
}

void section(const std::string &title) {
    std::cout << "\n" << std::string(kWidth, '-') << "\n  " << title << "\n"
              << std::string(kWidth, '-') << "\n";
}

void row(const std::string &label, const std::string &value) {
    std::cout << "    " << std::left << std::setw(26) << label << value << "\n";
}

void print_report(const avchon::DiagnosticReport &rep) {
    section("DIAGNOSIS");
    std::cout << "    Primary:   " << rep.primary_condition
              << " (confidence: " << std::fixed << std::setprecision(0)
              << (rep.primary_confidence * 100.0) << "%)\n";
    std::cout << "    Severity:  " << rep.severity_label << "\n";
    std::cout << "    " << rep.description << "\n";

    if (!rep.differential.empty()) {
        std::cout << "\n    Differential diagnoses:\n";
        for (const auto &d : rep.differential) {
            std::cout << "      * " << std::left << std::setw(30) << d.condition
                      << std::fixed << std::setprecision(0) << (d.confidence * 100.0) << "%\n";
        }
    }

    section("AUDIO FINDINGS  (auscultation)");
    row("Breath sounds:", rep.audio_findings.breath_sounds);
    std::string adv;
    for (size_t i = 0; i < rep.audio_findings.num_adventitious; ++i) {
        if (i > 0) adv += ", ";
        adv += rep.audio_findings.adventitious[i];
    }
    row("Adventitious:", adv);
    row("Intensity:", rep.audio_findings.intensity);
    std::ostringstream ws, cs, ies;
    ws << std::fixed << std::setprecision(1) << rep.audio_findings.wheeze_score << "  (>4.5 = wheeze)";
    cs << std::fixed << std::setprecision(1) << rep.audio_findings.crackle_score << "  (>6.0 = crackles)";
    ies << std::fixed << std::setprecision(2) << rep.audio_findings.ie_ratio << "  (<0.45 = prolonged expiration)";
    row("Wheeze score:", ws.str());
    row("Crackle score:", cs.str());
    row("I:E ratio:", ies.str());

    section("TOUCH FINDINGS  (percussion & palpation)");
    row("Percussion left:", rep.touch_findings.percussion_left);
    row("Percussion right:", rep.touch_findings.percussion_right);
    row("Fremitus left:", rep.touch_findings.fremitus_left);
    row("Fremitus right:", rep.touch_findings.fremitus_right);
    row("Chest expansion:", rep.touch_findings.expansion);
    row("Tracheal position:", rep.touch_findings.trachea);
    std::ostringstream rig;
    rig << std::fixed << std::setprecision(1) << rep.touch_findings.chest_rigidity << " / 3";
    row("Chest rigidity:", rig.str());

    section("VISUAL FINDINGS  (video analysis)");
    row("Respiratory rate:", rep.video_findings.respiratory_rate);
    row("I:E ratio:", rep.video_findings.ie_ratio);
    row("Regularity:", rep.video_findings.regularity);
    row("Chest symmetry:", rep.video_findings.chest_symmetry);
    row("Accessory muscles:", rep.video_findings.accessory_muscles);
    row("Cyanosis:", rep.video_findings.cyanosis);
    row("Breathing effort:", rep.video_findings.breathing_effort);
    row("Pattern:", rep.video_findings.breathing_pattern);

    section("RECOMMENDATIONS");
    for (const auto &r : rep.recommendations) {
        std::cout << "    * " << r << "\n";
    }

    section("PROBABILITY BREAKDOWN");
    for (const auto &kv : rep.probabilities) {
        int bar_len = static_cast<int>(kv.second * 40.0);
        std::string bar(static_cast<size_t>(bar_len), '#');
        bar.append(static_cast<size_t>(40 - bar_len), '-');
        const auto *info = avchon_condition_by_key(kv.first.c_str());
        std::cout << "    " << std::left << std::setw(26) << info->name
                  << bar << "  " << std::fixed << std::setprecision(1) << (kv.second * 100.0) << "%\n";
    }
    std::cout << "\n" << std::string(kWidth, '=') << "\n";
}

void run_demo(const avchon::FusionEngine &engine, const std::vector<AvchonConditionId> &targets) {
    AvchonRng rng;
    avchon_rng_seed(&rng, 2026);
    for (size_t idx = 0; idx < targets.size(); ++idx) {
        AvchonConditionId cond = targets[idx];
        const auto *info = avchon_condition_by_id(cond);
        banner(std::string("SIMULATED PATIENT - ") + info->name);

        std::array<float, AVCHON_AUDIO_FEATURES> a_feat{};
        AvchonAudioFindings a_find{};
        avchon_audio_analyze_file(nullptr, cond, &rng, a_feat.data(), &a_find);

        std::array<float, AVCHON_TOUCH_FEATURES> t_feat{};
        AvchonTouchFindings t_find{};
        avchon_touch_analyze(cond, nullptr, &rng, t_feat.data(), &t_find);

        std::array<float, AVCHON_VIDEO_FEATURES> v_feat{};
        AvchonVideoFindings v_find{};
        avchon_video_analyze_sim(cond, &rng, v_feat.data(), &v_find);

        auto rep = engine.diagnose(a_feat, t_feat, v_feat, a_find, t_find, v_find);
        print_report(rep);
    }
}

void run_accuracy(const avchon::FusionEngine &engine) {
    std::cout << "\nGenerating evaluation set (100 samples / condition) ...\n";
    auto rep = engine.evaluate_synthetic(100, 999);

    std::cout << "\n" << std::left << std::setw(26) << "Condition"
              << std::right << std::setw(11) << "Precision"
              << std::setw(10) << "Recall"
              << std::setw(10) << "F1-Score"
              << std::setw(10) << "Support" << "\n";
    std::cout << std::string(67, '-') << "\n";
    for (const auto &cm : rep.per_class) {
        std::cout << std::left << std::setw(26) << cm.label
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(11) << cm.precision
                  << std::setw(10) << cm.recall
                  << std::setw(10) << cm.f1
                  << std::setw(10) << cm.support << "\n";
    }
    std::cout << std::string(67, '-') << "\n";
    std::cout << std::left << std::setw(26) << "Accuracy"
              << std::right << std::fixed << std::setprecision(4)
              << std::setw(31) << rep.accuracy
              << std::setw(10) << rep.total_support << "\n";
    std::cout << std::left << std::setw(26) << "Macro avg"
              << std::right << std::fixed << std::setprecision(2)
              << std::setw(11) << rep.macro_precision
              << std::setw(10) << rep.macro_recall
              << std::setw(10) << rep.macro_f1
              << std::setw(10) << rep.total_support << "\n";
}

void export_signals_csv() {
    AvchonRng rng;
    avchon_rng_seed(&rng, 777);
    std::ofstream wf("waveforms.csv");
    wf << "condition,sample_idx,time_s,amplitude\n";
    for (size_t c = 0; c < avchon_condition_count(); ++c) {
        auto cond = static_cast<AvchonConditionId>(c);
        const auto *info = avchon_condition_by_id(cond);
        int sr = 0;
        float *wave = nullptr;
        size_t len = 0;
        if (avchon_audio_simulate_waveform(cond, 3.0, 0.08, &rng, &sr, &wave, &len) == AVCHON_OK) {
            for (size_t i = 0; i < len; ++i) {
                wf << info->key << "," << i << "," << (static_cast<double>(i) / sr) << "," << wave[i] << "\n";
            }
            free(wave);
        }
    }
    std::cout << "Saved waveforms.csv\n";

    std::ofstream mf("chest_motion.csv");
    mf << "condition,frame_idx,time_s,displacement_px\n";
    for (size_t c = 0; c < avchon_condition_count(); ++c) {
        auto cond = static_cast<AvchonConditionId>(c);
        const auto *info = avchon_condition_by_id(cond);
        double *mot = nullptr;
        size_t len = 0;
        if (avchon_video_simulate_motion(cond, 30.0, 15.0, &rng, &mot, &len) == AVCHON_OK) {
            for (size_t i = 0; i < len; ++i) {
                mf << info->key << "," << i << "," << (static_cast<double>(i) / 30.0) << "," << mot[i] << "\n";
            }
            free(mot);
        }
    }
    std::cout << "Saved chest_motion.csv\n";
}

} // namespace

int main(int argc, char **argv) {
    std::cout << "\n" << std::string(kWidth, '=') << "\n"
              << "               AI RESPIRATORY DIAGNOSTICS SYSTEM (C/C++)               \n"
              << "                    Educational / Research Use Only                     \n"
              << std::string(kWidth, '=') << "\n\n"
              << "  [!] DISCLAIMER: NOT FOR CLINICAL USE. Educational purposes only.\n"
              << "      Always consult a licensed medical professional.\n\n";

    std::string mode = (argc > 1) ? argv[1] : "demo";

    std::cout << "Initialising AI engine ...\n";
    auto t0 = std::chrono::steady_clock::now();
    avchon::FusionEngine engine("model.bin", "data", 300);
    if (!engine.load()) {
        engine.train(true);
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "  Ready in " << std::fixed << std::setprecision(2)
              << std::chrono::duration<double>(t1 - t0).count() << "s.\n\n";

    if (mode == "demo") {
        std::vector<AvchonConditionId> targets;
        if (argc > 2) {
            AvchonConditionId id;
            if (avchon_condition_id_from_key(argv[2], &id) != 0) {
                std::cerr << "Unknown condition '" << argv[2] << "'.\n";
                return 1;
            }
            targets.push_back(id);
        } else {
            for (size_t c = 0; c < avchon_condition_count(); ++c) {
                targets.push_back(static_cast<AvchonConditionId>(c));
            }
        }
        run_demo(engine, targets);
    } else if (mode == "accuracy") {
        run_accuracy(engine);
    } else if (mode == "export") {
        export_signals_csv();
    } else {
        std::cerr << "Unknown mode '" << mode << "'. Valid modes: demo, accuracy, export\n";
        return 1;
    }
    return 0;
}
