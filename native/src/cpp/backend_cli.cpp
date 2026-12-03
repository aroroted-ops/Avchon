#include "avchon/common.h"
#include "avchon/conditions.h"
#include "avchon/json.hpp"
#include "avchon/neural_net.hpp"
#include "avchon/touch_analyzer.h"

#include <iostream>
#include <string>
#include <vector>

namespace {

void setup_synthetic_data() {
    std::cout << "Generating synthetic audio and sensor datasets ...\n";
    for (int i = 0; i < AVCHON_BACKEND_NUM_CLASSES; ++i) {
        std::string cond = AVCHON_BACKEND_CLASSES[i];
        avchon::DatasetGenerator::generate_synthetic_audio(cond, 5, "data/raw/audio");
    }
    avchon::DatasetGenerator::generate_synthetic_sensor("asthma", 50, "data/raw/sensor");
    auto manifest = avchon::DatasetGenerator::create_manifest("data");
    std::cout << "Dataset setup complete:\n" << manifest.dump(2) << "\n";
}

void train_sensor() {
    std::cout << "Training C++17 BackendSensorModel (17 -> 128 -> 64 -> 32 -> 7) ...\n";
    AvchonRng rng;
    avchon_rng_seed(&rng, 42);

    std::vector<std::vector<float>> X;
    std::vector<int> y;
    for (int c = 0; c < AVCHON_BACKEND_NUM_CLASSES; ++c) {
        for (int s = 0; s < 40; ++s) {
            std::vector<double> ax(100), ay(100), az(100);
            double shift = c * 0.8;
            for (int k = 0; k < 100; ++k) {
                ax[static_cast<size_t>(k)] = shift + avchon_rng_normal(&rng) * 0.25;
                ay[static_cast<size_t>(k)] = shift * 0.5 + avchon_rng_normal(&rng) * 0.25;
                az[static_cast<size_t>(k)] = 9.81 + shift * 0.3 + avchon_rng_normal(&rng) * 0.25;
            }
            float feat[AVCHON_BACKEND_SENSOR_FEATURES];
            avchon_sensor_extract_features_3axis(ax.data(), ay.data(), az.data(), ax.size(), feat);
            X.emplace_back(feat, feat + AVCHON_BACKEND_SENSOR_FEATURES);
            y.push_back(c);
        }
    }

    avchon::BackendSensorModel model;
    double acc = model.train(X, y, 40, 16, 0.003f, 42);
    std::cout << "Training accuracy: " << (acc * 100.0) << "%\n";
    if (model.save("sensor_model.avm")) {
        std::cout << "Saved weights to sensor_model.avm\n";
    }
}

void verify_backend() {
    avchon::ModelManager mgr;
    mgr.audio_model().init_default_weights(1);
    mgr.video_model().init_default_weights(2);

    std::cout << "ModelManager status:\n" << mgr.get_status().dump(2) << "\n";
    auto a_pred = mgr.audio_model().predict_wav("");
    auto v_pred = mgr.video_model().predict_file_or_mock("");
    auto ens = mgr.ensemble_predict(&a_pred, &v_pred, nullptr);
    std::cout << "Ensemble prediction: " << ens.condition
              << " (confidence=" << ens.confidence << ")\n";
}

} // namespace

int main(int argc, char **argv) {
    std::string cmd = (argc > 1) ? argv[1] : "verify";
    if (cmd == "setup-data") {
        setup_synthetic_data();
    } else if (cmd == "train-sensor") {
        train_sensor();
    } else if (cmd == "verify") {
        verify_backend();
    } else {
        std::cerr << "Usage: avchon_backend_cli [setup-data|train-sensor|verify]\n";
        return 1;
    }
    return 0;
}
