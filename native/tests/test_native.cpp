#include "avchon/audio_analyzer.h"
#include "avchon/common.h"
#include "avchon/conditions.h"
#include "avchon/dsp.h"
#include "avchon/fusion_engine.hpp"
#include "avchon/http_server.hpp"
#include "avchon/json.hpp"
#include "avchon/neural_net.hpp"
#include "avchon/touch_analyzer.h"
#include "avchon/video_analyzer.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <vector>

namespace {

void test_conditions_and_rng() {
    assert(avchon_condition_count() == 8);
    AvchonConditionId id{};
    assert(avchon_condition_id_from_key("Pleural-Effusion", &id) == 0);
    assert(id == AVCHON_COND_PLEURAL_EFFUSION);
    const auto *info = avchon_condition_by_id(id);
    assert(info != nullptr);
    assert(info->severity == 3);
    assert(avchon_backend_class_from_name("healthy_lungs") == 0);
    assert(avchon_backend_class_from_name("hantavirus") == 5);

    AvchonRng rng;
    avchon_rng_seed(&rng, 42);
    double d[AVCHON_BACKEND_NUM_CLASSES];
    avchon_rng_dirichlet_ones(&rng, AVCHON_BACKEND_NUM_CLASSES, d);
    double sum = 0.0;
    for (double v : d) {
        assert(v > 0.0);
        sum += v;
    }
    assert(std::fabs(sum - 1.0) < 1e-9);
}

void test_dsp_fft_wav_and_butter() {
    // Test arbitrary-length Bluestein FFT on a 440 Hz sine wave (N = 1000, sr = 4000)
    const size_t N = 1000;
    const int sr = 4000;
    std::vector<double> sig(N);
    for (size_t i = 0; i < N; ++i) {
        sig[i] = std::sin(2.0 * 3.14159265358979323846 * 440.0 * static_cast<double>(i) / sr);
    }
    std::vector<double> mag(N / 2), freqs(N / 2);
    size_t bins = 0;
    assert(avchon_rfft_magnitude(sig.data(), N, sr, mag.data(), freqs.data(), &bins) == AVCHON_OK);
    assert(bins == N / 2);
    size_t peak_bin = 0;
    for (size_t i = 1; i < bins; ++i) {
        if (mag[i] > mag[peak_bin]) peak_bin = i;
    }
    assert(std::fabs(freqs[peak_bin] - 440.0) < 1.0);

    // Test WAV write + read round-trip
    const std::string wav_path = (std::filesystem::temp_directory_path() / "avchon_test.wav").string();
    std::vector<float> f32(400);
    for (size_t i = 0; i < f32.size(); ++i) f32[i] = static_cast<float>(sig[i]);
    assert(avchon_wav_write_file(wav_path.c_str(), sr, f32.data(), f32.size()) == AVCHON_OK);

    int out_sr = 0;
    float *out_pcm = nullptr;
    size_t out_n = 0;
    assert(avchon_wav_read_file(wav_path.c_str(), &out_sr, &out_pcm, &out_n) == AVCHON_OK);
    assert(out_sr == sr);
    assert(out_n == f32.size());
    free(out_pcm);
    std::filesystem::remove(wav_path);

    // Test Mel spectrogram
    float *mel_db = nullptr;
    size_t frames = 0;
    std::vector<float> audio22k(22050, 0.1f);
    assert(avchon_mel_spectrogram_db(audio22k.data(), audio22k.size(), 22050, 2048, 512, 128, &mel_db, &frames) == AVCHON_OK);
    assert(frames > 0);
    free(mel_db);

    // Test Butterworth + filtfilt + find_peaks on simulated normal chest motion
    AvchonRng rng;
    avchon_rng_seed(&rng, 7);
    double *motion = nullptr;
    size_t mlen = 0;
    assert(avchon_video_simulate_motion(AVCHON_COND_NORMAL, 30.0, 15.0, &rng, &motion, &mlen) == AVCHON_OK);
    float vfeat[AVCHON_VIDEO_FEATURES];
    assert(avchon_video_extract_features_from_motion(motion, mlen, 30.0, vfeat) == AVCHON_OK);
    assert(vfeat[0] >= 10.0f && vfeat[0] <= 22.0f); // RR near 15 bpm
    free(motion);
}

void test_fusion_engine_and_http() {
    const std::string tmp_model = (std::filesystem::temp_directory_path() / "avchon_rf_test.bin").string();
    avchon::FusionEngine engine(tmp_model, "nonexistent_data_dir", 60);
    engine.train(false);
    assert(engine.is_trained());

    auto rep = engine.evaluate_synthetic(40, 999);
    assert(rep.accuracy >= 0.90);

    // Verify reload from disk
    avchon::FusionEngine reloaded(tmp_model, "nonexistent_data_dir", 60);
    assert(reloaded.load());
    std::filesystem::remove(tmp_model);

    // Backend SensorModel training + ModelManager ensemble
    AvchonRng rng;
    avchon_rng_seed(&rng, 123);
    std::vector<std::vector<float>> X;
    std::vector<int> y;
    for (int c = 0; c < AVCHON_BACKEND_NUM_CLASSES; ++c) {
        for (int s = 0; s < 15; ++s) {
            std::vector<double> ax(50, c * 1.5), ay(50, c * 0.5), az(50, 9.81);
            float feat[AVCHON_BACKEND_SENSOR_FEATURES];
            avchon_sensor_extract_features_3axis(ax.data(), ay.data(), az.data(), ax.size(), feat);
            X.emplace_back(feat, feat + AVCHON_BACKEND_SENSOR_FEATURES);
            y.push_back(c);
        }
    }
    avchon::ModelManager mgr;
    double train_acc = mgr.sensor_model().train(X, y, 25, 16, 0.01f, 42);
    assert(train_acc >= 0.85);
    mgr.audio_model().init_default_weights(1);
    mgr.video_model().init_default_weights(2);

    // HTTP router tests (no network socket required)
    avchon::AvchonHttpServer server(reloaded, mgr, 0.5);

    avchon::HttpRequest req_health;
    req_health.method = "GET";
    req_health.path = "/health";
    auto r1 = server.handle_request(req_health);
    assert(r1.status == 200);

    avchon::HttpRequest req_diag;
    req_diag.method = "POST";
    req_diag.path = "/diagnose";
    std::string body = R"({"condition_hint": "pneumonia"})";
    req_diag.body.assign(body.begin(), body.end());
    auto r2 = server.handle_request(req_diag);
    assert(r2.status == 200);
    auto j2 = avchon::JsonValue::parse(r2.body);
    assert(j2.get("primary_key").as_string() == "pneumonia");

    avchon::HttpRequest req_api_sensor;
    req_api_sensor.method = "POST";
    req_api_sensor.path = "/api/diagnose/sensor-only";
    std::string sbody = R"({"x":[0.0,0.0,0.0],"y":[0.0,0.0,0.0],"z":[9.81,9.81,9.81]})";
    req_api_sensor.body.assign(sbody.begin(), sbody.end());
    auto r3 = server.handle_request(req_api_sensor);
    assert(r3.status == 200);
    auto j3 = avchon::JsonValue::parse(r3.body);
    assert(j3.get("success").as_bool());
}

} // namespace

int main() {
    test_conditions_and_rng();
    test_dsp_fft_wav_and_butter();
    test_fusion_engine_and_http();
    std::cout << "All C11/C++17 native tests passed!\n";
    return 0;
}
