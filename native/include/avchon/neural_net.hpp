#ifndef AVCHON_NEURAL_NET_HPP
#define AVCHON_NEURAL_NET_HPP

#include "avchon/common.h"
#include "avchon/conditions.h"
#include "avchon/json.hpp"

#include <string>
#include <vector>

namespace avchon {

/* Pure C++17 neural network primitives matching backend/train_*.py & backend/ml_models/*.py */

struct DenseLayer {
    int in_dim = 0;
    int out_dim = 0;
    std::vector<float> W;     // [in_dim * out_dim]
    std::vector<float> b;     // [out_dim]
    // Adam state
    std::vector<float> mW, vW, mb, vb;

    void init(int in_d, int out_d, AvchonRng &rng);
    std::vector<float> forward(const std::vector<float> &x, int batch) const;
    void backward_and_step(const std::vector<float> &x,
                           const std::vector<float> &grad_out,
                           int batch,
                           float lr,
                           int step,
                           std::vector<float> &grad_in);
};

struct Conv2DLayer {
    int in_c = 0, out_c = 0, kh = 3, kw = 3;
    std::vector<float> W; // [out_c, in_c, kh, kw]
    std::vector<float> b; // [out_c]

    void init(int ic, int oc, int k, AvchonRng &rng);
    std::vector<float> forward_relu_pool(const std::vector<float> &in, int H, int W_in,
                                         int &out_H, int &out_W) const;
};

struct Conv3DLayer {
    int in_c = 0, out_c = 0, kt = 3, kh = 3, kw = 3;
    std::vector<float> W; // [out_c, in_c, kt, kh, kw]
    std::vector<float> b; // [out_c]

    void init(int ic, int oc, int k, AvchonRng &rng);
    std::vector<float> forward_relu_pool(const std::vector<float> &in, int T, int H, int W_in,
                                         int &out_T, int &out_H, int &out_W) const;
};

struct ModalityPrediction {
    std::string condition;
    double confidence = 0.0;
    std::vector<double> scores; // size AVCHON_BACKEND_NUM_CLASSES
    std::string modality;
    bool mock = false;

    JsonValue to_json() const;
};

/* Backend Audio CNN: Conv2D(32)->Pool->Conv2D(64)->Pool->Conv2D(128)->Pool->GAP->Dense(256)->Dense(128)->Dense(7) */
class BackendAudioModel {
public:
    explicit BackendAudioModel(const std::string &weights_path = "");
    bool load(const std::string &path);
    bool save(const std::string &path) const;
    bool is_loaded() const { return loaded_; }

    ModalityPrediction predict_wav(const std::string &wav_path) const;
    ModalityPrediction predict_pcm(const float *samples, size_t n_samples, int sample_rate) const;

    void init_default_weights(uint64_t seed = 42);

private:
    bool loaded_ = false;
    Conv2DLayer c1_, c2_, c3_;
    DenseLayer d1_, d2_, d3_;
};

/* Backend Video 3D-CNN: Conv3D(32)->Pool->Conv3D(64)->Pool->Conv3D(128)->Pool->GAP->Dense(256)->Dense(128)->Dense(7) */
class BackendVideoModel {
public:
    explicit BackendVideoModel(const std::string &weights_path = "");
    bool load(const std::string &path);
    bool save(const std::string &path) const;
    bool is_loaded() const { return loaded_; }

    ModalityPrediction predict_frames(const std::vector<float> &frames_thwc, int T, int H, int W) const;
    ModalityPrediction predict_file_or_mock(const std::string &video_path) const;

    void init_default_weights(uint64_t seed = 43);

private:
    bool loaded_ = false;
    Conv3DLayer c1_, c2_, c3_;
    DenseLayer d1_, d2_, d3_;
};

/* Backend Sensor Dense NN: Dense(128)->Dense(64)->Dense(32)->Dense(7) trained with Adam */
class BackendSensorModel {
public:
    explicit BackendSensorModel(const std::string &weights_path = "");
    bool load(const std::string &path);
    bool save(const std::string &path) const;
    bool is_loaded() const { return loaded_; }

    /* Train on (X: N x 17, y: N class indices in [0, 6]) using Adam + cross-entropy */
    double train(const std::vector<std::vector<float>> &X,
                 const std::vector<int> &y,
                 int epochs = 50,
                 int batch_size = 32,
                 float lr = 0.001f,
                 uint64_t seed = 44);

    ModalityPrediction predict_json(const JsonValue &sensor_json) const;
    ModalityPrediction predict_axes(const std::vector<double> &x,
                                    const std::vector<double> &y,
                                    const std::vector<double> &z) const;

private:
    bool loaded_ = false;
    DenseLayer d1_, d2_, d3_, d4_;
    std::vector<float> mean_;
    std::vector<float> inv_std_;
};

struct EnsemblePrediction {
    std::string condition;
    double confidence = 0.0;
    std::vector<double> scores;
    bool meets_threshold = false;
    std::string error;
};

/* Mirrors backend/ml_models/model_manager.py */
class ModelManager {
public:
    ModelManager() = default;
    void load_models(const std::string &weights_dir = "ml_models/weights");

    EnsemblePrediction ensemble_predict(const ModalityPrediction *audio,
                                        const ModalityPrediction *video,
                                        const ModalityPrediction *sensor) const;

    JsonValue get_status() const;

    BackendAudioModel &audio_model() { return audio_; }
    BackendVideoModel &video_model() { return video_; }
    BackendSensorModel &sensor_model() { return sensor_; }

private:
    BackendAudioModel audio_;
    BackendVideoModel video_;
    BackendSensorModel sensor_;
};

/* Mirrors backend/data_pipeline/dataset_generator.py */
class DatasetGenerator {
public:
    static bool generate_synthetic_audio(const std::string &condition, int num_samples = 20,
                                         const std::string &output_dir = "data/raw/audio");
    static bool generate_synthetic_sensor(const std::string &condition, int num_samples = 50,
                                          const std::string &output_dir = "data/raw/sensor");
    static JsonValue create_manifest(const std::string &data_dir = "data");
};

} // namespace avchon

#endif // AVCHON_NEURAL_NET_HPP
