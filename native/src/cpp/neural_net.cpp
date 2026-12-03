#include "avchon/neural_net.hpp"
#include "avchon/dsp.h"
#include "avchon/touch_analyzer.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>

namespace fs = std::filesystem;

namespace avchon {

namespace {

void softmax_inplace(float *logits, int n) {
    float max_v = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        logits[i] = std::exp(logits[i] - max_v);
        sum += logits[i];
    }
    float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : (1.0f / static_cast<float>(n));
    for (int i = 0; i < n; ++i) logits[i] *= inv;
}

ModalityPrediction make_mock_prediction(const std::string &modality, uint64_t seed_salt) {
    AvchonRng rng;
    avchon_rng_seed(&rng, 0xA11CE5EEDULL ^ seed_salt);
    double raw[AVCHON_BACKEND_NUM_CLASSES];
    avchon_rng_dirichlet_ones(&rng, AVCHON_BACKEND_NUM_CLASSES, raw);
    ModalityPrediction pred;
    pred.modality = modality;
    pred.mock = true;
    pred.scores.assign(raw, raw + AVCHON_BACKEND_NUM_CLASSES);
    auto best_it = std::max_element(pred.scores.begin(), pred.scores.end());
    int best_idx = static_cast<int>(std::distance(pred.scores.begin(), best_it));
    pred.condition = AVCHON_BACKEND_CLASSES[best_idx];
    pred.confidence = *best_it;
    return pred;
}

bool write_vec(std::ostream &os, const std::vector<float> &v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    os.write(reinterpret_cast<const char *>(&n), sizeof(n));
    if (n > 0) os.write(reinterpret_cast<const char *>(v.data()), n * sizeof(float));
    return os.good();
}

bool read_vec(std::istream &is, std::vector<float> &v) {
    uint32_t n = 0;
    is.read(reinterpret_cast<char *>(&n), sizeof(n));
    if (!is.good()) return false;
    v.resize(n);
    if (n > 0) is.read(reinterpret_cast<char *>(v.data()), n * sizeof(float));
    return is.good();
}

} // namespace

void DenseLayer::init(int in_d, int out_d, AvchonRng &rng) {
    in_dim = in_d;
    out_dim = out_d;
    W.resize(static_cast<size_t>(in_d * out_d));
    b.assign(static_cast<size_t>(out_d), 0.0f);
    double scale = std::sqrt(2.0 / static_cast<double>(in_d));
    for (float &w : W) w = static_cast<float>(avchon_rng_normal(&rng) * scale);
    mW.assign(W.size(), 0.0f);
    vW.assign(W.size(), 0.0f);
    mb.assign(b.size(), 0.0f);
    vb.assign(b.size(), 0.0f);
}

std::vector<float> DenseLayer::forward(const std::vector<float> &x, int batch) const {
    std::vector<float> y(static_cast<size_t>(batch * out_dim), 0.0f);
    for (int n = 0; n < batch; ++n) {
        const float *xn = &x[static_cast<size_t>(n * in_dim)];
        float *yn = &y[static_cast<size_t>(n * out_dim)];
        for (int o = 0; o < out_dim; ++o) {
            double acc = b[static_cast<size_t>(o)];
            for (int i = 0; i < in_dim; ++i) {
                acc += static_cast<double>(xn[i]) * static_cast<double>(W[static_cast<size_t>(i * out_dim + o)]);
            }
            yn[o] = static_cast<float>(acc);
        }
    }
    return y;
}

void DenseLayer::backward_and_step(const std::vector<float> &x,
                                     const std::vector<float> &grad_out,
                                     int batch,
                                     float lr,
                                     int step,
                                     std::vector<float> &grad_in) {
    grad_in.assign(static_cast<size_t>(batch * in_dim), 0.0f);
    std::vector<float> gW(W.size(), 0.0f);
    std::vector<float> gb(b.size(), 0.0f);

    float inv_b = 1.0f / static_cast<float>(batch);
    for (int n = 0; n < batch; ++n) {
        const float *xn = &x[static_cast<size_t>(n * in_dim)];
        const float *go = &grad_out[static_cast<size_t>(n * out_dim)];
        float *gi = &grad_in[static_cast<size_t>(n * in_dim)];
        for (int o = 0; o < out_dim; ++o) {
            float g = go[o];
            gb[static_cast<size_t>(o)] += g * inv_b;
            for (int i = 0; i < in_dim; ++i) {
                size_t widx = static_cast<size_t>(i * out_dim + o);
                gW[widx] += xn[i] * g * inv_b;
                gi[i] += W[widx] * g;
            }
        }
    }

    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float b1t = 1.0f - std::pow(b1, static_cast<float>(step));
    float b2t = 1.0f - std::pow(b2, static_cast<float>(step));

    for (size_t k = 0; k < W.size(); ++k) {
        mW[k] = b1 * mW[k] + (1.0f - b1) * gW[k];
        vW[k] = b2 * vW[k] + (1.0f - b2) * gW[k] * gW[k];
        float mhat = mW[k] / b1t;
        float vhat = vW[k] / b2t;
        W[k] -= lr * mhat / (std::sqrt(vhat) + eps);
    }
    for (size_t k = 0; k < b.size(); ++k) {
        mb[k] = b1 * mb[k] + (1.0f - b1) * gb[k];
        vb[k] = b2 * vb[k] + (1.0f - b2) * gb[k] * gb[k];
        float mhat = mb[k] / b1t;
        float vhat = vb[k] / b2t;
        b[k] -= lr * mhat / (std::sqrt(vhat) + eps);
    }
}

void Conv2DLayer::init(int ic, int oc, int k, AvchonRng &rng) {
    in_c = ic;
    out_c = oc;
    kh = kw = k;
    W.resize(static_cast<size_t>(oc * ic * k * k));
    b.assign(static_cast<size_t>(oc), 0.0f);
    double scale = std::sqrt(2.0 / static_cast<double>(ic * k * k));
    for (float &w : W) w = static_cast<float>(avchon_rng_normal(&rng) * scale);
}

std::vector<float> Conv2DLayer::forward_relu_pool(const std::vector<float> &in, int H, int W_in,
                                                  int &out_H, int &out_W) const {
    out_H = std::max(1, H / 2);
    out_W = std::max(1, W_in / 2);
    std::vector<float> conv(static_cast<size_t>(out_c * H * W_in), 0.0f);
    int pad_h = kh / 2;
    int pad_w = kw / 2;

    for (int oc = 0; oc < out_c; ++oc) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W_in; ++x) {
                double acc = b[static_cast<size_t>(oc)];
                for (int ic = 0; ic < in_c; ++ic) {
                    for (int ky = 0; ky < kh; ++ky) {
                        int iy = y + ky - pad_h;
                        if (iy < 0 || iy >= H) continue;
                        for (int kx = 0; kx < kw; ++kx) {
                            int ix = x + kx - pad_w;
                            if (ix < 0 || ix >= W_in) continue;
                            float iv = in[static_cast<size_t>((ic * H + iy) * W_in + ix)];
                            float wv = W[static_cast<size_t>((((oc * in_c + ic) * kh) + ky) * kw + kx)];
                            acc += static_cast<double>(iv) * static_cast<double>(wv);
                        }
                    }
                }
                conv[static_cast<size_t>((oc * H + y) * W_in + x)] = (acc > 0.0) ? static_cast<float>(acc) : 0.0f;
            }
        }
    }

    std::vector<float> pooled(static_cast<size_t>(out_c * out_H * out_W), 0.0f);
    for (int oc = 0; oc < out_c; ++oc) {
        for (int py = 0; py < out_H; ++py) {
            for (int px = 0; px < out_W; ++px) {
                float m = 0.0f;
                for (int dy = 0; dy < 2 && py * 2 + dy < H; ++dy) {
                    for (int dx = 0; dx < 2 && px * 2 + dx < W_in; ++dx) {
                        float v = conv[static_cast<size_t>((oc * H + (py * 2 + dy)) * W_in + (px * 2 + dx))];
                        if (v > m) m = v;
                    }
                }
                pooled[static_cast<size_t>((oc * out_H + py) * out_W + px)] = m;
            }
        }
    }
    return pooled;
}

void Conv3DLayer::init(int ic, int oc, int k, AvchonRng &rng) {
    in_c = ic;
    out_c = oc;
    kt = kh = kw = k;
    W.resize(static_cast<size_t>(oc * ic * k * k * k));
    b.assign(static_cast<size_t>(oc), 0.0f);
    double scale = std::sqrt(2.0 / static_cast<double>(ic * k * k * k));
    for (float &w : W) w = static_cast<float>(avchon_rng_normal(&rng) * scale);
}

std::vector<float> Conv3DLayer::forward_relu_pool(const std::vector<float> &in, int T, int H, int W_in,
                                                  int &out_T, int &out_H, int &out_W) const {
    out_T = std::max(1, T / 2);
    out_H = std::max(1, H / 2);
    out_W = std::max(1, W_in / 2);
    std::vector<float> conv(static_cast<size_t>(out_c * T * H * W_in), 0.0f);
    int pt = kt / 2, ph = kh / 2, pw = kw / 2;

    for (int oc = 0; oc < out_c; ++oc) {
        for (int t = 0; t < T; ++t) {
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W_in; ++x) {
                    double acc = b[static_cast<size_t>(oc)];
                    for (int ic = 0; ic < in_c; ++ic) {
                        for (int dt = 0; dt < kt; ++dt) {
                            int it = t + dt - pt;
                            if (it < 0 || it >= T) continue;
                            for (int dy = 0; dy < kh; ++dy) {
                                int iy = y + dy - ph;
                                if (iy < 0 || iy >= H) continue;
                                for (int dx = 0; dx < kw; ++dx) {
                                    int ix = x + dx - pw;
                                    if (ix < 0 || ix >= W_in) continue;
                                    size_t iidx = static_cast<size_t>((((ic * T + it) * H + iy) * W_in) + ix);
                                    size_t widx = static_cast<size_t>((((((oc * in_c + ic) * kt + dt) * kh + dy) * kw) + dx));
                                    acc += static_cast<double>(in[iidx]) * static_cast<double>(W[widx]);
                                }
                            }
                        }
                    }
                    conv[static_cast<size_t>((((oc * T + t) * H + y) * W_in) + x)] =
                        (acc > 0.0) ? static_cast<float>(acc) : 0.0f;
                }
            }
        }
    }

    std::vector<float> pooled(static_cast<size_t>(out_c * out_T * out_H * out_W), 0.0f);
    for (int oc = 0; oc < out_c; ++oc) {
        for (int pt_i = 0; pt_i < out_T; ++pt_i) {
            for (int ph_i = 0; ph_i < out_H; ++ph_i) {
                for (int pw_i = 0; pw_i < out_W; ++pw_i) {
                    float m = 0.0f;
                    for (int dt = 0; dt < 2 && pt_i * 2 + dt < T; ++dt) {
                        for (int dy = 0; dy < 2 && ph_i * 2 + dy < H; ++dy) {
                            for (int dx = 0; dx < 2 && pw_i * 2 + dx < W_in; ++dx) {
                                float v = conv[static_cast<size_t>(
                                    (((oc * T + (pt_i * 2 + dt)) * H + (ph_i * 2 + dy)) * W_in) + (pw_i * 2 + dx))];
                                if (v > m) m = v;
                            }
                        }
                    }
                    pooled[static_cast<size_t>((((oc * out_T + pt_i) * out_H + ph_i) * out_W) + pw_i)] = m;
                }
            }
        }
    }
    return pooled;
}

JsonValue ModalityPrediction::to_json() const {
    JsonValue obj = JsonValue::object();
    obj["condition"] = condition;
    obj["confidence"] = confidence;
    JsonValue sc = JsonValue::array();
    for (double s : scores) sc.push_back(s);
    obj["scores"] = std::move(sc);
    obj["modality"] = modality;
    if (mock) obj["mock"] = true;
    return obj;
}

/* ── BackendAudioModel ──────────────────────────────────────────────────── */

BackendAudioModel::BackendAudioModel(const std::string &weights_path) {
    if (!weights_path.empty()) load(weights_path);
}

void BackendAudioModel::init_default_weights(uint64_t seed) {
    AvchonRng rng;
    avchon_rng_seed(&rng, seed);
    c1_.init(1, 32, 3, rng);
    c2_.init(32, 64, 3, rng);
    c3_.init(64, 128, 3, rng);
    d1_.init(128, 256, rng);
    d2_.init(256, 128, rng);
    d3_.init(128, AVCHON_BACKEND_NUM_CLASSES, rng);
    loaded_ = true;
}

bool BackendAudioModel::save(const std::string &path) const {
    if (!loaded_) return false;
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    const char magic[4] = {'A', 'V', 'A', 'M'};
    os.write(magic, 4);
    return write_vec(os, c1_.W) && write_vec(os, c1_.b) &&
           write_vec(os, c2_.W) && write_vec(os, c2_.b) &&
           write_vec(os, c3_.W) && write_vec(os, c3_.b) &&
           write_vec(os, d1_.W) && write_vec(os, d1_.b) &&
           write_vec(os, d2_.W) && write_vec(os, d2_.b) &&
           write_vec(os, d3_.W) && write_vec(os, d3_.b);
}

bool BackendAudioModel::load(const std::string &path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) return false;
    char magic[4] = {0};
    is.read(magic, 4);
    if (!is.good() || magic[0] != 'A' || magic[1] != 'V' || magic[2] != 'A' || magic[3] != 'M') {
        return false;
    }
    init_default_weights(1);
    loaded_ = read_vec(is, c1_.W) && read_vec(is, c1_.b) &&
              read_vec(is, c2_.W) && read_vec(is, c2_.b) &&
              read_vec(is, c3_.W) && read_vec(is, c3_.b) &&
              read_vec(is, d1_.W) && read_vec(is, d1_.b) &&
              read_vec(is, d2_.W) && read_vec(is, d2_.b) &&
              read_vec(is, d3_.W) && read_vec(is, d3_.b);
    return loaded_;
}

ModalityPrediction BackendAudioModel::predict_wav(const std::string &wav_path) const {
    if (!loaded_) return make_mock_prediction("audio", 11);
    int sr = 0;
    float *samples = nullptr;
    size_t n_samples = 0;
    if (avchon_wav_read_file(wav_path.c_str(), &sr, &samples, &n_samples) != AVCHON_OK) {
        return make_mock_prediction("audio", 12);
    }
    auto pred = predict_pcm(samples, n_samples, sr);
    free(samples);
    return pred;
}

ModalityPrediction BackendAudioModel::predict_pcm(const float *samples, size_t n_samples, int sample_rate) const {
    if (!loaded_ || !samples || n_samples == 0) return make_mock_prediction("audio", 13);

    float *mel_db = nullptr;
    size_t n_frames = 0;
    if (avchon_mel_spectrogram_db(samples, n_samples, sample_rate, 2048, 512, 128, &mel_db, &n_frames) != AVCHON_OK) {
        return make_mock_prediction("audio", 14);
    }

    // Downsample time axis if huge, and keep at least 8 frames for 3x2x2 pooling
    size_t target_frames = std::max<size_t>(8, std::min<size_t>(n_frames, 64));
    std::vector<float> input(128 * target_frames, 0.0f);
    for (size_t m = 0; m < 128; ++m) {
        for (size_t t = 0; t < target_frames; ++t) {
            size_t src_t = std::min(n_frames - 1, (t * n_frames) / target_frames);
            input[m * target_frames + t] = (mel_db[m * n_frames + src_t] + 80.0f) / 80.0f;
        }
    }
    free(mel_db);

    int h1 = 0, w1 = 0, h2 = 0, w2 = 0, h3 = 0, w3 = 0;
    auto x1 = c1_.forward_relu_pool(input, 128, static_cast<int>(target_frames), h1, w1);
    auto x2 = c2_.forward_relu_pool(x1, h1, w1, h2, w2);
    auto x3 = c3_.forward_relu_pool(x2, h2, w2, h3, w3);

    // GlobalAveragePooling2D over (h3 x w3)
    std::vector<float> gap(128, 0.0f);
    int hw = std::max(1, h3 * w3);
    for (int c = 0; c < 128; ++c) {
        double s = 0.0;
        for (int i = 0; i < hw; ++i) s += x3[static_cast<size_t>(c * hw + i)];
        gap[static_cast<size_t>(c)] = static_cast<float>(s / hw);
    }

    auto f1 = d1_.forward(gap, 1);
    for (float &v : f1) v = std::max(0.0f, v);
    auto f2 = d2_.forward(f1, 1);
    for (float &v : f2) v = std::max(0.0f, v);
    auto logits = d3_.forward(f2, 1);
    softmax_inplace(logits.data(), AVCHON_BACKEND_NUM_CLASSES);

    ModalityPrediction pred;
    pred.modality = "audio";
    pred.mock = false;
    pred.scores.assign(logits.begin(), logits.end());
    auto best_it = std::max_element(pred.scores.begin(), pred.scores.end());
    int best_idx = static_cast<int>(std::distance(pred.scores.begin(), best_it));
    pred.condition = AVCHON_BACKEND_CLASSES[best_idx];
    pred.confidence = *best_it;
    return pred;
}

/* ── BackendVideoModel ──────────────────────────────────────────────────── */

BackendVideoModel::BackendVideoModel(const std::string &weights_path) {
    if (!weights_path.empty()) load(weights_path);
}

void BackendVideoModel::init_default_weights(uint64_t seed) {
    AvchonRng rng;
    avchon_rng_seed(&rng, seed);
    c1_.init(3, 32, 3, rng);
    c2_.init(32, 64, 3, rng);
    c3_.init(64, 128, 3, rng);
    d1_.init(128, 256, rng);
    d2_.init(256, 128, rng);
    d3_.init(128, AVCHON_BACKEND_NUM_CLASSES, rng);
    loaded_ = true;
}

bool BackendVideoModel::save(const std::string &path) const {
    if (!loaded_) return false;
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    const char magic[4] = {'A', 'V', 'V', 'M'};
    os.write(magic, 4);
    return write_vec(os, c1_.W) && write_vec(os, c1_.b) &&
           write_vec(os, c2_.W) && write_vec(os, c2_.b) &&
           write_vec(os, c3_.W) && write_vec(os, c3_.b) &&
           write_vec(os, d1_.W) && write_vec(os, d1_.b) &&
           write_vec(os, d2_.W) && write_vec(os, d2_.b) &&
           write_vec(os, d3_.W) && write_vec(os, d3_.b);
}

bool BackendVideoModel::load(const std::string &path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) return false;
    char magic[4] = {0};
    is.read(magic, 4);
    if (!is.good() || magic[0] != 'A' || magic[1] != 'V' || magic[2] != 'V' || magic[3] != 'M') {
        return false;
    }
    init_default_weights(2);
    loaded_ = read_vec(is, c1_.W) && read_vec(is, c1_.b) &&
              read_vec(is, c2_.W) && read_vec(is, c2_.b) &&
              read_vec(is, c3_.W) && read_vec(is, c3_.b) &&
              read_vec(is, d1_.W) && read_vec(is, d1_.b) &&
              read_vec(is, d2_.W) && read_vec(is, d2_.b) &&
              read_vec(is, d3_.W) && read_vec(is, d3_.b);
    return loaded_;
}

ModalityPrediction BackendVideoModel::predict_frames(const std::vector<float> &frames_thwc, int T, int H, int W) const {
    if (!loaded_ || frames_thwc.size() != static_cast<size_t>(3 * T * H * W)) {
        return make_mock_prediction("video", 21);
    }
    int t1 = 0, h1 = 0, w1 = 0;
    int t2 = 0, h2 = 0, w2 = 0;
    int t3 = 0, h3 = 0, w3 = 0;
    auto x1 = c1_.forward_relu_pool(frames_thwc, T, H, W, t1, h1, w1);
    auto x2 = c2_.forward_relu_pool(x1, t1, h1, w1, t2, h2, w2);
    auto x3 = c3_.forward_relu_pool(x2, t2, h2, w2, t3, h3, w3);

    int vol = std::max(1, t3 * h3 * w3);
    std::vector<float> gap(128, 0.0f);
    for (int c = 0; c < 128; ++c) {
        double s = 0.0;
        for (int i = 0; i < vol; ++i) s += x3[static_cast<size_t>(c * vol + i)];
        gap[static_cast<size_t>(c)] = static_cast<float>(s / vol);
    }

    auto f1 = d1_.forward(gap, 1);
    for (float &v : f1) v = std::max(0.0f, v);
    auto f2 = d2_.forward(f1, 1);
    for (float &v : f2) v = std::max(0.0f, v);
    auto logits = d3_.forward(f2, 1);
    softmax_inplace(logits.data(), AVCHON_BACKEND_NUM_CLASSES);

    ModalityPrediction pred;
    pred.modality = "video";
    pred.mock = false;
    pred.scores.assign(logits.begin(), logits.end());
    auto best_it = std::max_element(pred.scores.begin(), pred.scores.end());
    int best_idx = static_cast<int>(std::distance(pred.scores.begin(), best_it));
    pred.condition = AVCHON_BACKEND_CLASSES[best_idx];
    pred.confidence = *best_it;
    return pred;
}

ModalityPrediction BackendVideoModel::predict_file_or_mock(const std::string &) const {
    return make_mock_prediction("video", 22);
}

/* ── BackendSensorModel ─────────────────────────────────────────────────── */

BackendSensorModel::BackendSensorModel(const std::string &weights_path) {
    if (!weights_path.empty()) load(weights_path);
}

double BackendSensorModel::train(const std::vector<std::vector<float>> &X,
                                 const std::vector<int> &y,
                                 int epochs,
                                 int batch_size,
                                 float lr,
                                 uint64_t seed) {
    if (X.empty() || X.size() != y.size()) return 0.0;
    const int in_dim = AVCHON_BACKEND_SENSOR_FEATURES;
    size_t n = X.size();

    mean_.assign(in_dim, 0.0f);
    inv_std_.assign(in_dim, 1.0f);
    for (const auto &row : X) {
        for (int j = 0; j < in_dim; ++j) mean_[j] += row[j];
    }
    for (int j = 0; j < in_dim; ++j) mean_[j] /= static_cast<float>(n);
    std::vector<double> var(in_dim, 0.0);
    for (const auto &row : X) {
        for (int j = 0; j < in_dim; ++j) {
            double d = row[j] - mean_[j];
            var[j] += d * d;
        }
    }
    for (int j = 0; j < in_dim; ++j) {
        double s = std::sqrt(var[j] / static_cast<double>(n));
        inv_std_[j] = static_cast<float>(1.0 / (s + 1e-8));
    }

    std::vector<std::vector<float>> Xn(n, std::vector<float>(in_dim));
    for (size_t i = 0; i < n; ++i) {
        for (int j = 0; j < in_dim; ++j) {
            Xn[i][j] = (X[i][j] - mean_[j]) * inv_std_[j];
        }
    }

    AvchonRng rng;
    avchon_rng_seed(&rng, seed);
    d1_.init(in_dim, 128, rng);
    d2_.init(128, 64, rng);
    d3_.init(64, 32, rng);
    d4_.init(32, AVCHON_BACKEND_NUM_CLASSES, rng);

    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);

    int step = 0;
    for (int ep = 0; ep < epochs; ++ep) {
        for (size_t i = n; i > 1; --i) {
            size_t j = static_cast<size_t>(avchon_rng_u64(&rng) % i);
            std::swap(order[i - 1], order[j]);
        }

        for (size_t start = 0; start < n; start += static_cast<size_t>(batch_size)) {
            int bs = static_cast<int>(std::min(static_cast<size_t>(batch_size), n - start));
            std::vector<float> xb(static_cast<size_t>(bs * in_dim));
            for (int b = 0; b < bs; ++b) {
                const auto &row = Xn[order[start + static_cast<size_t>(b)]];
                std::copy(row.begin(), row.end(), xb.begin() + b * in_dim);
            }

            auto z1 = d1_.forward(xb, bs);
            auto a1 = z1;
            for (float &v : a1) v = std::max(0.0f, v);

            auto z2 = d2_.forward(a1, bs);
            auto a2 = z2;
            for (float &v : a2) v = std::max(0.0f, v);

            auto z3 = d3_.forward(a2, bs);
            auto a3 = z3;
            for (float &v : a3) v = std::max(0.0f, v);

            auto probs = d4_.forward(a3, bs);
            for (int b = 0; b < bs; ++b) {
                softmax_inplace(&probs[static_cast<size_t>(b * AVCHON_BACKEND_NUM_CLASSES)],
                                AVCHON_BACKEND_NUM_CLASSES);
            }

            std::vector<float> g_logits = probs;
            for (int b = 0; b < bs; ++b) {
                int label = y[order[start + static_cast<size_t>(b)]];
                g_logits[static_cast<size_t>(b * AVCHON_BACKEND_NUM_CLASSES + label)] -= 1.0f;
            }

            ++step;
            std::vector<float> g_a3, g_a2, g_a1, g_x;
            d4_.backward_and_step(a3, g_logits, bs, lr, step, g_a3);
            for (size_t k = 0; k < g_a3.size(); ++k) {
                if (z3[k] <= 0.0f) g_a3[k] = 0.0f;
            }
            d3_.backward_and_step(a2, g_a3, bs, lr, step, g_a2);
            for (size_t k = 0; k < g_a2.size(); ++k) {
                if (z2[k] <= 0.0f) g_a2[k] = 0.0f;
            }
            d2_.backward_and_step(a1, g_a2, bs, lr, step, g_a1);
            for (size_t k = 0; k < g_a1.size(); ++k) {
                if (z1[k] <= 0.0f) g_a1[k] = 0.0f;
            }
            d1_.backward_and_step(xb, g_a1, bs, lr, step, g_x);
        }
    }

    loaded_ = true;

    // Training accuracy
    int correct = 0;
    for (size_t i = 0; i < n; ++i) {
        auto a1 = d1_.forward(Xn[i], 1);
        for (float &v : a1) v = std::max(0.0f, v);
        auto a2 = d2_.forward(a1, 1);
        for (float &v : a2) v = std::max(0.0f, v);
        auto a3 = d3_.forward(a2, 1);
        for (float &v : a3) v = std::max(0.0f, v);
        auto logits = d4_.forward(a3, 1);
        int pred = static_cast<int>(std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
        if (pred == y[i]) ++correct;
    }
    return static_cast<double>(correct) / static_cast<double>(n);
}

bool BackendSensorModel::save(const std::string &path) const {
    if (!loaded_) return false;
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    const char magic[4] = {'A', 'V', 'S', 'M'};
    os.write(magic, 4);
    return write_vec(os, mean_) && write_vec(os, inv_std_) &&
           write_vec(os, d1_.W) && write_vec(os, d1_.b) &&
           write_vec(os, d2_.W) && write_vec(os, d2_.b) &&
           write_vec(os, d3_.W) && write_vec(os, d3_.b) &&
           write_vec(os, d4_.W) && write_vec(os, d4_.b);
}

bool BackendSensorModel::load(const std::string &path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) return false;
    char magic[4] = {0};
    is.read(magic, 4);
    if (!is.good() || magic[0] != 'A' || magic[1] != 'V' || magic[2] != 'S' || magic[3] != 'M') {
        return false;
    }
    AvchonRng rng;
    avchon_rng_seed(&rng, 1);
    d1_.init(AVCHON_BACKEND_SENSOR_FEATURES, 128, rng);
    d2_.init(128, 64, rng);
    d3_.init(64, 32, rng);
    d4_.init(32, AVCHON_BACKEND_NUM_CLASSES, rng);

    loaded_ = read_vec(is, mean_) && read_vec(is, inv_std_) &&
              read_vec(is, d1_.W) && read_vec(is, d1_.b) &&
              read_vec(is, d2_.W) && read_vec(is, d2_.b) &&
              read_vec(is, d3_.W) && read_vec(is, d3_.b) &&
              read_vec(is, d4_.W) && read_vec(is, d4_.b);
    return loaded_;
}

ModalityPrediction BackendSensorModel::predict_json(const JsonValue &sensor_json) const {
    if (!sensor_json.is_object()) return make_mock_prediction("sensor", 31);
    auto extract_axis = [&](const char *k) {
        std::vector<double> out;
        const auto &v = sensor_json.get(k);
        if (v.is_array()) {
            for (const auto &el : v.as_array()) out.push_back(el.as_number());
        } else if (v.is_number()) {
            out.push_back(v.as_number());
        }
        return out;
    };
    return predict_axes(extract_axis("x"), extract_axis("y"), extract_axis("z"));
}

ModalityPrediction BackendSensorModel::predict_axes(const std::vector<double> &x,
                                                    const std::vector<double> &y,
                                                    const std::vector<double> &z) const {
    if (!loaded_ || x.empty() || y.empty() || z.empty()) {
        return make_mock_prediction("sensor", 32);
    }
    size_t n = std::min({x.size(), y.size(), z.size()});
    float feat[AVCHON_BACKEND_SENSOR_FEATURES];
    if (avchon_sensor_extract_features_3axis(x.data(), y.data(), z.data(), n, feat) != AVCHON_OK) {
        return make_mock_prediction("sensor", 33);
    }

    std::vector<float> xf(AVCHON_BACKEND_SENSOR_FEATURES);
    for (int j = 0; j < AVCHON_BACKEND_SENSOR_FEATURES; ++j) {
        xf[static_cast<size_t>(j)] = (feat[j] - mean_[static_cast<size_t>(j)]) * inv_std_[static_cast<size_t>(j)];
    }

    auto a1 = d1_.forward(xf, 1);
    for (float &v : a1) v = std::max(0.0f, v);
    auto a2 = d2_.forward(a1, 1);
    for (float &v : a2) v = std::max(0.0f, v);
    auto a3 = d3_.forward(a2, 1);
    for (float &v : a3) v = std::max(0.0f, v);
    auto logits = d4_.forward(a3, 1);
    softmax_inplace(logits.data(), AVCHON_BACKEND_NUM_CLASSES);

    ModalityPrediction pred;
    pred.modality = "sensor";
    pred.mock = false;
    pred.scores.assign(logits.begin(), logits.end());
    auto best_it = std::max_element(pred.scores.begin(), pred.scores.end());
    int best_idx = static_cast<int>(std::distance(pred.scores.begin(), best_it));
    pred.condition = AVCHON_BACKEND_CLASSES[best_idx];
    pred.confidence = *best_it;
    return pred;
}

/* ── ModelManager ───────────────────────────────────────────────────────── */

void ModelManager::load_models(const std::string &weights_dir) {
    fs::path dir(weights_dir);
    audio_.load((dir / "audio_model.avm").string());
    video_.load((dir / "video_model.avm").string());
    sensor_.load((dir / "sensor_model.avm").string());
}

EnsemblePrediction ModelManager::ensemble_predict(const ModalityPrediction *audio,
                                                  const ModalityPrediction *video,
                                                  const ModalityPrediction *sensor) const {
    std::vector<double> scores(AVCHON_BACKEND_NUM_CLASSES, 0.0);
    double total_weight = 0.0;

    auto add = [&](const ModalityPrediction *p, double w) {
        if (!p || p->scores.size() != AVCHON_BACKEND_NUM_CLASSES) return;
        for (int i = 0; i < AVCHON_BACKEND_NUM_CLASSES; ++i) {
            scores[static_cast<size_t>(i)] += p->scores[static_cast<size_t>(i)] * w;
        }
        total_weight += w;
    };

    add(audio, AVCHON_BACKEND_AUDIO_WEIGHT);
    add(video, AVCHON_BACKEND_VIDEO_WEIGHT);
    add(sensor, AVCHON_BACKEND_SENSOR_WEIGHT);

    EnsemblePrediction out;
    if (total_weight == 0.0) {
        out.condition = "unknown";
        out.confidence = 0.0;
        out.error = "No valid predictions";
        return out;
    }

    for (double &s : scores) s /= total_weight;
    auto best_it = std::max_element(scores.begin(), scores.end());
    int best_idx = static_cast<int>(std::distance(scores.begin(), best_it));
    out.condition = AVCHON_BACKEND_CLASSES[best_idx];
    out.confidence = *best_it;
    out.scores = std::move(scores);
    out.meets_threshold = out.confidence >= AVCHON_BACKEND_CONFIDENCE_THRESHOLD;
    return out;
}

JsonValue ModelManager::get_status() const {
    JsonValue obj = JsonValue::object();
    obj["audio_model_loaded"] = audio_.is_loaded();
    obj["video_model_loaded"] = video_.is_loaded();
    obj["sensor_model_loaded"] = sensor_.is_loaded();
    obj["ensemble_ready"] = audio_.is_loaded() && video_.is_loaded() && sensor_.is_loaded();
    return obj;
}

/* ── DatasetGenerator ───────────────────────────────────────────────────── */

bool DatasetGenerator::generate_synthetic_audio(const std::string &condition,
                                                int num_samples,
                                                const std::string &output_dir) {
    fs::path dir = fs::path(output_dir) / condition;
    fs::create_directories(dir);
    AvchonRng rng;
    avchon_rng_seed(&rng, 7001);

    int sr = 22050;
    size_t n = static_cast<size_t>(sr * 2); // 2s WAV per synthetic sample
    std::vector<float> buf(n);
    for (int i = 0; i < num_samples; ++i) {
        for (size_t k = 0; k < n; ++k) {
            buf[k] = static_cast<float>(avchon_rng_normal(&rng) * 0.25);
        }
        char fname[64];
        std::snprintf(fname, sizeof(fname), "sample_%04d.wav", i);
        if (avchon_wav_write_file((dir / fname).string().c_str(), sr, buf.data(), n) != AVCHON_OK) {
            return false;
        }
    }
    return true;
}

bool DatasetGenerator::generate_synthetic_sensor(const std::string &condition,
                                                 int num_samples,
                                                 const std::string &output_dir) {
    fs::path dir(output_dir);
    fs::create_directories(dir);
    AvchonRng rng;
    avchon_rng_seed(&rng, 7002);

    int cls_id = avchon_backend_class_from_name(condition.c_str());
    double bias = (cls_id >= 0) ? (cls_id * 0.35) : 0.0;

    JsonValue arr = JsonValue::array();
    for (int i = 0; i < num_samples; ++i) {
        JsonValue rec = JsonValue::object();
        char idbuf[32];
        std::snprintf(idbuf, sizeof(idbuf), "sample_%04d", i);
        rec["id"] = std::string(idbuf);
        rec["condition"] = condition;
        JsonValue xa = JsonValue::array(), ya = JsonValue::array(), za = JsonValue::array();
        for (int k = 0; k < 200; ++k) {
            xa.push_back(bias + avchon_rng_normal(&rng));
            ya.push_back(bias * 0.5 + avchon_rng_normal(&rng));
            za.push_back(9.81 + bias * 0.2 + avchon_rng_normal(&rng));
        }
        rec["x"] = std::move(xa);
        rec["y"] = std::move(ya);
        rec["z"] = std::move(za);
        arr.push_back(std::move(rec));
    }

    std::ofstream os(dir / "sensor_data.json");
    if (!os) return false;
    os << arr.dump(2);
    return os.good();
}

JsonValue DatasetGenerator::create_manifest(const std::string &data_dir) {
    auto scan = [](const fs::path &p) {
        JsonValue res = JsonValue::object();
        if (!fs::exists(p)) return res;
        for (const auto &entry : fs::directory_iterator(p)) {
            if (entry.is_directory()) {
                int cnt = 0;
                for (const auto &f : fs::directory_iterator(entry.path())) {
                    (void)f;
                    ++cnt;
                }
                res[entry.path().filename().string()] = cnt;
            }
        }
        return res;
    };
    JsonValue manifest = JsonValue::object();
    manifest["audio"] = scan(fs::path(data_dir) / "raw" / "audio");
    manifest["video"] = scan(fs::path(data_dir) / "raw" / "video");
    manifest["sensor"] = scan(fs::path(data_dir) / "raw" / "sensor");

    fs::create_directories(data_dir);
    std::ofstream os(fs::path(data_dir) / "manifest.json");
    if (os) os << manifest.dump(2);
    return manifest;
}

} // namespace avchon
