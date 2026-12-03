#include "avchon/random_forest.hpp"
#include "avchon/common.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>

namespace avchon {

void StandardScaler::fit(const std::vector<std::vector<float>> &X) {
    if (X.empty()) return;
    size_t d = X[0].size();
    size_t n = X.size();
    mean_.assign(d, 0.0);
    inv_std_.assign(d, 1.0);

    for (const auto &row : X) {
        for (size_t j = 0; j < d; ++j) {
            mean_[j] += static_cast<double>(row[j]);
        }
    }
    for (size_t j = 0; j < d; ++j) mean_[j] /= static_cast<double>(n);

    std::vector<double> var(d, 0.0);
    for (const auto &row : X) {
        for (size_t j = 0; j < d; ++j) {
            double diff = static_cast<double>(row[j]) - mean_[j];
            var[j] += diff * diff;
        }
    }
    for (size_t j = 0; j < d; ++j) {
        double s = std::sqrt(var[j] / static_cast<double>(n));
        inv_std_[j] = (s > 1e-12) ? (1.0 / s) : 1.0;
    }
}

std::vector<float> StandardScaler::transform_row(const std::vector<float> &x) const {
    std::vector<float> out(x.size());
    for (size_t j = 0; j < x.size(); ++j) {
        out[j] = static_cast<float>((static_cast<double>(x[j]) - mean_[j]) * inv_std_[j]);
    }
    return out;
}

std::vector<std::vector<float>> StandardScaler::transform(const std::vector<std::vector<float>> &X) const {
    std::vector<std::vector<float>> out;
    out.reserve(X.size());
    for (const auto &row : X) out.push_back(transform_row(row));
    return out;
}

bool StandardScaler::save(std::ostream &os) const {
    uint32_t d = static_cast<uint32_t>(mean_.size());
    os.write(reinterpret_cast<const char *>(&d), sizeof(d));
    if (d > 0) {
        os.write(reinterpret_cast<const char *>(mean_.data()), d * sizeof(double));
        os.write(reinterpret_cast<const char *>(inv_std_.data()), d * sizeof(double));
    }
    return os.good();
}

bool StandardScaler::load(std::istream &is) {
    uint32_t d = 0;
    is.read(reinterpret_cast<char *>(&d), sizeof(d));
    if (!is.good()) return false;
    mean_.resize(d);
    inv_std_.resize(d);
    if (d > 0) {
        is.read(reinterpret_cast<char *>(mean_.data()), d * sizeof(double));
        is.read(reinterpret_cast<char *>(inv_std_.data()), d * sizeof(double));
    }
    return is.good();
}

namespace {

double gini_from_counts(const std::vector<double> &counts, double total) {
    if (total <= 0.0) return 0.0;
    double sum_sq = 0.0;
    for (double c : counts) {
        double p = c / total;
        sum_sq += p * p;
    }
    return 1.0 - sum_sq;
}

} // namespace

void DecisionTreeClassifier::fit(const std::vector<std::vector<float>> &X,
                                 const std::vector<int> &y,
                                 const std::vector<double> &sample_weights,
                                 const std::vector<size_t> &sample_indices,
                                 int n_classes,
                                 int min_samples_split,
                                 int max_features,
                                 uint64_t seed) {
    nodes_.clear();
    n_classes_ = n_classes;
    if (sample_indices.empty() || X.empty()) return;

    int d = static_cast<int>(X[0].size());
    AvchonRng rng;
    avchon_rng_seed(&rng, seed);

    std::vector<int> feat_pool(static_cast<size_t>(d));
    std::iota(feat_pool.begin(), feat_pool.end(), 0);

    auto build = [&](auto &self, const std::vector<size_t> &indices) -> int32_t {
        TreeNode node;
        std::vector<double> class_w(static_cast<size_t>(n_classes), 0.0);
        double total_w = 0.0;
        for (size_t idx : indices) {
            int c = y[idx];
            double w = sample_weights[idx];
            class_w[static_cast<size_t>(c)] += w;
            total_w += w;
        }

        double parent_gini = gini_from_counts(class_w, total_w);
        bool pure = false;
        int non_zero = 0;
        for (double cw : class_w) {
            if (cw > 0.0) ++non_zero;
        }
        if (non_zero <= 1) pure = true;

        if (pure || static_cast<int>(indices.size()) < min_samples_split) {
            node.probs.resize(static_cast<size_t>(n_classes));
            for (int c = 0; c < n_classes; ++c) {
                node.probs[static_cast<size_t>(c)] =
                    (total_w > 0.0) ? static_cast<float>(class_w[static_cast<size_t>(c)] / total_w) : 0.0f;
            }
            int32_t id = static_cast<int32_t>(nodes_.size());
            nodes_.push_back(std::move(node));
            return id;
        }

        // Fisher-Yates partial shuffle for max_features candidate features
        for (int i = 0; i < max_features && i < d; ++i) {
            int j = i + static_cast<int>(avchon_rng_u64(&rng) % static_cast<uint64_t>(d - i));
            std::swap(feat_pool[static_cast<size_t>(i)], feat_pool[static_cast<size_t>(j)]);
        }

        int best_feat = -1;
        float best_thresh = 0.0f;
        double best_gain = 1e-12;

        std::vector<size_t> sorted = indices;
        std::vector<double> left_w(static_cast<size_t>(n_classes));
        std::vector<double> right_w(static_cast<size_t>(n_classes));

        int k_feats = std::min(max_features, d);
        for (int fi = 0; fi < k_feats; ++fi) {
            int f = feat_pool[static_cast<size_t>(fi)];
            std::sort(sorted.begin(), sorted.end(), [&](size_t a, size_t b) {
                return X[a][static_cast<size_t>(f)] < X[b][static_cast<size_t>(f)];
            });

            std::fill(left_w.begin(), left_w.end(), 0.0);
            right_w = class_w;
            double lw = 0.0;
            double rw = total_w;

            for (size_t i = 0; i + 1 < sorted.size(); ++i) {
                size_t idx = sorted[i];
                int c = y[idx];
                double w = sample_weights[idx];
                left_w[static_cast<size_t>(c)] += w;
                right_w[static_cast<size_t>(c)] -= w;
                lw += w;
                rw -= w;

                float v0 = X[idx][static_cast<size_t>(f)];
                float v1 = X[sorted[i + 1]][static_cast<size_t>(f)];
                if (v1 - v0 <= 1e-7f) continue;

                double g_left = gini_from_counts(left_w, lw);
                double g_right = gini_from_counts(right_w, rw);
                double weighted_gini = (lw / total_w) * g_left + (rw / total_w) * g_right;
                double gain = parent_gini - weighted_gini;
                if (gain > best_gain) {
                    best_gain = gain;
                    best_feat = f;
                    best_thresh = 0.5f * (v0 + v1);
                }
            }
        }

        if (best_feat < 0) {
            node.probs.resize(static_cast<size_t>(n_classes));
            for (int c = 0; c < n_classes; ++c) {
                node.probs[static_cast<size_t>(c)] =
                    (total_w > 0.0) ? static_cast<float>(class_w[static_cast<size_t>(c)] / total_w) : 0.0f;
            }
            int32_t id = static_cast<int32_t>(nodes_.size());
            nodes_.push_back(std::move(node));
            return id;
        }

        std::vector<size_t> left_idx, right_idx;
        left_idx.reserve(indices.size() / 2);
        right_idx.reserve(indices.size() / 2);
        for (size_t idx : indices) {
            if (X[idx][static_cast<size_t>(best_feat)] <= best_thresh) {
                left_idx.push_back(idx);
            } else {
                right_idx.push_back(idx);
            }
        }

        if (left_idx.empty() || right_idx.empty()) {
            node.probs.resize(static_cast<size_t>(n_classes));
            for (int c = 0; c < n_classes; ++c) {
                node.probs[static_cast<size_t>(c)] =
                    (total_w > 0.0) ? static_cast<float>(class_w[static_cast<size_t>(c)] / total_w) : 0.0f;
            }
            int32_t id = static_cast<int32_t>(nodes_.size());
            nodes_.push_back(std::move(node));
            return id;
        }

        int32_t id = static_cast<int32_t>(nodes_.size());
        nodes_.push_back(TreeNode{});
        int32_t left_id = self(self, left_idx);
        int32_t right_id = self(self, right_idx);
        nodes_[static_cast<size_t>(id)].feature = best_feat;
        nodes_[static_cast<size_t>(id)].threshold = best_thresh;
        nodes_[static_cast<size_t>(id)].left = left_id;
        nodes_[static_cast<size_t>(id)].right = right_id;
        return id;
    };

    build(build, sample_indices);
}

std::vector<float> DecisionTreeClassifier::predict_proba_row(const std::vector<float> &x) const {
    if (nodes_.empty()) return std::vector<float>(static_cast<size_t>(n_classes_), 0.0f);
    int32_t idx = 0;
    while (idx >= 0) {
        const TreeNode &n = nodes_[static_cast<size_t>(idx)];
        if (n.feature < 0) return n.probs;
        idx = (x[static_cast<size_t>(n.feature)] <= n.threshold) ? n.left : n.right;
    }
    return std::vector<float>(static_cast<size_t>(n_classes_), 0.0f);
}

bool DecisionTreeClassifier::save(std::ostream &os) const {
    uint32_t n = static_cast<uint32_t>(nodes_.size());
    os.write(reinterpret_cast<const char *>(&n), sizeof(n));
    for (const auto &node : nodes_) {
        os.write(reinterpret_cast<const char *>(&node.feature), sizeof(node.feature));
        os.write(reinterpret_cast<const char *>(&node.threshold), sizeof(node.threshold));
        os.write(reinterpret_cast<const char *>(&node.left), sizeof(node.left));
        os.write(reinterpret_cast<const char *>(&node.right), sizeof(node.right));
        uint8_t has_probs = node.probs.empty() ? 0 : 1;
        os.write(reinterpret_cast<const char *>(&has_probs), sizeof(has_probs));
        if (has_probs) {
            os.write(reinterpret_cast<const char *>(node.probs.data()),
                     static_cast<std::streamsize>(node.probs.size() * sizeof(float)));
        }
    }
    return os.good();
}

bool DecisionTreeClassifier::load(std::istream &is, int n_classes) {
    n_classes_ = n_classes;
    uint32_t n = 0;
    is.read(reinterpret_cast<char *>(&n), sizeof(n));
    if (!is.good()) return false;
    nodes_.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        TreeNode &node = nodes_[i];
        is.read(reinterpret_cast<char *>(&node.feature), sizeof(node.feature));
        is.read(reinterpret_cast<char *>(&node.threshold), sizeof(node.threshold));
        is.read(reinterpret_cast<char *>(&node.left), sizeof(node.left));
        is.read(reinterpret_cast<char *>(&node.right), sizeof(node.right));
        uint8_t has_probs = 0;
        is.read(reinterpret_cast<char *>(&has_probs), sizeof(has_probs));
        if (has_probs) {
            node.probs.resize(static_cast<size_t>(n_classes));
            is.read(reinterpret_cast<char *>(node.probs.data()),
                    static_cast<std::streamsize>(node.probs.size() * sizeof(float)));
        }
    }
    return is.good();
}

RandomForestClassifier::RandomForestClassifier(int n_estimators,
                                               int min_samples_split,
                                               bool class_weight_balanced,
                                               uint64_t random_state)
    : n_estimators_(n_estimators),
      min_samples_split_(min_samples_split),
      class_weight_balanced_(class_weight_balanced),
      random_state_(random_state) {}

void RandomForestClassifier::fit(const std::vector<std::vector<float>> &X,
                                 const std::vector<int> &y,
                                 int n_classes) {
    n_classes_ = n_classes;
    trees_.clear();
    if (X.empty() || X.size() != y.size() || n_classes <= 0) return;

    scaler_.fit(X);
    auto Xs = scaler_.transform(X);

    size_t n = Xs.size();
    int d = static_cast<int>(Xs[0].size());
    int max_features = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(d))));

    std::vector<double> class_counts(static_cast<size_t>(n_classes), 0.0);
    for (int label : y) {
        if (label >= 0 && label < n_classes) class_counts[static_cast<size_t>(label)] += 1.0;
    }

    std::vector<double> sample_weights(n, 1.0);
    if (class_weight_balanced_) {
        for (size_t i = 0; i < n; ++i) {
            double c = class_counts[static_cast<size_t>(y[i])];
            sample_weights[i] = (c > 0.0) ? (static_cast<double>(n) / (static_cast<double>(n_classes) * c)) : 1.0;
        }
    }

    AvchonRng rng;
    avchon_rng_seed(&rng, random_state_);

    trees_.resize(static_cast<size_t>(n_estimators_));
    for (int t = 0; t < n_estimators_; ++t) {
        std::vector<size_t> boot(n);
        for (size_t i = 0; i < n; ++i) {
            boot[i] = static_cast<size_t>(avchon_rng_u64(&rng) % n);
        }
        trees_[static_cast<size_t>(t)].fit(
            Xs, y, sample_weights, boot, n_classes,
            min_samples_split_, max_features,
            random_state_ + static_cast<uint64_t>(t + 1) * 0x9e3779b97f4a7c15ULL);
    }
}

std::vector<double> RandomForestClassifier::predict_proba_row(const std::vector<float> &x) const {
    std::vector<double> avg(static_cast<size_t>(n_classes_), 0.0);
    if (trees_.empty()) return avg;

    auto xs = scaler_.transform_row(x);
    for (const auto &tree : trees_) {
        auto p = tree.predict_proba_row(xs);
        for (int c = 0; c < n_classes_; ++c) {
            avg[static_cast<size_t>(c)] += static_cast<double>(p[static_cast<size_t>(c)]);
        }
    }
    double inv_t = 1.0 / static_cast<double>(trees_.size());
    double sum = 0.0;
    for (double &v : avg) {
        v *= inv_t;
        sum += v;
    }
    if (sum > 0.0) {
        for (double &v : avg) v /= sum;
    }
    return avg;
}

int RandomForestClassifier::predict_row(const std::vector<float> &x) const {
    auto p = predict_proba_row(x);
    return static_cast<int>(std::distance(p.begin(), std::max_element(p.begin(), p.end())));
}

std::vector<int> RandomForestClassifier::predict(const std::vector<std::vector<float>> &X) const {
    std::vector<int> out;
    out.reserve(X.size());
    for (const auto &row : X) out.push_back(predict_row(row));
    return out;
}

bool RandomForestClassifier::save_file(const std::string &path) const {
    if (trees_.empty()) return false;
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    const char magic[4] = {'A', 'V', 'R', 'F'};
    os.write(magic, 4);
    int32_t nc = n_classes_;
    int32_t nt = static_cast<int32_t>(trees_.size());
    os.write(reinterpret_cast<const char *>(&nc), sizeof(nc));
    os.write(reinterpret_cast<const char *>(&nt), sizeof(nt));
    if (!scaler_.save(os)) return false;
    for (const auto &t : trees_) {
        if (!t.save(os)) return false;
    }
    return os.good();
}

bool RandomForestClassifier::load_file(const std::string &path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) return false;
    char magic[4] = {0};
    is.read(magic, 4);
    if (!is.good() || magic[0] != 'A' || magic[1] != 'V' || magic[2] != 'R' || magic[3] != 'F') {
        return false;
    }
    int32_t nc = 0, nt = 0;
    is.read(reinterpret_cast<char *>(&nc), sizeof(nc));
    is.read(reinterpret_cast<char *>(&nt), sizeof(nt));
    if (!is.good() || nc <= 0 || nt <= 0) return false;
    n_classes_ = nc;
    if (!scaler_.load(is)) return false;
    trees_.resize(static_cast<size_t>(nt));
    for (int i = 0; i < nt; ++i) {
        if (!trees_[static_cast<size_t>(i)].load(is, nc)) return false;
    }
    return true;
}

ClassificationReport compute_classification_report(
    const std::vector<int> &y_true,
    const std::vector<int> &y_pred,
    const std::vector<std::string> &class_names) {
    ClassificationReport rep;
    int nc = static_cast<int>(class_names.size());
    size_t n = std::min(y_true.size(), y_pred.size());
    rep.total_support = static_cast<int>(n);
    if (n == 0 || nc <= 0) return rep;

    std::vector<int> tp(static_cast<size_t>(nc), 0);
    std::vector<int> fp(static_cast<size_t>(nc), 0);
    std::vector<int> fn(static_cast<size_t>(nc), 0);
    std::vector<int> sup(static_cast<size_t>(nc), 0);
    int correct = 0;

    for (size_t i = 0; i < n; ++i) {
        int yt = y_true[i];
        int yp = y_pred[i];
        if (yt >= 0 && yt < nc) ++sup[static_cast<size_t>(yt)];
        if (yt == yp && yt >= 0 && yt < nc) {
            ++correct;
            ++tp[static_cast<size_t>(yt)];
        } else {
            if (yp >= 0 && yp < nc) ++fp[static_cast<size_t>(yp)];
            if (yt >= 0 && yt < nc) ++fn[static_cast<size_t>(yt)];
        }
    }

    rep.accuracy = static_cast<double>(correct) / static_cast<double>(n);
    for (int c = 0; c < nc; ++c) {
        ClassMetric m;
        m.label = class_names[static_cast<size_t>(c)];
        m.support = sup[static_cast<size_t>(c)];
        int tpc = tp[static_cast<size_t>(c)];
        int fpc = fp[static_cast<size_t>(c)];
        int fnc = fn[static_cast<size_t>(c)];
        m.precision = (tpc + fpc > 0) ? static_cast<double>(tpc) / static_cast<double>(tpc + fpc) : 0.0;
        m.recall = (tpc + fnc > 0) ? static_cast<double>(tpc) / static_cast<double>(tpc + fnc) : 0.0;
        m.f1 = (m.precision + m.recall > 0.0) ? (2.0 * m.precision * m.recall / (m.precision + m.recall)) : 0.0;
        rep.per_class.push_back(m);

        rep.macro_precision += m.precision;
        rep.macro_recall += m.recall;
        rep.macro_f1 += m.f1;
        rep.weighted_precision += m.precision * m.support;
        rep.weighted_recall += m.recall * m.support;
        rep.weighted_f1 += m.f1 * m.support;
    }

    rep.macro_precision /= static_cast<double>(nc);
    rep.macro_recall /= static_cast<double>(nc);
    rep.macro_f1 /= static_cast<double>(nc);
    rep.weighted_precision /= static_cast<double>(n);
    rep.weighted_recall /= static_cast<double>(n);
    rep.weighted_f1 /= static_cast<double>(n);
    return rep;
}

} // namespace avchon
