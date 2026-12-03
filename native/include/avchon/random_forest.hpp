#ifndef AVCHON_RANDOM_FOREST_HPP
#define AVCHON_RANDOM_FOREST_HPP

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace avchon {

class StandardScaler {
public:
    void fit(const std::vector<std::vector<float>> &X);
    std::vector<float> transform_row(const std::vector<float> &x) const;
    std::vector<std::vector<float>> transform(const std::vector<std::vector<float>> &X) const;

    bool save(std::ostream &os) const;
    bool load(std::istream &is);

    size_t num_features() const { return mean_.size(); }

private:
    std::vector<double> mean_;
    std::vector<double> inv_std_;
};

struct TreeNode {
    int32_t feature = -1;     // -1 => leaf
    float threshold = 0.0f;
    int32_t left = -1;
    int32_t right = -1;
    std::vector<float> probs; // populated for leaves
};

class DecisionTreeClassifier {
public:
    void fit(const std::vector<std::vector<float>> &X,
             const std::vector<int> &y,
             const std::vector<double> &sample_weights,
             const std::vector<size_t> &sample_indices,
             int n_classes,
             int min_samples_split,
             int max_features,
             uint64_t seed);

    std::vector<float> predict_proba_row(const std::vector<float> &x) const;

    bool save(std::ostream &os) const;
    bool load(std::istream &is, int n_classes);

private:
    std::vector<TreeNode> nodes_;
    int n_classes_ = 0;
};

class RandomForestClassifier {
public:
    RandomForestClassifier(int n_estimators = 300,
                           int min_samples_split = 4,
                           bool class_weight_balanced = true,
                           uint64_t random_state = 42);

    void fit(const std::vector<std::vector<float>> &X,
             const std::vector<int> &y,
             int n_classes);

    std::vector<double> predict_proba_row(const std::vector<float> &x) const;
    int predict_row(const std::vector<float> &x) const;
    std::vector<int> predict(const std::vector<std::vector<float>> &X) const;

    bool save_file(const std::string &path) const;
    bool load_file(const std::string &path);

    int n_classes() const { return n_classes_; }
    size_t n_features() const { return scaler_.num_features(); }
    bool is_trained() const { return !trees_.empty(); }

private:
    int n_estimators_;
    int min_samples_split_;
    bool class_weight_balanced_;
    uint64_t random_state_;
    int n_classes_ = 0;
    StandardScaler scaler_;
    std::vector<DecisionTreeClassifier> trees_;
};

struct ClassMetric {
    std::string label;
    double precision = 0.0;
    double recall = 0.0;
    double f1 = 0.0;
    int support = 0;
};

struct ClassificationReport {
    double accuracy = 0.0;
    double macro_precision = 0.0;
    double macro_recall = 0.0;
    double macro_f1 = 0.0;
    double weighted_precision = 0.0;
    double weighted_recall = 0.0;
    double weighted_f1 = 0.0;
    int total_support = 0;
    std::vector<ClassMetric> per_class;
};

ClassificationReport compute_classification_report(
    const std::vector<int> &y_true,
    const std::vector<int> &y_pred,
    const std::vector<std::string> &class_names);

} // namespace avchon

#endif // AVCHON_RANDOM_FOREST_HPP
