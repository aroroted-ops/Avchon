#ifndef AVCHON_JSON_HPP
#define AVCHON_JSON_HPP

#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace avchon {

class JsonValue {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue>;

    JsonValue() : type_(Type::Null) {}
    JsonValue(std::nullptr_t) : type_(Type::Null) {}
    JsonValue(bool b) : type_(Type::Bool), bool_(b) {}
    JsonValue(int i) : type_(Type::Number), num_(static_cast<double>(i)) {}
    JsonValue(double d) : type_(Type::Number), num_(d) {}
    JsonValue(const char *s) : type_(Type::String), str_(s ? s : "") {}
    JsonValue(std::string s) : type_(Type::String), str_(std::move(s)) {}
    JsonValue(Array arr) : type_(Type::Array), arr_(std::move(arr)) {}
    JsonValue(Object obj) : type_(Type::Object), obj_(std::move(obj)) {}

    static JsonValue array() { return JsonValue(Array{}); }
    static JsonValue object() { return JsonValue(Object{}); }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool(bool def = false) const { return is_bool() ? bool_ : def; }
    double as_number(double def = 0.0) const { return is_number() ? num_ : def; }
    int as_int(int def = 0) const { return is_number() ? static_cast<int>(num_) : def; }
    const std::string &as_string() const { return str_; }
    const Array &as_array() const { return arr_; }
    Array &as_array() { return arr_; }
    const Object &as_object() const { return obj_; }
    Object &as_object() { return obj_; }

    bool contains(const std::string &k) const {
        return is_object() && obj_.find(k) != obj_.end();
    }

    const JsonValue &get(const std::string &k) const {
        static const JsonValue kNull;
        if (!is_object()) return kNull;
        auto it = obj_.find(k);
        return (it != obj_.end()) ? it->second : kNull;
    }

    JsonValue &operator[](const std::string &k) {
        if (type_ != Type::Object) {
            type_ = Type::Object;
            obj_.clear();
        }
        return obj_[k];
    }

    void push_back(JsonValue v) {
        if (type_ != Type::Array) {
            type_ = Type::Array;
            arr_.clear();
        }
        arr_.push_back(std::move(v));
    }

    std::string dump(int indent = -1) const;
    static JsonValue parse(const std::string &text);

private:
    Type type_;
    bool bool_ = false;
    double num_ = 0.0;
    std::string str_;
    Array arr_;
    Object obj_;

    void dump_impl(std::string &out, int indent, int depth) const;
};

} // namespace avchon

#endif // AVCHON_JSON_HPP
