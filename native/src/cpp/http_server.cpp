#include "avchon/http_server.hpp"
#include "avchon/audio_analyzer.h"
#include "avchon/common.h"
#include "avchon/conditions.h"
#include "avchon/dsp.h"
#include "avchon/touch_analyzer.h"
#include "avchon/video_analyzer.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using SocketHandle = SOCKET;
static constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
static void close_socket_portable(SocketHandle s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using SocketHandle = int;
static constexpr SocketHandle kInvalidSocket = -1;
static void close_socket_portable(SocketHandle s) { close(s); }
#endif

namespace avchon {

namespace {

std::string to_lower(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string &s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

std::string url_decode(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '+' ) {
            out.push_back(' ');
        } else if (s[i] == '%' && i + 2 < s.size()) {
            unsigned int v = 0;
            std::istringstream iss(s.substr(i + 1, 2));
            if (iss >> std::hex >> v) {
                out.push_back(static_cast<char>(v));
                i += 2;
            } else {
                out.push_back(s[i]);
            }
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

HttpResponse json_error(int status, const std::string &detail) {
    JsonValue obj = JsonValue::object();
    obj["detail"] = detail;
    return HttpResponse{status, "application/json", obj.dump()};
}

HttpResponse json_ok(const JsonValue &v, int status = 200) {
    return HttpResponse{status, "application/json", v.dump()};
}

const char *status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

bool extract_touch_input(const JsonValue &obj, AvchonTouchSensorInput &out) {
    if (!obj.is_object()) return false;
    std::memset(&out, 0, sizeof(out));
    auto set_field = [&](const char *k, double &val, int &flag) {
        if (obj.contains(k) && obj.get(k).is_number()) {
            val = obj.get(k).as_number();
            flag = 1;
        }
    };
    set_field("percussion_left", out.percussion_left, out.has_percussion_left);
    set_field("percussion_right", out.percussion_right, out.has_percussion_right);
    set_field("fremitus_left", out.fremitus_left, out.has_fremitus_left);
    set_field("fremitus_right", out.fremitus_right, out.has_fremitus_right);
    set_field("expansion_left", out.expansion_left, out.has_expansion_left);
    set_field("expansion_right", out.expansion_right, out.has_expansion_right);
    set_field("tracheal_deviation", out.tracheal_deviation, out.has_tracheal_deviation);
    set_field("chest_rigidity", out.chest_rigidity, out.has_chest_rigidity);
    return true;
}

const MultipartPart *find_part(const std::vector<MultipartPart> &parts, const std::string &name) {
    for (const auto &p : parts) {
        if (p.name == name) return &p;
    }
    return nullptr;
}

} // namespace

bool parse_multipart_form_data(const std::string &content_type,
                               const std::vector<uint8_t> &body,
                               std::vector<MultipartPart> &out_parts) {
    out_parts.clear();
    std::string lower_ct = to_lower(content_type);
    auto bpos = lower_ct.find("boundary=");
    if (bpos == std::string::npos) return false;

    std::string boundary = content_type.substr(bpos + 9);
    auto semi = boundary.find(';');
    if (semi != std::string::npos) boundary = boundary.substr(0, semi);
    boundary = trim(boundary);
    if (boundary.size() >= 2 && boundary.front() == '"' && boundary.back() == '"') {
        boundary = boundary.substr(1, boundary.size() - 2);
    }
    if (boundary.empty()) return false;

    std::string delim = "--" + boundary;
    std::string raw(reinterpret_cast<const char *>(body.data()), body.size());

    size_t pos = raw.find(delim);
    if (pos == std::string::npos) return false;

    while (pos != std::string::npos) {
        pos += delim.size();
        if (pos + 2 <= raw.size() && raw[pos] == '-' && raw[pos + 1] == '-') break;
        if (pos + 2 <= raw.size() && raw[pos] == '\r' && raw[pos + 1] == '\n') pos += 2;

        size_t next = raw.find("\r\n" + delim, pos);
        if (next == std::string::npos) break;

        std::string part_str = raw.substr(pos, next - pos);
        size_t hdr_end = part_str.find("\r\n\r\n");
        if (hdr_end != std::string::npos) {
            std::string hdrs = part_str.substr(0, hdr_end);
            MultipartPart part;

            std::istringstream hss(hdrs);
            std::string line;
            while (std::getline(hss, line)) {
                std::string l = to_lower(line);
                if (l.rfind("content-disposition:", 0) == 0) {
                    auto np = line.find("name=\"");
                    if (np != std::string::npos) {
                        np += 6;
                        auto nq = line.find('"', np);
                        if (nq != std::string::npos) part.name = line.substr(np, nq - np);
                    }
                    auto fp = line.find("filename=\"");
                    if (fp != std::string::npos) {
                        fp += 10;
                        auto fq = line.find('"', fp);
                        if (fq != std::string::npos) part.filename = line.substr(fp, fq - fp);
                    }
                } else if (l.rfind("content-type:", 0) == 0) {
                    part.content_type = trim(line.substr(13));
                }
            }

            size_t data_start = hdr_end + 4;
            part.data.assign(part_str.begin() + static_cast<std::ptrdiff_t>(data_start), part_str.end());
            out_parts.push_back(std::move(part));
        }

        pos = next + 2;
    }

    return !out_parts.empty();
}

std::map<std::string, std::string> parse_url_form(const std::string &body_str) {
    std::map<std::string, std::string> res;
    std::istringstream iss(body_str);
    std::string pair;
    while (std::getline(iss, pair, '&')) {
        auto eq = pair.find('=');
        if (eq != std::string::npos) {
            res[url_decode(pair.substr(0, eq))] = url_decode(pair.substr(eq + 1));
        }
    }
    return res;
}

AvchonHttpServer::AvchonHttpServer(FusionEngine &engine, ModelManager &model_manager, double startup_seconds)
    : engine_(engine), model_manager_(model_manager), startup_seconds_(startup_seconds) {}

HttpResponse AvchonHttpServer::handle_request(const HttpRequest &req) {
    if (req.method == "OPTIONS") {
        return HttpResponse{204, "text/plain", ""};
    }

    if (req.method == "GET" && req.path == "/") {
        JsonValue root = JsonValue::object();
        root["message"] = "AI Medical Diagnostics API (C/C++ Native)";
        root["version"] = "1.0.0";
        JsonValue eps = JsonValue::object();
        eps["health"] = "/health";
        eps["ready"] = "/ready";
        eps["conditions"] = "/conditions";
        eps["diagnose"] = "/diagnose";
        eps["diagnose_upload"] = "/diagnose/upload";
        eps["api_diagnose"] = "/api/diagnose";
        eps["models_status"] = "/models/status";
        eps["accuracy"] = "/accuracy";
        root["endpoints"] = std::move(eps);
        return json_ok(root);
    }

    if (req.method == "GET" && req.path == "/health") {
        JsonValue res = JsonValue::object();
        res["status"] = "ok";
        res["version"] = "1.0.0";
        return json_ok(res);
    }

    if (req.method == "GET" && req.path == "/ready") {
        if (!engine_.is_trained()) {
            return json_error(503, "Model not yet trained.");
        }
        JsonValue res = JsonValue::object();
        res["ready"] = true;
        res["startup_seconds"] = std::round(startup_seconds_ * 100.0) / 100.0;
        return json_ok(res);
    }

    if (req.method == "GET" && req.path == "/conditions") {
        JsonValue arr = JsonValue::array();
        for (size_t i = 0; i < avchon_condition_count(); ++i) {
            const auto *info = avchon_condition_by_id(static_cast<AvchonConditionId>(i));
            JsonValue item = JsonValue::object();
            item["key"] = std::string(info->key);
            item["name"] = std::string(info->name);
            item["description"] = std::string(info->description);
            item["severity"] = info->severity;
            arr.push_back(std::move(item));
        }
        return json_ok(arr);
    }

    if (req.method == "GET" && req.path == "/models/status") {
        return json_ok(model_manager_.get_status());
    }

    if (req.method == "POST" && req.path == "/diagnose") {
        if (!engine_.is_trained()) {
            return json_error(503, "Model is initialising, try again shortly.");
        }
        std::string body_str(reinterpret_cast<const char *>(req.body.data()), req.body.size());
        JsonValue payload = JsonValue::object();
        if (!body_str.empty()) {
            try {
                payload = JsonValue::parse(body_str);
            } catch (const std::exception &e) {
                return json_error(400, std::string("Invalid JSON: ") + e.what());
            }
        }
        std::string hint = payload.contains("condition_hint") && payload.get("condition_hint").is_string()
                               ? payload.get("condition_hint").as_string()
                               : "normal";
        AvchonConditionId cond_id = AVCHON_COND_NORMAL;
        if (avchon_condition_id_from_key(hint.c_str(), &cond_id) != 0) {
            return json_error(400, "Unknown condition '" + hint + "'.");
        }

        auto t0 = std::chrono::steady_clock::now();
        AvchonRng rng;
        avchon_rng_seed(&rng, static_cast<uint64_t>(t0.time_since_epoch().count()));

        std::array<float, AVCHON_AUDIO_FEATURES> a_feat{};
        AvchonAudioFindings a_find{};
        avchon_audio_analyze_file(nullptr, cond_id, &rng, a_feat.data(), &a_find);

        AvchonTouchSensorInput t_input{};
        bool has_touch = payload.contains("touch_sensor") &&
                         extract_touch_input(payload.get("touch_sensor"), t_input);
        std::array<float, AVCHON_TOUCH_FEATURES> t_feat{};
        AvchonTouchFindings t_find{};
        avchon_touch_analyze(cond_id, has_touch ? &t_input : nullptr, &rng, t_feat.data(), &t_find);

        std::array<float, AVCHON_VIDEO_FEATURES> v_feat{};
        AvchonVideoFindings v_find{};
        avchon_video_analyze_sim(cond_id, &rng, v_feat.data(), &v_find);

        DiagnosticReport rep = engine_.diagnose(a_feat, t_feat, v_feat, a_find, t_find, v_find);
        auto t1 = std::chrono::steady_clock::now();
        rep.inference_ms = std::round(std::chrono::duration<double, std::milli>(t1 - t0).count() * 100.0) / 100.0;
        return json_ok(rep.to_json());
    }

    if (req.method == "POST" && req.path == "/diagnose/upload") {
        if (!engine_.is_trained()) {
            return json_error(503, "Model is initialising, try again shortly.");
        }
        auto ct_it = req.headers.find("content-type");
        if (ct_it == req.headers.end()) {
            return json_error(400, "Missing Content-Type header.");
        }
        std::vector<MultipartPart> parts;
        if (!parse_multipart_form_data(ct_it->second, req.body, parts)) {
            return json_error(400, "Invalid multipart/form-data payload.");
        }

        const auto *audio_part = find_part(parts, "audio_file");
        if (!audio_part || audio_part->data.empty()) {
            return json_error(400, "audio_file is required.");
        }

        std::string hint = "normal";
        if (const auto *hp = find_part(parts, "condition_hint")) {
            hint.assign(hp->data.begin(), hp->data.end());
        }
        AvchonConditionId cond_id = AVCHON_COND_NORMAL;
        if (avchon_condition_id_from_key(hint.c_str(), &cond_id) != 0) {
            cond_id = AVCHON_COND_NORMAL;
        }

        AvchonTouchSensorInput t_input{};
        bool has_touch = false;
        if (const auto *tp = find_part(parts, "touch_sensor_json")) {
            std::string ts(tp->data.begin(), tp->data.end());
            try {
                JsonValue tj = JsonValue::parse(ts);
                has_touch = extract_touch_input(tj, t_input);
            } catch (...) {
                return json_error(400, "Invalid JSON for touch_sensor_json");
            }
        }

        auto t0 = std::chrono::steady_clock::now();
        AvchonRng rng;
        avchon_rng_seed(&rng, static_cast<uint64_t>(t0.time_since_epoch().count()));

        int sr = 0;
        float *samples = nullptr;
        size_t n_samples = 0;
        if (avchon_wav_read_mem(audio_part->data.data(), audio_part->data.size(),
                                &sr, &samples, &n_samples) != AVCHON_OK) {
            return json_error(400, "Audio analysis failed: invalid WAV payload.");
        }
        std::array<float, AVCHON_AUDIO_FEATURES> a_feat{};
        AvchonAudioFindings a_find{};
        AvchonStatus ast = avchon_audio_analyze_mem(samples, n_samples, sr, a_feat.data(), &a_find);
        free(samples);
        if (ast != AVCHON_OK) {
            return json_error(400, "Audio feature extraction failed.");
        }

        std::array<float, AVCHON_TOUCH_FEATURES> t_feat{};
        AvchonTouchFindings t_find{};
        avchon_touch_analyze(cond_id, has_touch ? &t_input : nullptr, &rng, t_feat.data(), &t_find);

        std::array<float, AVCHON_VIDEO_FEATURES> v_feat{};
        AvchonVideoFindings v_find{};
        avchon_video_analyze_sim(cond_id, &rng, v_feat.data(), &v_find);

        DiagnosticReport rep = engine_.diagnose(a_feat, t_feat, v_feat, a_find, t_find, v_find);
        auto t1 = std::chrono::steady_clock::now();
        rep.inference_ms = std::round(std::chrono::duration<double, std::milli>(t1 - t0).count() * 100.0) / 100.0;
        return json_ok(rep.to_json());
    }

    if (req.method == "GET" && req.path.rfind("/waveform/", 0) == 0) {
        std::string cond_str = req.path.substr(10);
        AvchonConditionId cond_id = AVCHON_COND_NORMAL;
        if (avchon_condition_id_from_key(cond_str.c_str(), &cond_id) != 0) {
            return json_error(400, "Unknown condition '" + cond_str + "'.");
        }
        double duration_s = 3.0;
        auto dit = req.query.find("duration_s");
        if (dit != req.query.end()) {
            try {
                duration_s = avchon_clamp(std::stod(dit->second), 1.0, 10.0);
            } catch (...) {
            }
        }
        AvchonRng rng;
        avchon_rng_seed(&rng, 12345);
        int sr = 0;
        float *wave = nullptr;
        size_t len = 0;
        avchon_audio_simulate_waveform(cond_id, duration_s, 0.08, &rng, &sr, &wave, &len);

        JsonValue samples = JsonValue::array();
        for (size_t i = 0; i < len; ++i) samples.push_back(static_cast<double>(wave[i]));
        free(wave);

        const auto *info = avchon_condition_by_id(cond_id);
        JsonValue res = JsonValue::object();
        res["condition"] = std::string(info->key);
        res["sample_rate"] = sr;
        res["duration_s"] = duration_s;
        res["samples"] = std::move(samples);
        return json_ok(res);
    }

    if (req.method == "GET" && req.path.rfind("/motion/", 0) == 0) {
        std::string cond_str = req.path.substr(8);
        AvchonConditionId cond_id = AVCHON_COND_NORMAL;
        if (avchon_condition_id_from_key(cond_str.c_str(), &cond_id) != 0) {
            return json_error(400, "Unknown condition '" + cond_str + "'.");
        }
        AvchonRng rng;
        avchon_rng_seed(&rng, 54321);
        double *motion = nullptr;
        size_t len = 0;
        avchon_video_simulate_motion(cond_id, AVCHON_VIDEO_FPS, 15.0, &rng, &motion, &len);

        JsonValue samples = JsonValue::array();
        for (size_t i = 0; i < len; ++i) samples.push_back(motion[i]);
        free(motion);

        const auto *info = avchon_condition_by_id(cond_id);
        JsonValue res = JsonValue::object();
        res["condition"] = std::string(info->key);
        res["fps"] = 30;
        res["samples"] = std::move(samples);
        return json_ok(res);
    }

    if (req.method == "GET" && req.path == "/accuracy") {
        if (!engine_.is_trained()) {
            return json_error(503, "Model not ready.");
        }
        auto rep = engine_.evaluate_synthetic(100, 42);
        JsonValue report_obj = JsonValue::object();
        for (const auto &cm : rep.per_class) {
            JsonValue m = JsonValue::object();
            m["precision"] = cm.precision;
            m["recall"] = cm.recall;
            m["f1-score"] = cm.f1;
            m["support"] = cm.support;
            report_obj[cm.label] = std::move(m);
        }
        report_obj["accuracy"] = rep.accuracy;
        JsonValue macro = JsonValue::object();
        macro["precision"] = rep.macro_precision;
        macro["recall"] = rep.macro_recall;
        macro["f1-score"] = rep.macro_f1;
        macro["support"] = rep.total_support;
        report_obj["macro avg"] = std::move(macro);

        JsonValue weighted = JsonValue::object();
        weighted["precision"] = rep.weighted_precision;
        weighted["recall"] = rep.weighted_recall;
        weighted["f1-score"] = rep.weighted_f1;
        weighted["support"] = rep.total_support;
        report_obj["weighted avg"] = std::move(weighted);

        JsonValue res = JsonValue::object();
        res["n_samples"] = rep.total_support;
        res["report"] = std::move(report_obj);
        return json_ok(res);
    }

    /* ── Backend ML endpoints (/api/diagnose*) ──────────────────────────── */
    if (req.method == "POST" && (req.path == "/api/diagnose" ||
                                 req.path == "/api/diagnose/audio-only" ||
                                 req.path == "/api/diagnose/video-only" ||
                                 req.path == "/api/diagnose/sensor-only")) {
        std::vector<MultipartPart> parts;
        auto ct_it = req.headers.find("content-type");
        std::string ct = (ct_it != req.headers.end()) ? ct_it->second : "";
        bool is_multipart = to_lower(ct).find("multipart/form-data") != std::string::npos;

        const MultipartPart *audio_part = nullptr;
        const MultipartPart *video_part = nullptr;
        std::string sensor_str;

        if (is_multipart) {
            parse_multipart_form_data(ct, req.body, parts);
            audio_part = find_part(parts, "audio_file");
            video_part = find_part(parts, "video_file");
            if (const auto *sp = find_part(parts, "sensor_data")) {
                sensor_str.assign(sp->data.begin(), sp->data.end());
            }
        } else if (to_lower(ct).find("application/x-www-form-urlencoded") != std::string::npos) {
            std::string body_str(reinterpret_cast<const char *>(req.body.data()), req.body.size());
            auto form = parse_url_form(body_str);
            if (form.count("sensor_data")) sensor_str = form["sensor_data"];
        } else if (!req.body.empty()) {
            sensor_str.assign(reinterpret_cast<const char *>(req.body.data()), req.body.size());
        }

        ModalityPrediction audio_pred, video_pred, sensor_pred;
        bool has_a = false, has_v = false, has_s = false;

        if (audio_part && !audio_part->data.empty()) {
            int sr = 0;
            float *samples = nullptr;
            size_t n_samples = 0;
            if (avchon_wav_read_mem(audio_part->data.data(), audio_part->data.size(),
                                    &sr, &samples, &n_samples) == AVCHON_OK) {
                audio_pred = model_manager_.audio_model().predict_pcm(samples, n_samples, sr);
                free(samples);
            } else {
                audio_pred = model_manager_.audio_model().predict_wav("");
            }
            has_a = true;
        }
        if (video_part && !video_part->data.empty()) {
            video_pred = model_manager_.video_model().predict_file_or_mock("");
            has_v = true;
        }
        if (!sensor_str.empty()) {
            try {
                JsonValue sj = JsonValue::parse(sensor_str);
                sensor_pred = model_manager_.sensor_model().predict_json(sj);
                has_s = true;
            } catch (...) {
                return json_error(400, "Invalid JSON in sensor_data.");
            }
        }

        if (req.path == "/api/diagnose/audio-only") {
            if (!has_a) return json_error(400, "audio_file is required.");
            JsonValue res = JsonValue::object();
            res["success"] = true;
            res["prediction"] = audio_pred.to_json();
            return json_ok(res);
        }
        if (req.path == "/api/diagnose/video-only") {
            if (!has_v) return json_error(400, "video_file is required.");
            JsonValue res = JsonValue::object();
            res["success"] = true;
            res["prediction"] = video_pred.to_json();
            return json_ok(res);
        }
        if (req.path == "/api/diagnose/sensor-only") {
            if (!has_s) return json_error(400, "sensor_data is required.");
            JsonValue res = JsonValue::object();
            res["success"] = true;
            res["prediction"] = sensor_pred.to_json();
            return json_ok(res);
        }

        if (!has_a && !has_v && !has_s) {
            return json_error(400, "At least one input modality is required (audio, video, or sensor data)");
        }

        auto ens = model_manager_.ensemble_predict(
            has_a ? &audio_pred : nullptr,
            has_v ? &video_pred : nullptr,
            has_s ? &sensor_pred : nullptr);

        JsonValue scores = JsonValue::object();
        scores["audio"] = has_a ? JsonValue(audio_pred.confidence) : JsonValue(nullptr);
        scores["video"] = has_v ? JsonValue(video_pred.confidence) : JsonValue(nullptr);
        scores["sensor"] = has_s ? JsonValue(sensor_pred.confidence) : JsonValue(nullptr);

        JsonValue indiv = JsonValue::object();
        indiv["audio"] = has_a ? audio_pred.to_json() : JsonValue(nullptr);
        indiv["video"] = has_v ? video_pred.to_json() : JsonValue(nullptr);
        indiv["sensor"] = has_s ? sensor_pred.to_json() : JsonValue(nullptr);

        JsonValue res = JsonValue::object();
        res["success"] = true;
        res["prediction"] = ens.condition;
        res["confidence"] = ens.confidence;
        res["scores"] = std::move(scores);
        res["individual_predictions"] = std::move(indiv);
        return json_ok(res);
    }

    return json_error(404, "Not found");
}

namespace {

void send_all(SocketHandle sock, const std::string &data) {
    size_t sent = 0;
    while (sent < data.size()) {
        int chunk = static_cast<int>(std::min<size_t>(data.size() - sent, 65536));
        int n = send(sock, data.data() + sent, chunk, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

void handle_client(SocketHandle client, AvchonHttpServer *server) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];

    size_t hdr_end = std::string::npos;
    while ((hdr_end = raw.find("\r\n\r\n")) == std::string::npos) {
        int n = recv(client, buf, sizeof(buf), 0);
        if (n <= 0) {
            close_socket_portable(client);
            return;
        }
        raw.append(buf, static_cast<size_t>(n));
        if (raw.size() > 64 * 1024) {
            close_socket_portable(client);
            return;
        }
    }

    HttpRequest req;
    std::string header_block = raw.substr(0, hdr_end);
    std::istringstream hss(header_block);
    std::string req_line;
    std::getline(hss, req_line);
    {
        std::istringstream rl(req_line);
        std::string target;
        rl >> req.method >> target;
        auto qpos = target.find('?');
        if (qpos == std::string::npos) {
            req.path = target;
        } else {
            req.path = target.substr(0, qpos);
            req.query = parse_url_form(target.substr(qpos + 1));
        }
    }

    size_t content_length = 0;
    std::string line;
    while (std::getline(hss, line)) {
        auto colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = to_lower(trim(line.substr(0, colon)));
            std::string v = trim(line.substr(colon + 1));
            req.headers[k] = v;
            if (k == "content-length") {
                content_length = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
            }
        }
    }

    const size_t max_body = 64ULL * 1024ULL * 1024ULL;
    if (content_length > max_body) {
        HttpResponse resp = json_error(400, "Payload too large");
        std::ostringstream oss;
        oss << "HTTP/1.1 400 Bad Request\r\nContent-Length: " << resp.body.size()
            << "\r\nConnection: close\r\n\r\n" << resp.body;
        send_all(client, oss.str());
        close_socket_portable(client);
        return;
    }

    size_t body_start = hdr_end + 4;
    if (raw.size() > body_start) {
        req.body.assign(raw.begin() + static_cast<std::ptrdiff_t>(body_start), raw.end());
    }
    while (req.body.size() < content_length) {
        int n = recv(client, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.body.insert(req.body.end(), buf, buf + n);
    }
    if (req.body.size() > content_length) {
        req.body.resize(content_length);
    }

    HttpResponse resp = server->handle_request(req);
    std::ostringstream oss;
    oss << "HTTP/1.1 " << resp.status << " " << status_text(resp.status) << "\r\n"
        << "Content-Type: " << resp.content_type << "\r\n"
        << "Content-Length: " << resp.body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: *\r\n"
        << "Connection: close\r\n\r\n"
        << resp.body;

    send_all(client, oss.str());
    close_socket_portable(client);
}

} // namespace

int AvchonHttpServer::listen_and_serve(const std::string &host, uint16_t port) {
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cerr << "WSAStartup failed\n";
        return 1;
    }
#endif

    SocketHandle srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == kInvalidSocket) {
        std::cerr << "Failed to create socket\n";
        return 1;
    }

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (host == "0.0.0.0" || host.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    }

    if (bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        std::cerr << "Failed to bind " << host << ":" << port << "\n";
        close_socket_portable(srv);
        return 1;
    }

    if (listen(srv, 64) != 0) {
        std::cerr << "listen() failed\n";
        close_socket_portable(srv);
        return 1;
    }

    running_ = true;
    std::cout << "Avchon C++17 REST server listening on http://" << host << ":" << port << "\n" << std::flush;

    while (running_) {
        sockaddr_in cli_addr{};
#ifdef _WIN32
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        SocketHandle cli = accept(srv, reinterpret_cast<sockaddr *>(&cli_addr), &cli_len);
        if (cli == kInvalidSocket) {
            if (!running_) break;
            continue;
        }
        std::thread(handle_client, cli, this).detach();
    }

    close_socket_portable(srv);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

void AvchonHttpServer::stop() {
    running_ = false;
}

} // namespace avchon
