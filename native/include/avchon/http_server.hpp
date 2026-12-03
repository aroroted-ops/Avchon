#ifndef AVCHON_HTTP_SERVER_HPP
#define AVCHON_HTTP_SERVER_HPP

#include "avchon/fusion_engine.hpp"
#include "avchon/neural_net.hpp"

#include <atomic>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace avchon {

struct MultipartPart {
    std::string name;
    std::string filename;
    std::string content_type;
    std::vector<uint8_t> data;
};

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> query;
    std::map<std::string, std::string> headers;
    std::vector<uint8_t> body;
};

struct HttpResponse {
    int status = 200;
    std::string content_type = "application/json";
    std::string body;
};

/* Parse multipart/form-data body given the Content-Type header value. */
bool parse_multipart_form_data(const std::string &content_type,
                               const std::vector<uint8_t> &body,
                               std::vector<MultipartPart> &out_parts);

/* Parse URL-encoded form body (e.g. sensor_data=...) */
std::map<std::string, std::string> parse_url_form(const std::string &body_str);

class AvchonHttpServer {
public:
    AvchonHttpServer(FusionEngine &engine, ModelManager &model_manager, double startup_seconds);

    /* Route a single HTTP request (can be called directly in tests without sockets). */
    HttpResponse handle_request(const HttpRequest &req);

    /* Start blocking HTTP/1.1 TCP server on host:port. */
    int listen_and_serve(const std::string &host, uint16_t port);
    void stop();

private:
    FusionEngine &engine_;
    ModelManager &model_manager_;
    double startup_seconds_;
    std::atomic<bool> running_{false};
};

} // namespace avchon

#endif // AVCHON_HTTP_SERVER_HPP
