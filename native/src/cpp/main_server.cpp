#include "avchon/fusion_engine.hpp"
#include "avchon/http_server.hpp"
#include "avchon/neural_net.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
    std::string host = "0.0.0.0";
    uint16_t port = 8000;
    std::string model_path = "model.bin";
    std::string data_dir = "data";
    std::string weights_dir = "ml_models/weights";

    if (const char *env_port = std::getenv("PORT")) {
        int p = std::atoi(env_port);
        if (p > 0 && p <= 65535) port = static_cast<uint16_t>(p);
    }

    for (int i = 1; i + 1 < argc; i += 2) {
        std::string arg = argv[i];
        std::string val = argv[i + 1];
        if (arg == "--host") host = val;
        else if (arg == "--port") port = static_cast<uint16_t>(std::atoi(val.c_str()));
        else if (arg == "--model") model_path = val;
        else if (arg == "--data-dir") data_dir = val;
        else if (arg == "--weights-dir") weights_dir = val;
    }

    auto t0 = std::chrono::steady_clock::now();
    avchon::FusionEngine engine(model_path, data_dir, 300);
    if (!engine.load()) {
        std::cout << "Model not found at '" << model_path << "'. Training RandomForest fusion model ...\n";
        engine.train(true);
    }

    avchon::ModelManager model_manager;
    model_manager.load_models(weights_dir);

    auto t1 = std::chrono::steady_clock::now();
    double startup_s = std::chrono::duration<double>(t1 - t0).count();

    avchon::AvchonHttpServer server(engine, model_manager, startup_s);
    return server.listen_and_serve(host, port);
}
