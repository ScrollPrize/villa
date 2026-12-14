// Host one object store for clients without filesystem access to it.
#include "vc_object_store/server/Server.hpp"

#include <chrono>
#include <charconv>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
int usage()
{
    std::cerr << "usage: vc_object_server STORE.vcobj [--listen ADDRESS] [--port N] [--read-workers N]\n"
                 "    [--max-payload-mib N] [--max-staged-mib N] [--max-command-mib N] [--staging-dir DIR]\n"
                 "    [--request-deadline SECONDS] [--strip-cache DIR]\n"
                 "Serves STORE over HTTP until SIGINT/SIGTERM. There is no authentication: the\n"
                 "default listen address is 127.0.0.1 (reach it through an SSH tunnel); use a\n"
                 "trusted private network address only. Standalone writers must be closed first.\n"
                 "Uploads are staged in DIR (default STORE.vcobj.staging); staged payloads are dropped at startup.\n"
                 "--request-deadline bounds one request on a connection (default 300); a link_objects request\n"
                 "answers only when its detection is done, so set it above the longest link. --strip-cache keeps\n"
                 "the fiber strips of link_objects requests between runs. --max-command-mib bounds one\n"
                 "transaction/command body (default 16; a link refresh over many objects may need more).\n";
    return 2;
}
// A positive whole number of MiB that still fits in bytes.
std::size_t mebibytes(const std::string& flag, const std::string& value)
{
    std::size_t mib = 0;
    const auto end = value.data() + value.size();
    const auto [next, error] = std::from_chars(value.data(), end, mib);
    if (error != std::errc{} || next != end || mib == 0 || mib > (std::numeric_limits<std::size_t>::max() >> 20))
        throw std::invalid_argument(flag + " must be a positive whole number of MiB");
    return mib << 20;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc < 2 || std::string(argv[1]) == "--help") return usage();
    vc::objects::server::ServerOptions options;
    options.port = 8750;
    try {
        for (int i = 2; i < argc; ++i) {
            const std::string flag = argv[i];
            if (i + 1 >= argc) return usage();
            const std::string value = argv[++i];
            if (flag == "--listen") options.listenAddress = value;
            else if (flag == "--port") {
                const auto end = value.data() + value.size();
                const auto [next, error] = std::from_chars(value.data(), end, options.port);
                if (error != std::errc{} || next != end)
                    throw std::invalid_argument("--port must be an integer from 0 to 65535");
            }
            else if (flag == "--read-workers") options.readWorkers = std::stoi(value);
            else if (flag == "--max-payload-mib") options.maxPayloadBytes = std::stoull(value) << 20;
            else if (flag == "--max-staged-mib") options.maxStagedBytes = std::stoull(value) << 20;
            else if (flag == "--max-command-mib") options.maxCommandBytes = mebibytes(flag, value);
            else if (flag == "--staging-dir") options.stagingDirectory = value;
            else if (flag == "--request-deadline") options.requestDeadline = std::chrono::seconds(std::stol(value));
            else if (flag == "--strip-cache") options.linkScratchDirectory = value;
            else return usage();
        }
        vc::objects::server::Server server(argv[1], options);
        std::cerr << "vc_object_server: serving " << argv[1] << " on " << options.listenAddress << ":" << server.port() << "\n";
        server.run();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "vc_object_server: " << error.what() << "\n";
        return 1;
    }
}
