#include "../../src/cpp/http.hpp"
#include <cstdlib>
#include <iostream>
#include <map>

// libcurl's own bundle is kept when it exists or when it has none; a missing one is
// replaced only by a file that exists.
int main(int, char** argv)
{
    // A file that exists wherever the test runs from: this executable (__FILE__ is
    // relative to the build tree in some builds).
    const auto self = std::filesystem::absolute(argv[0]).string();
    if (!vcr::select_ca_bundle("").empty() || !vcr::select_ca_bundle(self).empty()) {
        std::cerr << "kept bundle was replaced\n";
        return EXIT_FAILURE;
    }
    const auto replacement = vcr::select_ca_bundle("/nonexistent/ca-bundle.crt");
    if (!replacement.empty() && !std::filesystem::is_regular_file(replacement)) {
        std::cerr << "replacement bundle does not exist\n";
        return EXIT_FAILURE;
    }
    std::map<std::string, std::string> env;
    const auto resolve = [&] {
        return vcr::ca_paths_from_env([&](const char* name) -> const char* {
            const auto it = env.find(name);
            return it == env.end() ? nullptr : it->second.c_str();
        });
    };
    if (!resolve().bundle.empty() || !resolve().directory.empty())
        return EXIT_FAILURE;
    env["SSL_CERT_DIR"] = "hashed roots";
    if (!resolve().bundle.empty() || resolve().directory != "hashed roots")
        return EXIT_FAILURE;
    env["AWS_CA_BUNDLE"] = "aws.pem";
    env["SSL_CERT_FILE"] = "";
    if (resolve().bundle != "aws.pem")
        return EXIT_FAILURE;
    env["SSL_CERT_FILE"] = "ssl.pem";
    env["CURL_CA_BUNDLE"] = "";
    if (resolve().bundle != "ssl.pem")
        return EXIT_FAILURE;
    env["CURL_CA_BUNDLE"] = "explicit/path with spaces.pem";
    if (resolve().bundle != env["CURL_CA_BUNDLE"] || resolve().directory != "hashed roots")
        return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
