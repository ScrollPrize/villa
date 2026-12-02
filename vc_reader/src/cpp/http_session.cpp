#include "vc_reader/http.hpp"
#include "http.hpp"

namespace vcr::http {

struct Session::Impl {
    explicit Impl(const Options& o)
        : client(HttpOptions{o.connections, o.connectTimeoutMs, o.stallTimeoutS, o.retries, {}, o.requestTimeoutMs, o.pathAsIs, o.bypassProxy}) {}
    HttpClient client;
};

Session::Session(Options options) : impl_(std::make_unique<Impl>(options)) {}
Session::~Session() = default;

Response Session::request(const char* method, const std::string& url, std::string_view body, const Headers& headers)
{
    Response result;
    const auto response = impl_->client.exchange(method, url, body.data(), body.size(), headers, result.body);
    result.status = response.status;
    result.contentType = response.content_type;
    return result;
}

long Session::get_stream(const std::string& url, std::function<void()> reset,
                         std::function<void(const char*, std::size_t)> write,
                         const Headers& headers, long bodyStatus)
{
    return impl_->client.get_stream(url, std::move(reset), std::move(write), headers, bodyStatus).status;
}

void Session::sign(const S3Keys& keys)
{
    impl_->client.set_auth(keys.accessKeyId.empty() ? Auth{} : Auth{"s3", keys.accessKeyId, keys.secretAccessKey, keys.sessionToken, keys.region});
}

} // namespace vcr::http
