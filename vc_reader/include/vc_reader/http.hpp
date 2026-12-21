// HTTP requests whose answers the caller interprets (service APIs), over the
// same pooled transport, retry and backoff as vc_reader's chunk reads.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vcr::http {

struct Options {
    // Concurrent requests; also how many idle connections to an origin the
    // process keeps for this session's returning handles (vc_reader's pool is
    // process-wide, so other clients' requests use connections of their own).
    int connections = 4;
    long connectTimeoutMs = 10000;
    long stallTimeoutS = 30;        // abort an attempt after this long without receiving data
    int retries = 5;
    long requestTimeoutMs = 0;      // whole-attempt limit; 0 = none
    bool pathAsIs = false;          // preserve dot segments when paths contain opaque identifiers
    bool bypassProxy = false;       // owned local transports must not use environment proxies
};

struct Response {
    long status = 0;
    std::string body, contentType;
};

using Headers = std::vector<std::pair<std::string, std::string>>;

// Keys to sign requests for S3 with (AWS Signature Version 4).
struct S3Keys {
    std::string accessKeyId, secretAccessKey, sessionToken, region;
};

// Returns the status and body of every final response: 2xx, 3xx and 4xx
// (except 429) are answers, not errors. Connection failures, stalls, 429 and
// 5xx are retried with exponential backoff and throw once retries run out, so
// send only requests that are safe to repeat: idempotent ones, or ones that
// carry a durable request id the server deduplicates.
class Session {
public:
    explicit Session(Options = {});
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    Response request(const char* method, const std::string& url, std::string_view body = {}, const Headers& headers = {});
    // Stream a GET response directly into a caller-owned sink (zero-copy), returning the HTTP status code.
    long get_stream(const std::string& url, std::function<void()> reset,
                    std::function<void(const char*, std::size_t)> write,
                    const Headers& headers = {}, long bodyStatus = 200);
    // Later requests are signed with these keys (refreshed temporary keys replace the old ones for requests not yet
    // begun); an empty accessKeyId sends them unsigned again.
    void sign(const S3Keys& keys);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vcr::http
