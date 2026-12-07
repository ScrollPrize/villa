// How remote arrays are requested: their request URLs and credentials, and
// reading one metadata object of a node.
#include "vc_reader/catalog.hpp"
#include "vc_reader/s3_listing.hpp"
#include "vc_reader/sftp.hpp"
#include "vc_reader/zarr.hpp"
#include "files.hpp"
#include "vc_reader/native/utf8_path.hpp"
#include "vc_reader/native/http.hpp"

#include <curl/curl.h>

#include <nlohmann/json.hpp>

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>

namespace vcr::zarr {
namespace {
std::string env(const char* name)
{
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

std::pair<std::string, std::string> splitS3(const std::string& url)
{
    const auto rest = url.substr(5);
    const auto slash = rest.find('/');
    auto bucket = rest.substr(0, slash);
    if (bucket.empty())
        throw std::invalid_argument("no bucket in '" + url + "'");
    return {bucket, slash == std::string::npos ? std::string() : rest.substr(slash + 1)};
}

std::string percentEncode(const std::string& key)
{
    static constexpr char digits[] = "0123456789ABCDEF";
    std::string out;
    for (const char c : key) {
        const auto u = static_cast<unsigned char>(c);
        if (std::isalnum(u) || std::string_view("/-_.~").find(c) != std::string_view::npos) {
            out += c;
        } else {
            out += '%';
            out += digits[u >> 4];
            out += digits[u & 15];
        }
    }
    return out;
}

std::string trim(std::string s)
{
    const auto b = s.find_first_not_of(" \t\r\n\"");
    const auto e = s.find_last_not_of(" \t\r\n\"");
    return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
}

// section -> key -> value of an INI file (AWS config/credentials, VC3D.ini).
using Ini = std::map<std::string, std::map<std::string, std::string>>;
Ini readIni(const std::filesystem::path& path)
{
    Ini out;
    std::ifstream in(path);
    std::string line, section;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#' || line[0] == ';')
            continue;
        if (line.front() == '[' && line.back() == ']') {
            section = trim(line.substr(1, line.size() - 2));
            continue;
        }
        const auto eq = line.find('=');
        if (eq != std::string::npos)
            out[section][trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
    }
    return out;
}

std::filesystem::path awsFile(const char* variable, const char* name)
{
    const auto configured = env(variable);
    if (!configured.empty())
        return configured;
    return std::filesystem::path(env("HOME")) / ".aws" / name;
}

std::string lookup(const Ini& ini, const std::string& section, const std::string& key)
{
    const auto s = ini.find(section);
    if (s == ini.end())
        return {};
    const auto k = s->second.find(key);
    return k == s->second.end() ? std::string() : k->second;
}

std::size_t headerRegion(char* data, std::size_t size, std::size_t count, void* user)
{
    const std::string line(data, size * count);
    const auto colon = line.find(':');
    if (colon != std::string::npos) {
        std::string name = line.substr(0, colon);
        for (auto& c : name)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (name == "x-amz-bucket-region")
            *static_cast<std::string*>(user) = trim(line.substr(colon + 1));
    }
    return size * count;
}

std::string bucketRoot(const Access& access, const std::string& bucket)
{
    if (!access.endpoint.empty())
        return access.endpoint + "/" + bucket + "/";
    if (bucket.find('.') != std::string::npos)  // virtual-host names with dots fail TLS verification
        return "https://s3." + access.auth.region + ".amazonaws.com/" + bucket + "/";
    return "https://" + bucket + ".s3." + access.auth.region + ".amazonaws.com/";
}
}  // namespace

bool isPublicLocation(const std::string& location)
{
    return catalog::openDataS3Url(catalog::resolveOpenDataUrl(location)).has_value();
}

bool isRemote(const std::string& location)
{
    return location.starts_with("http://") || location.starts_with("https://") || location.starts_with("s3://") ||
           location.starts_with("s3+") || sftp::isSftpUrl(location);
}

std::string httpUrl(const std::string& location)
{
    if (location.starts_with("s3://") || location.starts_with("s3+"))
        return catalog::resolveOpenDataUrl(location);
    return location;
}

std::optional<std::string> s3Location(const std::string& url)
{
    if (url.starts_with("s3://"))
        return url;
    const auto https = httpUrl(url);
    const auto prefix = s3::splitPrefixUrl(https);
    if (!prefix || !https.starts_with("http"))
        return std::nullopt;
    const auto host = prefix->origin.substr(prefix->origin.find("://") + 3);
    const auto s3 = host.find(".s3.");
    if (s3 == std::string::npos || s3 == 0 || !host.ends_with(".amazonaws.com"))
        return std::nullopt;
    auto key = withoutTrailingSlashes(prefix->key);
    return "s3://" + host.substr(0, s3) + (key.empty() ? std::string() : "/" + key);
}

std::optional<std::string> levelGroupLocation(const std::string& location)
{
    const bool url = location.find("://") != std::string::npos;
    auto path = location.substr(0, url ? location.find_first_of("?#") : std::string::npos);
    path = withoutTrailingSlashes(std::move(path), true);
    const auto slash = path.rfind('/');
    if (slash == std::string::npos || slash + 1 == path.size())
        return std::nullopt;
    const auto leaf = path.substr(slash + 1);
    if (!isLevelName(leaf))
        return std::nullopt;
    const auto parentPath = path.substr(0, slash);
    const bool group = parentPath.ends_with(".zarr") || (!url && isLocalZarrNode(utf8Path(parentPath)));
    if (!group)
        return std::nullopt;
    return parentLocation(location);
}

std::string Access::url(const std::string& location) const
{
    if (kind != Kind::S3 || !location.starts_with("s3://"))
        return httpUrl(location);
    const auto [bucket, key] = splitS3(location);
    return bucketRoot(*this, bucket) + percentEncode(key);
}

std::string Access::cacheUrl(const std::string& location) const
{
    return location.starts_with("s3://") || kind == Kind::S3 ? location : httpUrl(location);
}

// ---- role credentials ------------------------------------------------------------------
// The temporary keys of a role, as a pod gets them: IRSA's web identity token exchanged at
// STS, or the container credentials endpoint (EKS Pod Identity, ECS). They are asked for
// again shortly before they expire, so a run can outlive them.
namespace {
using Clock = std::chrono::system_clock;

// Keys are renewed this long before they expire: requests already signed stay valid, and a
// failed renewal leaves time to try again with the old keys still working.
constexpr auto kRenewBefore = std::chrono::minutes(5);

struct RoleKeys {
    RenewingKeys::Keys keys;
    Clock::time_point expires = Clock::time_point::max();
};

// An ISO 8601 UTC time as STS and the container endpoint write it ("2026-12-07T10:53:27Z").
std::optional<Clock::time_point> parseUtc(const std::string& text)
{
    int y = 0, mo = 0, d = 0, h = 0, mi = 0, s = 0;
    if (std::sscanf(text.c_str(), "%4d-%2d-%2dT%2d:%2d:%2d", &y, &mo, &d, &h, &mi, &s) != 6)
        return std::nullopt;
    const std::chrono::year_month_day day{std::chrono::year(y), std::chrono::month(unsigned(mo)), std::chrono::day(unsigned(d))};
    if (!day.ok())
        return std::nullopt;
    return Clock::time_point(std::chrono::sys_days(day)) + std::chrono::hours(h) + std::chrono::minutes(mi) + std::chrono::seconds(s);
}

std::string readTrimmed(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw HttpDenied("cannot read " + path);
    std::ostringstream text;
    text << in.rdbuf();
    return trim(text.str());
}

// The text of the first <name> element of an STS answer.
std::string xmlElement(const std::string& xml, const std::string& name)
{
    const auto open = xml.find("<" + name + ">");
    if (open == std::string::npos)
        return {};
    const auto start = open + name.size() + 2;
    const auto end = xml.find("</" + name + ">", start);
    return end == std::string::npos ? std::string() : trim(xml.substr(start, end - start));
}

RoleKeys finished(RoleKeys keys, const std::string& what, const std::string& expiration)
{
    if (keys.keys.user.empty() || keys.keys.secret.empty())
        throw HttpDenied(what + ": the answer has no keys");
    if (!expiration.empty()) {
        const auto expires = parseUtc(expiration);
        if (!expires)
            throw HttpDenied(what + ": cannot read the expiration '" + expiration + "'");
        keys.expires = *expires;
    }
    return keys;
}

// IRSA: AWS_ROLE_ARN and AWS_WEB_IDENTITY_TOKEN_FILE. The token file is read on every
// renewal: the kubelet replaces the token before it expires.
std::string stsEndpoint()
{
    for (const char* variable : {"AWS_ENDPOINT_URL_STS", "AWS_ENDPOINT_URL"}) {
        auto endpoint = withoutTrailingSlashes(env(variable));
        if (!endpoint.empty())
            return endpoint;
    }
    auto region = env("AWS_REGION");
    if (region.empty())
        region = env("AWS_DEFAULT_REGION");
    return region.empty() ? std::string("https://sts.amazonaws.com") : "https://sts." + region + ".amazonaws.com";
}

RoleKeys assumeRoleWithWebIdentity(const std::string& endpoint, const std::string& roleArn, const std::string& tokenFile,
                                   const std::string& sessionName)
{
    const auto what = "AssumeRoleWithWebIdentity for " + roleArn;
    const auto token = readTrimmed(tokenFile);
    if (token.empty())
        throw HttpDenied(what + ": the web identity token file " + tokenFile + " is empty");
    const auto body = "Action=AssumeRoleWithWebIdentity&Version=2011-06-15&RoleArn=" + percentEncode(roleArn) +
                      "&RoleSessionName=" + percentEncode(sessionName) + "&WebIdentityToken=" + percentEncode(token);
    HttpOptions options;
    options.connections = 1;
    options.retries = 3;
    HttpClient http(options);
    std::string answer;
    const auto response = http.exchange("POST", endpoint + "/", body.data(), body.size(),
                                        {{"Content-Type", "application/x-www-form-urlencoded"}}, answer);
    if (response.status != 200)
        throw HttpDenied(what + " at " + endpoint + ": HTTP " + std::to_string(response.status) + ": " +
                         xmlElement(answer, "Code") + " " + xmlElement(answer, "Message"));
    return finished({{xmlElement(answer, "AccessKeyId"), xmlElement(answer, "SecretAccessKey"), xmlElement(answer, "SessionToken")}},
                    what, xmlElement(answer, "Expiration"));
}

// Whether a plain-HTTP container credentials URI may be sent the authorization token:
// only the link-local endpoints EKS and ECS serve, and this machine (as the SDKs allow).
bool trustedContainerHost(const std::string& uri)
{
    if (!uri.starts_with("http://"))
        return uri.starts_with("https://");
    const auto rest = uri.substr(7);
    const auto host = rest.starts_with("[") ? rest.substr(0, rest.find(']') + 1) : rest.substr(0, rest.find_first_of(":/"));
    return host == "169.254.170.2" || host == "169.254.170.23" || host == "[fd00:ec2::23]" || host == "localhost" ||
           host == "[::1]" || host.starts_with("127.");
}

std::string containerCredentialsUri()
{
    const auto relative = env("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI");
    if (!relative.empty())
        return "http://169.254.170.2" + relative;
    auto full = env("AWS_CONTAINER_CREDENTIALS_FULL_URI");
    if (!full.empty() && !trustedContainerHost(full))
        throw HttpDenied("AWS_CONTAINER_CREDENTIALS_FULL_URI " + full +
                         ": plain HTTP is only used for the container endpoints and this machine");
    return full;
}

RoleKeys containerCredentials(const std::string& uri)
{
    const auto what = "container credentials from " + uri;
    const auto tokenFile = env("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE");
    const auto token = tokenFile.empty() ? env("AWS_CONTAINER_AUTHORIZATION_TOKEN") : readTrimmed(tokenFile);
    std::vector<std::pair<std::string, std::string>> headers;
    if (!token.empty())
        headers.emplace_back("Authorization", token);
    HttpOptions options;
    options.connections = 1;
    options.retries = 3;
    options.bypass_proxy = true;  // a link-local address, never behind a proxy
    HttpClient http(options);
    std::string answer;
    const auto response = http.exchange("GET", uri, nullptr, 0, headers, answer);
    if (response.status != 200)
        throw HttpDenied(what + ": HTTP " + std::to_string(response.status) + ": " + answer.substr(0, 200));
    const auto data = nlohmann::json::parse(answer, nullptr, false);
    if (!data.is_object())
        throw HttpDenied(what + ": the answer is not a JSON object");
    const auto field = [&](const char* name) {
        const auto it = data.find(name);
        return it != data.end() && it->is_string() ? it->get<std::string>() : std::string();
    };
    return finished({{field("AccessKeyId"), field("SecretAccessKey"), field("Token")}}, what, field("Expiration"));
}

// The keys of one source (a role and its token, or a container endpoint), shared by every
// Access of the process that uses it, and asked for again before they expire.
class RoleSource final : public RenewingKeys {
public:
    RoleSource(std::string name, std::function<RoleKeys()> fetch)
        : name_(std::move(name)), fetch_(std::move(fetch)), owner_(processId())
    {}

    Keys current() override
    {
        // A forked child asks its own source: this one's lock may be held by a parent thread.
        if (owner_ != processId())
            return forProcess(name_, fetch_)->current();
        std::lock_guard lock(mutex_);
        const auto now = Clock::now();
        if (!keys_ || now + kRenewBefore >= keys_->expires) {
            try {
                keys_ = fetch_();
            } catch (...) {
                if (!keys_ || now >= keys_->expires)
                    throw;  // keys that still work are used until they expire
            }
        }
        return keys_->keys;
    }

    static std::shared_ptr<RoleSource> forProcess(const std::string& name, const std::function<RoleKeys()>& fetch)
    {
        auto& sources = perProcess<Sources>();
        std::lock_guard lock(sources.mutex);
        auto& source = sources.byName[name];
        if (!source)
            source = std::make_shared<RoleSource>(name, fetch);
        return source;
    }

private:
    struct Sources {
        std::mutex mutex;
        std::map<std::string, std::shared_ptr<RoleSource>> byName;
    };

    const std::string name_;
    const std::function<RoleKeys()> fetch_;
    const long owner_;
    std::mutex mutex_;
    std::optional<RoleKeys> keys_;
};

// The role keys the environment names, if any: IRSA's web identity, then the container
// credentials endpoint. Their first keys are fetched here, so a refusal shows when opening.
std::shared_ptr<RoleSource> webIdentitySource()
{
    const auto roleArn = env("AWS_ROLE_ARN"), tokenFile = env("AWS_WEB_IDENTITY_TOKEN_FILE");
    if (roleArn.empty() || tokenFile.empty())
        return nullptr;
    auto sessionName = env("AWS_ROLE_SESSION_NAME");
    if (sessionName.empty())
        sessionName = "vc_reader-" + std::to_string(std::chrono::duration_cast<std::chrono::seconds>(
                                                        Clock::now().time_since_epoch()).count());
    const auto endpoint = stsEndpoint();
    return RoleSource::forProcess("web-identity\n" + roleArn + "\n" + tokenFile + "\n" + endpoint, [=] {
        return assumeRoleWithWebIdentity(endpoint, roleArn, tokenFile, sessionName);
    });
}

std::shared_ptr<RoleSource> containerSource()
{
    const auto uri = containerCredentialsUri();
    if (uri.empty())
        return nullptr;
    return RoleSource::forProcess("container\n" + uri, [uri] { return containerCredentials(uri); });
}

Auth roleAuth(const std::shared_ptr<RoleSource>& source)
{
    auto keys = source->current();
    return Auth{"s3", std::move(keys.user), std::move(keys.secret), std::move(keys.token), env("AWS_REGION"), source};
}
}  // namespace

std::optional<Auth> awsCredentials(const std::string& profileName)
{
    const auto key = env("AWS_ACCESS_KEY_ID"), secret = env("AWS_SECRET_ACCESS_KEY");
    std::string profile = profileName;
    if (profile.empty()) {
        if (!key.empty() && !secret.empty())
            return Auth{"s3", key, secret, env("AWS_SESSION_TOKEN"), env("AWS_REGION")};
        if (const auto source = webIdentitySource())
            return roleAuth(source);
        profile = env("AWS_PROFILE");
        if (profile.empty())
            profile = env("AWS_DEFAULT_PROFILE");
        if (profile.empty())
            profile = "default";
    }
    const auto credentials = readIni(awsFile("AWS_SHARED_CREDENTIALS_FILE", "credentials"));
    const auto config = readIni(awsFile("AWS_CONFIG_FILE", "config"));
    const auto configSection = profile == "default" ? std::string("default") : "profile " + profile;
    const auto region = lookup(config, configSection, "region");
    auto id = lookup(credentials, profile, "aws_access_key_id");
    auto secretKey = lookup(credentials, profile, "aws_secret_access_key");
    if (!id.empty() && !secretKey.empty())
        return Auth{"s3", id, secretKey, lookup(credentials, profile, "aws_session_token"), region};
    id = lookup(config, configSection, "aws_access_key_id");
    secretKey = lookup(config, configSection, "aws_secret_access_key");
    if (!id.empty() && !secretKey.empty())
        return Auth{"s3", id, secretKey, lookup(config, configSection, "aws_session_token"), region};
    if (profileName.empty())
        if (const auto source = containerSource())
            return roleAuth(source);
    return std::nullopt;
}

std::optional<std::string> bucketRegion(const std::string& bucket)
{
    static std::mutex mutex;
    static std::map<std::string, std::optional<std::string>> regions;
    {
        std::lock_guard lock(mutex);
        if (const auto it = regions.find(bucket); it != regions.end())
            return it->second;
    }
    static std::once_flag init;
    std::call_once(init, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
    std::string region;
    if (CURL* h = curl_easy_init()) {
        const auto url = "https://" + bucket + ".s3.amazonaws.com/";
        curl_easy_setopt(h, CURLOPT_URL, url.c_str());
        curl_easy_setopt(h, CURLOPT_NOBODY, 1L);
        curl_easy_setopt(h, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(h, CURLOPT_TIMEOUT, 10L);
        curl_easy_setopt(h, CURLOPT_HEADERFUNCTION, &headerRegion);
        curl_easy_setopt(h, CURLOPT_HEADERDATA, &region);
        curl_easy_perform(h);  // 403 (private) and 301 (other region) carry the header too
        curl_easy_cleanup(h);
    }
    std::optional<std::string> result;
    if (!region.empty())
        result = region;
    std::lock_guard lock(mutex);
    regions[bucket] = result;
    return result;
}

namespace {
Access signedAccess(const std::string& location, Auth keys, std::string endpoint, const std::string& fallbackRegion)
{
    const auto bucket = splitS3(location).first;
    if (endpoint.empty())
        endpoint = env("AWS_ENDPOINT_URL_S3");
    if (endpoint.empty())
        endpoint = env("AWS_ENDPOINT_URL");
    endpoint = withoutTrailingSlashes(std::move(endpoint));
    if (keys.region.empty() && endpoint.empty())
        keys.region = bucketRegion(bucket).value_or("");
    if (keys.region.empty())
        keys.region = env("AWS_REGION");
    if (keys.region.empty())
        keys.region = env("AWS_DEFAULT_REGION");
    if (keys.region.empty())
        keys.region = fallbackRegion;
    if (keys.region.empty())
        keys.region = "us-east-1";
    keys.kind = "s3";
    Access access;
    access.kind = Access::Kind::S3;
    access.auth = std::move(keys);
    access.endpoint = std::move(endpoint);
    return access;
}
}  // namespace

Access s3Access(const std::string& location, Auth keys, std::string endpoint, bool offline)
{
    if (!location.starts_with("s3://"))
        throw std::invalid_argument("S3 credentials need an s3:// URL, not '" + location + "'");
    if (offline)
        return Access{};
    return signedAccess(location, std::move(keys), std::move(endpoint), {});
}

Access basicAccess(std::string user, std::string password)
{
    Access access;
    access.kind = Access::Kind::Basic;
    access.auth = Auth{"basic", std::move(user), std::move(password), "", ""};
    return access;
}

void reloadEnvironmentKeys(Access& access)
{
    if (!access.fromEnvironment)
        return;
    const auto keys = awsCredentials();
    if (!keys)
        throw HttpDenied("no AWS credentials found (environment, web identity, AWS_PROFILE or ~/.aws, container endpoint)");
    access.auth.user = keys->user;
    access.auth.secret = keys->secret;
    access.auth.token = keys->token;
    access.auth.renewing = keys->renewing;
}

std::pair<std::string, std::string> loadBasicAuth(const std::filesystem::path& path)
{
    std::ifstream in(path);
    if (!in)
        throw std::filesystem::filesystem_error("cannot read credentials", path, std::error_code(errno, std::generic_category()));
    const auto data = nlohmann::json::parse(in);
    if (!data.is_object())
        throw std::invalid_argument(utf8String(path) + ": expected a JSON object");
    const auto& root = data.contains("auth") && data.at("auth").is_object() ? data.at("auth") : data;
    const auto field = [&](const char* name) {
        const auto it = root.find(name);
        return it == root.end() || it->is_null() ? std::optional<std::string>{}
                                                 : std::optional<std::string>(it->is_string() ? it->get<std::string>() : it->dump());
    };
    auto user = field("username");
    if (!user)
        user = field("user");
    const auto password = field("password");
    if (!user || user->empty() || !password)
        throw std::invalid_argument(utf8String(path) + ": needs 'username' (or 'user') and 'password'");
    return {*user, *password};
}

namespace {
// The listing endpoint and key prefix of `location`/`keyPrefix`, and the location's own key
// (with its '/'), which listed keys are relative to.
struct ListingRequest {
    std::string s3;
    s3::Prefix prefix;
    std::string prefixKey;
};
ListingRequest listingRequest(const Access& access, const std::string& location, const std::string& keyPrefix)
{
    // s3+<region>:// names the region for plain HTTP; listing goes through the bucket's own endpoint.
    const auto plain = detail::withoutS3Region(location);
    const auto s3 = plain.starts_with("s3://") ? std::optional<std::string>(plain) : catalog::openDataS3Url(location);
    if (!s3)
        throw std::invalid_argument("cannot list " + location + ": plain HTTP has no listing and the group has no "
                                    "consolidated .zmetadata; open its children by name");
    const auto [bucket, key] = splitS3(*s3);
    auto origin = access.kind == Access::Kind::S3 ? bucketRoot(access, bucket) : "https://" + bucket + ".s3.amazonaws.com/";
    origin.pop_back();
    auto prefixKey = withoutTrailingSlashes(key);
    if (!prefixKey.empty())
        prefixKey += '/';
    return {*s3, s3::Prefix{origin, prefixKey + keyPrefix}, prefixKey};
}

s3::ListPage fetchPage(HttpClient& http, const ListingRequest& request, std::string_view delimiter,
                       const std::string& token, int maxKeys)
{
    std::vector<std::uint8_t> body;
    if (!http.get(s3::listUrl(request.prefix, delimiter, token, maxKeys), body))
        throw NotFound("cannot list " + request.s3 + ": bucket not found");
    return s3::parseListPage(std::string_view(reinterpret_cast<const char*>(body.data()), body.size()));
}

// Every page of a listing under `location`, with its key prefix.
void listPages(const Access& access, const std::string& location, std::string_view delimiter, const std::string& keyPrefix,
               const std::function<void(const s3::ListPage&, const std::string&)>& visit)
{
    const auto request = listingRequest(access, location, keyPrefix);
    HttpOptions options;
    options.connections = 1;
    options.auth = access.auth;
    const auto http = httpClient(options);
    std::string token;
    do {
        const auto page = fetchPage(*http, request, delimiter, token, 1000);
        visit(page, request.prefixKey);
        token = page.nextContinuationToken;
    } while (!token.empty());
}
}  // namespace

Listing listPage(const Access& access, const std::string& location, const std::string& keyPrefix,
                 const std::string& continuationToken, int maxKeys)
{
    const auto request = listingRequest(access, location, keyPrefix);
    HttpOptions options;
    options.connections = 1;
    options.auth = access.auth;
    const auto page = fetchPage(*httpClient(options), request, "/", continuationToken, maxKeys);
    Listing listing;
    for (const auto& object : page.objects) {
        auto key = object.key.substr(request.prefixKey.size());
        if (!key.empty() && key.back() != '/')
            listing.objects.push_back({std::move(key), object.size, object.etag, object.lastModified});
    }
    for (const auto& child : page.commonPrefixes) {
        auto name = child.substr(request.prefixKey.size());
        name = withoutTrailingSlashes(std::move(name));
        if (!name.empty())
            listing.children.push_back(std::move(name));
    }
    listing.nextContinuationToken = page.nextContinuationToken;
    return listing;
}

std::vector<std::string> listChildren(const Access& access, const std::string& location)
{
    std::vector<std::string> names;
    listPages(access, location, "/", {}, [&](const s3::ListPage& page, const std::string& prefixKey) {
        for (const auto& child : page.commonPrefixes) {
            auto name = child.substr(prefixKey.size());
            name = withoutTrailingSlashes(std::move(name));
            if (!name.empty())
                names.push_back(std::move(name));
        }
    });
    return names;
}

std::vector<s3::Object> listObjects(const Access& access, const std::string& location, const std::string& keyPrefix)
{
    std::vector<s3::Object> objects;
    listPages(access, location, "", keyPrefix, [&](const s3::ListPage& page, const std::string& prefixKey) {
        for (const auto& object : page.objects)
            objects.push_back({object.key.substr(prefixKey.size()), object.size, object.etag, object.lastModified});
    });
    return objects;
}

Access resolveAccess(const std::string& location, AuthMode mode, bool offline)
{
    const bool s3 = location.starts_with("s3://");
    // Open data is never signed, whatever keys the environment holds.
    if (!isRemote(location) || mode == AuthMode::Anonymous || isPublicLocation(location))
        return {};
    // Cached reads need neither signing credentials nor a bucket region.
    if (offline && s3)
        return {};
    if (mode == AuthMode::Auto && !s3)
        return {};
    if (!s3)
        throw std::invalid_argument("AWS credentials need an s3:// URL, not '" + location + "'");
    auto keys = awsCredentials();
    if (!keys) {
        if (mode == AuthMode::Auto)  // no credentials: anonymous, as for a public bucket
            return {};
        throw HttpDenied("no AWS credentials found (environment, web identity, AWS_PROFILE or ~/.aws, container endpoint)");
    }
    // The bucket's own region, then AWS_REGION, then the profile's.
    const auto profileRegion = std::move(keys->region);
    keys->region.clear();
    auto access = signedAccess(location, std::move(*keys), {}, profileRegion);
    access.fromEnvironment = true;
    return access;
}

std::string detail::withoutS3Region(const std::string& location)
{
    const auto scheme = location.starts_with("s3+") ? location.find("://") : std::string::npos;
    return scheme == std::string::npos ? location : "s3" + location.substr(scheme);
}

std::string detail::sourceCacheUrl(const std::string& location, const Access& access)
{
    return access.cacheUrl(withoutS3Region(withoutTrailingSlashes(location)));
}

std::optional<std::string> detail::readTextFile(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return std::nullopt;
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

std::optional<Json> detail::readJsonFile(const std::filesystem::path& path)
{
    const auto text = readTextFile(path);
    if (!text)
        return std::nullopt;
    try {
        return Json::parse(*text);
    } catch (const Json::exception& error) {
        throw std::runtime_error(utf8String(path) + " is not valid JSON: " + error.what());
    }
}

std::optional<std::string> detail::localDocument(const std::string& location, const std::string& name)
{
    const auto path = utf8Path(location) / utf8Path(name);
    std::error_code ec;
    if (std::filesystem::status(path, ec).type() == std::filesystem::file_type::not_found)
        return std::nullopt;
    auto text = readTextFile(path);
    if (!text)
        throw std::filesystem::filesystem_error("cannot read", path, std::error_code(errno, std::generic_category()));
    return text;
}

detail::StoreReader detail::storeReader(const Access& access, int connections)
{
    HttpOptions options;
    options.connections = connections;
    options.auth = access.auth;
    auto http = httpClient(options);
    return [access, http](const std::string& location, const std::string& name) -> std::optional<std::string> {
        if (!isRemote(location))
            return localDocument(location, name);
        std::vector<std::uint8_t> body;
        try {
            if (!http->get(access.url(joinLocation(location, name)), body))
                return std::nullopt;
        } catch (const HttpDenied& e) {
            if (access.kind == Access::Kind::Anonymous)
                throw HttpDenied(std::string(e.what()) + " (requested anonymously: pass credentials)");
            throw;
        }
        return std::string(body.begin(), body.end());
    };
}

}  // namespace vcr::zarr
