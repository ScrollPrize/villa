#include "vc_reader/sftp.hpp"
#include "ssh_process.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#else
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace vcr::sftp {
namespace {
constexpr uint32_t kMaxPacket = 16 * 1024 * 1024;
constexpr uint32_t kChunk = 32768;                  // fallback READ/WRITE size; every server accepts it
constexpr uint32_t kMaxReadChunk = 256 * 1024;      // upper cap when limits@openssh.com permits larger reads
constexpr size_t kTargetReadInFlightBytes = 4 * 1024 * 1024;
constexpr size_t kReadsInFlight = 64;               // 2 MiB per round trip at 32 KiB chunks
constexpr size_t kWritesInFlight = 64;

enum Type : uint8_t {
    Init = 1, Version = 2, Open = 3, Close = 4, ReadRequest = 5, WriteRequest = 6, Lstat = 7, Fstat = 8,
    Setstat = 9, Fsetstat = 10, Opendir = 11, Readdir = 12, Remove = 13, Mkdir = 14, Rmdir = 15, Realpath = 16, Stat = 17,
    Rename = 18, StatusReply = 101, HandleReply = 102, DataReply = 103, NameReply = 104, AttrsReply = 105,
    Extended = 200, ExtendedReply = 201,
};

inline uint32_t readU32Be(const std::byte* p)
{
    return (uint32_t(std::to_integer<uint8_t>(p[0])) << 24) |
           (uint32_t(std::to_integer<uint8_t>(p[1])) << 16) |
           (uint32_t(std::to_integer<uint8_t>(p[2])) << 8) |
           uint32_t(std::to_integer<uint8_t>(p[3]));
}
enum AttributeFlags : uint32_t { SizeFlag = 1, OwnerFlag = 2, PermissionsFlag = 4, TimesFlag = 8, ExtendedFlag = 0x80000000u };

std::mutex authenticatorMutex;
Authenticator processAuthenticator;

Authenticator currentAuthenticator()
{
    std::lock_guard lock(authenticatorMutex);
    return processAuthenticator;
}

uint16_t availableLoopbackPort()
{
#ifdef _WIN32
    WSADATA data;
    if (WSAStartup(MAKEWORD(2, 2), &data)) throw std::runtime_error("Cannot initialize TCP forwarding");
    struct Cleanup { ~Cleanup() { WSACleanup(); } } cleanup;
    const auto socket = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (socket == INVALID_SOCKET) throw std::runtime_error("Cannot allocate a TCP forwarding socket");
    int length = sizeof(sockaddr_in);
#else
    const auto socket = ::socket(AF_INET, SOCK_STREAM, 0);
    if (socket < 0) throw std::runtime_error("Cannot allocate a TCP forwarding socket");
    socklen_t length = sizeof(sockaddr_in);
#endif
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const bool ok = ::bind(socket, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0 &&
                    ::getsockname(socket, reinterpret_cast<sockaddr*>(&address), &length) == 0;
#ifdef _WIN32
    closesocket(socket);
#else
    ::close(socket);
#endif
    if (!ok) throw std::runtime_error("Cannot allocate a loopback port for SSH forwarding");
    // ssh must bind this port itself. ExitOnForwardFailure prevents readiness
    // if another process wins the race after we release the reservation.
    return ntohs(address.sin_port);
}

void u32(std::string& b, uint32_t v)
{
    for (int n = 24; n >= 0; n -= 8) b += char(v >> n);
}
void u64(std::string& b, uint64_t v)
{
    u32(b, uint32_t(v >> 32));
    u32(b, uint32_t(v));
}
void str(std::string& b, std::string_view v)
{
    u32(b, uint32_t(v.size()));
    b.append(v);
}

struct Packet {
    std::string bytes;
    size_t pos = 0;
    uint8_t byte()
    {
        if (pos >= bytes.size()) throw std::runtime_error("truncated SFTP packet");
        return uint8_t(bytes[pos++]);
    }
    uint32_t integer()
    {
        if (bytes.size() - pos < 4) throw std::runtime_error("truncated SFTP packet");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v = (v << 8) | uint8_t(bytes[pos++]);
        return v;
    }
    uint64_t large()
    {
        const uint64_t hi = integer();
        return (hi << 32) | integer();
    }
    std::string_view stringView()
    {
        const auto n = integer();
        if (n > bytes.size() - pos) throw std::runtime_error("invalid SFTP string length");
        const std::string_view out(bytes.data() + pos, n);
        pos += n;
        return out;
    }
    std::string string()
    {
        const auto view = stringView();
        return std::string(view);
    }
    bool done() const { return pos >= bytes.size(); }
};

Attributes attributes(Packet& p)
{
    Attributes a;
    const auto flags = p.integer();
    if (flags & SizeFlag) a.size = p.large();
    if (flags & OwnerFlag) { p.integer(); p.integer(); }
    if (flags & PermissionsFlag) a.permissions = p.integer();
    if (flags & TimesFlag) { p.integer(); a.modified = p.integer(); }
    if (flags & ExtendedFlag)
        for (auto n = p.integer(); n--;) { p.string(); p.string(); }
    return a;
}

int hexValue(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
std::string decode(std::string_view text)
{
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '%') { out += text[i]; continue; }
        if (i + 2 >= text.size() || hexValue(text[i + 1]) < 0 || hexValue(text[i + 2]) < 0)
            throw std::invalid_argument("Invalid percent encoding in SFTP URL");
        out += char(hexValue(text[i + 1]) * 16 + hexValue(text[i + 2]));
        i += 2;
    }
    return out;
}
std::string encode(std::string_view text, std::string_view literal)
{
    static constexpr char digits[] = "0123456789ABCDEF";
    std::string out;
    for (const char c : text) {
        const auto u = static_cast<unsigned char>(c);
        if (std::isalnum(u) || std::string_view("-._~").find(c) != std::string_view::npos ||
            literal.find(c) != std::string_view::npos)
            out += c;
        else { out += '%'; out += digits[u >> 4]; out += digits[u & 15]; }
    }
    return out;
}
}  // namespace

StatusError::StatusError(uint32_t code, const std::string& message)
    : std::runtime_error("SFTP status " + std::to_string(code) + ": " + message), status(code)
{}

bool isSftpUrl(std::string_view text) noexcept
{
    auto starts = [&](std::string_view prefix) {
        if (text.size() < prefix.size()) return false;
        for (size_t i = 0; i < prefix.size(); ++i)
            if (std::tolower(static_cast<unsigned char>(text[i])) != prefix[i]) return false;
        return true;
    };
    return starts("sftp://") || starts("ssh://");
}

std::string encodePath(std::string_view path) { return encode(path, "!$&'()*+,;=:@/"); }

Url parseUrl(std::string_view text)
{
    const auto invalid = [] {
        return std::invalid_argument("Expected sftp://[user@]host[:port]/absolute/path (no password, query or fragment)");
    };
    if (!isSftpUrl(text)) throw invalid();
    for (const char c : text)
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) throw invalid();
    const auto rest = text.substr(text.find("://") + 3);
    if (rest.find_first_of("?#") != std::string_view::npos) throw invalid();
    const auto slash = rest.find('/');
    const auto authority = rest.substr(0, slash);
    Url url;
    auto hostPort = authority;
    if (const auto at = authority.rfind('@'); at != std::string_view::npos) {
        const auto user = authority.substr(0, at);
        if (user.empty() || user.find(':') != std::string_view::npos) throw invalid();
        url.user = decode(user);
        hostPort = authority.substr(at + 1);
    }
    std::string_view port;
    if (hostPort.starts_with('[')) {
        const auto close = hostPort.find(']');
        if (close == std::string_view::npos) throw invalid();
        url.host = hostPort.substr(1, close - 1);
        const auto after = hostPort.substr(close + 1);
        if (!after.empty()) {
            if (after[0] != ':') throw invalid();
            port = after.substr(1);
            if (port.empty()) throw invalid();
        }
        if (url.host.empty() || url.host.find_first_not_of("0123456789abcdefABCDEF:.") != std::string::npos) throw invalid();
    } else {
        const auto colon = hostPort.rfind(':');
        url.host = hostPort.substr(0, colon);
        if (colon != std::string_view::npos) {
            port = hostPort.substr(colon + 1);
            if (port.empty()) throw invalid();
        }
        for (const char c : url.host)
            if (!std::isalnum(static_cast<unsigned char>(c)) && c != '.' && c != '-' && c != '_') throw invalid();
    }
    if (url.host.empty() || url.host[0] == '-' || (!url.user.empty() && url.user[0] == '-')) throw invalid();
    std::transform(url.host.begin(), url.host.end(), url.host.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (!port.empty()) {
        if (port.size() > 5 || port.find_first_not_of("0123456789") != std::string_view::npos) throw invalid();
        const auto value = std::stoul(std::string(port));
        if (value == 0 || value > 65535) throw invalid();
        url.port = uint16_t(value);
    }
    url.path = slash == std::string_view::npos ? "/" : decode(rest.substr(slash));
    if (url.path.find_first_of(std::string_view("\0\n\r", 3)) != std::string::npos)
        throw std::invalid_argument("Invalid control character in SFTP path");
    return url;
}

std::string Url::authority() const
{
    auto out = user.empty() ? std::string() : user + "@";
    out += host.find(':') != std::string::npos ? "[" + host + "]" : host;
    if (port) out += ":" + std::to_string(*port);
    return out;
}

std::string Url::str() const
{
    auto out = std::string("sftp://") + (user.empty() ? "" : encode(user, "!$&'()*+,;=") + "@");
    out += host.find(':') != std::string::npos ? "[" + host + "]" : host;
    if (port) out += ":" + std::to_string(*port);
    return out + encodePath(path);
}

Url Url::withPath(std::string newPath) const
{
    auto out = *this;
    out.path = std::move(newPath);
    return out;
}

void setAuthenticator(Authenticator authenticator)
{
    std::lock_guard lock(authenticatorMutex);
    processAuthenticator = std::move(authenticator);
}

Url parseForwardUrl(std::string_view endpoint)
{
    auto url = parseUrl(endpoint);
    if (!url.port || url.path != "/")
        throw std::invalid_argument("Expected ssh://[user@]host:SERVICE_PORT or sftp://[user@]host:SERVICE_PORT (no file path)");
    return url;
}

struct Forward::Impl {
    std::string endpoint;
    std::unique_ptr<detail::SshProcess> process;
    std::atomic<bool> stopDrain{false};
    std::thread drain;

    ~Impl()
    {
        // Stop and join the drain thread before process is destroyed.
        stopDrain.store(true, std::memory_order_relaxed);
        if (drain.joinable()) drain.join();
    }
};

Forward::Forward(const std::string& endpoint, Options options) : impl_(std::make_unique<Impl>())
{
    auto destination = parseForwardUrl(endpoint);
    const auto servicePort = *destination.port;
    destination.port.reset(); // SSH login uses ~/.ssh/config, not the service port.
    const auto localPort = availableLoopbackPort();
    impl_->endpoint = "http://127.0.0.1:" + std::to_string(localPort);
    impl_->process = std::make_unique<detail::SshProcess>(destination, options, currentAuthenticator(),
        "127.0.0.1:" + std::to_string(localPort) + ":127.0.0.1:" + std::to_string(servicePort));
    std::string output;
    auto activity = std::chrono::steady_clock::now();
    while (output.find("VC_SSH_FORWARD_READY\n") == std::string::npos &&
           output.find("VC_SSH_FORWARD_READY\r\n") == std::string::npos) {
        if (options.cancelled && options.cancelled()) throw std::runtime_error("SSH forwarding cancelled");
        const auto now = std::chrono::steady_clock::now();
        if (impl_->process->prompting()) activity = now;
        if (now - activity > options.idleTimeout)
            throw std::runtime_error("SSH forwarding timed out: " + impl_->process->diagnostics());
        std::byte buffer[256];
        const auto count = impl_->process->read(buffer, std::chrono::milliseconds(100));
        output.append(reinterpret_cast<const char*>(buffer), count);
        if (output.size() > 4096) output.erase(0, output.size() - 4096);
    }
    impl_->process->authenticated();
    // A long-lived forward must drain ssh's diagnostics even between HTTP
    // requests, or repeated remote connection errors can fill its stderr pipe.
    impl_->drain = std::thread([process = impl_->process.get(), stop = &impl_->stopDrain] {
        std::byte buffer[256];
        while (!stop->load(std::memory_order_relaxed)) {
            try { process->read(buffer, std::chrono::milliseconds(100)); }
            catch (const std::exception&) { break; }
        }
    });
}

Forward::~Forward() = default;
const std::string& Forward::endpoint() const { return impl_->endpoint; }

struct Session::Impl {
    Url url;
    Options options;
    std::unique_ptr<detail::SshProcess> process;
    uint32_t serial = 0;
    uint32_t readChunkSize = kChunk;
    uint64_t maxOpenHandles = 0;
    size_t maxReadsInFlight = kReadsInFlight;
    std::map<uint32_t, Packet> replies;
    std::map<std::string, std::string, std::less<>> extensions;
    std::deque<uint32_t> writes;  // unacknowledged WRITE requests, oldest first
    std::chrono::steady_clock::time_point lastActivity = std::chrono::steady_clock::now();
    bool waitingForUser = false;

    void check()
    {
        if (options.cancelled && options.cancelled()) throw std::runtime_error("SFTP transfer cancelled");
        const auto now = std::chrono::steady_clock::now();
        if (process->prompting()) { waitingForUser = true; return; }
        if (waitingForUser) { waitingForUser = false; lastActivity = now; }
        if (now - lastActivity > options.idleTimeout)
            throw std::runtime_error("SSH connection failed or stalled: " + process->diagnostics() +
                                     " Verify login and host trust using ssh from a terminal.");
    }
    void readExactInto(std::span<std::byte> out)
    {
        for (size_t have = 0; have < out.size();) {
            check();
            const auto got = process->read(out.subspan(have), std::chrono::milliseconds(100));
            if (got) { have += got; lastActivity = std::chrono::steady_clock::now(); }
        }
    }
    void skipExact(size_t n)
    {
        std::byte scratch[4096];
        while (n > 0) {
            const size_t step = std::min(n, sizeof(scratch));
            readExactInto(std::span<std::byte>(scratch, step));
            n -= step;
        }
    }
    std::string readExact(size_t n)
    {
        std::string out(n, '\0');
        readExactInto(std::as_writable_bytes(std::span(out)));
        return out;
    }
    Packet packet()
    {
        std::byte lenBuf[4];
        readExactInto(lenBuf);
        const auto size = readU32Be(lenBuf);
        if (!size || size > kMaxPacket) throw std::runtime_error("invalid SFTP packet size");
        return {readExact(size)};
    }
    void sendRaw(std::string_view framed)
    {
        lastActivity = std::chrono::steady_clock::now();
        process->write(std::as_bytes(std::span(framed)), [this] { check(); });
    }
    void send(const std::string& body)
    {
        std::string framed;
        framed.reserve(4 + body.size());
        u32(framed, uint32_t(body.size()));
        framed += body;
        sendRaw(framed);
    }
    uint32_t appendReadRequest(std::string& burst, std::string_view handle, uint64_t offset, uint32_t size)
    {
        const auto id = ++serial;
        if (id == 0) throw std::runtime_error("SFTP request IDs exhausted; reconnecting");
        const uint32_t bodyLen = uint32_t(1 + 4 + 4 + handle.size() + 8 + 4);
        u32(burst, bodyLen);
        burst += char(ReadRequest);
        u32(burst, id);
        str(burst, handle);
        u64(burst, offset);
        u32(burst, size);
        return id;
    }
    uint32_t request(uint8_t type, const std::string& payload)
    {
        const auto id = ++serial;
        if (id == 0) throw std::runtime_error("SFTP request IDs exhausted; reconnecting");
        std::string framed;
        framed.reserve(9 + payload.size());
        u32(framed, uint32_t(5 + payload.size()));
        framed += char(type);
        u32(framed, id);
        framed += payload;
        sendRaw(framed);
        return id;
    }
    // Replies to pipelined requests may arrive in any order.
    Packet response(uint32_t id, uint8_t expected)
    {
        while (!replies.contains(id)) {
            auto incoming = packet();
            incoming.pos = 1;
            const auto responseId = incoming.integer();
            incoming.pos = 0;
            if (responseId == 0 || responseId > serial || replies.size() > maxReadsInFlight + kWritesInFlight ||
                !replies.emplace(responseId, std::move(incoming)).second)
                throw std::runtime_error("Invalid SFTP response ID");
        }
        auto p = std::move(replies.at(id));
        replies.erase(id);
        const auto type = p.byte();
        if (p.integer() != id) throw std::runtime_error("SFTP response ID mismatch");
        if (type == StatusReply) {
            const auto status = p.integer();
            const auto message = p.string();
            if (status || expected != StatusReply) throw StatusError(status, message);
        } else if (type != expected)
            throw std::runtime_error("Unexpected SFTP response type");
        return p;
    }
    // Every request other than WRITE first collects queued write replies, so a
    // later read or sync cannot overtake them.
    void flush()
    {
        std::optional<StatusError> failure;
        while (!writes.empty()) {
            const auto id = writes.front();
            writes.pop_front();
            try { response(id, StatusReply); }
            catch (const StatusError& error) { if (!failure) failure = error; }
        }
        if (failure) throw *failure;
    }
    Packet call(uint8_t type, const std::string& payload, uint8_t expected)
    {
        flush();
        return response(request(type, payload), expected);
    }
    std::string pathPayload(const std::string& path)
    {
        std::string b;
        str(b, path);
        return b;
    }
};

Session::Session(const Url& destination, Options options) : impl_(std::make_unique<Impl>())
{
    impl_->url = destination;
    impl_->options = std::move(options);
    impl_->process = std::make_unique<detail::SshProcess>(destination, impl_->options, currentAuthenticator());
    std::string init(1, char(Init));
    u32(init, 3);
    impl_->send(init);
    auto version = impl_->packet();
    if (version.byte() != Version || version.integer() != 3) throw std::runtime_error("Server does not support SFTP v3");
    while (!version.done()) {
        auto name = version.string();
        impl_->extensions[std::move(name)] = version.string();
    }
    impl_->process->authenticated();
    if (supports("limits@openssh.com")) {
        try {
            std::string b;
            str(b, "limits@openssh.com");
            auto lim = impl_->call(Extended, b, ExtendedReply);
            const uint64_t maxPacket = lim.large();
            const uint64_t maxRead = lim.large();
            (void)lim.large();  // max_write_len
            impl_->maxOpenHandles = lim.large();
            uint64_t chunk = maxRead ? maxRead : kChunk;
            if (maxPacket > 64) chunk = std::min(chunk, maxPacket - 64);
            chunk = std::clamp<uint64_t>(chunk, kChunk, kMaxReadChunk);
            impl_->readChunkSize = uint32_t(chunk);
            impl_->maxReadsInFlight = std::max<size_t>(16, std::min<size_t>(128, kTargetReadInFlightBytes / impl_->readChunkSize));
        } catch (const StatusError&) {
            // Keep conservative defaults if the server refuses limits@openssh.com.
        }
    }
}

Session::~Session() = default;

void Session::setOptions(Options options)
{
    impl_->options = std::move(options);
    impl_->lastActivity = std::chrono::steady_clock::now();
}
const Url& Session::destination() const { return impl_->url; }
bool Session::supports(std::string_view extension) const { return impl_->extensions.find(extension) != impl_->extensions.end(); }
uint32_t Session::readChunkSize() const { return impl_->readChunkSize; }
uint64_t Session::maxOpenHandles() const { return impl_->maxOpenHandles; }
bool Session::transportClosed() const { return impl_->process->closed(); }

Attributes Session::stat(const std::string& path)
{
    auto p = impl_->call(Stat, impl_->pathPayload(path), AttrsReply);
    return attributes(p);
}
Attributes Session::lstat(const std::string& path)
{
    auto p = impl_->call(Lstat, impl_->pathPayload(path), AttrsReply);
    return attributes(p);
}

std::vector<DirectoryEntry> Session::list(const std::string& path)
{
    const auto handle = impl_->call(Opendir, impl_->pathPayload(path), HandleReply).string();
    std::vector<DirectoryEntry> result;
    for (;;) {
        Packet p;
        try {
            p = impl_->call(Readdir, impl_->pathPayload(handle), NameReply);
        } catch (const StatusError& error) {
            if (error.status == Eof) break;
            close(handle);
            throw;
        }
        for (auto count = p.integer(); count--;) {
            auto name = p.string();
            p.string();  // long name
            auto a = attributes(p);
            if (name == "." || name == "..") continue;
            if (name.find('/') != std::string::npos || name.find('\0') != std::string::npos)
                throw std::runtime_error("Invalid SFTP directory entry");
            result.push_back({std::move(name), a});
        }
    }
    close(handle);
    return result;
}

std::string Session::realpath(const std::string& path)
{
    auto p = impl_->call(Realpath, impl_->pathPayload(path), NameReply);
    if (p.integer() != 1) throw std::runtime_error("Invalid SFTP realpath reply");
    return p.string();
}

void Session::mkdir(const std::string& path, uint32_t mode)
{
    auto b = impl_->pathPayload(path);
    u32(b, PermissionsFlag);
    u32(b, mode);
    impl_->call(Mkdir, b, StatusReply);
}
void Session::rmdir(const std::string& path) { impl_->call(Rmdir, impl_->pathPayload(path), StatusReply); }
void Session::remove(const std::string& path) { impl_->call(Remove, impl_->pathPayload(path), StatusReply); }
void Session::rename(const std::string& from, const std::string& to)
{
    // Plain SFTP rename refuses an existing target; OpenSSH's extension replaces it.
    const bool posix = supports("posix-rename@openssh.com");
    std::string b;
    if (posix) str(b, "posix-rename@openssh.com");
    str(b, from);
    str(b, to);
    impl_->call(posix ? Extended : Rename, b, StatusReply);
}

Session::Handle Session::open(const std::string& path, uint32_t flags, uint32_t mode)
{
    auto b = impl_->pathPayload(path);
    u32(b, flags);
    if (flags & Create) { u32(b, PermissionsFlag); u32(b, mode); }
    else u32(b, 0);
    return impl_->call(Open, b, HandleReply).string();
}
void Session::close(const Handle& handle) { impl_->call(Close, impl_->pathPayload(handle), StatusReply); }
Attributes Session::fstat(const Handle& handle)
{
    auto p = impl_->call(Fstat, impl_->pathPayload(handle), AttrsReply);
    return attributes(p);
}
void Session::truncate(const Handle& handle, uint64_t size)
{
    auto b = impl_->pathPayload(handle);
    u32(b, SizeFlag);
    u64(b, size);
    impl_->call(Fsetstat, b, StatusReply);
}
void Session::setPermissions(const Handle& handle, uint32_t mode)
{
    auto b = impl_->pathPayload(handle);
    u32(b, PermissionsFlag);
    u32(b, mode);
    impl_->call(Fsetstat, b, StatusReply);
}
void Session::setPathPermissions(const std::string& path, uint32_t mode)
{
    auto b = impl_->pathPayload(path);
    u32(b, PermissionsFlag);
    u32(b, mode);
    impl_->call(Setstat, b, StatusReply);
}
void Session::fsync(const Handle& handle)
{
    if (!supports("fsync@openssh.com")) throw StatusError(OpUnsupported, "server lacks fsync@openssh.com");
    std::string b;
    str(b, "fsync@openssh.com");
    str(b, handle);
    impl_->call(Extended, b, StatusReply);
}

size_t Session::read(const Handle& handle, uint64_t offset, std::span<std::byte> out)
{
    impl_->flush();
    struct Pending { uint32_t size; uint64_t relOffset; };
    std::unordered_map<uint32_t, Pending> active;
    const uint32_t chunkSize = impl_->readChunkSize;
    const size_t maxInFlight = impl_->maxReadsInFlight;
    std::string burst;
    burst.reserve(maxInFlight * (32 + handle.size()));
    uint64_t submitted = 0, end = out.size();
    auto queueReq = [&](uint64_t rel, uint32_t size) {
        const uint32_t id = impl_->appendReadRequest(burst, handle, offset + rel, size);
        active.emplace(id, Pending{size, rel});
    };
    auto flushBurst = [&] {
        if (!burst.empty()) { impl_->sendRaw(burst); burst.clear(); }
    };
    auto drain = [&] {
        while (!active.empty()) {
            std::byte hdr[9];
            impl_->readExactInto(hdr);
            const uint32_t pktLen = readU32Be(hdr);
            if (pktLen < 5 || pktLen > kMaxPacket) break;
            const uint32_t id = readU32Be(hdr + 5);
            impl_->skipExact(pktLen - 5);
            active.erase(id);
        }
    };
    while (submitted < end || !active.empty()) {
        while (submitted < end && active.size() < maxInFlight) {
            const auto n = uint32_t(std::min<uint64_t>(chunkSize, end - submitted));
            queueReq(submitted, n);
            submitted += n;
        }
        flushBurst();
        if (active.empty()) break;
        std::byte hdr[9];
        impl_->readExactInto(hdr);
        const uint32_t pktLen = readU32Be(hdr);
        if (pktLen < 5 || pktLen > kMaxPacket) throw std::runtime_error("invalid SFTP packet size");
        const uint8_t type = std::to_integer<uint8_t>(hdr[4]);
        const uint32_t id = readU32Be(hdr + 5);
        const auto it = active.find(id);
        if (it == active.end()) {
            impl_->skipExact(pktLen - 5);
            throw std::runtime_error("Invalid SFTP response ID");
        }
        const Pending r = it->second;
        active.erase(it);
        if (type == DataReply) {
            if (pktLen < 9) { drain(); throw std::runtime_error("truncated SFTP packet"); }
            std::byte dlenBuf[4];
            impl_->readExactInto(dlenBuf);
            const uint32_t dataLen = readU32Be(dlenBuf);
            if (dataLen == 0 || dataLen > r.size || uint64_t(9) + dataLen > pktLen) {
                if (pktLen > 9) impl_->skipExact(pktLen - 9);
                drain();
                throw std::runtime_error("Invalid SFTP read length");
            }
            impl_->readExactInto(out.subspan(size_t(r.relOffset), dataLen));
            if (pktLen > 9 + dataLen) impl_->skipExact(pktLen - 9 - dataLen);
            if (dataLen < r.size && r.relOffset + dataLen < end)
                queueReq(r.relOffset + dataLen, uint32_t(std::min<uint64_t>(r.size - dataLen, end - r.relOffset - dataLen)));
            continue;
        }
        Packet body{impl_->readExact(pktLen - 5)};
        if (type == StatusReply) {
            const auto status = body.integer();
            const auto message = body.string();
            if (status == Eof) {
                end = std::min(end, r.relOffset);
                continue;
            }
            drain();
            throw StatusError(status, message);
        }
        drain();
        throw std::runtime_error("Unexpected SFTP response type");
    }
    return size_t(end);
}

void Session::read(const Handle& handle, std::span<const ReadRange> ranges)
{
    impl_->flush();
    struct Pending { uint32_t size; uint64_t offset; std::byte* out; };
    std::unordered_map<uint32_t, Pending> active;
    const uint32_t chunkSize = impl_->readChunkSize;
    const size_t maxInFlight = impl_->maxReadsInFlight;
    std::string burst;
    burst.reserve(maxInFlight * (32 + handle.size()));
    auto queueReq = [&](uint64_t offset, uint32_t size, std::byte* out) {
        const uint32_t id = impl_->appendReadRequest(burst, handle, offset, size);
        active.emplace(id, Pending{size, offset, out});
    };
    auto flushBurst = [&] {
        if (!burst.empty()) { impl_->sendRaw(burst); burst.clear(); }
    };
    auto drain = [&] {
        while (!active.empty()) {
            std::byte hdr[9];
            impl_->readExactInto(hdr);
            const uint32_t pktLen = readU32Be(hdr);
            if (pktLen < 5 || pktLen > kMaxPacket) break;
            const uint32_t id = readU32Be(hdr + 5);
            impl_->skipExact(pktLen - 5);
            active.erase(id);
        }
    };
    size_t range = 0;
    uint64_t within = 0;  // bytes of ranges[range] already asked for
    for (;;) {
        while (active.size() < maxInFlight && range < ranges.size()) {
            const auto& r = ranges[range];
            if (within >= r.out.size()) { ++range; within = 0; continue; }
            const auto n = uint32_t(std::min<uint64_t>(chunkSize, r.out.size() - within));
            queueReq(r.offset + within, n, r.out.data() + within);
            within += n;
        }
        flushBurst();
        if (active.empty()) break;
        std::byte hdr[9];
        impl_->readExactInto(hdr);
        const uint32_t pktLen = readU32Be(hdr);
        if (pktLen < 5 || pktLen > kMaxPacket) throw std::runtime_error("invalid SFTP packet size");
        const uint8_t type = std::to_integer<uint8_t>(hdr[4]);
        const uint32_t id = readU32Be(hdr + 5);
        const auto it = active.find(id);
        if (it == active.end()) {
            impl_->skipExact(pktLen - 5);
            throw std::runtime_error("Invalid SFTP response ID");
        }
        const Pending r = it->second;
        active.erase(it);
        if (type == DataReply) {
            if (pktLen < 9) { drain(); throw std::runtime_error("truncated SFTP packet"); }
            std::byte dlenBuf[4];
            impl_->readExactInto(dlenBuf);
            const uint32_t dataLen = readU32Be(dlenBuf);
            if (dataLen == 0 || dataLen > r.size || uint64_t(9) + dataLen > pktLen) {
                if (pktLen > 9) impl_->skipExact(pktLen - 9);
                drain();
                throw std::runtime_error("Invalid SFTP read length");
            }
            impl_->readExactInto(std::span<std::byte>(r.out, dataLen));
            if (pktLen > 9 + dataLen) impl_->skipExact(pktLen - 9 - dataLen);
            // Servers may return short reads: request the remainder separately.
            if (dataLen < r.size) queueReq(r.offset + dataLen, r.size - dataLen, r.out + dataLen);
            continue;
        }
        Packet body{impl_->readExact(pktLen - 5)};
        if (type == StatusReply) {
            const auto status = body.integer();
            const auto message = body.string();
            drain();
            if (status == Eof) throw std::runtime_error("SFTP file ended inside a requested range");
            throw StatusError(status, message);
        }
        drain();
        throw std::runtime_error("Unexpected SFTP response type");
    }
}

uint64_t Session::read(const Handle& handle, uint64_t offset, uint64_t length,
                       const std::function<void(std::span<const std::byte>)>& sink)
{
    std::vector<std::byte> window(4 << 20);
    uint64_t delivered = 0;
    while (delivered < length) {
        const auto want = size_t(std::min<uint64_t>(window.size(), length - delivered));
        const auto got = read(handle, offset + delivered, std::span(window).first(want));
        if (got) sink(std::span(window).first(got));
        delivered += got;
        if (got < want) break;
    }
    return delivered;
}

void Session::write(const Handle& handle, uint64_t offset, std::span<const std::byte> data)
{
    for (size_t done = 0; done < data.size();) {
        const auto n = std::min<size_t>(kChunk, data.size() - done);
        auto b = impl_->pathPayload(handle);
        u64(b, offset + done);
        str(b, std::string_view(reinterpret_cast<const char*>(data.data() + done), n));
        impl_->writes.push_back(impl_->request(WriteRequest, b));
        done += n;
        if (impl_->writes.size() > kWritesInFlight) {
            const auto id = impl_->writes.front();
            impl_->writes.pop_front();
            impl_->response(id, StatusReply);
        }
    }
}
void Session::flush() { impl_->flush(); }
bool Session::writesPending() const { return !impl_->writes.empty(); }

}  // namespace vcr::sftp
