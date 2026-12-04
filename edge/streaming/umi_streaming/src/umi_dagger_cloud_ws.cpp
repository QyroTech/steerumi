/**
 * @file umi_dagger_cloud_ws.cpp
 * @brief Implementation of DaggerCloudWs: TLS (OpenSSL) + WS upgrade (X-Dagger-Token) + binary frames.
 */
#include "umi_dagger_cloud_ws.hpp"

#include "json_minimal.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <openssl/rand.h>
#include <openssl/sha.h>
#include <openssl/ssl.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>

namespace umi::net::dagger {

namespace {
constexpr int kBackoffStartMs = 500;
constexpr int kBackoffMaxMs   = 5000;
// Idle keepalive: the connection is send-only, so a silently dead peer is normally detected
// only on the next write. Sending a WS ping after this much idle time forces a write and
// turns the failure into a reconnect attempt.
constexpr int kIdlePingMs     = 15000;
constexpr char kWsGuid[]      = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

std::string base64(const unsigned char *p, std::size_t n)
{
    static const char *t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    for (std::size_t i = 0; i < n; i += 3) {
        const unsigned a = p[i];
        const unsigned b = (i + 1 < n) ? p[i + 1] : 0;
        const unsigned c = (i + 2 < n) ? p[i + 2] : 0;
        o.push_back(t[a >> 2]);
        o.push_back(t[((a & 3) << 4) | (b >> 4)]);
        o.push_back((i + 1 < n) ? t[((b & 15) << 2) | (c >> 6)] : '=');
        o.push_back((i + 2 < n) ? t[c & 63] : '=');
    }
    return o;
}

/// Split wss://host[:port]/path (TLS) or ws://host[:port]/path (plain).
/// Defaults to 443 for wss and 80 for ws when no port is given.
bool parse_ws_url(const std::string &url, bool *tls, std::string *host, int *port, std::string *path)
{
    std::string r = url;
    *tls = true;
    if (r.compare(0, 6, "wss://") == 0) {
        *tls = true;
        r = r.substr(6);
    } else if (r.compare(0, 5, "ws://") == 0) {
        *tls = false;
        r = r.substr(5);
    }
    const std::size_t slash = r.find('/');
    if (slash == std::string::npos)
        return false;
    std::string hostport = r.substr(0, slash);
    *path = r.substr(slash);
    const std::size_t colon = hostport.find(':');
    if (colon == std::string::npos) {
        *host = hostport;
        *port = *tls ? 443 : 80;
    } else {
        *host = hostport.substr(0, colon);
        *port = std::atoi(hostport.c_str() + colon + 1);
    }
    return !host->empty() && *port > 0;
}

int tcp_connect(const std::string &host, int port)
{
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo *res = nullptr;
    const std::string sport = std::to_string(port);
    if (getaddrinfo(host.c_str(), sport.c_str(), &hints, &res) != 0 || res == nullptr)
        return -1;
    int fd = -1;
    for (addrinfo *ai = res; ai != nullptr; ai = ai->ai_next) {
        fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0)
            continue;
        if (::connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
            // OS-level keepalive complements the application ping: the kernel detects a dead
            // or half-open peer, and the application ping forces a write failure.
            int on = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &on, sizeof(on));
#ifdef TCP_KEEPIDLE
            int idle = 20, intvl = 5, cnt = 3; // idle 20 s, probe every 5 s, give up after 3
            ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
            ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
            ::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#endif
            break;
        }
        ::close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

// Unified read/write: TLS when ssl is non-null, plain fd otherwise.
bool io_write_all(SSL *ssl, int fd, const std::uint8_t *buf, std::size_t len)
{
    std::size_t off = 0;
    while (off < len) {
        int w;
        if (ssl != nullptr)
            w = SSL_write(ssl, buf + off, static_cast<int>(len - off));
        else
            w = static_cast<int>(::send(fd, buf + off, len - off, MSG_NOSIGNAL));
        if (w <= 0)
            return false;
        off += static_cast<std::size_t>(w);
    }
    return true;
}

int io_read1(SSL *ssl, int fd, char *c)
{
    if (ssl != nullptr)
        return SSL_read(ssl, c, 1);
    return static_cast<int>(::recv(fd, c, 1, 0));
}

/// Send one WS frame (client frames must be masked). opcode 0x1 text / 0x2 binary.
bool ws_send_frame(SSL *ssl, int fd, std::uint8_t opcode, const std::uint8_t *payload, std::size_t len)
{
    std::vector<std::uint8_t> out;
    out.push_back(static_cast<std::uint8_t>(0x80 | (opcode & 0x0F))); // FIN + opcode
    constexpr std::uint8_t mb = 0x80;                                 // mask bit
    if (len < 126) {
        out.push_back(static_cast<std::uint8_t>(len | mb));
    } else if (len < 65536) {
        out.push_back(static_cast<std::uint8_t>(126 | mb));
        out.push_back((len >> 8) & 0xFF);
        out.push_back(len & 0xFF);
    } else {
        out.push_back(static_cast<std::uint8_t>(127 | mb));
        for (int i = 7; i >= 0; --i)
            out.push_back(static_cast<std::uint8_t>((static_cast<std::uint64_t>(len) >> (i * 8)) & 0xFF));
    }
    std::uint8_t mask[4];
    if (RAND_bytes(mask, 4) != 1)
        return false;
    out.insert(out.end(), mask, mask + 4);
    const std::size_t hdr = out.size();
    out.resize(hdr + len);
    for (std::size_t i = 0; i < len; ++i)
        out[hdr + i] = static_cast<std::uint8_t>(payload[i] ^ mask[i % 4]);
    return io_write_all(ssl, fd, out.data(), out.size());
}
} // namespace

DaggerCloudWs::~DaggerCloudWs()
{
    stop();
}

bool DaggerCloudWs::start()
{
    if (running_.exchange(true))
        return true; // already running (idempotent)
    if (!cfg_.valid()) {
        running_.store(false);
        std::fprintf(stderr, "[dagger.ws] invalid configuration (missing url), not starting\n");
        return false;
    }
    worker_ = std::thread([this] { worker_fn(); });
    return true;
}

void DaggerCloudWs::stop()
{
    if (!running_.exchange(false)) {
        if (worker_.joinable())
            worker_.join();
        return;
    }
    sendq_.stop(); // wakes pop_blocking() so run_send_loop() can exit
    // Interrupt a worker blocked in SSL_connect/SSL_read. The worker itself closes the
    // socket, so the SSL object is never freed from another thread.
    if (fd_ >= 0)
        ::shutdown(fd_, SHUT_RDWR);
    if (worker_.joinable())
        worker_.join();
}

void DaggerCloudWs::worker_fn()
{
    int backoff = kBackoffStartMs;
    while (running_.load()) {
        const bool ok = connect_handshake_register();
        if (ok) {
            backoff = kBackoffStartMs; // reset backoff after a successful connect
            connected_.store(true);
            run_send_loop();           // blocks until disconnect or stop
            connected_.store(false);
            close_socket();
            if (!running_.load())
                break;
        }
        // Failure or disconnect: reconnect with exponential backoff.
        for (int waited = 0; waited < backoff && running_.load(); waited += 50)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        backoff = backoff < kBackoffMaxMs ? backoff * 2 : kBackoffMaxMs;
    }
    connected_.store(false);
}

std::string DaggerCloudWs::build_register_json() const
{
    // Slot capabilities: slots [1,0,0,1,1] - this endpoint provides video + skin + gripper
    // and no headset/tracker hardware.
    std::ostringstream o;
    o << "{\"type\":\"register\""
      << ",\"role\":\"" << json::escape_string(cfg_.role_str) << "\""
      << ",\"conn\":\"data\""
      << ",\"kit_id\":\"" << json::escape_string(cfg_.kit_id_text) << "\""
      << ",\"device_id\":\"" << json::escape_string(cfg_.device_id) << "\""
      << ",\"session_id\":\"" << json::escape_string(cfg_.session_id) << "\""
      << ",\"fw_ver\":\"" << json::escape_string(cfg_.fw_ver) << "\""
      << ",\"proto_ver\":" << int(kProtoVer)
      << ",\"slot_table_ver\":" << int(kSlotTableVer)
      << ",\"time_src\":\"" << json::escape_string(cfg_.time_src) << "\""
      << ",\"capabilities\":{\"slots\":[1,0,0,1,1]}}";
    return o.str();
}

// (Optional TLS) connect + WS upgrade (optional X-Dagger-Token) + send the register text frame.
bool DaggerCloudWs::connect_handshake_register()
{
    bool tls = true;
    std::string host, path;
    int port = 0;
    if (!parse_ws_url(cfg_.url, &tls, &host, &port, &path)) {
        std::fprintf(stderr, "[dagger.ws] url parse failed (content redacted)\n");
        return false;
    }
    fd_ = tcp_connect(host, port);
    if (fd_ < 0) {
        std::fprintf(stderr, "[dagger.ws] TCP connect failed (endpoint redacted)\n");
        return false;
    }
    SSL *ssl = nullptr; // null = plain socket
    if (tls) {
        SSL_CTX *ctx = SSL_CTX_new(TLS_client_method());
        if (ctx == nullptr) {
            close_socket();
            return false;
        }
        ssl = SSL_new(ctx);
        if (ssl == nullptr) {
            SSL_CTX_free(ctx);
            close_socket();
            return false;
        }
        SSL_set_fd(ssl, fd_);
        SSL_set_tlsext_host_name(ssl, host.c_str()); // SNI
        if (SSL_connect(ssl) != 1) {
            std::fprintf(stderr, "[dagger.ws] TLS handshake failed\n");
            SSL_free(ssl);
            SSL_CTX_free(ctx);
            close_socket();
            return false;
        }
        ssl_ = ssl;
        ssl_ctx_ = ctx;
    } else {
        std::fprintf(stderr, "[dagger.ws] plain ws connection (no TLS, endpoint redacted)\n");
    }

    // WS upgrade request (X-Dagger-Token optional; never logged)
    std::uint8_t keyraw[16];
    RAND_bytes(keyraw, sizeof(keyraw));
    const std::string key = base64(keyraw, sizeof(keyraw));
    std::ostringstream req;
    req << "GET " << path << " HTTP/1.1\r\n"
        << "Host: " << host << "\r\n"
        << "Upgrade: websocket\r\nConnection: Upgrade\r\n"
        << "Sec-WebSocket-Key: " << key << "\r\n"
        << "Sec-WebSocket-Version: 13\r\n";
    if (!cfg_.token.empty())
        req << "X-Dagger-Token: " << cfg_.token << "\r\n";
    req << "\r\n";
    const std::string reqs = req.str();
    if (!io_write_all(ssl, fd_, reinterpret_cast<const std::uint8_t *>(reqs.data()), reqs.size())) {
        close_socket();
        return false;
    }
    // Read the handshake response up to \r\n\r\n
    std::string resp;
    char ch;
    while (resp.find("\r\n\r\n") == std::string::npos && resp.size() < 8192) {
        const int r = io_read1(ssl, fd_, &ch);
        if (r <= 0) {
            close_socket();
            return false;
        }
        resp.push_back(ch);
    }
    unsigned char sha[SHA_DIGEST_LENGTH];
    const std::string acc_in = key + kWsGuid;
    SHA1(reinterpret_cast<const unsigned char *>(acc_in.data()), acc_in.size(), sha);
    const std::string expect = base64(sha, SHA_DIGEST_LENGTH);
    if (resp.find(" 101 ") == std::string::npos || resp.find(expect) == std::string::npos) {
        std::fprintf(stderr, "[dagger.ws] WS upgrade rejected (not 101 or Accept mismatch)\n");
        close_socket();
        return false;
    }
    // Send register (text frame, masked)
    const std::string reg = build_register_json();
    if (!ws_send_frame(ssl, fd_, 0x1, reinterpret_cast<const std::uint8_t *>(reg.data()), reg.size())) {
        close_socket();
        return false;
    }
    std::fprintf(stderr, "[dagger.ws] connected and registered (kit_id=%s role=%s%s)\n",
                 cfg_.kit_id_text.c_str(), cfg_.role_str.c_str(), tls ? "" : ", plain");
    return true;
}

// pop queue -> write binary WS frames; return on write failure to trigger a reconnect.
// Idle (no batch for kIdlePingMs) -> send a WS ping as a liveness probe; any write failure
// exits, and the worker reconnects with backoff.
bool DaggerCloudWs::run_send_loop()
{
    std::vector<std::uint8_t> buf;
    while (running_.load() && connected_.load()) {
        const auto st = sendq_.pop_blocking_for(buf, kIdlePingMs);
        if (st == DaggerSendQueue::PopStatus::kStopped)
            break;
        if (st == DaggerSendQueue::PopStatus::kTimeout) {
            // Liveness probe (opcode 0x9, empty payload, masked). Send-only: no pong wait;
            // the point is to make a dead connection surface as a write failure.
            if (!ws_send_frame(static_cast<SSL *>(ssl_), fd_, 0x9, nullptr, 0))
                return true;
            continue;
        }
        // Data frame: plain socket when ssl_ is null, TLS otherwise.
        if (!ws_send_frame(static_cast<SSL *>(ssl_), fd_, 0x2, buf.data(), buf.size())) {
            return true; // write failed -> reconnect
        }
        buf.clear();
    }
    return true;
}

void DaggerCloudWs::close_socket()
{
    if (ssl_ != nullptr) {
        SSL_shutdown(static_cast<SSL *>(ssl_));
        SSL_free(static_cast<SSL *>(ssl_));
        ssl_ = nullptr;
    }
    if (ssl_ctx_ != nullptr) {
        SSL_CTX_free(static_cast<SSL_CTX *>(ssl_ctx_));
        ssl_ctx_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

} // namespace umi::net::dagger
