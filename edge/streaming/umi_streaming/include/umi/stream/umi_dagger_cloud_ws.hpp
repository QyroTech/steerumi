/**
 * @file umi_dagger_cloud_ws.hpp
 * @brief Outbound WebSocket connection to the cloud ingestion service (send-only).
 *
 * One persistent WSS connection per device: established when the network is up, kept alive,
 * and reconnected with exponential backoff on failure. Starting or stopping a recording
 * only opens/closes the streaming gate; it never creates or tears down the connection.
 * The handshake carries an optional X-Dagger-Token header.
 *
 * Credential discipline: the token and opaque path segment must never appear in logs, error
 * messages or crash traces.
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "umi_dagger_batch.hpp" // Role
#include "umi_dagger_sendq.hpp"

namespace umi::net::dagger {

struct DaggerCloudConfig {
    std::string url;            // ws://host:port/path (plain) or wss://... (TLS) - never log
    std::string token;          // X-Dagger-Token value; empty = omit the header - never log
    bool        use_tls = true;
    // Fields reported in the register message
    Role        role       = Role::kUmiLeft;
    std::string role_str   = "umi-left";  // "umi-left" / "umi-right"
    std::string kit_id_text;              // plain kit id used for room routing
    std::string device_id;
    std::string session_id;
    std::string fw_ver;
    std::string time_src   = "t3_timecode"; // fallback: "local_mono"
    bool        valid() const { return !url.empty(); }
};

class DaggerCloudWs {
public:
    DaggerCloudWs() = default;
    ~DaggerCloudWs();

    DaggerCloudWs(const DaggerCloudWs &) = delete;
    DaggerCloudWs &operator=(const DaggerCloudWs &) = delete;

    void configure(const DaggerCloudConfig &cfg) { cfg_ = cfg; }

    /// Start the background connection thread (idempotent). Returns false for invalid config.
    bool start();
    /// Stop and join (idempotent).
    void stop();

    /// Enqueue one serialized batch; returns true if a batch was dropped (queue full).
    /// Batches can be enqueued before the connection is ready.
    bool send_binary(std::vector<std::uint8_t> &&batch) { return sendq_.push(std::move(batch)); }

    bool connected() const { return connected_.load(); }
    DaggerSendQueue::Stats queue_stats() const { return sendq_.stats(); }

private:
    void worker_fn();
    bool connect_handshake_register(); ///< TCP/TLS + WS upgrade + register
    bool run_send_loop();              ///< pop queue -> write binary frames until stop/error
    void close_socket();
    std::string build_register_json() const;

    DaggerCloudConfig cfg_;
    // Real-time policy: keep only the newest batch, so a congested link drops old frames.
    // Safe because the 224 encoder produces all-intra frames (gop=1): dropping intermediate
    // batches never breaks downstream decoding.
    DaggerSendQueue   sendq_{1, kMaxBatchBytes};
    std::thread       worker_;
    std::atomic<bool> running_{false};
    std::atomic<bool> connected_{false};
    int               fd_ = -1;      // TCP socket
    void             *ssl_ = nullptr; // SSL* (void* keeps OpenSSL out of the header)
    void             *ssl_ctx_ = nullptr; // SSL_CTX*
};

} // namespace umi::net::dagger
