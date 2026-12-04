package streaming

import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.LinkedBlockingDeque
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * The headset's `data` connection: sends binary batches to the cloud. **Send-only, never receives.**
 *
 * - Connects at network-up, **stays up 24/7**, and retries forever on disconnect (exponential backoff,
 *   capped at [StreamConstants.RECONNECT_MAX_BACKOFF_MS]).
 *   ⚠ Recording start and end **do not change the connection state**.
 * - The handshake carries the token in header `X-Stream-Token`; the path is the unguessable path from config.
 * - The send queue holds a **fixed [StreamConstants.SEND_QUEUE_CAPACITY] batches and drops the oldest whole
 *   batch when full**. ⚠ This is **the OOM floor, not a degradation strategy**, and it is the only congestion
 *   behaviour: if the link is too slow, batches are dropped — no alert, no downgrade, no adaptation.
 *   Dropped batches still consume a `batch_seq`, so the gap the cloud sees is the only trace of a local drop.
 * - ⚠ **No heartbeat** (`pingInterval = 0`): keep-alive and dead-peer detection are deliberately out of scope.
 *
 * ⚠ **Credential hygiene**: the `token` and the random part of `path` **never go into logs, exception
 * messages or any diagnostic string**. Logs always print `cloud=<host>/<redacted>`.
 */
class StreamCloudClient(
    private val deviceId: String,
    private val fwVer: String,
    /**
     * The device's **real** `kit_id` in plain text. The cloud routes rooms by it — the room name is the kit_id.
     *
     * ⚠ Required, and **must be plain text**: batch header `0x0C` holds a hash that cannot be reversed,
     * so the cloud cannot build a room from it.
     * ⚠ Must be **exactly the same** on every connection of this device, otherwise the connections land in different rooms.
     * ⚠ `kit_id` is not a credential; it may and **must** be logged — it is the only on-site clue when two kits collide.
     */
    private val kitId: String = "",
) {
    companion object {
        private const val HEADER_TOKEN = "X-Stream-Token"

        /**
         * OkHttp's own send buffer is **unbounded**; calling `send()` directly lets congestion pile up there
         * and makes our bounded queue pointless. So the next batch is only handed over once OkHttp has
         * mostly drained, pushing back-pressure into this class's queue where "drop oldest" handles it.
         */
        private const val WS_SOFT_QUEUE_LIMIT_BYTES = 64L * 1024L

        /** Backstop timeout for an in-flight handshake: clears the [connecting] flag so a new attempt can start. */
        private const val HANDSHAKE_WATCHDOG_MS = 15_000L

        /** Diagnostic threshold: wsQueue staying above it means "send stalled / half-dead connection". Well above [WS_SOFT_QUEUE_LIMIT_BYTES]. */
        private const val STALL_HARD_BYTES = 128L * 1024L
    }

    private val client: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(8, TimeUnit.SECONDS)
        .readTimeout(0, TimeUnit.SECONDS)
        .writeTimeout(10, TimeUnit.SECONDS)
        .pingInterval(0, TimeUnit.SECONDS) // no application-level keep-alive
        .retryOnConnectionFailure(true)
        .build()

    // ── Configuration (credentials never leak) ──────────────────────────
    @Volatile private var host: String = ""
    @Volatile private var path: String = ""
    @Volatile private var token: String = ""
    @Volatile private var sessionId: String = ""
    @Volatile private var timeSrcLabel: String = "timecode"

    /**
     * Whether to use TLS (`wss` / `ws`).
     *
     * ⚠ **Defaults to true**, but must be configurable — a relay may listen in **plain text** (e.g. on
     * port 80). A TLS handshake against a plain-text port fails at the TLS stage, and **the cloud application
     * layer sees nothing** (no "websocket connected" log), which is easily misread as "the cloud received
     * nothing".
     *
     * ⚠ In plain text the token and the random path segment cross the network unencrypted, so this is only
     * acceptable on an internal network for bring-up; switch back to TLS with full authentication before
     * going public.
     */
    @Volatile private var useTls: Boolean = true

    @Volatile private var ws: WebSocket? = null
    @Volatile private var registered: Boolean = false

    /** Whether a handshake is in flight. Keeps [connectLoop] from opening another one before the async handshake calls back (see there). */
    private val connecting = AtomicBoolean(false)

    @Volatile private var connectStartedMs: Long = 0L

    private val running = AtomicBoolean(false)
    private var senderThread: Thread? = null
    private var connectThread: Thread? = null

    private val queue = LinkedBlockingDeque<ByteArray>(StreamConstants.SEND_QUEUE_CAPACITY)

    // ── Stats (all of the bring-up observability) ───────────────────────
    val sentBatches = AtomicLong(0)
    val droppedOldest = AtomicLong(0)
    val sentBytes = AtomicLong(0)
    @Volatile var lastError: String = ""
        private set
    @Volatile var reconnectCount: Long = 0L
        private set

    /** Connection attempts (including failed ones). If the connection never comes up, check whether this keeps growing to see if the retry loop is running. */
    @Volatile var attemptCount: Long = 0L
        private set

    /** Instance identity: an app/scene restart creates a new instance, so a changed iid confirms "instance recreated" rather than one instance flapping. */
    private val iid = System.identityHashCode(this)

    /** Diagnostics: current backoff (maintained by connectLoop). Failure logs include it to show whether backoff is actually in effect. */
    @Volatile private var lastBackoffMs: Long = 0L

    /** Diagnostics: when the send stall started (wsQueue stuck above the threshold = half-dead connection). 0 = not stalled. */
    @Volatile private var stallSinceMs: Long = 0L

    val isConnected: Boolean get() = ws != null && registered

    /** Configure cloud access. If any of the three items is missing, the config is treated as absent (report the error, never guess). */
    fun configure(
        host: String?,
        path: String?,
        token: String?,
        sessionId: String?,
        useTls: Boolean = true,
    ): Boolean {
        if (host.isNullOrBlank() || path.isNullOrBlank() || token.isNullOrBlank()) {
            lastError = "incomplete_cloud_config"
            StreamLog.e(
                "cloud.cfg",
                "Incomplete cloud config, rejected (host/path/token are all required): " +
                    "host=${if (host.isNullOrBlank()) "missing" else "set"} " +
                    "path=${if (path.isNullOrBlank()) "missing" else "set"} " +
                    "token=${if (token.isNullOrBlank()) "missing" else "set"}",
            )
            return false
        }
        this.host = host.trim()
        this.path = path.trim().let { if (it.startsWith("/")) it else "/$it" }
        this.token = token
        this.sessionId = sessionId ?: ""
        this.useTls = useTls
        // ⚠ A wrong scheme is the number one cause of "the cloud says it received nothing": a TLS handshake
        //   against a plain-text port fails at the TLS stage and the cloud never even logs `websocket connected`.
        //   So this line must be clearly visible.
        StreamLog.i(
            "cloud.cfg",
            "Cloud config accepted scheme=${if (useTls) "wss" else "ws"} cloud=${this.host}/<redacted> " +
                "pathLen=${this.path.length} tokenLen=${this.token.length}",
        )
        if (!useTls) {
            StreamLog.w(
                "cloud.cfg",
                "⚠ Plain-text ws: the token and the random path segment travel unencrypted. Internal bring-up only; switch back to wss before going public. " +
                    "⚠ Plain text also requires usesCleartextTraffic=true on the AndroidManifest application, " +
                    "otherwise the platform blocks it before the socket opens (UnknownServiceException: CLEARTEXT not permitted)",
            )
        }
        return true
    }

    fun setSessionId(sessionId: String?) {
        this.sessionId = sessionId ?: ""
    }

    fun setTimeSrcLabel(timecodeLocked: Boolean) {
        timeSrcLabel = if (timecodeLocked) "timecode" else "local_mono"
    }

    /** Call at network-up. Idempotent. */
    fun start() {
        if (host.isEmpty() || token.isEmpty()) {
            StreamLog.e("cloud.start", "start() rejected: not configured yet (host/token empty)")
            return
        }
        if (!running.compareAndSet(false, true)) {
            StreamLog.i("cloud.start", "start() no-op: connection threads already running")
            return
        }

        connectThread = Thread({ connectLoop() }, "StreamCloudConnect").apply {
            isDaemon = true
            start()
        }
        senderThread = Thread({ senderLoop() }, "StreamCloudSender").apply {
            isDaemon = true
            start()
        }
        StreamLog.i("cloud.start", "Connect and sender threads started cloud=$host/<redacted> iid=$iid (kept alive 24/7)")
    }

    /** Only call on process exit / permanent shutdown; do **not** call this at recording end. */
    fun stop() {
        if (!running.compareAndSet(true, false)) return
        queue.clear()
        try {
            ws?.close(1000, null)
        } catch (_: Throwable) {
        }
        ws = null
        registered = false
        // ⚠ Must be cleared too: otherwise connecting is still true on the next start() and the guard locks reconnects out forever.
        connecting.set(false)
        connectThread?.interrupt()
        senderThread?.interrupt()
        connectThread = null
        senderThread = null
        StreamLog.w("cloud.stop", "Connection shut down permanently sent=${sentBatches.get()} dropped=${droppedOldest.get()}")
    }

    /**
     * Enqueue one batch. **When full, drop the oldest whole batch** (not the newest — the newest is what the model needs most).
     *
     * Returns immediately and never blocks the caller (the caller is the batching thread; blocking it would stall capture).
     * Single producer (the pipe thread), so "evict the head, then enqueue" cannot race.
     */
    fun enqueue(batch: ByteArray) {
        StreamLog.once(
            "cloud.enq.first",
            "cloud.enq",
            "First batch enqueued bytes=${batch.size} connected=$isConnected registered=$registered " +
                "(if this line appears but cloud.send never logs a first batch, the break is in the sender thread; check registered)",
        )
        if (queue.offerLast(batch)) return
        // Queue full → drop the oldest whole batch, then insert
        queue.pollFirst()
        droppedOldest.incrementAndGet()
        if (!queue.offerLast(batch)) droppedOldest.incrementAndGet()
        StreamLog.periodic("cloud.enq.full", 2_000L, "cloud.enq") {
            "Send queue full (capacity ${StreamConstants.SEND_QUEUE_CAPACITY}), dropping the oldest whole batch " +
                "dropped=${droppedOldest.get()} connected=$isConnected — link too slow or not connected"
        }
    }

    /**
     * Discard every **pending** batch, e.g. when the host stops streaming mid-session and older frames must not reach the cloud.
     * ⚠ Only clears this class's bounded queue; the one or two batches already handed to OkHttp's buffer or
     * being written to the socket cannot be recalled. Once the stream gate is closed no new batches arrive,
     * so uploads stop almost immediately after the queue is cleared.
     */
    fun clearQueue() {
        val n = queue.size
        queue.clear()
        StreamLog.i("cloud.enq", "Send queue cleared, dropped $n pending batches")
    }

    private fun connectLoop() {
        var backoffMs = 200L
        while (running.get()) {
            // ⚠ `newWebSocket` is **asynchronous**: it returns immediately, and `ws` is only set in onOpen.
            //    Without this guard, any handshake that takes longer than one backoff period triggers another
            //    one on the next round, and nobody cancels the orphans — they pile into the cloud's single
            //    pico-record/data slot (the cloud rule is "a later connection with the same role replaces the
            //    earlier one") and make diagnostics a mess.
            if (ws == null && !connecting.get()) {
                try {
                    connecting.set(true)
                    connectStartedMs = System.currentTimeMillis()
                    openOnce()
                    // ⚠ Do **not** reset the backoff here: `openOnce()` only kicks off the async handshake,
                    //    and returning does not mean we are connected (`ws` is only set in onOpen).
                    //    Resetting `backoffMs = 200L` here used to knock the backoff back to 200 ms every
                    //    round — measured at 295 attempts in one minute, i.e. no backoff at all.
                    //    Backoff is adjusted only at the end of the loop, based on whether we actually connected.
                } catch (t: Throwable) {
                    connecting.set(false)
                    lastError = t.javaClass.simpleName
                    StreamLog.w(
                        "cloud.try",
                        "Threw while starting the handshake: ${t.javaClass.simpleName}: ${redact(t.message)}",
                    )
                }
            } else if (connecting.get()) {
                // Backstop for a stuck handshake: clear the flag after the timeout so the next round can
                // retry (OkHttp also times out and calls back on its own)
                val inFlightMs = System.currentTimeMillis() - connectStartedMs
                if (inFlightMs > HANDSHAKE_WATCHDOG_MS) {
                    StreamLog.w("cloud.try", "Handshake watchdog: in flight for ${inFlightMs}ms with no callback, clearing the flag and retrying")
                    connecting.set(false)
                }
            }
            try {
                Thread.sleep(backoffMs)
            } catch (_: InterruptedException) {
                return
            }
            backoffMs = if (ws == null) {
                (backoffMs * 2).coerceAtMost(StreamConstants.RECONNECT_MAX_BACKOFF_MS)
            } else {
                200L
            }
            lastBackoffMs = backoffMs
        }
    }

    private fun openOnce() {
        val url = (if (useTls) "wss://" else "ws://") + host + path
        val req = Request.Builder()
            .url(url)
            .addHeader(HEADER_TOKEN, token)
            .build()
        attemptCount++
        // ⚠ Log only the host and lengths, never the random path segment or the token.
        // ⚠ While the connection is down this runs every 200 ms – 5 s, so it **must not be mirrored to the
        //   host log every round** (it would flood the log file): the first 3 attempts are logged one by one
        //   (the most valuable evidence), then aggregated to one line every 5 seconds.
        val tryLine = "Connect attempt #$attemptCount scheme=${if (useTls) "wss" else "ws"} " +
            "cloud=$host/<redacted> pathLen=${path.length} tokenLen=${token.length} " +
            "role=pico-record conn=data"
        if (attemptCount <= 3L) {
            StreamLog.i("cloud.try", tryLine)
        } else {
            StreamLog.periodic("cloud.try", 5_000L, "cloud.try") { tryLine }
        }
        client.newWebSocket(req, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                connecting.set(false)
                ws = webSocket
                registered = false
                lastError = ""
                // ⚠ Handshake details matter for debugging: HTTP code, negotiated subprotocol, whether a proxy was used
                StreamLog.i(
                    "cloud.open",
                    "WS connected cloud=$host/<redacted> http=${response.code} " +
                        "protocol=${response.protocol} " +
                        "subproto=${response.header("Sec-WebSocket-Protocol") ?: "(none)"} " +
                        "handshakeMs=${response.receivedResponseAtMillis - response.sentRequestAtMillis} " +
                        "attempt#$attemptCount",
                )
                // Diagnostics: the "healthy baseline" network state at connect time, for comparison with failures
                StreamLog.i("cloud.open", "Baseline at connect iid=$iid ${NetDiag.snapshot(host)}")
                try {
                    val reg = buildRegisterJson()
                    val ok = webSocket.send(reg)
                    registered = ok
                    // ⚠ registered gates every send (senderLoop drops batches while !registered), so this line
                    //   must reach the host log: when it is false the device is "connected but sends nothing".
                    StreamLog.i(
                        "cloud.reg",
                        "register sent ok=$ok bytes=${reg.toByteArray(Charsets.UTF_8).size} " +
                            "role=pico-record conn=data kit_id=${kitId.ifBlank { "(empty!)" }} (registered=$registered; " +
                            "while false, every later batch is dropped)",
                    )
                    if (!ok) lastError = "register_enqueue_failed"
                } catch (t: Throwable) {
                    lastError = "register:" + t.javaClass.simpleName
                    StreamLog.e(
                        "cloud.reg",
                        "register send failed: ${t.javaClass.simpleName}: ${redact(t.message)}" +
                            " → registered stays false, later batches are dropped",
                    )
                }
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                // The `data` connection is send-only. Anything other than register_ack is ignored and not
                // parsed — but during bring-up we want to see what the cloud replied; replies carry no
                // credentials, so they can be logged.
                StreamLog.i("cloud.rx", "Cloud replied ${text.length}B: ${redact(text.take(300))}")
            }

            override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                // Same as above; should never happen
                StreamLog.w("cloud.rx", "Binary message on the data connection ${bytes.size}B (unexpected)")
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                connecting.set(false)
                // ⚠ The URL / headers / response body may echo credentials back — always pass through redact()
                val http = response?.let { "http=${it.code} ${it.message}" } ?: "http=(none, failed at the transport layer)"
                lastError = t.javaClass.simpleName + (response?.let { ":" + it.code } ?: "")
                ws = null
                registered = false
                reconnectCount++
                val failLine = "Connect/connection failed cloud=$host/<redacted> $http " +
                    "err=${t.javaClass.simpleName}: ${redact(t.message)}" +
                    (t.cause?.let { " cause=${it.javaClass.simpleName}: ${redact(it.message)}" } ?: "") +
                    " reconnects=$reconnectCount attempts=$attemptCount" +
                    " iid=$iid backoff=${lastBackoffMs}ms ${NetDiag.snapshot(host)}"
                // ⚠ Same reasoning as cloud.try: failures also repeat every 200 ms – 5 s, so log the first 3
                //   one by one and aggregate every 5 seconds after that
                if (reconnectCount <= 3L) {
                    StreamLog.w("cloud.fail", failLine)
                } else {
                    StreamLog.periodic("cloud.fail", 5_000L, "cloud.fail") { failLine }
                }
                // Spell out the common causes in the log so nobody has to guess from the exception name
                // ⚠ Each hint is logged once per cause category (once), not repeated on every retry
                val hint = when {
                    response?.code == 404 ->
                        "404: wrong access path (the unguessable path segment)"
                    response?.code == 401 || response?.code == 403 ->
                        "${response.code}: wrong token or wrong header name (expected $HEADER_TOKEN)"
                    response?.code == 502 || response?.code == 503 || response?.code == 504 ->
                        "${response.code}: the backend behind the gateway/LB is down; the request never reached the cloud process"
                    t is java.net.UnknownServiceException ->
                        "Plain text blocked by the platform: the AndroidManifest application needs " +
                            "usesCleartextTraffic=true, or switch the cloud to wss. " +
                            "⚠ This happens before the socket opens, so the cloud application layer sees nothing"
                    t is java.net.UnknownHostException ->
                        "DNS cannot resolve the host; check cloud_host in the network config"
                    t is java.net.ConnectException ->
                        "TCP connect failed: port closed / blocked by a security group / address unreachable"
                    t is java.net.SocketTimeoutException ->
                        "Timeout: the port is reachable but the peer does not respond (maybe not a TLS port)"
                    t is javax.net.ssl.SSLException ->
                        "TLS failed: certificate/host mismatch, self-signed certificate, or the peer only has a plain-text port"
                    else -> null
                }
                if (hint != null) {
                    StreamLog.once(
                        "cloud.fail.hint." + t.javaClass.simpleName + (response?.code ?: 0),
                        "cloud.fail",
                        "  → $hint",
                        "W",
                    )
                }
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                connecting.set(false)
                ws = null
                registered = false
                reconnectCount++
                StreamLog.w(
                    "cloud.closed",
                    "Connection closed code=$code reason=${redact(reason)} " +
                        "(sent=${sentBatches.get()} dropped=${droppedOldest.get()})",
                )
                if (code == 1000 && reason.isBlank()) {
                    StreamLog.once(
                        "cloud.closed.1000",
                        "cloud.closed",
                        "  → Closed normally by the peer. On a role conflict the cloud lets the later connection replace the earlier one; " +
                            "make sure no other client (e.g. a debug probe) holds the pico-record/data slot",
                        "W",
                    )
                }
            }
        })
    }

    /** ⚠ Strip the token and the random path segment from any output. */
    private fun redact(s: String?): String {
        if (s.isNullOrEmpty()) return s ?: ""
        var r = s
        if (token.isNotEmpty()) r = r.replace(token, "<redacted-token>")
        if (path.isNotEmpty()) r = r.replace(path, "<redacted-path>")
        return r
    }

    private fun buildRegisterJson(): String {
        val caps = JSONObject().put(
            "slots",
            JSONArray().apply { StreamConstants.CAPABILITY_SLOTS.forEach { put(it) } },
        )
        return JSONObject()
            .put("type", "register")
            .put("role", "pico-record")
            .put("conn", "data")
            .put("kit_id", kitId)   // plain text; the cloud routes the room by it
            .put("device_id", deviceId)
            .put("session_id", sessionId)
            .put("fw_ver", fwVer)
            .put("proto_ver", StreamConstants.PROTO_VER)
            .put("slot_table_ver", StreamConstants.SLOT_TABLE_VER)
            .put("time_src", timeSrcLabel)
            .put("capabilities", caps)
            .toString()
    }

    private fun senderLoop() {
        while (running.get()) {
            val batch: ByteArray = try {
                queue.pollFirst(200, TimeUnit.MILLISECONDS) ?: continue
            } catch (_: InterruptedException) {
                return
            }

            val sock = ws
            if (sock == null || !registered) {
                // Not connected → drop immediately, no caching. The queue is OOM protection, not an offline buffer.
                droppedOldest.incrementAndGet()
                // ⚠ This is the only trace of "batches exist but cannot be sent". When the stream gate is open
                //   and the cloud receives nothing, check this line first: ws=null means not connected,
                //   registered=false means connected but registration failed.
                StreamLog.periodic("cloud.send.nolink", 2_000L, "cloud.send") {
                    "Batch ready but link unavailable, dropping batch ws=${if (sock == null) "null" else "ok"} " +
                        "registered=$registered dropped=${droppedOldest.get()} " +
                        "queue=${queue.size} lastError=$lastError"
                }
                continue
            }

            // Push back-pressure into this class's bounded queue (see WS_SOFT_QUEUE_LIMIT_BYTES)
            var guard = 0
            while (running.get() && sock.queueSize() > WS_SOFT_QUEUE_LIMIT_BYTES && guard < 50) {
                try {
                    Thread.sleep(2)
                } catch (_: InterruptedException) {
                    return
                }
                guard++
            }

            // Diagnostics: if wsQueue is still above the hard threshold after throttling, the socket cannot
            //   write yet reports no error = half-dead connection. Record how long it lasts plus the network
            //   state at that moment, to tell "stalled" from "really disconnected" next time.
            val wsq = sock.queueSize()
            if (wsq > STALL_HARD_BYTES) {
                if (stallSinceMs == 0L) stallSinceMs = System.currentTimeMillis()
                StreamLog.periodic("cloud.send.stall", 2_000L, "cloud.send") {
                    "⚠ Send stalled wsQueue=${wsq}B for=${System.currentTimeMillis() - stallSinceMs}ms " +
                        "(cannot write but no error = half-dead connection) queue=${queue.size} sent=${sentBatches.get()} " +
                        "iid=$iid ${NetDiag.snapshot(host)}"
                }
            } else if (stallSinceMs != 0L) {
                StreamLog.i("cloud.send", "Send stall recovered wsQueue=${wsq}B stalledFor=${System.currentTimeMillis() - stallSinceMs}ms iid=$iid")
                stallSinceMs = 0L
            }

            // ⚠ `t_sent_unix_ms` is filled at the very last moment before the socket write
            BatchAssembler.patchSentTimestamp(batch, System.currentTimeMillis())
            val ok = try {
                sock.send(batch.toByteString(0, batch.size))
            } catch (t: Throwable) {
                lastError = t.javaClass.simpleName
                false
            }
            if (ok) {
                val n = sentBatches.incrementAndGet()
                sentBytes.addAndGet(batch.size.toLong())
                if (n == 1L) {
                    StreamLog.i(
                        "cloud.send",
                        "✅ First batch written to socket bytes=${batch.size} — link to the cloud is up",
                    )
                }
                StreamLog.periodic("cloud.send.stat", 2_000L, "cloud.send") {
                    "Stats sent=$n bytes=${sentBytes.get()} dropped=${droppedOldest.get()} " +
                        "queue=${queue.size} wsQueue=${sock.queueSize()}"
                }
            } else {
                droppedOldest.incrementAndGet()
                StreamLog.periodic("cloud.send.fail", 2_000L, "cloud.send") {
                    "socket.send returned false or threw, dropping batch dropped=${droppedOldest.get()} " +
                        "lastError=$lastError"
                }
            }
        }
    }

    /** Diagnostic snapshot. ⚠ Contains no token and no random path segment. */
    fun diagnosticsJson(): JSONObject = JSONObject()
        .put("connected", isConnected)
        .put("cloud_host", host)
        .put("scheme", if (useTls) "wss" else "ws")
        .put("sent_batches", sentBatches.get())
        .put("sent_bytes", sentBytes.get())
        .put("dropped_oldest", droppedOldest.get())
        .put("reconnects", reconnectCount)
        .put("attempts", attemptCount)
        .put("queue_depth", queue.size)
        .put("last_error", lastError)
}
