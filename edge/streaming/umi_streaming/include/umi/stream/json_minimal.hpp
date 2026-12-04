/**
 * @file json_minimal.hpp
 * @brief Minimal JSON helpers: string escaping and scalar field extraction from compact JSON.
 *
 * Designed for protocol messages that are always compact (no pretty printing), so a full
 * parser is unnecessary. The getters tolerate quoted numbers and common boolean spellings.
 */
#pragma once

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>

namespace umi::net::json {

/** Escape a string for embedding inside a JSON string literal. */
inline std::string escape_string(const std::string &s)
{
    std::ostringstream o;
    for (unsigned char c : s) {
        switch (c) {
        case '"':
            o << "\\\"";
            break;
        case '\\':
            o << "\\\\";
            break;
        case '\b':
            o << "\\b";
            break;
        case '\f':
            o << "\\f";
            break;
        case '\n':
            o << "\\n";
            break;
        case '\r':
            o << "\\r";
            break;
        case '\t':
            o << "\\t";
            break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                o << buf;
            } else {
                o << c;
            }
        }
    }
    return o.str();
}

/** Skip whitespace. */
inline void skip_ws(const std::string &s, std::size_t &i)
{
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) {
        ++i;
    }
}

/** Parse a JSON string literal starting at `i` (leading whitespace allowed). Advances `i`. */
inline bool parse_string_literal(const std::string &s, std::size_t &i, std::string &out)
{
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"')
        return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"')
            return true;
        if (c != '\\') {
            out += c;
            continue;
        }
        if (i >= s.size())
            return false;
        char e = s[i++];
        switch (e) {
        case '"':
            out += '"';
            break;
        case '\\':
            out += '\\';
            break;
        case '/':
            out += '/';
            break;
        case 'b':
            out += '\b';
            break;
        case 'f':
            out += '\f';
            break;
        case 'n':
            out += '\n';
            break;
        case 'r':
            out += '\r';
            break;
        case 't':
            out += '\t';
            break;
        case 'u': {
            if (i + 4 > s.size())
                return false;
            unsigned v = 0;
            for (int k = 0; k < 4; ++k) {
                char h = s[i++];
                v <<= 4;
                if (h >= '0' && h <= '9')
                    v += static_cast<unsigned>(h - '0');
                else if (h >= 'a' && h <= 'f')
                    v += 10u + static_cast<unsigned>(h - 'a');
                else if (h >= 'A' && h <= 'F')
                    v += 10u + static_cast<unsigned>(h - 'A');
                else
                    return false;
            }
            if (v < 0x80) {
                out += static_cast<char>(v);
            } else if (v < 0x800) {
                out += static_cast<char>(0xC0 | ((v >> 6) & 0x1F));
                out += static_cast<char>(0x80 | (v & 0x3F));
            } else {
                out += static_cast<char>(0xE0 | ((v >> 12) & 0x0F));
                out += static_cast<char>(0x80 | ((v >> 6) & 0x3F));
                out += static_cast<char>(0x80 | (v & 0x3F));
            }
            break;
        }
        default:
            return false;
        }
    }
    return false;
}

/**
 * Locate `"key"` where it appears as an object key (followed by optional whitespace and ':')
 * and return the index where the value starts. Returns nullopt when there is no match.
 *
 * Why not a single find(): a plain search can hit a string *value* that happens to contain
 * the same text. Each occurrence is therefore checked for a following ':' and skipped
 * otherwise. This makes all getters below immune to key/value substring collisions.
 */
inline std::optional<std::size_t> find_key_value_start(const std::string &s, const char *key)
{
    std::string pat = "\"";
    pat += key;
    pat += "\"";
    std::size_t from = 0;
    while (true) {
        std::size_t p = s.find(pat, from);
        if (p == std::string::npos)
            return std::nullopt;
        std::size_t i = p + pat.size();
        skip_ws(s, i);
        if (i < s.size() && s[i] == ':') {
            ++i;
            skip_ws(s, i);
            return i;
        }
        from = p + 1; // This occurrence is a value, not a key; keep looking.
    }
}

/** Read `"key": "value"`. */
inline std::optional<std::string> get_str(const std::string &s, const char *key)
{
    auto pos = find_key_value_start(s, key);
    if (!pos)
        return std::nullopt;
    std::size_t i = *pos;
    std::string val;
    if (!parse_string_literal(s, i, val))
        return std::nullopt;
    return val;
}

/** Read an integer field (32-bit range). */
inline std::optional<int> get_int(const std::string &s, const char *key)
{
    auto pos = find_key_value_start(s, key);
    if (!pos)
        return std::nullopt;
    std::size_t i = *pos;
    bool neg = false;
    if (i < s.size() && s[i] == '-') {
        neg = true;
        ++i;
    }
    if (i >= s.size() || s[i] < '0' || s[i] > '9')
        return std::nullopt;
    long long v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        v = v * 10 + (s[i] - '0');
        ++i;
    }
    if (neg)
        v = -v;
    if (v > 2147483647LL || v < -2147483648LL)
        return std::nullopt;
    return static_cast<int>(v);
}

/** Read a 64-bit integer field (for timestamps such as start_at_unix_ms). */
inline std::optional<long long> get_int64(const std::string &s, const char *key)
{
    auto pos = find_key_value_start(s, key);
    if (!pos)
        return std::nullopt;
    std::size_t i = *pos;
    bool neg = false;
    if (i < s.size() && s[i] == '-') {
        neg = true;
        ++i;
    }
    if (i >= s.size() || s[i] < '0' || s[i] > '9')
        return std::nullopt;
    long long v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        v = v * 10 + (s[i] - '0');
        ++i;
    }
    if (neg)
        v = -v;
    return v;
}

/** Read an integer field that may be either a number or a JSON string. */
inline std::optional<long long> get_int64_flexible(const std::string &s, const char *key)
{
    auto pos = find_key_value_start(s, key);
    if (!pos)
        return std::nullopt;
    std::size_t i = *pos;
    if (i >= s.size())
        return std::nullopt;
    if (s[i] == '"') {
        std::string str;
        if (!parse_string_literal(s, i, str))
            return std::nullopt;
        if (str.empty())
            return std::nullopt;
        char *end = nullptr;
        long long v = std::strtoll(str.c_str(), &end, 10);
        if (end == str.c_str())
            return std::nullopt;
        return v;
    }
    bool neg = false;
    if (s[i] == '-') {
        neg = true;
        ++i;
    }
    if (i >= s.size() || s[i] < '0' || s[i] > '9')
        return std::nullopt;
    long long v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        v = v * 10 + (s[i] - '0');
        ++i;
    }
    if (neg)
        v = -v;
    return v;
}

/**
 * Read a boolean field leniently: true/false literals, any number (0 = false), or strings
 * "true"/"false"/"on"/"off"/"yes"/"no"/"1"/"0" (case-insensitive).
 * Returns nullopt when the key is missing or the value is not recognised; callers then
 * apply their own default.
 */
inline std::optional<bool> get_bool_flexible(const std::string &s, const char *key)
{
    auto pos = find_key_value_start(s, key);
    if (!pos)
        return std::nullopt;
    std::size_t i = *pos;
    if (i >= s.size())
        return std::nullopt;
    auto match_token = [](std::string t) -> std::optional<bool> {
        for (char &c : t)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (t == "true" || t == "on" || t == "yes" || t == "1")
            return true;
        if (t == "false" || t == "off" || t == "no" || t == "0")
            return false;
        return std::nullopt;
    };
    if (s[i] == '"') {
        std::string str;
        if (!parse_string_literal(s, i, str))
            return std::nullopt;
        return match_token(str);
    }
    if (s[i] == 't' || s[i] == 'T')
        return true;
    if (s[i] == 'f' || s[i] == 'F')
        return false;
    if (s[i] == '-' || (s[i] >= '0' && s[i] <= '9')) {
        if (auto n = get_int64_flexible(s, key))
            return *n != 0;
        return std::nullopt;
    }
    return std::nullopt;
}

} // namespace umi::net::json
