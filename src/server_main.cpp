// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#include "haven_diff/backend.hpp"
#include "haven_diff/clip.hpp"
#include "haven_diff/compute.hpp"
#include "haven_diff/diffusion_forge.hpp"
#include "haven_diff/flux.hpp"
#include "haven_diff/haven_features.hpp"
#include "haven_diff/haven_memory.hpp"
#include "haven_diff/image_io.hpp"
#include "haven_diff/lora.hpp"
#include "haven_diff/pipeline.hpp"
#include "haven_diff/scheduler.hpp"
#include "haven_diff/t5.hpp"
#include "haven_diff/tokenizer.hpp"
#include "haven_diff/unet.hpp"
#include "haven_diff/vae.hpp"
#include "haven_diff/weights.hpp"
#include "webui_html.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <shellapi.h>
using SocketHandle = SOCKET;
static constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
static void close_socket(SocketHandle s) noexcept { if (s != INVALID_SOCKET) closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
using SocketHandle = int;
static constexpr SocketHandle kInvalidSocket = -1;
static void close_socket(SocketHandle s) noexcept { if (s >= 0) close(s); }
#endif

namespace {

std::atomic<bool> g_running{true};
static constexpr size_t kMaxListenSockets = 16;
std::atomic<SocketHandle> g_listen_socks[kMaxListenSockets];

void init_listen_slots() {
    for (size_t i = 0; i < kMaxListenSockets; ++i) {
        g_listen_socks[i].store(kInvalidSocket, std::memory_order_relaxed);
    }
}

void close_all_listen_sockets() {
    for (size_t i = 0; i < kMaxListenSockets; ++i) {
        const SocketHandle s = g_listen_socks[i].exchange(kInvalidSocket);
        if (s != kInvalidSocket) close_socket(s);
    }
}

void handle_signal(int) {
    g_running.store(false);
    close_all_listen_sockets();
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::vector<std::string> parse_bind_hosts(const std::string& raw) {
    std::vector<std::string> hosts;
    size_t start = 0;
    while (start <= raw.size()) {
        size_t sep = raw.find_first_of(",;", start);
        std::string token = (sep == std::string::npos) ? raw.substr(start) : raw.substr(start, sep - start);
        size_t f = token.find_first_not_of(" \t\r\n");
        size_t l = token.find_last_not_of(" \t\r\n");
        if (f != std::string::npos && l != std::string::npos) {
            token = token.substr(f, l - f + 1);
            if (to_lower(token) == "localhost") token = "127.0.0.1";
            if (!token.empty() && std::find(hosts.begin(), hosts.end(), token) == hosts.end()) {
                hosts.push_back(token);
            }
        }
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    if (hosts.empty()) hosts.push_back("127.0.0.1");
    return hosts;
}

bool ends_with_ci(const std::string& s, const std::string& suf) {
    if (suf.size() > s.size()) return false;
    return to_lower(s.substr(s.size() - suf.size())) == to_lower(suf);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string url_decode(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            const int hi = hex(in[i + 1]);
            const int lo = hex(in[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        } else if (in[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(in[i]);
    }
    return out;
}

// ============================================================================
// Minimal Clean-Room JSON Parser (Zero External Dependencies)
// ============================================================================

struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    bool is_object() const noexcept { return kind == Kind::Object; }
    bool is_array() const noexcept { return kind == Kind::Array; }
    bool is_string() const noexcept { return kind == Kind::String; }
    bool is_number() const noexcept { return kind == Kind::Number; }
    bool is_bool() const noexcept { return kind == Kind::Bool; }

    const JsonValue* get(const std::string& key) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }

    std::string str(const std::string& key, const std::string& def = "") const {
        const auto* v = get(key);
        return (v && v->is_string()) ? v->sval : def;
    }

    double num(const std::string& key, double def = 0.0) const {
        const auto* v = get(key);
        return (v && v->is_number()) ? v->nval : def;
    }

    int integer(const std::string& key, int def = 0) const {
        const auto* v = get(key);
        return (v && v->is_number()) ? static_cast<int>(std::llround(v->nval)) : def;
    }

    bool flag(const std::string& key, bool def = false) const {
        const auto* v = get(key);
        return (v && v->is_bool()) ? v->bval : def;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!parse_val(out, err, 0)) return false;
        skip_ws();
        return true;
    }

private:
    void skip_ws() noexcept {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\r' || s_[p_] == '\n')) ++p_;
    }

    bool parse_str(std::string& out, std::string& err) {
        if (p_ >= s_.size() || s_[p_] != '"') { err = "Expected JSON string"; return false; }
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= s_.size()) { err = "Truncated JSON escape"; return false; }
                char e = s_[p_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > s_.size()) { err = "Truncated \\u escape"; return false; }
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[p_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                            else { err = "Invalid hex in \\u escape"; return false; }
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "Unterminated JSON string";
        return false;
    }

    bool parse_val(JsonValue& out, std::string& err, int depth) {
        if (depth > 32) { err = "JSON nesting too deep"; return false; }
        skip_ws();
        if (p_ >= s_.size()) { err = "Unexpected end of JSON"; return false; }
        char c = s_[p_];
        if (c == '"') {
            out.kind = JsonValue::Kind::String;
            return parse_str(out.sval, err);
        }
        if (c == '{') {
            ++p_;
            out.kind = JsonValue::Kind::Object;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == '}') { ++p_; return true; }
            while (true) {
                skip_ws();
                std::string k;
                if (!parse_str(k, err)) return false;
                skip_ws();
                if (p_ >= s_.size() || s_[p_] != ':') { err = "Expected ':' in JSON object"; return false; }
                ++p_;
                JsonValue v;
                if (!parse_val(v, err, depth + 1)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p_ < s_.size() && s_[p_] == ',') { ++p_; continue; }
                if (p_ < s_.size() && s_[p_] == '}') { ++p_; return true; }
                err = "Expected ',' or '}' in JSON object";
                return false;
            }
        }
        if (c == '[') {
            ++p_;
            out.kind = JsonValue::Kind::Array;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ']') { ++p_; return true; }
            while (true) {
                JsonValue v;
                if (!parse_val(v, err, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p_ < s_.size() && s_[p_] == ',') { ++p_; continue; }
                if (p_ < s_.size() && s_[p_] == ']') { ++p_; return true; }
                err = "Expected ',' or ']' in JSON array";
                return false;
            }
        }
        if (s_.compare(p_, 4, "true") == 0) { p_ += 4; out.kind = JsonValue::Kind::Bool; out.bval = true; return true; }
        if (s_.compare(p_, 5, "false") == 0) { p_ += 5; out.kind = JsonValue::Kind::Bool; out.bval = false; return true; }
        if (s_.compare(p_, 4, "null") == 0) { p_ += 4; out.kind = JsonValue::Kind::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = s_.c_str() + p_;
            char* end = nullptr;
            out.nval = std::strtod(start, &end);
            if (end == start) { err = "Invalid JSON number"; return false; }
            p_ = static_cast<size_t>(end - s_.c_str());
            out.kind = JsonValue::Kind::Number;
            return true;
        }
        err = "Unexpected character in JSON";
        return false;
    }

    const std::string& s_;
    size_t p_ = 0;
};

std::string auto_find_clip_merges() {
    namespace fs = std::filesystem;
    const std::vector<std::string> local_candidates = {
        "bpe_simple_vocab_16e6.txt", "merges.txt", "assets/bpe_simple_vocab_16e6.txt", "tokenizer/merges.txt"
    };
    for (const auto& c : local_candidates) {
        std::error_code ec;
        if (fs::exists(c, ec) && fs::is_regular_file(c, ec)) return c;
    }
    const char* home = std::getenv("USERPROFILE");
    if (!home) home = std::getenv("HOME");
    if (home) {
        const fs::path hf_hub = fs::path(home) / ".cache" / "huggingface" / "hub";
        std::error_code ec;
        if (fs::exists(hf_hub, ec) && fs::is_directory(hf_hub, ec)) {
            for (const auto& repo : fs::directory_iterator(hf_hub, ec)) {
                if (!repo.is_directory(ec)) continue;
                const std::string name = to_lower(repo.path().filename().string());
                if (name.find("stable-diffusion") == std::string::npos && name.find("clip-vit") == std::string::npos) continue;
                const fs::path snaps = repo.path() / "snapshots";
                if (!fs::exists(snaps, ec)) continue;
                for (const auto& snap : fs::directory_iterator(snaps, ec)) {
                    const fs::path p1 = snap.path() / "tokenizer" / "merges.txt";
                    const fs::path p2 = snap.path() / "merges.txt";
                    if (fs::exists(p1, ec)) return p1.string();
                    if (fs::exists(p2, ec)) return p2.string();
                }
            }
        }
    }
    return {};
}

haven_diff::SamplerKind parse_sampler_or_auto(const std::string& s,
                                              const std::string& model_name,
                                              haven_diff::ModelFamily fam = haven_diff::ModelFamily::Unknown) {
    const std::string lo = to_lower(s);
    if (lo == "lcm") return haven_diff::SamplerKind::Lcm;
    if (lo == "euler_a" || lo == "euler-a" || lo == "euler_ancestral") return haven_diff::SamplerKind::EulerAncestral;
    if (lo == "dpmpp2m" || lo == "dpm++2m" || lo == "dpmpp_2m" || lo == "karras") return haven_diff::SamplerKind::Dpmpp2mKarras;
    if (lo == "euler_trailing" || lo == "trailing" || lo == "sgm_uniform" || lo == "lightning") return haven_diff::SamplerKind::EulerTrailing;
    if (lo == "euler") return haven_diff::SamplerKind::Euler;
    if (lo == "flow_heun" || lo == "heun" || lo == "rectified_flow_heun") return haven_diff::SamplerKind::RectifiedFlowHeun;
    if (lo == "flow" || lo == "rectified_flow") return haven_diff::SamplerKind::RectifiedFlow;

    if (fam == haven_diff::ModelFamily::DiffusionForgeDiT || fam == haven_diff::ModelFamily::FluxDiT) {
        return haven_diff::SamplerKind::RectifiedFlow;
    }
    const std::string lm = to_lower(model_name);
    if (lm.find("lcm") != std::string::npos) return haven_diff::SamplerKind::Lcm;
    if (lm.find("lightning") != std::string::npos || lm.find("turbo") != std::string::npos || lm.find("sdxs") != std::string::npos) {
        return haven_diff::SamplerKind::EulerTrailing;
    }
    return haven_diff::SamplerKind::Dpmpp2mKarras;
}

const char* sampler_label(haven_diff::SamplerKind k) noexcept {
    switch (k) {
        case haven_diff::SamplerKind::Euler: return "euler";
        case haven_diff::SamplerKind::EulerAncestral: return "euler_a";
        case haven_diff::SamplerKind::Dpmpp2mKarras: return "dpmpp2m";
        case haven_diff::SamplerKind::EulerTrailing: return "euler_trailing";
        case haven_diff::SamplerKind::Lcm: return "lcm";
        case haven_diff::SamplerKind::RectifiedFlow: return "rectified_flow";
        case haven_diff::SamplerKind::RectifiedFlowHeun: return "rectified_flow_heun";
    }
    return "euler";
}

bool is_safe_filename(const std::string& name) noexcept {
    if (name.empty() || name.size() > 200) return false;
    if (name.find("..") != std::string::npos) return false;
    for (char c : name) {
        if (c == '/' || c == '\\' || c == ':' || c == '\0') return false;
    }
    return true;
}

// ============================================================================
// Sovereign Server Engine (Warm Checkpoint + HMB + SSE Telemetry)
// ============================================================================

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 1234;
    std::string model_path;
    std::string vae_path;
    std::string sdxl_vae_path;
    std::string flux_vae_path;
    std::string t5_path;
    std::string clip_path;
    std::string spiece_path;
    std::string bpe_path;
    std::string models_dir;
    std::string loras_dir;
    std::string hmb_path;
    std::string esrgan_path;
    std::string gallery_dir;
    int vae_tile = 64;
    bool open_browser = false;
    bool save_config = false;
};

std::filesystem::path get_user_home_dir() {
    namespace fs = std::filesystem;
#ifdef _WIN32
    if (const char* up = std::getenv("USERPROFILE"); up && *up) return fs::path(up);
#endif
    if (const char* home = std::getenv("HOME"); home && *home) return fs::path(home);
    return fs::current_path();
}

std::filesystem::path default_config_path() {
    namespace fs = std::filesystem;
#ifdef _WIN32
    if (const char* la = std::getenv("LOCALAPPDATA"); la && *la) {
        return fs::path(la) / "HavenDiffusion" / "server.json";
    }
    return get_user_home_dir() / "AppData" / "Local" / "HavenDiffusion" / "server.json";
#elif defined(__APPLE__)
    return get_user_home_dir() / "Library" / "Application Support" / "HavenDiffusion" / "server.json";
#else
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && *xdg) {
        return fs::path(xdg) / "haven-diffusion" / "server.json";
    }
    return get_user_home_dir() / ".config" / "haven-diffusion" / "server.json";
#endif
}

bool dir_has_checkpoints(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return false;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec)) {
            const std::string n = entry.path().filename().string();
            if (ends_with_ci(n, ".safetensors") || ends_with_ci(n, ".gguf")) return true;
        } else if (entry.is_directory(ec)) {
            const std::string dn = to_lower(entry.path().filename().string());
            if (dn == "checkpoints" || dn == "models" || dn == "diffusion") {
                for (const auto& sub : fs::directory_iterator(entry.path(), ec)) {
                    if (!sub.is_regular_file(ec)) continue;
                    const std::string sn = sub.path().filename().string();
                    if (ends_with_ci(sn, ".safetensors") || ends_with_ci(sn, ".gguf")) return true;
                }
            }
        }
    }
    return false;
}

void apply_default_user_dirs(ServerConfig& cfg) {
    namespace fs = std::filesystem;
    const fs::path home = get_user_home_dir();
    const fs::path root = home / "HavenDiffusion";
    std::error_code ec;

    if (cfg.models_dir.empty()) {
        const fs::path def_models = root / "models";
        const fs::path sdcpp_models = home / "stable-diffusion-cpp" / "models";
        if (dir_has_checkpoints(def_models)) {
            cfg.models_dir = def_models.string();
        } else if (dir_has_checkpoints(sdcpp_models)) {
            cfg.models_dir = sdcpp_models.string();
        } else {
            fs::create_directories(def_models, ec);
            cfg.models_dir = def_models.string();
        }
    }
    if (cfg.loras_dir.empty()) {
        const fs::path def_loras = root / "loras";
        const fs::path sdcpp_loras = home / "stable-diffusion-cpp" / "lora-models";
        if (fs::exists(def_loras, ec) && !fs::is_empty(def_loras, ec)) {
            cfg.loras_dir = def_loras.string();
        } else if (fs::exists(sdcpp_loras, ec)) {
            cfg.loras_dir = sdcpp_loras.string();
        } else {
            fs::create_directories(def_loras, ec);
            cfg.loras_dir = def_loras.string();
        }
    }
    if (cfg.gallery_dir.empty()) {
        const fs::path def_gal = root / "gallery";
        fs::create_directories(def_gal, ec);
        cfg.gallery_dir = def_gal.string();
    }
}

void load_config_file(const std::filesystem::path& path, ServerConfig& cfg) {
    std::ifstream in(path);
    if (!in) return;
    std::ostringstream ss;
    ss << in.rdbuf();
    JsonValue root;
    std::string err;
    JsonParser parser(ss.str());
    if (!parser.parse(root, err) || root.kind != JsonValue::Kind::Object) return;
    if (auto s = root.str("host"); !s.empty()) cfg.host = s;
    const int p = root.integer("port", 0);
    if (p >= 1 && p <= 65535) cfg.port = p;
    if (auto s = root.str("model"); !s.empty()) cfg.model_path = s;
    if (auto s = root.str("vae"); !s.empty()) cfg.vae_path = s;
    if (auto s = root.str("sdxl_vae"); !s.empty()) cfg.sdxl_vae_path = s;
    if (auto s = root.str("flux_vae"); !s.empty()) cfg.flux_vae_path = s;
    if (auto s = root.str("t5"); !s.empty()) cfg.t5_path = s;
    if (auto s = root.str("clip"); !s.empty()) cfg.clip_path = s;
    if (auto s = root.str("spiece"); !s.empty()) cfg.spiece_path = s;
    if (auto s = root.str("bpe"); !s.empty()) cfg.bpe_path = s;
    if (auto s = root.str("models_dir"); !s.empty()) cfg.models_dir = s;
    if (auto s = root.str("loras_dir"); !s.empty()) cfg.loras_dir = s;
    if (auto s = root.str("gallery_dir"); !s.empty()) cfg.gallery_dir = s;
    if (auto s = root.str("hmb"); !s.empty()) cfg.hmb_path = s;
    if (auto s = root.str("esrgan"); !s.empty()) cfg.esrgan_path = s;
    const int tile = root.integer("tile", 0);
    if (tile >= 32) cfg.vae_tile = tile;
}

void apply_env_overrides(ServerConfig& cfg) {
    auto env_str = [](const char* key, std::string& dst) {
        if (const char* v = std::getenv(key); v && *v) dst = v;
    };
    env_str("HAVEN_DIFF_HOST", cfg.host);
    if (const char* p = std::getenv("HAVEN_DIFF_PORT"); p && *p) {
        const int pv = std::atoi(p);
        if (pv >= 1 && pv <= 65535) cfg.port = pv;
    }
    env_str("HAVEN_DIFF_MODEL", cfg.model_path);
    env_str("HAVEN_DIFF_VAE", cfg.vae_path);
    env_str("HAVEN_DIFF_SDXL_VAE", cfg.sdxl_vae_path);
    env_str("HAVEN_DIFF_FLUX_VAE", cfg.flux_vae_path);
    env_str("HAVEN_DIFF_T5", cfg.t5_path);
    env_str("HAVEN_DIFF_CLIP", cfg.clip_path);
    env_str("HAVEN_DIFF_SPIECE", cfg.spiece_path);
    env_str("HAVEN_DIFF_BPE", cfg.bpe_path);
    env_str("HAVEN_DIFF_MODELS_DIR", cfg.models_dir);
    env_str("HAVEN_DIFF_LORAS_DIR", cfg.loras_dir);
    env_str("HAVEN_DIFF_GALLERY_DIR", cfg.gallery_dir);
    env_str("HAVEN_DIFF_HMB", cfg.hmb_path);
    env_str("HAVEN_DIFF_ESRGAN", cfg.esrgan_path);
}

bool save_config_file(const std::filesystem::path& path, const ServerConfig& cfg) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::trunc);
    if (!out) return false;
    out << "{\n"
        << "  \"host\": \"" << json_escape(cfg.host) << "\",\n"
        << "  \"port\": " << cfg.port << ",\n"
        << "  \"models_dir\": \"" << json_escape(cfg.models_dir) << "\",\n"
        << "  \"loras_dir\": \"" << json_escape(cfg.loras_dir) << "\",\n"
        << "  \"gallery_dir\": \"" << json_escape(cfg.gallery_dir) << "\"";
    if (!cfg.model_path.empty()) out << ",\n  \"model\": \"" << json_escape(cfg.model_path) << "\"";
    if (!cfg.sdxl_vae_path.empty()) out << ",\n  \"sdxl_vae\": \"" << json_escape(cfg.sdxl_vae_path) << "\"";
    if (!cfg.flux_vae_path.empty()) out << ",\n  \"flux_vae\": \"" << json_escape(cfg.flux_vae_path) << "\"";
    if (!cfg.hmb_path.empty()) out << ",\n  \"hmb\": \"" << json_escape(cfg.hmb_path) << "\"";
    if (!cfg.esrgan_path.empty()) out << ",\n  \"esrgan\": \"" << json_escape(cfg.esrgan_path) << "\"";
    out << "\n}\n";
    return static_cast<bool>(out);
}

void open_studio_in_browser(const std::string& host, int port) {
    std::string open_host = host;
    const size_t sep = open_host.find_first_of(",;");
    if (sep != std::string::npos) open_host = open_host.substr(0, sep);
    if (open_host.empty() || open_host == "0.0.0.0" || open_host == "::") open_host = "127.0.0.1";
    const std::string url = "http://" + open_host + ":" + std::to_string(port) + "/";
#ifdef _WIN32
    ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#elif defined(__APPLE__)
    const pid_t pid = fork();
    if (pid == 0) {
        execlp("open", "open", url.c_str(), static_cast<char*>(nullptr));
        _exit(0);
    }
#else
    const pid_t pid = fork();
    if (pid == 0) {
        execlp("xdg-open", "xdg-open", url.c_str(), static_cast<char*>(nullptr));
        _exit(0);
    }
#endif
}

struct ProgressEvent {
    uint64_t seq = 0;
    uint64_t gallery_rev = 0;
    bool busy = false;
    std::string status = "idle";
    int step = 0;
    int total_steps = 0;
    double sigma = 0.0;
    double timestep = 0.0;
    std::string message = "Ready";
    std::string latest_image;
};

class HavenServerEngine {
public:
    explicit HavenServerEngine(ServerConfig cfg)
        : cfg_(std::move(cfg)),
          start_time_(std::chrono::steady_clock::now()),
          backend_(haven_diff::create_cpu_backend()),
          tokenizer_(std::make_shared<haven_diff::ClipBpeTokenizer>()) {}

    bool initialize(std::string& error) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (!cfg_.gallery_dir.empty()) {
            fs::create_directories(cfg_.gallery_dir, ec);
            const auto existing = list_gallery();
            std::lock_guard<std::mutex> slk(state_mtx_);
            gallery_rev_ = static_cast<uint64_t>(existing.size());
            if (!existing.empty()) {
                latest_image_ = existing.front();
                prog_.latest_image = latest_image_;
            }
            prog_.gallery_rev = gallery_rev_;
        }

        if (cfg_.bpe_path.empty()) cfg_.bpe_path = auto_find_clip_merges();
        if (!cfg_.bpe_path.empty()) {
            if (!tokenizer_->load_from_merges_file(cfg_.bpe_path, error)) {
                return false;
            }
        }

        if (!cfg_.hmb_path.empty()) {
            std::string hmb_err;
            if (hmb_.load_from_file(cfg_.hmb_path, hmb_err)) {
                std::cout << "  HMB Vault  : " << cfg_.hmb_path << " (" << hmb_.count() << " memories)\n";
            } else {
                std::cerr << "  HMB Warn   : " << hmb_err << "\n";
            }
        }

        if (!cfg_.esrgan_path.empty()) {
            std::string esr_err;
            esrgan_archive_ = haven_diff::WeightArchive::open(cfg_.esrgan_path, esr_err);
            if (esrgan_archive_) {
                esrgan_ = haven_diff::EsrganUpscaler::create_auto(*esrgan_archive_, *backend_, esr_err);
                if (esrgan_) {
                    std::cout << "  ESRGAN     : " << cfg_.esrgan_path << " (" << esrgan_->scale() << "x RRDBNet)\n";
                }
            }
            if (!esrgan_) std::cerr << "  ESRGAN Warn: " << esr_err << "\n";
        }

        if (!cfg_.vae_path.empty()) {
            ext_vae_archive_ = haven_diff::WeightArchive::open(cfg_.vae_path, error);
            if (!ext_vae_archive_) return false;
        }
        if (cfg_.sdxl_vae_path.empty() && !cfg_.models_dir.empty()) {
            const std::vector<fs::path> vae_dirs = {
                fs::path(cfg_.models_dir),
                fs::path(cfg_.models_dir) / "vae",
                fs::path(cfg_.models_dir).parent_path() / "vae",
            };
            for (const auto& vd : vae_dirs) {
                if (!fs::exists(vd, ec) || !fs::is_directory(vd, ec)) continue;
                for (const auto& e : fs::directory_iterator(vd, ec)) {
                    if (!e.is_regular_file(ec)) continue;
                    const std::string fn = to_lower(e.path().filename().string());
                    if ((fn.find("sdxl") != std::string::npos && fn.find("vae") != std::string::npos) &&
                        (ends_with_ci(fn, ".safetensors") || ends_with_ci(fn, ".gguf"))) {
                        cfg_.sdxl_vae_path = e.path().string();
                        break;
                    }
                }
                if (!cfg_.sdxl_vae_path.empty()) break;
            }
        }
        if (!cfg_.sdxl_vae_path.empty()) {
            sdxl_vae_archive_ = haven_diff::WeightArchive::open(cfg_.sdxl_vae_path, error);
            if (!sdxl_vae_archive_) return false;
        }
        if (!cfg_.flux_vae_path.empty()) {
            flux_vae_archive_ = haven_diff::WeightArchive::open(cfg_.flux_vae_path, error);
            if (!flux_vae_archive_) return false;
        }
        if (!cfg_.t5_path.empty()) {
            t5_archive_ = haven_diff::WeightArchive::open(cfg_.t5_path, error);
            if (!t5_archive_) return false;
        }
        if (!cfg_.clip_path.empty()) {
            clip_archive_ = haven_diff::WeightArchive::open(cfg_.clip_path, error);
            if (!clip_archive_) return false;
        }
        spiece_tokenizer_ = std::make_shared<haven_diff::T5SentencePieceTokenizer>();
        if (!cfg_.spiece_path.empty()) {
            const bool ok_sp = ends_with_ci(cfg_.spiece_path, ".json")
                ? spiece_tokenizer_->load_from_tokenizer_json(cfg_.spiece_path, error)
                : spiece_tokenizer_->load_from_spiece_model(cfg_.spiece_path, error);
            if (!ok_sp) return false;
        }

        if (cfg_.model_path.empty() && !cfg_.models_dir.empty()) {
            const auto discovered = scan_models();
            for (const auto& [name, path] : discovered) {
                const std::string lo = to_lower(name);
                if (lo.find("vae") != std::string::npos || lo.find("taesd") != std::string::npos ||
                    lo.find("t5") != std::string::npos || lo.find("clip_l") != std::string::npos) {
                    continue;
                }
                cfg_.model_path = path;
                break;
            }
        }

        if (!cfg_.model_path.empty()) {
            if (!load_checkpoint_locked(cfg_.model_path, error)) {
                std::cerr << "  Model Warn : " << error << "\n";
                error.clear();
            }
        }
        return true;
    }

    std::map<std::string, std::string> scan_models() const {
        namespace fs = std::filesystem;
        std::map<std::string, std::string> out;
        if (!active_model_path_.empty()) {
            out[fs::path(active_model_path_).filename().string()] = active_model_path_;
        }
        if (cfg_.models_dir.empty()) return out;
        std::error_code ec;
        if (!fs::exists(cfg_.models_dir, ec)) return out;
        for (const auto& entry : fs::directory_iterator(cfg_.models_dir, ec)) {
            if (entry.is_regular_file(ec)) {
                const std::string n = entry.path().filename().string();
                if (ends_with_ci(n, ".safetensors") || ends_with_ci(n, ".gguf")) {
                    out[n] = entry.path().string();
                }
            } else if (entry.is_directory(ec)) {
                const std::string dn = to_lower(entry.path().filename().string());
                if (dn == "checkpoints" || dn == "models" || dn == "diffusion") {
                    for (const auto& sub : fs::directory_iterator(entry.path(), ec)) {
                        if (!sub.is_regular_file(ec)) continue;
                        const std::string sn = sub.path().filename().string();
                        if (ends_with_ci(sn, ".safetensors") || ends_with_ci(sn, ".gguf")) {
                            out[sn] = sub.path().string();
                        }
                    }
                }
            }
        }
        return out;
    }

    std::map<std::string, std::string> scan_loras() const {
        namespace fs = std::filesystem;
        std::map<std::string, std::string> out;
        if (cfg_.loras_dir.empty()) return out;
        std::error_code ec;
        if (!fs::exists(cfg_.loras_dir, ec)) return out;
        for (const auto& entry : fs::directory_iterator(cfg_.loras_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::string n = entry.path().filename().string();
            if (ends_with_ci(n, ".safetensors") || ends_with_ci(n, ".gguf")) {
                out[n] = entry.path().string();
            }
        }
        return out;
    }

    std::vector<std::string> list_gallery() const {
        namespace fs = std::filesystem;
        std::vector<std::pair<fs::file_time_type, std::string>> items;
        std::error_code ec;
        if (fs::exists(cfg_.gallery_dir, ec)) {
            for (const auto& e : fs::directory_iterator(cfg_.gallery_dir, ec)) {
                if (!e.is_regular_file(ec)) continue;
                const std::string n = e.path().filename().string();
                if (ends_with_ci(n, ".png")) {
                    items.emplace_back(e.last_write_time(ec), n);
                }
            }
        }
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second > b.second;
        });
        std::vector<std::string> names;
        names.reserve(items.size());
        for (auto& kv : items) names.push_back(std::move(kv.second));
        return names;
    }

    bool read_gallery_file(const std::string& filename, std::vector<uint8_t>& out_bytes) const {
        if (!is_safe_filename(filename)) return false;
        const std::filesystem::path p = std::filesystem::path(cfg_.gallery_dir) / filename;
        std::ifstream in(p, std::ios::binary | std::ios::ate);
        if (!in) return false;
        const std::streamsize sz = in.tellg();
        if (sz <= 0 || sz > 64 * 1024 * 1024) return false;
        in.seekg(0, std::ios::beg);
        out_bytes.resize(static_cast<size_t>(sz));
        return static_cast<bool>(in.read(reinterpret_cast<char*>(out_bytes.data()), sz));
    }

    std::string save_to_gallery(const std::vector<uint8_t>& png_bytes, const std::string& tag) {
        const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const uint64_t seq = ++file_seq_;
        const std::string name = "haven_" + tag + "_" + std::to_string(now_ms) + "_" + std::to_string(seq) + ".png";
        const std::filesystem::path p = std::filesystem::path(cfg_.gallery_dir) / name;
        {
            std::ofstream out(p, std::ios::binary);
            if (!out) return {};
            out.write(reinterpret_cast<const char*>(png_bytes.data()), static_cast<std::streamsize>(png_bytes.size()));
            out.flush();
            if (!out) return {};
        }
        {
            std::lock_guard<std::mutex> slk(state_mtx_);
            gallery_rev_++;
            latest_image_ = name;
        }
        return name;
    }

    uint64_t gallery_revision() const {
        std::lock_guard<std::mutex> lk(state_mtx_);
        return gallery_rev_;
    }

    ProgressEvent current_event() const {
        std::lock_guard<std::mutex> lk(state_mtx_);
        ProgressEvent ev = prog_;
        ev.busy = busy_;
        ev.gallery_rev = gallery_rev_;
        ev.latest_image = latest_image_;
        return ev;
    }

    void publish_progress(const std::string& status, int step, int total, double sigma, double ts, const std::string& msg) {
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            prog_.seq++;
            prog_.gallery_rev = gallery_rev_;
            prog_.busy = busy_;
            prog_.status = status;
            prog_.step = step;
            prog_.total_steps = total;
            prog_.sigma = sigma;
            prog_.timestep = ts;
            prog_.message = msg;
            prog_.latest_image = latest_image_;
        }
        sse_cv_.notify_all();
    }

    ProgressEvent wait_next_event(uint64_t last_seq, int timeout_ms) {
        std::unique_lock<std::mutex> lk(state_mtx_);
        sse_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
            return prog_.seq != last_seq || !g_running.load();
        });
        ProgressEvent ev = prog_;
        ev.busy = busy_;
        ev.gallery_rev = gallery_rev_;
        ev.latest_image = latest_image_;
        return ev;
    }

    std::string build_health_json() const {
        std::lock_guard<std::mutex> lk(state_mtx_);
        std::ostringstream os;
        os << "{\"status\":\"ok\",\"engine\":\"haven-diffusion\",\"version\":\"0.7.0\","
           << "\"model_loaded\":" << (model_loaded_ ? "true" : "false") << ","
           << "\"busy\":" << (busy_ ? "true" : "false") << "}";
        return os.str();
    }

    std::string build_telemetry_json() const {
        std::lock_guard<std::mutex> lk(state_mtx_);
        const double uptime = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
        std::ostringstream os;
        os << std::fixed << std::setprecision(2)
           << "{\"engine\":\"haven-diffusion\",\"version\":\"0.7.0\","
           << "\"backend\":\"" << json_escape(backend_->name()) << "\","
           << "\"avx2\":" << (haven_diff::compute::has_avx2_runtime() ? "true" : "false") << ","
           << "\"model_loaded\":" << (model_loaded_ ? "true" : "false") << ","
           << "\"model_name\":\"" << json_escape(active_model_name_) << "\","
           << "\"model_family\":\"" << haven_diff::model_family_name(active_family_) << "\","
           << "\"hmb_memories\":" << hmb_.count() << ","
           << "\"esrgan_loaded\":" << (esrgan_ ? "true" : "false") << ","
           << "\"busy\":" << (busy_ ? "true" : "false") << ","
           << "\"total_generations\":" << total_generations_ << ","
           << "\"gallery_rev\":" << gallery_rev_ << ","
           << "\"latest_image\":\"" << json_escape(latest_image_) << "\","
           << "\"uptime_sec\":" << uptime << ","
           << "\"models_dir\":\"" << json_escape(cfg_.models_dir) << "\","
           << "\"loras_dir\":\"" << json_escape(cfg_.loras_dir) << "\","
           << "\"gallery_dir\":\"" << json_escape(cfg_.gallery_dir) << "\","
           << "\"step\":" << prog_.step << ","
           << "\"total_steps\":" << prog_.total_steps << ","
           << "\"status\":\"" << json_escape(prog_.status) << "\"}";
        return os.str();
    }

    std::string handle_nb_plan(const JsonValue& body) {
        const std::string prompt = body.str("prompt");
        const int req_w = std::max(64, body.integer("width", 512));
        const int req_h = std::max(64, body.integer("height", 512));

        haven_diff::ModelFamily fam;
        std::string mname;
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            fam = active_family_;
            mname = active_model_name_;
        }
        if (fam == haven_diff::ModelFamily::Unknown) fam = haven_diff::ModelFamily::Sd15;

        const auto cap = haven_diff::plan_native_resolution(fam, req_w, req_h);
        const std::string lp = to_lower(prompt);
        const bool duo = (lp.find("two ") != std::string::npos ||
                          lp.find("couple") != std::string::npos ||
                          lp.find("side by side") != std::string::npos ||
                          lp.find(" and ") != std::string::npos ||
                          lp.find("duo") != std::string::npos);

        const auto rec_sampler = parse_sampler_or_auto("auto", mname, fam);
        int rec_steps = 20;
        double rec_cfg = 6.5;
        if (rec_sampler == haven_diff::SamplerKind::Lcm) { rec_steps = 6; rec_cfg = 1.5; }
        else if (rec_sampler == haven_diff::SamplerKind::EulerTrailing) { rec_steps = 4; rec_cfg = 1.5; }
        else if (rec_sampler == haven_diff::SamplerKind::RectifiedFlow || rec_sampler == haven_diff::SamplerKind::RectifiedFlowHeun) {
            rec_steps = (fam == haven_diff::ModelFamily::FluxDiT) ? 20 : 24;
            rec_cfg = (fam == haven_diff::ModelFamily::FluxDiT) ? 1.0 : 4.5;
        }

        std::vector<haven_diff::HmbSearchHit> hits;
        {
            std::lock_guard<std::mutex> hlk(hmb_mtx_);
            hits = hmb_.search_top_k(prompt, 4, 0.12f);
        }

        std::ostringstream os;
        os << std::fixed << std::setprecision(3)
           << "{\"ok\":true,\"family\":\"" << haven_diff::model_family_name(fam) << "\","
           << "\"model_name\":\"" << json_escape(mname) << "\","
           << "\"requested_width\":" << req_w << ",\"requested_height\":" << req_h << ","
           << "\"recommended_width\":" << cap.width << ",\"recommended_height\":" << cap.height << ","
           << "\"was_capped\":" << (cap.was_capped ? "true" : "false") << ","
           << "\"recommended_sampler\":\"" << sampler_label(rec_sampler) << "\","
           << "\"recommended_steps\":" << rec_steps << ","
           << "\"recommended_cfg\":" << rec_cfg << ","
           << "\"duo_detected\":" << (duo ? "true" : "false") << ","
           << "\"hmb_hits\":[";
        for (size_t i = 0; i < hits.size(); ++i) {
            if (i) os << ",";
            os << "{\"concept\":\"" << json_escape(hits[i].anchor->concept_name) << "\","
               << "\"category\":\"" << json_escape(hits[i].anchor->category) << "\","
               << "\"score\":" << hits[i].score << ","
               << "\"content\":\"" << json_escape(hits[i].anchor->text_content) << "\"}";
        }
        os << "]}";
        return os.str();
    }

    std::string handle_prewarm(const JsonValue& body, int& http_status) {
        std::lock_guard<std::mutex> lk(infer_mtx_);
        const std::string req_model = body.str("model");
        std::string err;
        if (!req_model.empty()) {
            const auto models = scan_models();
            auto it = models.find(req_model);
            if (it == models.end()) {
                http_status = 404;
                return "{\"ok\":false,\"error\":\"Requested model not found in configured models directory\"}";
            }
            if (!load_checkpoint_locked(it->second, err)) {
                http_status = 500;
                return "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}";
            }
        }
        if (!active_archive_) {
            http_status = 400;
            return "{\"ok\":false,\"error\":\"No checkpoint loaded; launch server with --model\"}";
        }
        http_status = 200;
        std::ostringstream os;
        os << "{\"ok\":true,\"model_name\":\"" << json_escape(active_model_name_) << "\","
           << "\"family\":\"" << haven_diff::model_family_name(active_family_) << "\","
           << "\"tensors\":" << active_archive_->tensor_count() << ","
           << "\"hmb_memories\":" << hmb_.count() << "}";
        return os.str();
    }

    std::string handle_generate(const JsonValue& body, bool allow_regional, bool default_autocap, int& http_status) {
        const std::string prompt = body.str("prompt");
        if (prompt.empty()) {
            http_status = 400;
            return "{\"error\":\"Missing required field: prompt\"}";
        }

        std::lock_guard<std::mutex> lk(infer_mtx_);
        {
            std::lock_guard<std::mutex> slk(state_mtx_);
            busy_ = true;
        }
        struct BusyReset {
            HavenServerEngine* self;
            ~BusyReset() {
                std::lock_guard<std::mutex> slk(self->state_mtx_);
                self->busy_ = false;
            }
        } reset_guard{this};

        std::string err;
        const std::string req_model = body.str("model");
        if (!req_model.empty() && req_model != active_model_name_) {
            const auto models = scan_models();
            auto it = models.find(req_model);
            if (it == models.end()) {
                http_status = 404;
                return "{\"error\":\"Model not found: " + json_escape(req_model) + "\"}";
            }
            publish_progress("loading", 0, 1, 0.0, 0.0, "Loading checkpoint " + req_model + "...");
            if (!load_checkpoint_locked(it->second, err)) {
                http_status = 500;
                return "{\"error\":\"" + json_escape(err) + "\"}";
            }
        }

        if (!active_archive_) {
            http_status = 400;
            return "{\"error\":\"No checkpoint loaded on server\"}";
        }

        // Parse width/height (supports OpenAI size="512x512" or explicit width/height)
        int width = body.integer("width", 512);
        int height = body.integer("height", 512);
        const std::string sz_str = body.str("size");
        if (!sz_str.empty()) {
            const size_t xpos = sz_str.find('x');
            if (xpos != std::string::npos) {
                width = std::max(64, std::atoi(sz_str.substr(0, xpos).c_str()));
                height = std::max(64, std::atoi(sz_str.substr(xpos + 1).c_str()));
            }
        }
        width = std::clamp((width / 8) * 8, 64, 2048);
        height = std::clamp((height / 8) * 8, 64, 2048);

        const bool use_autocap = body.flag("autocap", default_autocap);
        bool was_capped = false;
        if (use_autocap) {
            const auto plan = haven_diff::plan_native_resolution(active_family_, width, height);
            width = plan.width;
            height = plan.height;
            was_capped = plan.was_capped;
        }

        const auto sampler = parse_sampler_or_auto(body.str("sampler", "auto"), active_model_name_, active_family_);
        const int default_steps = (sampler == haven_diff::SamplerKind::EulerTrailing) ? 4
                                : (sampler == haven_diff::SamplerKind::Lcm ? 6 : 16);
        const float default_cfg = (sampler == haven_diff::SamplerKind::EulerTrailing || sampler == haven_diff::SamplerKind::Lcm) ? 1.5f
                                : (active_family_ == haven_diff::ModelFamily::FluxDiT ? 1.0f : 6.0f);

        const int steps = std::clamp(body.integer("steps", default_steps), 1, 80);
        const float cfg = std::clamp(static_cast<float>(body.num("cfg_scale", default_cfg)), 1.0f, 20.0f);
        const float guidance = std::clamp(static_cast<float>(body.num("guidance", 3.5)), 1.0f, 15.0f);
        const float flow_shift = std::clamp(static_cast<float>(body.num("flow_shift", 3.0)), 1.0f, 6.0f);
        const int64_t raw_seed = static_cast<int64_t>(std::llround(body.num("seed", -1.0)));
        const uint64_t seed = (raw_seed < 0)
            ? haven_diff::generate_random_seed()
            : static_cast<uint64_t>(raw_seed);
        const std::string neg = body.str("negative_prompt");
        const float strength = std::clamp(static_cast<float>(body.num("strength", 0.75)), 0.05f, 1.0f);

        // Optional Live Non-Destructive Multi-LoRA Stack (supports both loras:[{name,strength}] and legacy lora:"...")
        haven_diff::LoraStack lora_stack;
        std::unique_ptr<haven_diff::LoraOverlayBackend> lora_backend;
        haven_diff::IDiffBackend* active_be = backend_.get();
        std::vector<std::pair<std::string, float>> req_loras;
        if (const auto* larr = body.get("loras"); larr && larr->is_array()) {
            for (const auto& lv : larr->arr) {
                if (!lv.is_object()) continue;
                const std::string ln = lv.str("name");
                const float ls = static_cast<float>(lv.num("strength", 0.8));
                if (!ln.empty() && std::fabs(ls) > 1e-4f) req_loras.emplace_back(ln, ls);
            }
        }
        const std::string single_lora = body.str("lora");
        const float single_str = static_cast<float>(body.num("lora_strength", 0.8));
        if (!single_lora.empty() && std::fabs(single_str) > 1e-4f) {
            req_loras.emplace_back(single_lora, single_str);
        }
        std::vector<std::string> applied_lora_names;
        std::vector<std::string> lora_warnings;
        if (!req_loras.empty()) {
            const auto avail_loras = scan_loras();
            auto find_lora_path = [&](const std::string& req_name) -> std::pair<std::string, std::string> {
                if (auto it = avail_loras.find(req_name); it != avail_loras.end()) {
                    return {it->first, it->second};
                }
                const std::string low = to_lower(req_name);
                for (const auto& [k, v] : avail_loras) {
                    const std::string kl = to_lower(k);
                    if (kl == low || kl == low + ".safetensors" || kl == low + ".gguf") {
                        return {k, v};
                    }
                }
                return {};
            };

            for (const auto& [ln, ls] : req_loras) {
                auto [canon_name, lpath] = find_lora_path(ln);
                if (lpath.empty()) {
                    if (req_loras.size() == 1) {
                        http_status = 404;
                        return "{\"error\":\"LoRA not found: " + json_escape(ln) + "\"}";
                    }
                    lora_warnings.push_back("LoRA not found: " + ln);
                    continue;
                }
                std::string lerr;
                if (!lora_stack.add_lora(lpath, ls, *active_archive_, lerr)) {
                    if (req_loras.size() == 1) {
                        http_status = 500;
                        return "{\"error\":\"" + json_escape(lerr) + "\"}";
                    }
                    lora_warnings.push_back(canon_name + ": " + lerr);
                    continue;
                }
                applied_lora_names.push_back(canon_name);
            }
            if (lora_stack.adapter_count() > 0) {
                lora_backend = std::make_unique<haven_diff::LoraOverlayBackend>(*backend_, lora_stack);
                active_be = lora_backend.get();
            } else if (!lora_warnings.empty()) {
                http_status = 500;
                return "{\"error\":\"" + json_escape(lora_warnings.front()) + "\"}";
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        publish_progress("encoding", 0, steps, 0.0, 0.0, "Encoding prompt conditioning...");

        std::unique_ptr<haven_diff::ITextEncoder> text_enc;
        std::unique_ptr<haven_diff::IDenoiser> denoiser;
        std::unique_ptr<haven_diff::IVaeDecoder> vae_dec;
        std::unique_ptr<haven_diff::IVaeEncoder> vae_enc;
        const bool want_img2img = !body.str("init_image_b64").empty();

        if (active_family_ == haven_diff::ModelFamily::DiffusionForgeDiT) {
            text_enc = haven_diff::CleanRoomTextEncoder::create_auto(*active_archive_, *active_be, nullptr, err);
            if (!text_enc) { http_status = 500; return "{\"error\":\"" + json_escape(err) + "\"}"; }
            denoiser = haven_diff::HavenDitDenoiser::create_auto(*active_archive_, *active_be, err);
            if (!denoiser) { http_status = 500; return "{\"error\":\"" + json_escape(err) + "\"}"; }
            vae_dec = haven_diff::CleanRoomVaeDecoder::create_auto(*active_archive_, *backend_, err);
            if (!vae_dec) { http_status = 500; return "{\"error\":\"" + json_escape(err) + "\"}"; }
            if (want_img2img) {
                vae_enc = haven_diff::CleanRoomVaeEncoder::create_auto(*active_archive_, *backend_, err);
                if (!vae_enc) { http_status = 500; return "{\"error\":\"CleanRoomVAE encoder unavailable\"}"; }
            }
        } else if (active_family_ == haven_diff::ModelFamily::FluxDiT) {
            denoiser = haven_diff::FluxDitDenoiser::create_auto(*active_archive_, *active_be, err);
            if (!denoiser) { http_status = 500; return "{\"error\":\"" + json_escape(err) + "\"}"; }
            const haven_diff::WeightArchive& t5_src = t5_archive_ ? *t5_archive_ : *active_archive_;
            auto t5 = haven_diff::T5EncoderModel::create_auto(t5_src, *active_be, spiece_tokenizer_, err, 256);
            if (!t5) { http_status = 500; return "{\"error\":\"Flux requires --t5 encoder: " + json_escape(err) + "\"}"; }
            std::unique_ptr<haven_diff::ITextEncoder> clip_l;
            if (clip_archive_) {
                clip_l = haven_diff::ClipConditioningEncoder::create_from_archive(*clip_archive_, *active_be, tokenizer_, err);
            }
            text_enc = std::make_unique<haven_diff::FluxConditioningEncoder>(std::move(clip_l), std::move(t5));
            const haven_diff::WeightArchive& fvae_src = flux_vae_archive_ ? *flux_vae_archive_
                                                      : (ext_vae_archive_ ? *ext_vae_archive_ : *active_archive_);
            haven_diff::VaeDecodeOptions vopts;
            vopts.scale_factor = 0.3611f;
            vopts.shift_factor = 0.1159f;
            vopts.tile_size = cfg_.vae_tile;
            vae_dec = haven_diff::AutoencoderKlDecoder::create_auto(fvae_src, *backend_, err, vopts);
            if (!vae_dec) { http_status = 500; return "{\"error\":\"Flux requires --flux-vae: " + json_escape(err) + "\"}"; }
            if (want_img2img) {
                vae_enc = haven_diff::AutoencoderKlEncoder::create_auto(fvae_src, *backend_, err, vopts.scale_factor, vopts.shift_factor);
                if (!vae_enc) { http_status = 500; return "{\"error\":\"Flux VAE encoder unavailable\"}"; }
            }
        } else {
            text_enc = haven_diff::ClipConditioningEncoder::create_from_archive(*active_archive_, *active_be, tokenizer_, err);
            if (!text_enc) { http_status = 500; return "{\"error\":\"" + json_escape(err) + "\"}"; }
            denoiser = haven_diff::UnetDenoiser::create_auto(*active_archive_, *active_be, err);
            if (!denoiser) { http_status = 500; return "{\"error\":\"" + json_escape(err) + "\"}"; }

            haven_diff::VaeDecodeOptions vopts;
            vopts.scale_factor = (denoiser->family() == haven_diff::ModelFamily::Sdxl) ? 0.13025f : 0.18215f;
            vopts.tile_size = cfg_.vae_tile;
            // Smart family-aware VAE hot-swap: prefer --sdxl-vae for SDXL, embedded VAE for SD1.5 unless --vae set
            const haven_diff::WeightArchive* vae_src = active_archive_.get();
            if (denoiser->family() == haven_diff::ModelFamily::Sdxl && sdxl_vae_archive_) {
                vae_src = sdxl_vae_archive_.get();
            } else if (ext_vae_archive_) {
                vae_src = ext_vae_archive_.get();
            }
            vae_dec = haven_diff::AutoencoderKlDecoder::create_auto(*vae_src, *backend_, err, vopts);
            if (!vae_dec && vae_src != active_archive_.get()) {
                vae_dec = haven_diff::AutoencoderKlDecoder::create_auto(*active_archive_, *backend_, err, vopts);
                vae_src = active_archive_.get();
            }
            if (!vae_dec) { http_status = 500; return "{\"error\":\"" + json_escape(err) + "\"}"; }
            if (want_img2img) {
                vae_enc = haven_diff::AutoencoderKlEncoder::create_auto(*vae_src, *backend_, err, vopts.scale_factor);
                if (!vae_enc) { http_status = 500; return "{\"error\":\"VAE encoder unavailable for img2img\"}"; }
            }
        }

        haven_diff::GenerationRequest req;
        req.prompt = prompt;
        req.negative_prompt = neg;
        req.width = width;
        req.height = height;
        req.steps = steps;
        req.cfg_scale = cfg;
        req.guidance = guidance;
        req.flow_shift = flow_shift;
        req.strength = strength;
        req.seed = seed;
        req.sampler = sampler;
        req.on_progress = [&](const haven_diff::GenerationProgress& p) {
            std::ostringstream m;
            m << "Step " << p.step << "/" << p.total_steps << " (t=" << static_cast<int>(p.timestep) << ")";
            publish_progress("running", p.step, p.total_steps, p.sigma, p.timestep, m.str());
            return g_running.load();
        };

        const std::string init_b64 = body.str("init_image_b64");
        if (!init_b64.empty()) {
            std::vector<uint8_t> raw_png;
            if (!haven_diff::base64_decode(init_b64, raw_png) ||
                !haven_diff::decode_png_memory(raw_png.data(), raw_png.size(), req.init_image, err)) {
                http_status = 400;
                return "{\"error\":\"Invalid init_image_b64 PNG: " + json_escape(err) + "\"}";
            }
            const std::string mask_b64 = body.str("mask_b64");
            if (!mask_b64.empty()) {
                std::vector<uint8_t> m_png;
                if (!haven_diff::base64_decode(mask_b64, m_png) ||
                    !haven_diff::decode_png_memory(m_png.data(), m_png.size(), req.mask_image, err)) {
                    http_status = 400;
                    return "{\"error\":\"Invalid mask_b64 PNG: " + json_escape(err) + "\"}";
                }
            }
        }

        haven_diff::ImageRgb8 out_img;
        const JsonValue* reg_arr = allow_regional ? body.get("regions") : nullptr;
        bool ok = false;
        if (reg_arr && reg_arr->is_array() && !reg_arr->arr.empty() && !req.init_image.valid()) {
            haven_diff::RegionalPredictor rp(*text_enc, *denoiser, *vae_dec);
            haven_diff::RegionalGenerationRequest rreq;
            rreq.base = req;
            rreq.polish_steps = std::clamp(body.integer("polish_steps", 2), 0, steps);
            for (const auto& rv : reg_arr->arr) {
                if (!rv.is_object()) continue;
                haven_diff::RegionSpec rs;
                rs.prompt = rv.str("prompt");
                rs.x0 = static_cast<float>(rv.num("x0", 0.0));
                rs.y0 = static_cast<float>(rv.num("y0", 0.0));
                rs.x1 = static_cast<float>(rv.num("x1", 1.0));
                rs.y1 = static_cast<float>(rv.num("y1", 1.0));
                rs.blend_weight = static_cast<float>(rv.num("weight", rv.num("blend_weight", 1.0)));
                if (!rs.prompt.empty()) rreq.regions.push_back(std::move(rs));
            }
            ok = rp.generate(rreq, out_img, err);
        } else {
            haven_diff::DiffusionSession session(std::move(text_enc), std::move(denoiser), std::move(vae_dec), std::move(vae_enc));
            ok = session.generate(req, out_img, err);
        }

        if (!ok) {
            {
                std::lock_guard<std::mutex> slk(state_mtx_);
                busy_ = false;
            }
            publish_progress("error", 0, steps, 0.0, 0.0, "Error: " + err);
            http_status = 500;
            return "{\"error\":\"" + json_escape(err) + "\"}";
        }

        std::vector<uint8_t> png_bytes;
        if (!haven_diff::encode_png_memory(out_img, png_bytes, err)) {
            http_status = 500;
            return "{\"error\":\"" + json_escape(err) + "\"}";
        }

        const std::string saved_name = save_to_gallery(png_bytes, "gen");
        const std::string b64 = haven_diff::base64_encode(png_bytes.data(), png_bytes.size());
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();

        {
            std::lock_guard<std::mutex> slk(state_mtx_);
            total_generations_++;
            busy_ = false;
        }
        publish_progress("done", steps, steps, 0.0, 0.0, "Completed in " + std::to_string(elapsed_ms) + "ms");

        const auto created = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        http_status = 200;
        std::ostringstream os;
        os << "{\"created\":" << created << ","
           << "\"model\":\"" << json_escape(active_model_name_) << "\","
           << "\"family\":\"" << haven_diff::model_family_name(active_family_) << "\","
           << "\"loras_applied\":" << lora_stack.adapter_count() << ","
           << "\"lora_deltas\":" << lora_stack.total_delta_count() << ","
           << "\"lora_names\":[";
        for (size_t i = 0; i < applied_lora_names.size(); ++i) {
            if (i) os << ",";
            os << "\"" << json_escape(applied_lora_names[i]) << "\"";
        }
        os << "],\"lora_warnings\":[";
        for (size_t i = 0; i < lora_warnings.size(); ++i) {
            if (i) os << ",";
            os << "\"" << json_escape(lora_warnings[i]) << "\"";
        }
        os << "],"
           << "\"width\":" << out_img.width << ","
           << "\"height\":" << out_img.height << ","
           << "\"sampler\":\"" << sampler_label(sampler) << "\","
           << "\"steps\":" << steps << ","
           << "\"cfg_scale\":" << cfg << ","
           << "\"seed\":" << seed << ","
           << "\"autocapped\":" << (was_capped ? "true" : "false") << ","
           << "\"elapsed_ms\":" << elapsed_ms << ","
           << "\"data\":[{\"b64_json\":\"" << b64 << "\","
           << "\"url\":\"/gallery/" << json_escape(saved_name) << "\"}]}";
        return os.str();
    }

    std::string handle_upscale(const JsonValue& body, int& http_status) {
        const std::string img_b64 = body.str("image_b64");
        if (img_b64.empty()) {
            http_status = 400;
            return "{\"error\":\"Missing required field: image_b64\"}";
        }
        std::vector<uint8_t> raw_png;
        haven_diff::ImageRgb8 src;
        std::string err;
        if (!haven_diff::base64_decode(img_b64, raw_png) ||
            !haven_diff::decode_png_memory(raw_png.data(), raw_png.size(), src, err)) {
            http_status = 400;
            return "{\"error\":\"Invalid PNG in image_b64: " + json_escape(err) + "\"}";
        }

        const float scale = std::clamp(static_cast<float>(body.num("scale", 2.0)), 0.5f, 4.0f);
        const bool dehalo = body.flag("dehalo", true);
        const int target_w = std::clamp(static_cast<int>(std::lround(src.width * scale)), 16, 4096);
        const int target_h = std::clamp(static_cast<int>(std::lround(src.height * scale)), 16, 4096);

        std::lock_guard<std::mutex> lk(infer_mtx_);
        {
            std::lock_guard<std::mutex> slk(state_mtx_);
            busy_ = true;
        }
        struct UpscaleBusyReset {
            HavenServerEngine* self;
            ~UpscaleBusyReset() {
                std::lock_guard<std::mutex> slk(self->state_mtx_);
                self->busy_ = false;
            }
        } up_reset_guard{this};
        publish_progress("upscaling", 0, 1, 0.0, 0.0, "Upscaling to " + std::to_string(target_w) + "x" + std::to_string(target_h) + "...");
        const auto t0 = std::chrono::steady_clock::now();
        haven_diff::ImageRgb8 dst;
        std::string method = "Mitchell-Netravali";

        if (esrgan_) {
            if (!esrgan_->upscale(src, dst, err, 128, 12, dehalo)) {
                {
                    std::lock_guard<std::mutex> slk(state_mtx_);
                    busy_ = false;
                }
                publish_progress("error", 0, 1, 0.0, 0.0, "Upscale error: " + err);
                http_status = 500;
                return "{\"error\":\"" + json_escape(err) + "\"}";
            }
            if (dst.width != target_w || dst.height != target_h) {
                dst = haven_diff::resize_mitchell_rgb8(dst, target_w, target_h);
            }
            method = "ESRGAN-RRDBNet";
        } else {
            dst = haven_diff::resize_mitchell_rgb8(src, target_w, target_h);
            if (dehalo) haven_diff::apply_dehalo_rgb8(dst, 0.25f, 6.0f);
        }

        std::vector<uint8_t> png_bytes;
        if (!haven_diff::encode_png_memory(dst, png_bytes, err)) {
            {
                std::lock_guard<std::mutex> slk(state_mtx_);
                busy_ = false;
            }
            publish_progress("error", 0, 1, 0.0, 0.0, "Upscale encode error: " + err);
            http_status = 500;
            return "{\"error\":\"" + json_escape(err) + "\"}";
        }
        const std::string saved_name = save_to_gallery(png_bytes, "up");
        const std::string out_b64 = haven_diff::base64_encode(png_bytes.data(), png_bytes.size());
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> slk(state_mtx_);
            busy_ = false;
        }
        publish_progress("done", 1, 1, 0.0, 0.0, "Upscaled (" + method + ") in " + std::to_string(elapsed_ms) + "ms");

        http_status = 200;
        std::ostringstream os;
        os << "{\"ok\":true,\"method\":\"" << method << (dehalo ? "+DeHalo" : "") << "\","
           << "\"width\":" << dst.width << ",\"height\":" << dst.height << ","
           << "\"elapsed_ms\":" << elapsed_ms << ","
           << "\"url\":\"/gallery/" << json_escape(saved_name) << "\","
           << "\"b64_json\":\"" << out_b64 << "\"}";
        return os.str();
    }

    std::string handle_parity(const JsonValue& body, int& http_status) const {
        const std::string a_b64 = body.str("image_a_b64");
        const std::string b_b64 = body.str("image_b_b64");
        if (a_b64.empty() || b_b64.empty()) {
            http_status = 400;
            return "{\"error\":\"Missing image_a_b64 or image_b_b64\"}";
        }
        std::vector<uint8_t> raw_a, raw_b;
        haven_diff::ImageRgb8 img_a, img_b;
        std::string err;
        if (!haven_diff::base64_decode(a_b64, raw_a) || !haven_diff::decode_png_memory(raw_a.data(), raw_a.size(), img_a, err) ||
            !haven_diff::base64_decode(b_b64, raw_b) || !haven_diff::decode_png_memory(raw_b.data(), raw_b.size(), img_b, err)) {
            http_status = 400;
            return "{\"error\":\"Failed decoding PNG inputs: " + json_escape(err) + "\"}";
        }
        const auto m = haven_diff::compute_image_parity(img_a, img_b);
        if (!m.valid) {
            http_status = 400;
            return "{\"error\":\"Image dimension mismatch\"}";
        }
        http_status = 200;
        std::ostringstream os;
        os << std::fixed << std::setprecision(5)
           << "{\"ok\":true,\"cosine\":" << m.cosine << ",\"ssim\":" << m.ssim
           << ",\"psnr_db\":" << m.psnr_db << ",\"mse\":" << m.mse
           << ",\"max_abs_diff\":" << m.max_abs_diff << "}";
        return os.str();
    }

private:
    bool load_checkpoint_locked(const std::string& path, std::string& error) {
        auto ar = haven_diff::WeightArchive::open(path, error);
        if (!ar) return false;
        const auto fam = haven_diff::detect_model_family(*ar);
        const std::string fname = std::filesystem::path(path).filename().string();
        active_archive_ = std::move(ar);
        active_model_path_ = path;
        {
            std::lock_guard<std::mutex> slk(state_mtx_);
            active_model_name_ = fname;
            active_family_ = fam;
            model_loaded_ = true;
        }
        return true;
    }

    ServerConfig cfg_;
    std::chrono::steady_clock::time_point start_time_;
    std::unique_ptr<haven_diff::IDiffBackend> backend_;
    std::shared_ptr<haven_diff::ClipBpeTokenizer> tokenizer_;
    mutable std::mutex hmb_mtx_;
    haven_diff::HavenMemoryVault hmb_;
    std::unique_ptr<haven_diff::WeightArchive> ext_vae_archive_;
    std::unique_ptr<haven_diff::WeightArchive> sdxl_vae_archive_;
    std::unique_ptr<haven_diff::WeightArchive> flux_vae_archive_;
    std::unique_ptr<haven_diff::WeightArchive> t5_archive_;
    std::unique_ptr<haven_diff::WeightArchive> clip_archive_;
    std::shared_ptr<haven_diff::T5SentencePieceTokenizer> spiece_tokenizer_;
    std::unique_ptr<haven_diff::WeightArchive> esrgan_archive_;
    std::unique_ptr<haven_diff::EsrganUpscaler> esrgan_;

    std::mutex infer_mtx_;
    std::unique_ptr<haven_diff::WeightArchive> active_archive_;
    std::string active_model_path_;

    mutable std::mutex state_mtx_;
    std::condition_variable sse_cv_;
    std::string active_model_name_ = "none";
    haven_diff::ModelFamily active_family_ = haven_diff::ModelFamily::Unknown;
    bool model_loaded_ = false;
    bool busy_ = false;
    uint64_t total_generations_ = 0;
    uint64_t gallery_rev_ = 0;
    std::string latest_image_;
    ProgressEvent prog_;
    std::atomic<uint64_t> file_seq_{0};
};

// ============================================================================
// Clean-Room HTTP/1.1 Socket Helpers
// ============================================================================

bool send_all(SocketHandle s, const char* data, size_t len) noexcept {
    size_t sent = 0;
#ifdef MSG_NOSIGNAL
    constexpr int kSendFlags = MSG_NOSIGNAL;
#else
    constexpr int kSendFlags = 0;
#endif
    while (sent < len) {
        const size_t chunk = std::min<size_t>(len - sent, 1u << 20);
        const int n = static_cast<int>(send(s, data + sent, static_cast<int>(chunk), kSendFlags));
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

const char* status_text(int code) noexcept {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        default:  return "Internal Server Error";
    }
}

bool ct_equal(const std::string& a, const std::string& b) {
    if (a.size() != b.size() || a.empty()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    }
    return diff == 0;
}

std::string get_env_api_key() {
    const char* k = std::getenv("HAVEN_DIFF_API_KEY");
    return k ? std::string(k) : std::string();
}

std::string extract_origin_host(const std::string& origin) {
    const size_t scheme = origin.find("://");
    if (scheme == std::string::npos) return "";
    size_t start = scheme + 3;
    size_t end = origin.find_first_of("/?#", start);
    std::string hostport = (end == std::string::npos) ? origin.substr(start) : origin.substr(start, end - start);
    return to_lower(hostport);
}

std::string strip_port_lower(const std::string& hostport) {
    std::string s = to_lower(hostport);
    if (s.empty()) return s;
    if (s.front() == '[') {
        const size_t rb = s.find(']');
        return (rb == std::string::npos) ? s : s.substr(0, rb + 1);
    }
    const size_t col = s.find(':');
    return (col == std::string::npos) ? s : s.substr(0, col);
}

bool is_trusted_origin(const std::string& origin, const std::string& req_host) {
    if (origin.empty()) return true; // Non-browser local/server caller
    const std::string ohp = extract_origin_host(origin);
    if (ohp.empty()) return false;
    if (!req_host.empty() && ohp == to_lower(req_host)) return true;
    const std::string h = strip_port_lower(ohp);
    return h == "127.0.0.1" || h == "localhost" || h == "[::1]";
}

void send_http_response(SocketHandle s, int status, const char* content_type, const void* body, size_t len, bool no_cache = false, const std::string& trusted_origin = "") {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status << " " << status_text(status) << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << len << "\r\n"
        << "X-Content-Type-Options: nosniff\r\n";
    if (no_cache) {
        hdr << "Cache-Control: no-store, no-cache, must-revalidate\r\n"
            << "Pragma: no-cache\r\n";
    }
    if (!trusted_origin.empty()) {
        hdr << "Access-Control-Allow-Origin: " << trusted_origin << "\r\n"
            << "Vary: Origin\r\n"
            << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    }
    hdr << "Connection: close\r\n\r\n";
    const std::string h = hdr.str();
    if (!send_all(s, h.data(), h.size())) return;
    if (body && len > 0) send_all(s, static_cast<const char*>(body), len);
}

void send_json(SocketHandle s, int status, const std::string& json, const std::string& trusted_origin = "") {
    send_http_response(s, status, "application/json; charset=utf-8", json.data(), json.size(), true, trusted_origin);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

bool read_http_request(SocketHandle s, HttpRequest& req) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        const int n = static_cast<int>(recv(s, buf, sizeof(buf), 0));
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 65536u && hdr_end == std::string::npos) return false;
    }

    const std::string header_block = raw.substr(0, hdr_end);
    std::istringstream hs(header_block);
    std::string req_line;
    if (!std::getline(hs, req_line)) return false;
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();

    std::istringstream rl(req_line);
    std::string raw_target, version;
    if (!(rl >> req.method >> raw_target >> version)) return false;
    const size_t qpos = raw_target.find('?');
    req.path = (qpos == std::string::npos) ? raw_target : raw_target.substr(0, qpos);

    std::string line;
    size_t content_length = 0;
    while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t col = line.find(':');
        if (col == std::string::npos) continue;
        std::string k = to_lower(line.substr(0, col));
        std::string v = line.substr(col + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
        if (k == "content-length") content_length = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
        req.headers.emplace(std::move(k), std::move(v));
    }

    static constexpr size_t kMaxBody = 64u * 1024u * 1024u;
    if (content_length > kMaxBody) return false;

    req.body = raw.substr(hdr_end + 4);
    while (req.body.size() < content_length) {
        const int n = static_cast<int>(recv(s, buf, sizeof(buf), 0));
        if (n <= 0) break;
        req.body.append(buf, static_cast<size_t>(n));
    }
    if (req.body.size() > content_length && content_length > 0) {
        req.body.resize(content_length);
    }
    return true;
}

std::string format_sse_event(const ProgressEvent& ev) {
    std::ostringstream payload;
    payload << "data: {\"seq\":" << ev.seq
            << ",\"gallery_rev\":" << ev.gallery_rev
            << ",\"busy\":" << (ev.busy ? "true" : "false")
            << ",\"status\":\"" << json_escape(ev.status) << "\""
            << ",\"step\":" << ev.step
            << ",\"total_steps\":" << ev.total_steps
            << ",\"sigma\":" << ev.sigma
            << ",\"timestep\":" << ev.timestep
            << ",\"message\":\"" << json_escape(ev.message) << "\""
            << ",\"latest_image\":\"" << json_escape(ev.latest_image) << "\"}\n\n";
    return payload.str();
}

void handle_sse_client(SocketHandle s, HavenServerEngine& engine, const std::string& trusted_origin = "") {
    std::ostringstream hss;
    hss << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: text/event-stream\r\n"
        << "Cache-Control: no-cache, no-store\r\n"
        << "X-Accel-Buffering: no\r\n"
        << "X-Content-Type-Options: nosniff\r\n";
    if (!trusted_origin.empty()) {
        hss << "Access-Control-Allow-Origin: " << trusted_origin << "\r\n"
            << "Vary: Origin\r\n";
    }
    hss << "Connection: keep-alive\r\n\r\n";
    const std::string hdr = hss.str();
    if (!send_all(s, hdr.data(), hdr.size())) return;

    // Immediately push current server & gallery state on connect so remote tabs sync right away
    ProgressEvent cur = engine.current_event();
    uint64_t last_seq = cur.seq;
    const std::string init_chunk = format_sse_event(cur);
    if (!send_all(s, init_chunk.data(), init_chunk.size())) return;

    while (g_running.load()) {
        const ProgressEvent ev = engine.wait_next_event(last_seq, 5000);
        if (!g_running.load()) break;
        if (ev.seq != last_seq) {
            last_seq = ev.seq;
            const std::string chunk = format_sse_event(ev);
            if (!send_all(s, chunk.data(), chunk.size())) break;
        } else {
            static constexpr const char kPing[] = ": ping\n\n";
            if (!send_all(s, kPing, sizeof(kPing) - 1)) break;
        }
    }
}

void handle_client(SocketHandle client_sock, HavenServerEngine& engine, const std::string& studio_html) {
    HttpRequest req;
    if (!read_http_request(client_sock, req)) {
        close_socket(client_sock);
        return;
    }

    const auto origin_it = req.headers.find("origin");
    const std::string origin = (origin_it == req.headers.end()) ? "" : origin_it->second;
    const auto host_it = req.headers.find("host");
    const std::string req_host = (host_it == req.headers.end()) ? "" : host_it->second;

    if (!is_trusted_origin(origin, req_host)) {
        send_json(client_sock, 403, "{\"error\":\"Forbidden origin\"}");
        close_socket(client_sock);
        return;
    }

    if (req.method == "OPTIONS") {
        send_http_response(client_sock, 204, "text/plain", nullptr, 0, false, origin);
        close_socket(client_sock);
        return;
    }

    const std::string required_key = get_env_api_key();
    const bool is_public_get = (req.method == "GET") && (req.path == "/" || req.path == "/index.html" || req.path == "/health");
    if (!required_key.empty() && !is_public_get) {
        std::string provided;
        const auto auth_it = req.headers.find("authorization");
        if (auth_it != req.headers.end() && auth_it->second.rfind("Bearer ", 0) == 0) {
            provided = auth_it->second.substr(7);
        } else {
            const auto xk_it = req.headers.find("x-api-key");
            if (xk_it != req.headers.end()) provided = xk_it->second;
        }
        if (!ct_equal(provided, required_key)) {
            send_json(client_sock, 401, "{\"error\":\"Unauthorized\"}", origin);
            close_socket(client_sock);
            return;
        }
    }

    if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
        send_http_response(client_sock, 200, "text/html; charset=utf-8", studio_html.data(), studio_html.size(), true, origin);
    } else if (req.method == "GET" && req.path == "/health") {
        send_json(client_sock, 200, engine.build_health_json(), origin);
    } else if (req.method == "GET" && req.path == "/api/telemetry") {
        send_json(client_sock, 200, engine.build_telemetry_json(), origin);
    } else if (req.method == "GET" && req.path == "/api/events") {
        handle_sse_client(client_sock, engine, origin);
    } else if (req.method == "GET" && req.path == "/api/models") {
        const auto models = engine.scan_models();
        std::ostringstream os;
        os << "{\"models\":[";
        bool first = true;
        for (const auto& [name, _] : models) {
            if (!first) os << ",";
            first = false;
            os << "\"" << json_escape(name) << "\"";
        }
        os << "]}";
        send_json(client_sock, 200, os.str());
    } else if (req.method == "GET" && req.path == "/api/loras") {
        const auto loras = engine.scan_loras();
        std::ostringstream os;
        os << "{\"loras\":[";
        bool first = true;
        for (const auto& [name, _] : loras) {
            if (!first) os << ",";
            first = false;
            os << "\"" << json_escape(name) << "\"";
        }
        os << "]}";
        send_json(client_sock, 200, os.str());
    } else if (req.method == "GET" && req.path == "/api/gallery") {
        const auto imgs = engine.list_gallery();
        const uint64_t rev = engine.gallery_revision();
        std::ostringstream os;
        os << "{\"rev\":" << rev << ",\"total\":" << imgs.size() << ",\"images\":[";
        for (size_t i = 0; i < imgs.size(); ++i) {
            if (i) os << ",";
            os << "\"" << json_escape(imgs[i]) << "\"";
        }
        os << "]}";
        send_json(client_sock, 200, os.str());
    } else if (req.method == "GET" && req.path.rfind("/gallery/", 0) == 0) {
        const std::string fname = url_decode(req.path.substr(9));
        std::vector<uint8_t> bytes;
        if (engine.read_gallery_file(fname, bytes)) {
            send_http_response(client_sock, 200, "image/png", bytes.data(), bytes.size());
        } else {
            send_json(client_sock, 404, "{\"error\":\"Gallery file not found\"}");
        }
    } else if (req.method == "POST") {
        JsonValue body;
        std::string jerr;
        if (req.body.empty()) {
            body.kind = JsonValue::Kind::Object;
        } else {
            JsonParser jp(req.body);
            if (!jp.parse(body, jerr) || !body.is_object()) {
                send_json(client_sock, 400, "{\"error\":\"Invalid JSON request body: " + json_escape(jerr) + "\"}");
                close_socket(client_sock);
                return;
            }
        }

        int code = 200;
        if (req.path == "/v1/images/generations") {
            const std::string resp = engine.handle_generate(body, true, false, code);
            send_json(client_sock, code, resp);
        } else if (req.path == "/v1/nb/generate") {
            const std::string resp = engine.handle_generate(body, true, true, code);
            send_json(client_sock, code, resp);
        } else if (req.path == "/v1/nb/plan") {
            send_json(client_sock, 200, engine.handle_nb_plan(body));
        } else if (req.path == "/v1/haven/prewarm") {
            const std::string resp = engine.handle_prewarm(body, code);
            send_json(client_sock, code, resp);
        } else if (req.path == "/api/upscale") {
            const std::string resp = engine.handle_upscale(body, code);
            send_json(client_sock, code, resp);
        } else if (req.path == "/api/parity") {
            const std::string resp = engine.handle_parity(body, code);
            send_json(client_sock, code, resp);
        } else {
            send_json(client_sock, 404, "{\"error\":\"Unknown POST endpoint\"}");
        }
    } else {
        send_json(client_sock, 404, "{\"error\":\"Endpoint not found\"}");
    }

    close_socket(client_sock);
}

} // namespace

int main(int argc, char** argv) {
    ServerConfig cfg;
    const auto cfg_path = default_config_path();
    load_config_file(cfg_path, cfg);
    apply_env_overrides(cfg);

    bool cli_host_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string opt = argv[i];
        if (opt == "--version" || opt == "-v") {
            auto backend = haven_diff::create_cpu_backend();
            std::cout << "haven-diff-server 0.7.0 | Backend=" << backend->name()
                      << " | AVX2=" << (haven_diff::compute::has_avx2_runtime() ? "yes" : "no") << "\n";
            return 0;
        }
        if (opt == "--license") {
            std::cout << "Haven Diffusion (haven-diff-server v0.7.0)\n"
                      << "Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.\n"
                      << "SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial\n"
                      << "Multi-licensed under:\n"
                      << "  1. GNU Affero General Public License v3.0 (AGPLv3) — LICENSE\n"
                      << "  2. Haven Diffusion Commercial License — COMMERCIAL_LICENSE.md\n"
                      << "  3. Haven Diffusion Resell, Marketplace & OEM License — RESELL_COMMERCIAL_LICENSE.md\n"
                      << "Images you generate and checkpoints you supply are always 100% yours.\n"
                      << "Repository: https://github.com/ssfdre38/haven-diffusion\n";
            return 0;
        }
        if (opt == "--help" || opt == "-h") {
            std::cout << "haven-diff-server v0.7.0 — Clean-Room Sovereign Diffusion HTTP/SSE Server\n"
                      << "Usage: haven-diff-server [options]\n"
                      << "  --version | --license       Print version/backend or multi-license summary\n"
                      << "  --open                      Open Haven Diffusion Studio automatically in default browser\n"
                      << "  --save-config               Persist host/port/folders to " << cfg_path.string() << "\n"
                      << "  --host <ip[,ip2,...]>       Bind address(es), e.g. 127.0.0.1 or 127.0.0.1,100.95.198.162\n"
                      << "  --port <1234>               Listening TCP port\n"
                      << "  --model <ckpt>              Default checkpoint (SD1.5 / SDXL / Flux / HavenBundle)\n"
                      << "  --vae <vae>                 Optional default external AutoencoderKL VAE\n"
                      << "  --sdxl-vae <vae>            Optional SDXL VAE auto-attached on SDXL checkpoints\n"
                      << "  --flux-vae <vae>            Optional 16ch Flux VAE auto-attached on Flux checkpoints\n"
                      << "  --t5 <t5-xxl>               Optional T5-XXL archive for Flux checkpoints\n"
                      << "  --clip <clip-l>             Optional CLIP-L archive for Flux checkpoints\n"
                      << "  --spiece <spiece.model>     Optional T5 SentencePiece model/tokenizer.json\n"
                      << "  --bpe <merges.txt>          CLIP BPE merges file (auto-detected if omitted)\n"
                      << "  --models-dir <dir>          Directory to scan for selectable checkpoints\n"
                      << "  --loras-dir <dir>           Directory to scan for live Multi-LoRA overlays\n"
                      << "  --hmb <vault.hmb>           Optional HAVENMEM v2 vault for /v1/nb/plan\n"
                      << "  --esrgan <model>            Optional RRDBNet ESRGAN Safetensors/GGUF upscaler\n"
                      << "  --gallery-dir <dir>         Output PNG gallery folder (default: ~/HavenDiffusion/gallery)\n"
                      << "  --tile <64>                 Latent VAE tile size (default: 64)\n";
            return 0;
        }
        if (opt == "--open") { cfg.open_browser = true; continue; }
        if (opt == "--save-config") { cfg.save_config = true; continue; }
        if (i + 1 >= argc) break;
        if (opt == "--host") {
            const std::string val = argv[++i];
            if (!cli_host_set) { cfg.host = val; cli_host_set = true; }
            else { cfg.host += "," + val; }
        }
        else if (opt == "--port") cfg.port = std::atoi(argv[++i]);
        else if (opt == "--model") cfg.model_path = argv[++i];
        else if (opt == "--vae") cfg.vae_path = argv[++i];
        else if (opt == "--sdxl-vae") cfg.sdxl_vae_path = argv[++i];
        else if (opt == "--flux-vae") cfg.flux_vae_path = argv[++i];
        else if (opt == "--t5") cfg.t5_path = argv[++i];
        else if (opt == "--clip") cfg.clip_path = argv[++i];
        else if (opt == "--spiece") cfg.spiece_path = argv[++i];
        else if (opt == "--bpe") cfg.bpe_path = argv[++i];
        else if (opt == "--models-dir") cfg.models_dir = argv[++i];
        else if (opt == "--loras-dir") cfg.loras_dir = argv[++i];
        else if (opt == "--hmb") cfg.hmb_path = argv[++i];
        else if (opt == "--esrgan") cfg.esrgan_path = argv[++i];
        else if (opt == "--gallery-dir") cfg.gallery_dir = argv[++i];
        else if (opt == "--tile") cfg.vae_tile = std::atoi(argv[++i]);
    }

    apply_default_user_dirs(cfg);
    if (cfg.save_config) {
        if (save_config_file(cfg_path, cfg)) {
            std::cout << "  Config     : Saved -> " << cfg_path.string() << "\n";
        }
    }

#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cerr << "WSAStartup failed\n";
        return 1;
    }
#else
    std::signal(SIGPIPE, SIG_IGN);
#endif

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::cout << "haven-diff-server v0.7.0 (Clean-Room ISO C++20)\n";
    HavenServerEngine engine(cfg);
    std::string err;
    if (!engine.initialize(err)) {
        std::cerr << "Initialization failed: " << err << "\n";
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    const std::string studio_html = haven_diff::webui::get_studio_html();

    init_listen_slots();
    const std::vector<std::string> requested_hosts = parse_bind_hosts(cfg.host);
    std::vector<SocketHandle> listen_socks;
    std::vector<std::string> bound_hosts;

    for (const std::string& h : requested_hosts) {
        if (listen_socks.size() >= kMaxListenSockets) break;
        SocketHandle srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (srv == kInvalidSocket) {
            std::cerr << "Warning: failed to create socket for " << h << ":" << cfg.port << "\n";
            continue;
        }

        int optval = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&optval), sizeof(optval));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
        if (inet_pton(AF_INET, h.c_str(), &addr.sin_addr) != 1) {
            std::cerr << "Warning: invalid IPv4 bind address '" << h << "' — skipping.\n";
            close_socket(srv);
            continue;
        }

        if (bind(srv, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0 ||
            listen(srv, 16) != 0) {
            std::cerr << "Warning: failed binding/listening on " << h << ":" << cfg.port << "\n";
            close_socket(srv);
            continue;
        }

        g_listen_socks[listen_socks.size()].store(srv, std::memory_order_release);
        listen_socks.push_back(srv);
        bound_hosts.push_back(h);
    }

    if (listen_socks.empty()) {
        std::cerr << "Failed binding/listening on any requested host (" << cfg.host << "):" << cfg.port << "\n";
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    for (const std::string& bh : bound_hosts) {
        std::cout << "  Listening  : http://" << bh << ":" << cfg.port << "/\n";
    }
    std::cout << "  Models Dir : " << cfg.models_dir << "\n"
              << "  LoRAs Dir  : " << cfg.loras_dir << "\n"
              << "  Gallery    : " << cfg.gallery_dir << "\n"
              << "  Endpoints  : GET / | /health | /api/telemetry | /api/events | /api/models | /api/loras | /api/gallery\n"
              << "               POST /v1/images/generations | /v1/nb/plan | /v1/nb/generate | /v1/haven/prewarm | /api/upscale\n"
              << std::flush;

    if (cfg.open_browser) {
        open_studio_in_browser(bound_hosts.front(), cfg.port);
    }

    while (g_running.load()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        SocketHandle max_fd = 0;
        for (SocketHandle s : listen_socks) {
            FD_SET(s, &rfds);
#ifndef _WIN32
            if (s > max_fd) max_fd = s;
#endif
        }
        timeval tv{};
        tv.tv_sec = 0;
        tv.tv_usec = 250000;
        const int ready = select(static_cast<int>(max_fd) + 1, &rfds, nullptr, nullptr, &tv);
        if (ready < 0) {
            if (!g_running.load()) break;
            continue;
        }
        if (ready == 0) continue;

        for (SocketHandle s : listen_socks) {
            if (!FD_ISSET(s, &rfds)) continue;
            sockaddr_in cli{};
            socklen_t cli_len = sizeof(cli);
            SocketHandle client = accept(s, reinterpret_cast<sockaddr*>(&cli), &cli_len);
            if (client == kInvalidSocket) {
                if (!g_running.load()) break;
                continue;
            }
            std::thread([client, &engine, &studio_html]() {
                handle_client(client, engine, studio_html);
            }).detach();
        }
    }

    close_all_listen_sockets();
#ifdef _WIN32
    WSACleanup();
#endif
    std::cout << "haven-diff-server shut down cleanly.\n";
    return 0;
}
