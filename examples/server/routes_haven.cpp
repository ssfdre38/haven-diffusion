// cpp-httplib must include Winsock2 before other headers include windows.h.
#include "server_access.h"
#include "routes_haven.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>

#include "async_jobs.h"
#include "common/common.h"
#include "common/log.h"
#include "common/media_io.h"
#include "common/resource_owners.hpp"
#include "model_catalog.h"
#include "routes.h"

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

namespace fs = std::filesystem;

namespace {

struct HavenTelemetryState {
    std::atomic<int64_t> start_ms{unix_timestamp_now_ms()};
    std::atomic<uint64_t> jobs_total{0};
    std::atomic<uint64_t> jobs_completed{0};
    std::atomic<uint64_t> jobs_failed{0};
    std::atomic<int64_t> last_job_ms{0};
    std::atomic<int64_t> total_job_ms{0};
    std::atomic<uint64_t> gallery_seq{0};
    std::mutex info_mutex;
    std::string last_job_model;
    std::string last_job_size;
};

HavenTelemetryState& get_telemetry_state() {
    static HavenTelemetryState state;
    return state;
}

struct HavenUpscalerCache {
    std::mutex probe_mutex;
    std::unordered_map<std::string, std::pair<uint64_t, int>> probed_scales;

    std::mutex ctx_mutex;
    UpscalerCtxPtr upscaler;
    std::string cached_path;
    std::string cached_name;
    int cached_tile_size     = 0;
    int cached_scale         = 0;
    int cached_conv_direct   = -1;
    bool cached_linear_i8    = false;
    uint64_t cached_size     = 0;
    uint64_t hits            = 0;
    uint64_t misses          = 0;
};

HavenUpscalerCache& get_upscaler_cache() {
    static HavenUpscalerCache cache;
    return cache;
}

int probe_upscaler_scale_cached(const UpscalerEntry& entry) {
    auto& cache = get_upscaler_cache();
    {
        std::lock_guard<std::mutex> lock(cache.probe_mutex);
        auto it = cache.probed_scales.find(entry.fullpath);
        if (it != cache.probed_scales.end() && it->second.first == entry.file_size) {
            return it->second.second;
        }
    }
    const int scale = sd_upscaler_probe_scale(entry.fullpath.c_str());
    std::lock_guard<std::mutex> lock(cache.probe_mutex);
    cache.probed_scales[entry.fullpath] = {static_cast<uint64_t>(entry.file_size), scale};
    return scale;
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string trim_ascii(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
        s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
        s.pop_back();
    return s;
}

std::string current_model_filename(const ServerRuntime& runtime) {
    if (!runtime.ctx_params->model_path.empty()) {
        return fs::u8path(runtime.ctx_params->model_path).filename().u8string();
    }
    if (!runtime.ctx_params->diffusion_model_path.empty()) {
        return fs::u8path(runtime.ctx_params->diffusion_model_path).filename().u8string();
    }
    return "";
}

double process_ram_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

int resolved_thread_count(const ServerRuntime& runtime) {
    if (runtime.ctx_params->n_threads.has_value() && *runtime.ctx_params->n_threads > 0) {
        return *runtime.ctx_params->n_threads;
    }
    unsigned int hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int>(hw <= 4 ? hw : hw / 2) : 4;
}

std::string find_catalog_file(const ServerModels& models, const std::string& category, const std::string& needle_lower) {
    std::string partial_match;
    for (const auto& entry : models.files) {
        if (entry.second.category != category) {
            continue;
        }
        const std::string id_lower   = to_lower_ascii(entry.first);
        const std::string name_lower = to_lower_ascii(entry.second.name);
        if (id_lower == needle_lower || name_lower == needle_lower) {
            return entry.first;
        }
        if (partial_match.empty() && (id_lower.find(needle_lower) != std::string::npos ||
                                      name_lower.find(needle_lower) != std::string::npos)) {
            partial_match = entry.first;
        }
    }
    return partial_match;
}

struct PresetSpec {
    std::string recipe_id;
    std::string ckpt_hint;
    std::string vae_hint;
    int default_steps            = 4;
    float default_cfg            = 1.0f;
    std::string default_sampler  = "euler";
    std::string default_sched    = "sgm_uniform";
    int default_width            = 512;
    int default_height           = 512;
    bool apply_tier_defaults     = false;
};

PresetSpec parse_preset_target(const std::string& raw_target) {
    const std::string t = to_lower_ascii(raw_target);
    PresetSpec spec;

    if (t == "fast" || t == "sdxs" || t == "speed" || t == "turbo-fast" || t == "thumbnail") {
        spec.recipe_id           = "sdxs";
        spec.ckpt_hint           = "sdxs";
        spec.default_steps       = 1;
        spec.default_cfg         = 1.0f;
        spec.default_sampler     = "euler_a";
        spec.default_sched       = "discrete";
        spec.default_width       = 512;
        spec.default_height      = 512;
        spec.apply_tier_defaults = true;
    } else if (t == "balanced" || t == "default" || t == "photoreal" || t == "realistic" || t == "realvis") {
        spec.recipe_id           = "sdxl-checkpoint";
        spec.ckpt_hint           = "realvisxl";
        spec.vae_hint            = "sdxl_vae-fp16-fix";
        spec.default_steps       = 4;
        spec.default_cfg         = 1.0f;
        spec.default_sampler     = "euler";
        spec.default_sched       = "sgm_uniform";
        spec.default_width       = 512;
        spec.default_height      = 512;
        spec.apply_tier_defaults = true;
    } else if (t == "quality" || t == "hq" || t == "high" || t == "poster") {
        spec.recipe_id           = "sdxl-checkpoint";
        spec.ckpt_hint           = "realvisxl";
        spec.vae_hint            = "sdxl_vae-fp16-fix";
        spec.default_steps       = 6;
        spec.default_cfg         = 1.0f;
        spec.default_sampler     = "euler";
        spec.default_sched       = "sgm_uniform";
        spec.default_width       = 768;
        spec.default_height      = 768;
        spec.apply_tier_defaults = true;
    } else if (t == "stylized" || t == "dreamshaper-xl" || t == "dreamshaperxl" || t == "fantasy") {
        spec.recipe_id           = "sdxl-checkpoint";
        spec.ckpt_hint           = "dreamshaper-xl";
        spec.vae_hint            = "sdxl_vae-fp16-fix";
        spec.default_steps       = 6;
        spec.default_cfg         = 1.5f;
        spec.default_sampler     = "euler_a";
        spec.default_sched       = "karras";
        spec.default_width       = 768;
        spec.default_height      = 768;
        spec.apply_tier_defaults = true;
    } else if (t == "pony" || t == "anime-xl") {
        spec.recipe_id           = "sdxl-checkpoint";
        spec.ckpt_hint           = "pony-diffusion";
        spec.vae_hint            = "sdxl_vae-fp16-fix";
        spec.default_steps       = 12;
        spec.default_cfg         = 5.0f;
        spec.default_sampler     = "euler_a";
        spec.default_sched       = "karras";
        spec.default_width       = 768;
        spec.default_height      = 768;
        spec.apply_tier_defaults = true;
    } else if (t == "ds8" || t == "dreamshaper8" || t == "sd15" || t == "lcm") {
        spec.recipe_id           = "sd1-checkpoint";
        spec.ckpt_hint           = "dreamshaper8";
        spec.default_steps       = 6;
        spec.default_cfg         = 1.8f;
        spec.default_sampler     = "lcm";
        spec.default_sched       = "discrete";
        spec.default_width       = 512;
        spec.default_height      = 512;
        spec.apply_tier_defaults = true;
    } else {
        spec.ckpt_hint = t;
    }
    return spec;
}

bool paths_refer_to_same_file(const std::string& a, const std::string& b) {
    if (a.empty() && b.empty()) {
        return true;
    }
    if (a.empty() || b.empty()) {
        return false;
    }
    std::error_code ec1, ec2;
    auto ca = fs::weakly_canonical(fs::u8path(a), ec1);
    auto cb = fs::weakly_canonical(fs::u8path(b), ec2);
    if (!ec1 && !ec2) {
        return ca == cb;
    }
    return a == b;
}

void apply_tier_defaults_to_params(const PresetSpec& spec, SDGenerationParams& params) {
    if (!spec.apply_tier_defaults) {
        return;
    }
    params.width                          = spec.default_width;
    params.height                         = spec.default_height;
    params.sample_params.sample_steps     = spec.default_steps;
    params.sample_params.guidance.txt_cfg = spec.default_cfg;
    params.sample_params.sample_method    = spec.default_sampler;
    params.sample_params.scheduler        = spec.default_sched;
}

json build_haven_presets_json() {
    return json::array({
        {{"id", "fast"}, {"name", "Lightning SDXS (1-Step 5s)"}, {"recipe", "sdxs"}, {"model_hint", "sdxs-512-tinySDdistilled_Q8_0.gguf"}, {"steps", 1}, {"cfg_scale", 1.0}, {"sampling_method", "euler_a"}, {"width", 512}, {"height", 512}},
        {{"id", "balanced"}, {"name", "RealVisXL V5.0 Lightning (4-Step Fast)"}, {"recipe", "sdxl-checkpoint"}, {"model_hint", "realvisxl-v5.0-lightning-Q4_K_S.gguf"}, {"steps", 4}, {"cfg_scale", 1.0}, {"sampling_method", "euler"}, {"scheduler", "sgm_uniform"}, {"width", 512}, {"height", 512}},
        {{"id", "quality"}, {"name", "RealVisXL V5.0 Lightning (6-Step 768p HD)"}, {"recipe", "sdxl-checkpoint"}, {"model_hint", "realvisxl-v5.0-lightning-Q4_K_S.gguf"}, {"steps", 6}, {"cfg_scale", 1.0}, {"sampling_method", "euler"}, {"scheduler", "sgm_uniform"}, {"width", 768}, {"height", 768}},
        {{"id", "stylized"}, {"name", "DreamShaper XL v2 Turbo (6-Step Stylized)"}, {"recipe", "sdxl-checkpoint"}, {"model_hint", "dreamshaper-xl-v2-turbo-Q4_K_S.gguf"}, {"steps", 6}, {"cfg_scale", 1.5}, {"sampling_method", "euler_a"}, {"scheduler", "karras"}, {"width", 768}, {"height", 768}},
        {{"id", "ds8"}, {"name", "DreamShaper 8 LCM (Legacy SD1.5)"}, {"recipe", "sd1-checkpoint"}, {"model_hint", "DreamShaper8_LCM_q8_0.gguf"}, {"steps", 6}, {"cfg_scale", 1.8}, {"sampling_method", "lcm"}, {"scheduler", "discrete"}, {"width", 512}, {"height", 512}},
        {{"id", "pony"}, {"name", "Pony Diffusion V6 XL"}, {"recipe", "sdxl-checkpoint"}, {"model_hint", "pony-diffusion-v6-xl-Q4_K.gguf"}, {"steps", 12}, {"cfg_scale", 5.0}, {"sampling_method", "euler_a"}, {"scheduler", "karras"}, {"width", 768}, {"height", 768}},
    });
}

struct NbSessionState {
    std::string last_image_b64;
    std::string last_gallery_file;
    std::string last_prompt;
    std::string last_preset;
    std::string last_aspect;
    int width      = 512;
    int height     = 512;
    int turn_count = 0;
    int64_t updated_ms = 0;
};

struct NbSessionStore {
    static constexpr size_t kMaxSessions = 16;
    std::mutex mutex;
    std::unordered_map<std::string, NbSessionState> sessions;
};

NbSessionStore& get_nb_session_store() {
    static NbSessionStore store;
    return store;
}

bool nb_get_session(const std::string& session_id, NbSessionState& out) {
    if (session_id.empty())
        return false;
    auto& store = get_nb_session_store();
    std::lock_guard<std::mutex> lock(store.mutex);
    auto it = store.sessions.find(session_id);
    if (it == store.sessions.end())
        return false;
    out = it->second;
    return true;
}

void nb_put_session(const std::string& session_id, NbSessionState state) {
    if (session_id.empty())
        return;
    auto& store = get_nb_session_store();
    std::lock_guard<std::mutex> lock(store.mutex);
    state.updated_ms = unix_timestamp_now_ms();
    if (store.sessions.find(session_id) == store.sessions.end() && store.sessions.size() >= NbSessionStore::kMaxSessions) {
        auto oldest = store.sessions.begin();
        for (auto it = store.sessions.begin(); it != store.sessions.end(); ++it) {
            if (it->second.updated_ms < oldest->second.updated_ms)
                oldest = it;
        }
        store.sessions.erase(oldest);
    }
    store.sessions[session_id] = std::move(state);
}

bool nb_erase_session(const std::string& session_id) {
    if (session_id.empty())
        return false;
    auto& store = get_nb_session_store();
    std::lock_guard<std::mutex> lock(store.mutex);
    return store.sessions.erase(session_id) > 0;
}

class NbSynchronousJobGuard {
    AsyncJobManager& manager_;
    const SDSvrParams& params_;

public:
    explicit NbSynchronousJobGuard(const ServerRuntime& runtime)
        : manager_(*runtime.async_job_manager), params_(*runtime.svr_params) {
        std::lock_guard<std::mutex> lock(manager_.mutex);
        ++manager_.synchronous_jobs;
    }
    NbSynchronousJobGuard(const NbSynchronousJobGuard&)            = delete;
    NbSynchronousJobGuard& operator=(const NbSynchronousJobGuard&) = delete;
    ~NbSynchronousJobGuard() {
        {
            std::lock_guard<std::mutex> lock(manager_.mutex);
            --manager_.synchronous_jobs;
            manager_.record_context_job_completion(params_);
        }
        manager_.cv.notify_one();
    }
};

std::string nb_env_or(const char* key, const char* fallback) {
    const char* val = std::getenv(key);
    return (val && *val) ? std::string(val) : std::string(fallback);
}

bool parse_http_host_port(const std::string& url, std::string& host, int& port) {
    std::string clean = url;
    const std::string prefix = "http://";
    if (clean.rfind(prefix, 0) == 0)
        clean = clean.substr(prefix.size());
    auto slash = clean.find('/');
    if (slash != std::string::npos)
        clean = clean.substr(0, slash);
    if (clean.empty())
        return false;
    auto colon = clean.rfind(':');
    if (colon != std::string::npos && colon + 1 < clean.size()) {
        host = clean.substr(0, colon);
        try {
            port = std::stoi(clean.substr(colon + 1));
        } catch (...) {
            port = 11434;
        }
    } else {
        host = clean;
        port = 11434;
    }
    return !host.empty() && port > 0 && port <= 65535;
}

bool contains_any(const std::string& hay_lower, std::initializer_list<const char*> needles) {
    for (const char* n : needles) {
        if (hay_lower.find(n) != std::string::npos)
            return true;
    }
    return false;
}

std::string normalize_nb_preset_name(const std::string& raw, const std::string& prompt_lower) {
    const std::string r = to_lower_ascii(raw);
    if (r == "fast" || r == "sdxs" || r == "speed" || r == "draft" || r == "quick")
        return "fast";
    if (r == "quality" || r == "hq" || r == "hd" || r == "high" || r == "poster")
        return "quality";
    if (r == "stylized" || r == "concept" || r == "art" || r == "fantasy" || r == "illustration" || r == "cyberpunk")
        return "stylized";
    if (r == "pony" || r == "anime" || r == "manga")
        return "pony";
    if (r == "ds8" || r == "lcm" || r == "sd15")
        return "ds8";
    if (r == "balanced" || r == "photoreal" || r == "realistic" || r == "photo" || r == "realvis")
        return "balanced";

    if (contains_any(prompt_lower, {"anime", "manga", "cel shaded", "cel-shaded", "chibi", "vtuber"}))
        return "pony";
    if (contains_any(prompt_lower, {"cyberpunk", "concept art", "fantasy", "illustration", "digital painting",
                                    "oil painting", "watercolor", "sci-fi", "neon", "synthwave", "dragon",
                                    "arcane", "magical", "pixel art", "3d render", "unreal engine"}))
        return "stylized";
    if (contains_any(prompt_lower, {"quick draft", "rough sketch", "thumbnail", "instant preview"}))
        return "fast";
    if (contains_any(prompt_lower, {"4k", "8k", "poster", "ultra detailed", "editorial photography", "studio portrait"}))
        return "quality";
    return "balanced";
}

void resolve_nb_aspect_and_size(const std::string& aspect_hint,
                                const std::string& prompt_lower,
                                const std::string& preset,
                                int& width,
                                int& height,
                                std::string& normalized_aspect) {
    std::string ar = to_lower_ascii(aspect_hint);
    if (ar.empty() || ar == "auto") {
        if (contains_any(prompt_lower, {"21:9", "ultrawide", "ultra-wide", "panoramic banner"}))
            ar = "21:9";
        else if (contains_any(prompt_lower, {"16:9", "widescreen", "wide screen", "desktop wallpaper", "youtube thumbnail", "cinematic wide"}))
            ar = "16:9";
        else if (contains_any(prompt_lower, {"9:16", "vertical", "phone wallpaper", "mobile wallpaper", "tiktok", "reels", "story"}))
            ar = "9:16";
        else if (contains_any(prompt_lower, {"3:4", "portrait", "headshot", "character sheet"}))
            ar = "3:4";
        else if (contains_any(prompt_lower, {"4:3", "landscape", "classic photo"}))
            ar = "4:3";
        else if (contains_any(prompt_lower, {"3:2", "dslr"}))
            ar = "3:2";
        else if (contains_any(prompt_lower, {"2:3", "book cover", "poster"}))
            ar = "2:3";
        else
            ar = "1:1";
    }

    const bool hi_res = (preset == "quality" || preset == "stylized" || preset == "pony");
    if (ar == "16:9") {
        width = hi_res ? 896 : 768;
        height = hi_res ? 512 : 448;
    } else if (ar == "9:16") {
        width = hi_res ? 512 : 448;
        height = hi_res ? 896 : 768;
    } else if (ar == "4:3") {
        width = hi_res ? 768 : 640;
        height = hi_res ? 576 : 512;
    } else if (ar == "3:4") {
        width = hi_res ? 576 : 512;
        height = hi_res ? 768 : 640;
    } else if (ar == "3:2") {
        width = 768;
        height = 512;
    } else if (ar == "2:3") {
        width = 512;
        height = 768;
    } else if (ar == "21:9") {
        width = 896;
        height = 384;
    } else {
        ar = "1:1";
        width = hi_res ? 768 : 512;
        height = hi_res ? 768 : 512;
    }
    normalized_aspect = ar;
}

bool detect_nb_edit_intent(const std::string& prompt_lower) {
    return contains_any(prompt_lower, {
        "now make", "change the", "change it", "add a ", "add an ", "add the ",
        "remove the", "replace the", "turn the", "turn it", "give the", "give him", "give her",
        "put a ", "make the ", "make it ", "keep the", "same scene", "same character",
        "edit ", "modify ", "tweak ", "remix ", "restyle ", "instead of", "wearing "
    });
}

struct NbSpatialRegionSpec {
    std::array<float, 4> box = {0.f, 0.f, 1.f, 1.f};
    std::string prompt;
    std::string label;
    float weight  = 1.0f;
    float feather = 0.08f;
};

bool has_explicit_spatial_tags(const std::string& prompt) {
    if (prompt.find('<') == std::string::npos) {
        return false;
    }
    const std::string low = to_lower_ascii(prompt);
    return low.find("<left>") != std::string::npos ||
           low.find("<right>") != std::string::npos ||
           low.find("<top>") != std::string::npos ||
           low.find("<bottom>") != std::string::npos ||
           low.find("<center>") != std::string::npos ||
           low.find("<bg>") != std::string::npos ||
           low.find("<background>") != std::string::npos ||
           low.find("<region:") != std::string::npos;
}

bool resolve_spatial_box_alias(const std::string& raw_label, std::array<float, 4>& out_box) {
    struct BoxAlias {
        const char* name;
        std::array<float, 4> box;
    };
    static constexpr BoxAlias kAliases[] = {
        {"left",         {0.00f, 0.00f, 0.46f, 1.00f}},
        {"left half",    {0.00f, 0.00f, 0.46f, 1.00f}},
        {"left side",    {0.00f, 0.00f, 0.46f, 1.00f}},
        {"right",        {0.54f, 0.00f, 1.00f, 1.00f}},
        {"right half",   {0.54f, 0.00f, 1.00f, 1.00f}},
        {"right side",   {0.54f, 0.00f, 1.00f, 1.00f}},
        {"top",          {0.00f, 0.00f, 1.00f, 0.46f}},
        {"top half",     {0.00f, 0.00f, 1.00f, 0.46f}},
        {"upper",        {0.00f, 0.00f, 1.00f, 0.46f}},
        {"bottom",       {0.00f, 0.54f, 1.00f, 1.00f}},
        {"bottom half",  {0.00f, 0.54f, 1.00f, 1.00f}},
        {"lower",        {0.00f, 0.54f, 1.00f, 1.00f}},
        {"foreground",   {0.00f, 0.54f, 1.00f, 1.00f}},
        {"center",       {0.20f, 0.18f, 0.80f, 0.85f}},
        {"middle",       {0.20f, 0.18f, 0.80f, 0.85f}},
        {"top-left",     {0.00f, 0.00f, 0.47f, 0.47f}},
        {"top_left",     {0.00f, 0.00f, 0.47f, 0.47f}},
        {"top left",     {0.00f, 0.00f, 0.47f, 0.47f}},
        {"upper-left",   {0.00f, 0.00f, 0.47f, 0.47f}},
        {"top-right",    {0.53f, 0.00f, 1.00f, 0.47f}},
        {"top_right",    {0.53f, 0.00f, 1.00f, 0.47f}},
        {"top right",    {0.53f, 0.00f, 1.00f, 0.47f}},
        {"upper-right",  {0.53f, 0.00f, 1.00f, 0.47f}},
        {"bottom-left",  {0.00f, 0.53f, 0.47f, 1.00f}},
        {"bottom_left",  {0.00f, 0.53f, 0.47f, 1.00f}},
        {"bottom left",  {0.00f, 0.53f, 0.47f, 1.00f}},
        {"lower-left",   {0.00f, 0.53f, 0.47f, 1.00f}},
        {"bottom-right", {0.53f, 0.53f, 1.00f, 1.00f}},
        {"bottom_right", {0.53f, 0.53f, 1.00f, 1.00f}},
        {"bottom right", {0.53f, 0.53f, 1.00f, 1.00f}},
        {"lower-right",  {0.53f, 0.53f, 1.00f, 1.00f}},
    };
    const std::string low = to_lower_ascii(trim_ascii(raw_label));
    for (const auto& entry : kAliases) {
        if (low == entry.name) {
            out_box = entry.box;
            return true;
        }
    }
    return false;
}

std::string clean_spatial_clause(const std::string& raw) {
    auto trim_punct = [](std::string s) {
        auto is_trim = [](unsigned char c) {
            return std::isspace(c) || c == ',' || c == ';' || c == ':' || c == '|' || c == '.' || c == '-';
        };
        size_t l = 0;
        while (l < s.size() && is_trim(static_cast<unsigned char>(s[l]))) {
            ++l;
        }
        size_t r = s.size();
        while (r > l && is_trim(static_cast<unsigned char>(s[r - 1]))) {
            --r;
        }
        return s.substr(l, r - l);
    };

    std::string out = trim_punct(raw);
    static const char* kLeadPrefixes[] = {
        "and ", "while ", "whereas ", "with ", "there is ", "there are ",
        "there's ", "showing ", "shows ", "featuring ", "is ", "are ",
        "versus ", "vs ", "then ",
    };
    bool stripped = true;
    while (stripped && !out.empty()) {
        stripped = false;
        const std::string low = to_lower_ascii(out);
        for (const char* p : kLeadPrefixes) {
            const size_t len = std::strlen(p);
            if (low.size() > len && low.rfind(p, 0) == 0) {
                out      = trim_punct(out.substr(len));
                stripped = true;
                break;
            }
        }
    }
    static const char* kTrailSuffixes[] = {
        " and", " while", " with", " versus", " vs", " while",
    };
    stripped = true;
    while (stripped && !out.empty()) {
        stripped = false;
        const std::string low = to_lower_ascii(out);
        for (const char* s : kTrailSuffixes) {
            const size_t len = std::strlen(s);
            if (low.size() > len && low.compare(low.size() - len, len, s) == 0) {
                out      = trim_punct(out.substr(0, out.size() - len));
                stripped = true;
                break;
            }
        }
    }
    return out;
}

void split_trailing_backdrop_clause(std::string& last_clause, std::string& out_backdrop) {
    // Prefer explicit strong separator (; | .) first, then scenery prepositions after a comma.
    const size_t strong = last_clause.find_first_of(";|");
    if (strong != std::string::npos) {
        const std::string tail = clean_spatial_clause(last_clause.substr(strong + 1));
        if (tail.size() >= 4) {
            out_backdrop = tail;
            last_clause  = clean_spatial_clause(last_clause.substr(0, strong));
            return;
        }
    }
    const std::string low = to_lower_ascii(last_clause);
    static const char* kSceneMarkers[] = {
        ", in a ", ", in an ", ", in the ", ", on a ", ", on an ", ", on the ",
        ", at a ", ", at an ", ", at the ", ", under ", ", against ", ", surrounded by ",
        ", standing on ", ", sitting on ", ", set in ", ", set on ",
        " in the background",
    };
    size_t best_pos = std::string::npos;
    for (const char* m : kSceneMarkers) {
        const size_t p = low.find(m);
        if (p != std::string::npos && p >= 6 && (best_pos == std::string::npos || p < best_pos)) {
            best_pos = p;
        }
    }
    if (best_pos == std::string::npos) {
        const size_t last_comma = low.rfind(',');
        if (last_comma != std::string::npos && last_comma >= 6) {
            const std::string tail_low = low.substr(last_comma + 1);
            if (contains_any(tail_low, {"alley", "sky", "rooftop", "street", "forest", "night",
                                        "rain", "sunset", "city", "room", "studio", "background",
                                        "lighting", "scene", "landscape", "mountain", "ocean",
                                        "beach", "clouds", "storm", "stars", "world", "setting"})) {
                best_pos = last_comma;
            }
        }
    }
    if (best_pos != std::string::npos) {
        const std::string tail = clean_spatial_clause(last_clause.substr(best_pos));
        if (tail.size() >= 6) {
            out_backdrop = tail;
            last_clause  = clean_spatial_clause(last_clause.substr(0, best_pos));
        }
    }
}

std::vector<NbSpatialRegionSpec> decompose_spatial_prompt_regions(const std::string& raw_prompt,
                                                                  std::string& out_global_backdrop) {
    out_global_backdrop.clear();
    if (raw_prompt.empty() || has_explicit_spatial_tags(raw_prompt)) {
        return {};
    }
    struct AnchorRule {
        const char* phrase;
        const char* label;
        std::array<float, 4> box;
        bool is_backdrop;
    };
    static constexpr AnchorRule kRules[] = {
        // Explicit background/setting markers
        {"in the background",   "background",   {0.f, 0.f, 1.f, 1.f}, true},
        {"background:",         "background",   {0.f, 0.f, 1.f, 1.f}, true},
        {"backdrop:",           "background",   {0.f, 0.f, 1.f, 1.f}, true},
        {"setting:",            "background",   {0.f, 0.f, 1.f, 1.f}, true},
        {"environment:",        "background",   {0.f, 0.f, 1.f, 1.f}, true},
        // Quadrant spatial anchors
        {"on the top left",     "top-left",     {0.00f, 0.00f, 0.47f, 0.47f}, false},
        {"in the top left",     "top-left",     {0.00f, 0.00f, 0.47f, 0.47f}, false},
        {"top-left",            "top-left",     {0.00f, 0.00f, 0.47f, 0.47f}, false},
        {"top left",            "top-left",     {0.00f, 0.00f, 0.47f, 0.47f}, false},
        {"upper left",          "top-left",     {0.00f, 0.00f, 0.47f, 0.47f}, false},
        {"on the top right",    "top-right",    {0.53f, 0.00f, 1.00f, 0.47f}, false},
        {"in the top right",    "top-right",    {0.53f, 0.00f, 1.00f, 0.47f}, false},
        {"top-right",           "top-right",    {0.53f, 0.00f, 1.00f, 0.47f}, false},
        {"top right",           "top-right",    {0.53f, 0.00f, 1.00f, 0.47f}, false},
        {"upper right",         "top-right",    {0.53f, 0.00f, 1.00f, 0.47f}, false},
        {"on the bottom left",  "bottom-left",  {0.00f, 0.53f, 0.47f, 1.00f}, false},
        {"in the bottom left",  "bottom-left",  {0.00f, 0.53f, 0.47f, 1.00f}, false},
        {"bottom-left",         "bottom-left",  {0.00f, 0.53f, 0.47f, 1.00f}, false},
        {"bottom left",         "bottom-left",  {0.00f, 0.53f, 0.47f, 1.00f}, false},
        {"lower left",          "bottom-left",  {0.00f, 0.53f, 0.47f, 1.00f}, false},
        {"on the bottom right", "bottom-right", {0.53f, 0.53f, 1.00f, 1.00f}, false},
        {"in the bottom right", "bottom-right", {0.53f, 0.53f, 1.00f, 1.00f}, false},
        {"bottom-right",        "bottom-right", {0.53f, 0.53f, 1.00f, 1.00f}, false},
        {"bottom right",        "bottom-right", {0.53f, 0.53f, 1.00f, 1.00f}, false},
        {"lower right",         "bottom-right", {0.53f, 0.53f, 1.00f, 1.00f}, false},
        // Half / center spatial anchors
        {"in the center",       "center",       {0.20f, 0.18f, 0.80f, 0.85f}, false},
        {"at the center",       "center",       {0.20f, 0.18f, 0.80f, 0.85f}, false},
        {"in the middle",       "center",       {0.20f, 0.18f, 0.80f, 0.85f}, false},
        {"center:",             "center",       {0.20f, 0.18f, 0.80f, 0.85f}, false},
        {"on the left side",    "left",         {0.00f, 0.00f, 0.46f, 1.00f}, false},
        {"on the far left",     "left",         {0.00f, 0.00f, 0.46f, 1.00f}, false},
        {"to the left",         "left",         {0.00f, 0.00f, 0.46f, 1.00f}, false},
        {"on the left",         "left",         {0.00f, 0.00f, 0.46f, 1.00f}, false},
        {"left side",           "left",         {0.00f, 0.00f, 0.46f, 1.00f}, false},
        {"left half",           "left",         {0.00f, 0.00f, 0.46f, 1.00f}, false},
        {"left:",               "left",         {0.00f, 0.00f, 0.46f, 1.00f}, false},
        {"on the right side",   "right",        {0.54f, 0.00f, 1.00f, 1.00f}, false},
        {"on the far right",    "right",        {0.54f, 0.00f, 1.00f, 1.00f}, false},
        {"to the right",        "right",        {0.54f, 0.00f, 1.00f, 1.00f}, false},
        {"on the right",        "right",        {0.54f, 0.00f, 1.00f, 1.00f}, false},
        {"right side",          "right",        {0.54f, 0.00f, 1.00f, 1.00f}, false},
        {"right half",          "right",        {0.54f, 0.00f, 1.00f, 1.00f}, false},
        {"right:",              "right",        {0.54f, 0.00f, 1.00f, 1.00f}, false},
        {"in the foreground",   "bottom",       {0.00f, 0.54f, 1.00f, 1.00f}, false},
        {"foreground:",         "bottom",       {0.00f, 0.54f, 1.00f, 1.00f}, false},
        {"at the bottom",       "bottom",       {0.00f, 0.54f, 1.00f, 1.00f}, false},
        {"bottom half",         "bottom",       {0.00f, 0.54f, 1.00f, 1.00f}, false},
        {"bottom:",             "bottom",       {0.00f, 0.54f, 1.00f, 1.00f}, false},
        {"at the top",          "top",          {0.00f, 0.00f, 1.00f, 0.46f}, false},
        {"top half",            "top",          {0.00f, 0.00f, 1.00f, 0.46f}, false},
        {"in the sky",          "top",          {0.00f, 0.00f, 1.00f, 0.46f}, false},
        {"top:",                "top",          {0.00f, 0.00f, 1.00f, 0.46f}, false},
    };

    const std::string low = to_lower_ascii(raw_prompt);
    struct AnchorHit {
        size_t start;
        size_t end;
        const AnchorRule* rule;
    };
    std::vector<AnchorHit> hits;
    size_t scan = 0;
    while (scan < low.size()) {
        size_t best_pos           = std::string::npos;
        size_t best_len           = 0;
        const AnchorRule* best_rl = nullptr;
        for (const auto& rule : kRules) {
            const size_t len = std::strlen(rule.phrase);
            size_t p         = low.find(rule.phrase, scan);
            while (p != std::string::npos) {
                const bool left_ok  = (p == 0 || !std::isalnum(static_cast<unsigned char>(low[p - 1])));
                const size_t e      = p + len;
                const bool right_ok = (e >= low.size() || !std::isalnum(static_cast<unsigned char>(low[e])));
                if (left_ok && right_ok) {
                    if (p < best_pos || (p == best_pos && len > best_len)) {
                        best_pos = p;
                        best_len = len;
                        best_rl  = &rule;
                    }
                    break;
                }
                p = low.find(rule.phrase, p + 1);
            }
        }
        if (!best_rl) {
            break;
        }
        hits.push_back({best_pos, best_pos + best_len, best_rl});
        scan = best_pos + best_len;
    }

    size_t fg_count = 0;
    for (const auto& h : hits) {
        if (!h.rule->is_backdrop) {
            ++fg_count;
        }
    }
    if (fg_count < 2) {
        // Fallback: split binary interaction prompts ("A Dragon spitting fire at a goose") into left/right actors
        struct InteractionRule {
            const char* phrase;
            const char* effect_bridge;
        };
        static constexpr InteractionRule kInteractions[] = {
            {"spitting fire at",     "blazing orange fire flames streaming through air"},
            {"breathing fire at",    "blazing orange fire flames streaming through air"},
            {"blasting fire at",     "blazing orange fire flames streaming through air"},
            {"shooting fire at",     "blazing orange fire flames streaming through air"},
            {"breathing flames at",  "blazing orange fire flames streaming through air"},
            {"spitting flames at",   "blazing orange fire flames streaming through air"},
            {"spraying fire at",     "blazing orange fire flames streaming through air"},
            {"hurling fireballs at", "blazing fireballs and sparks streaming through air"},
            {"shooting lasers at",   "glowing energy laser beam streaking through air"},
            {"blasting lightning at","crackling electric lightning arc across air"},
            {"facing off against",   "dramatic tense standoff scene"},
            {"squaring off against", "dramatic tense standoff scene"},
            {"fighting against",     "dynamic action clash across scene"},
            {"battling against",     "dynamic action clash across scene"},
            {"charging at",          "dynamic action confrontation"},
            {"lunging at",           "dynamic action confrontation"},
            {"roaring at",           "dramatic heated confrontation"},
            {"glaring at",           "tense dramatic standoff"},
            {"spitting at",          "dramatic dynamic clash"},
            {"shooting at",          "dynamic projectile action across air"},
            {"aiming at",            "tense confrontation scene"},
            {"attacking",            "dynamic action clash scene"},
            {"fighting",             "dynamic action clash scene"},
            {"battling",             "dynamic action clash scene"},
            {"chasing",              "dynamic high-speed pursuit"},
            {"facing",               "dramatic standoff scene"},
            {"versus",               "dramatic epic confrontation"},
            {"vs.",                  "dramatic epic confrontation"},
            {"vs",                   "dramatic epic confrontation"},
        };
        for (const auto& ir : kInteractions) {
            const size_t plen = std::strlen(ir.phrase);
            size_t p          = low.find(ir.phrase);
            while (p != std::string::npos) {
                const bool l_ok = (p > 0 && std::isspace(static_cast<unsigned char>(low[p - 1])));
                const size_t e  = p + plen;
                const bool r_ok = (e < low.size() && std::isspace(static_cast<unsigned char>(low[e])));
                if (l_ok && r_ok) {
                    std::string left_subj  = clean_spatial_clause(raw_prompt.substr(0, p));
                    std::string right_subj = clean_spatial_clause(raw_prompt.substr(e));
                    std::string scene_tail;
                    split_trailing_backdrop_clause(right_subj, scene_tail);
                    if (left_subj.size() >= 3 && right_subj.size() >= 3 && right_subj.size() <= 90) {
                        NbSpatialRegionSpec left_reg;
                        left_reg.box    = {0.00f, 0.00f, 0.46f, 1.00f};
                        left_reg.label  = "left";
                        left_reg.prompt = left_subj + " facing right";
                        if (std::string(ir.phrase).find("fire") != std::string::npos ||
                            std::string(ir.phrase).find("flame") != std::string::npos) {
                            left_reg.prompt += ", breathing roaring flames";
                        }

                        NbSpatialRegionSpec right_reg;
                        right_reg.box    = {0.54f, 0.00f, 1.00f, 1.00f};
                        right_reg.label  = "right";
                        right_reg.prompt = right_subj + " flapping facing left";

                        out_global_backdrop = ir.effect_bridge;
                        if (!scene_tail.empty()) {
                            out_global_backdrop += ", " + scene_tail;
                        }
                        return {std::move(left_reg), std::move(right_reg)};
                    }
                    break;
                }
                p = low.find(ir.phrase, p + 1);
            }
        }
        return {};
    }

    // Decide prefix style ("on the left, A; on the right, B") vs postfix ("A on the left and B on the right")
    const std::string before_first_raw = trim_ascii(raw_prompt.substr(0, hits[0].start));
    const std::string before_first     = clean_spatial_clause(before_first_raw);
    const bool has_intro_delim         = !before_first_raw.empty() &&
                                         (before_first_raw.back() == ':' || before_first_raw.back() == ';' ||
                                          before_first_raw.back() == '|' || before_first_raw.back() == '-');
    const bool prefix_mode = hits[0].rule->is_backdrop || before_first.empty() || has_intro_delim;

    std::vector<NbSpatialRegionSpec> regions;
    if (prefix_mode) {
        if (!before_first.empty()) {
            out_global_backdrop = before_first;
        }
        for (size_t i = 0; i < hits.size(); ++i) {
            const size_t seg_end = (i + 1 < hits.size()) ? hits[i + 1].start : raw_prompt.size();
            std::string clause   = clean_spatial_clause(raw_prompt.substr(hits[i].end, seg_end - hits[i].end));
            if (hits[i].rule->is_backdrop) {
                if (!clause.empty()) {
                    if (!out_global_backdrop.empty())
                        out_global_backdrop += ", ";
                    out_global_backdrop += clause;
                }
            } else if (!clause.empty()) {
                NbSpatialRegionSpec spec;
                spec.box    = hits[i].rule->box;
                spec.label  = hits[i].rule->label;
                spec.prompt = std::move(clause);
                regions.push_back(std::move(spec));
            }
        }
        // Only peel trailing scene if there wasn't already an explicit background segment at the end
        if (!hits.back().rule->is_backdrop && !regions.empty() && out_global_backdrop.empty()) {
            split_trailing_backdrop_clause(regions.back().prompt, out_global_backdrop);
        }
    } else {
        for (size_t i = 0; i < hits.size(); ++i) {
            if (hits[i].rule->is_backdrop) {
                const size_t seg_end = (i + 1 < hits.size()) ? hits[i + 1].start : raw_prompt.size();
                std::string bg       = clean_spatial_clause(raw_prompt.substr(hits[i].end, seg_end - hits[i].end));
                if (!bg.empty()) {
                    if (!out_global_backdrop.empty())
                        out_global_backdrop += ", ";
                    out_global_backdrop += bg;
                }
                continue;
            }
            const size_t seg_start = (i == 0) ? 0 : hits[i - 1].end;
            std::string clause     = clean_spatial_clause(raw_prompt.substr(seg_start, hits[i].start - seg_start));
            if (!clause.empty()) {
                NbSpatialRegionSpec spec;
                spec.box    = hits[i].rule->box;
                spec.label  = hits[i].rule->label;
                spec.prompt = std::move(clause);
                regions.push_back(std::move(spec));
            }
        }
        if (!hits.back().rule->is_backdrop) {
            std::string tail = clean_spatial_clause(raw_prompt.substr(hits.back().end));
            if (!tail.empty()) {
                if (!out_global_backdrop.empty())
                    out_global_backdrop += ", ";
                out_global_backdrop += tail;
            }
        }
    }

    size_t valid_count = 0;
    for (const auto& r : regions) {
        if (r.prompt.size() >= 2) {
            ++valid_count;
        }
    }
    if (valid_count < 2) {
        out_global_backdrop.clear();
        return {};
    }
    return regions;
}

std::vector<NbSpatialRegionSpec> parse_spatial_regions_json(const json& regions_val,
                                                            std::string& out_backdrop) {
    std::vector<NbSpatialRegionSpec> regions;
    if (!regions_val.is_array()) {
        return regions;
    }
    for (const auto& item : regions_val) {
        if (!item.is_object()) {
            continue;
        }
        std::string rprompt = item.value("prompt", item.value("text", ""));
        rprompt             = clean_spatial_clause(rprompt);
        if (rprompt.empty()) {
            continue;
        }
        std::string label = item.value("position", item.value("region", item.value("label", "")));
        const std::string label_low = to_lower_ascii(trim_ascii(label));
        if (label_low == "bg" || label_low == "background" || label_low == "backdrop") {
            if (!out_backdrop.empty())
                out_backdrop += ", ";
            out_backdrop += rprompt;
            continue;
        }

        NbSpatialRegionSpec spec;
        spec.prompt  = std::move(rprompt);
        spec.label   = label_low;
        spec.weight  = std::clamp(item.value("weight", 1.0f), 0.1f, 4.0f);
        spec.feather = std::clamp(item.value("feather", 0.16f), 0.01f, 0.5f);

        bool has_box = false;
        if (item.contains("box") && item["box"].is_array() && item["box"].size() == 4) {
            bool all_num = true;
            for (size_t k = 0; k < 4; ++k) {
                if (!item["box"][k].is_number()) {
                    all_num = false;
                    break;
                }
                spec.box[k] = std::clamp(item["box"][k].get<float>(), 0.0f, 1.0f);
            }
            if (all_num && spec.box[0] < spec.box[2] && spec.box[1] < spec.box[3]) {
                has_box = true;
            }
        }
        if (!has_box && !label_low.empty()) {
            has_box = resolve_spatial_box_alias(label_low, spec.box);
        }
        if (!has_box) {
            continue;
        }
        if (spec.label.empty()) {
            spec.label = "custom";
        }
        regions.push_back(std::move(spec));
        if (regions.size() >= 16) {
            break;
        }
    }
    return regions;
}

std::string format_spatial_region_markup(const std::vector<NbSpatialRegionSpec>& regions,
                                         const std::string& global_backdrop,
                                         int spatial_steps   = -1,
                                         float spatial_base  = -1.0f) {
    if (regions.empty()) {
        return global_backdrop;
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    for (size_t i = 0; i < regions.size(); ++i) {
        if (i > 0) {
            oss << " ";
        }
        const auto& r = regions[i];
        oss << "<region:" << r.box[0] << "," << r.box[1] << "," << r.box[2] << "," << r.box[3];
        if (std::fabs(r.weight - 1.0f) > 0.01f || std::fabs(r.feather - 0.16f) > 0.01f) {
            oss << ":" << r.weight << ":" << r.feather;
        }
        oss << ">" << r.prompt << "</region>";
    }
    if (spatial_steps > 0) {
        oss << " <spatial_steps:" << spatial_steps << ">";
    }
    if (spatial_base >= 0.0f) {
        oss << " <spatial_base:" << spatial_base << ">";
    }
    const std::string bg = trim_ascii(global_backdrop);
    if (!bg.empty()) {
        oss << " " << bg;
    }
    return oss.str();
}

struct NbDirectorPlan {
    std::string original_prompt;
    std::string enhanced_prompt;
    std::string negative_prompt;
    std::string preset          = "balanced";
    std::string aspect_ratio    = "1:1";
    std::string caption;
    std::string director_source = "heuristic";
    std::string llm_model;
    int width                   = 512;
    int height                  = 512;
    bool is_edit                = false;
    float strength              = 0.62f;
    int64_t director_ms         = 0;
    std::vector<NbSpatialRegionSpec> regions;
};

NbDirectorPlan plan_nb_heuristic(const std::string& raw_prompt,
                                 const std::string& requested_style,
                                 const std::string& requested_aspect,
                                 bool has_prior_canvas,
                                 bool force_edit,
                                 bool force_new) {
    NbDirectorPlan plan;
    plan.original_prompt = raw_prompt;
    const std::string low = to_lower_ascii(raw_prompt);
    plan.preset = normalize_nb_preset_name(requested_style, low);
    resolve_nb_aspect_and_size(requested_aspect, low, plan.preset, plan.width, plan.height, plan.aspect_ratio);
    plan.is_edit = !force_new && (force_edit || (has_prior_canvas && detect_nb_edit_intent(low)));

    std::string quality_suffix;
    if (plan.preset == "pony") {
        quality_suffix = ", crisp anime linework, vibrant cel shading, expressive eyes, clean composition, high detail";
        plan.negative_prompt = "lowres, bad anatomy, bad hands, extra digits, blurry, jpeg artifacts, signature, watermark, ugly";
    } else if (plan.preset == "stylized") {
        quality_suffix = ", dramatic volumetric lighting, sharp digital illustration, rich color harmony, crisp focal detail";
        plan.negative_prompt = "low quality, blurry, flat lighting, muddy colors, deformed anatomy, extra limbs, watermark, text clutter";
    } else {
        quality_suffix = ", natural lighting, crisp focus, high dynamic range, fine texture detail, balanced composition";
        plan.negative_prompt = "low quality, blurry, worst quality, overprocessed, plastic skin, deformed anatomy, extra limbs, watermark";
    }

    plan.enhanced_prompt = raw_prompt;
    if (raw_prompt.size() < 180 && low.find("lighting") == std::string::npos && low.find("masterpiece") == std::string::npos) {
        plan.enhanced_prompt += quality_suffix;
    }
    plan.caption = plan.is_edit
        ? "Edited canvas via Haven NB (" + plan.preset + ", " + plan.aspect_ratio + ")"
        : "Generated via Haven NB (" + plan.preset + ", " + plan.aspect_ratio + ")";
    return plan;
}

std::string nb_json_str(const json& obj, const char* key, const std::string& fallback = "") {
    if (!obj.is_object() || !obj.contains(key) || !obj[key].is_string())
        return fallback;
    return obj[key].get<std::string>();
}

std::vector<std::string> collect_nb_llm_candidates(httplib::Client& cli, const std::string& requested_llm_model) {
    std::vector<std::string> candidates;
    auto push_unique = [&](const std::string& m) {
        if (!m.empty() && std::find(candidates.begin(), candidates.end(), m) == candidates.end())
            candidates.push_back(m);
    };
    const std::string req_low = to_lower_ascii(requested_llm_model);
    if (!requested_llm_model.empty() && req_low != "auto" && req_low != "local") {
        push_unique(requested_llm_model);
        return candidates;
    }
    // Prefer compact non-speech models already warm in Ollama RAM (skip >7 GB models that stall CPU)
    bool saw_heavy_active = false;
    if (auto ps_res = cli.Get("/api/ps"); ps_res && ps_res->status == 200) {
        try {
            json ps_json = json::parse(ps_res->body);
            if (ps_json.contains("models") && ps_json["models"].is_array()) {
                for (const auto& m : ps_json["models"]) {
                    const std::string name    = nb_json_str(m, "name");
                    const uint64_t size_bytes = (m.contains("size") && m["size"].is_number_unsigned())
                                                    ? m["size"].get<uint64_t>()
                                                    : 0ULL;
                    const bool too_heavy      = size_bytes > (7ULL * 1024ULL * 1024ULL * 1024ULL);
                    if (too_heavy) {
                        saw_heavy_active = true;
                    }
                    if (!name.empty() && name.rfind("phonon:", 0) != 0 && !too_heavy) {
                        push_unique(name);
                    }
                }
            }
        } catch (...) {
        }
    }
    const char* env_ptr = std::getenv("SD_NB_LLM_MODEL");
    if (env_ptr && *env_ptr) {
        push_unique(env_ptr);
    }
    // If CPU RAM already holds a heavy (>7 GB) LLM and no compact LLM is warm, avoid stalling generation.
    if (candidates.empty() && saw_heavy_active && (!env_ptr || !*env_ptr)) {
        return candidates;
    }
    push_unique("qwen3.5:2b");
    push_unique("ssfdre38/gemma4-nano:e2b");
    push_unique("gemma4-nano:e2b");
    push_unique("ssfdre38/gemma4.5-turbo:e2b");
    return candidates;
}

bool try_nb_ollama_plan(const std::string& raw_prompt,
                        const std::string& requested_style,
                        const std::string& requested_aspect,
                        const std::string& requested_llm_model,
                        const NbSessionState* prior_session,
                        bool has_prior_canvas,
                        bool force_new,
                        bool allow_spatial,
                        NbDirectorPlan& plan) {
    const std::string llm_url = nb_env_or("SD_NB_LLM_URL", "http://127.0.0.1:11434");
    std::string host;
    int port = 11434;
    if (!parse_http_host_port(llm_url, host, port)) {
        return false;
    }

    httplib::Client cli(host, port);
    cli.set_connection_timeout(1, 0);
    cli.set_read_timeout(8, 0);
    cli.set_write_timeout(2, 0);

    const std::vector<std::string> candidates = collect_nb_llm_candidates(cli, requested_llm_model);
    if (candidates.empty()) {
        return false;
    }

    std::string system_msg =
        "You are Haven NB Prompt Director translating conversational requests into concise Stable Diffusion parameters. "
        "Reply ONLY with valid JSON containing keys: "
        "enhanced_prompt (vivid visual prompt/setting under 35 words keeping every requested subject), "
        "negative_prompt (under 10 words, comma-separated artifacts), "
        "preset (exact single token: balanced, stylized, quality, pony, or fast), "
        "aspect_ratio (one of: 1:1, 16:9, 9:16, 4:3, 3:4, 3:2, 2:3, 21:9), "
        "is_edit (boolean: true ONLY if modifying the previous image), "
        "strength (number 0.45-0.78 when is_edit is true), "
        "regions (array of {position: left|right|top|bottom|center, prompt} ONLY when subjects have distinct screen placements, else []), "
        "caption (short 1-sentence reply).";

    std::ostringstream user_msg;
    user_msg << "User request: " << raw_prompt << "\n";
    if (!requested_style.empty() && to_lower_ascii(requested_style) != "auto")
        user_msg << "Requested style override: " << requested_style << "\n";
    if (!requested_aspect.empty() && to_lower_ascii(requested_aspect) != "auto")
        user_msg << "Requested aspect_ratio override: " << requested_aspect << "\n";
    if (has_prior_canvas && !force_new && prior_session) {
        user_msg << "Previous canvas prompt: " << prior_session->last_prompt << "\n"
                 << "Previous aspect_ratio: " << prior_session->last_aspect << "\n"
                 << "Note: Set is_edit=true if the user wants to modify the previous image, or false for a brand new scene.";
    } else {
        user_msg << "No prior canvas active; is_edit must be false.";
    }

    for (const auto& model_name : candidates) {
        json req_body = {
            {"model", model_name},
            {"stream", false},
            {"think", false},
            {"format", "json"},
            {"keep_alive", "10m"},
            {"options", {{"temperature", 0.3}, {"num_predict", 200}, {"num_ctx", 2048}}},
            {"messages", json::array({
                {{"role", "system"}, {"content", system_msg}},
                {{"role", "user"}, {"content", user_msg.str()}},
            })},
        };
        auto res = cli.Post("/api/chat", req_body.dump(), "application/json");
        if (!res) {
            return false;
        }
        if (res->status == 404) {
            continue;
        }
        if (res->status != 200) {
            return false;
        }
        try {
            json outer = json::parse(res->body);
            std::string content = outer.contains("message") && outer["message"].is_object()
                                      ? outer["message"].value("content", "")
                                      : "";
            if (content.empty())
                continue;
            // Strip optional markdown code fences if a model emits them
            auto fence = content.find("```");
            if (fence != std::string::npos) {
                auto nl = content.find('\n', fence);
                auto end_fence = content.rfind("```");
                if (nl != std::string::npos && end_fence != std::string::npos && end_fence > nl)
                    content = content.substr(nl + 1, end_fence - nl - 1);
            }
            json parsed = json::parse(content);
            if (!parsed.is_object())
                continue;

            const std::string enh = parsed.value("enhanced_prompt", "");
            if (!enh.empty())
                plan.enhanced_prompt = enh;
            const std::string neg = parsed.value("negative_prompt", "");
            if (!neg.empty())
                plan.negative_prompt = neg;
            if (requested_style.empty() || to_lower_ascii(requested_style) == "auto") {
                const std::string p = parsed.value("preset", "");
                if (!p.empty())
                    plan.preset = normalize_nb_preset_name(p, to_lower_ascii(raw_prompt));
            }
            if (requested_aspect.empty() || to_lower_ascii(requested_aspect) == "auto") {
                const std::string ar = parsed.value("aspect_ratio", "");
                if (!ar.empty())
                    resolve_nb_aspect_and_size(ar, to_lower_ascii(raw_prompt), plan.preset, plan.width, plan.height, plan.aspect_ratio);
            } else {
                resolve_nb_aspect_and_size(requested_aspect, to_lower_ascii(raw_prompt), plan.preset, plan.width, plan.height, plan.aspect_ratio);
            }
            if (has_prior_canvas && !force_new && parsed.contains("is_edit") && parsed["is_edit"].is_boolean()) {
                plan.is_edit = parsed["is_edit"].get<bool>();
            }
            if (parsed.contains("strength") && parsed["strength"].is_number()) {
                float s = parsed["strength"].get<float>();
                if (s >= 0.25f && s <= 0.92f)
                    plan.strength = s;
            }
            const std::string cap = parsed.value("caption", "");
            if (!cap.empty())
                plan.caption = cap;
            if (allow_spatial && !plan.is_edit && parsed.contains("regions") && parsed["regions"].is_array() &&
                !has_explicit_spatial_tags(raw_prompt)) {
                std::string bg = plan.enhanced_prompt;
                auto llm_regions = parse_spatial_regions_json(parsed["regions"], bg);
                if (llm_regions.size() >= 2) {
                    plan.regions = std::move(llm_regions);
                    plan.enhanced_prompt = bg;
                }
            }
            plan.director_source = "ollama:" + model_name;
            plan.llm_model       = model_name;
            return true;
        } catch (...) {
            continue;
        }
    }
    return false;
}

std::string build_heuristic_edit_prompt(const std::string& raw_prompt, const NbSessionState* prior_session) {
    if (!prior_session || prior_session->last_prompt.empty()) {
        return raw_prompt;
    }
    const std::string prior_low = to_lower_ascii(prior_session->last_prompt);
    const std::string raw_low   = to_lower_ascii(raw_prompt);
    // Avoid duplicating prior context if user already wrote a standalone full description
    if (raw_prompt.size() > 140 || raw_low.find("instead of") != std::string::npos) {
        return raw_prompt;
    }
    std::string anchor = prior_session->last_prompt;
    const size_t comma_limit = anchor.find(", natural lighting");
    const size_t cut_pos     = std::min<size_t>(comma_limit != std::string::npos ? comma_limit : anchor.size(), 140);
    anchor                   = trim_ascii(anchor.substr(0, cut_pos));
    if (anchor.empty() || anchor == raw_prompt || prior_low == raw_low) {
        return raw_prompt;
    }
    return anchor + ", modified edit: " + raw_prompt;
}

NbDirectorPlan plan_nb_request(const json& body, const NbSessionState* prior_session, bool has_explicit_init) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string raw_prompt = body.value("prompt", "");
    std::string style            = body.value("style", body.value("preset", ""));
    if (style.empty())
        style = body.value("quality", "");
    const std::string aspect     = body.value("aspect_ratio", body.value("aspectRatio", ""));
    const std::string llm_model  = body.value("llm_model", "");
    const bool enhance           = body.value("enhance", true);
    const bool allow_spatial     = body.value("spatial", true);
    const bool force_new         = body.value("new_canvas", false);
    const std::string mode_str   = to_lower_ascii(body.value("mode", ""));
    const bool force_edit        = has_explicit_init || mode_str == "edit";
    const bool has_prior_canvas  = has_explicit_init || (prior_session != nullptr && !prior_session->last_image_b64.empty());

    NbDirectorPlan plan = plan_nb_heuristic(raw_prompt, style, aspect, has_prior_canvas, force_edit, force_new);
    bool used_ollama    = false;
    if (enhance && !raw_prompt.empty() && !has_explicit_spatial_tags(raw_prompt)) {
        used_ollama = try_nb_ollama_plan(raw_prompt, style, aspect, llm_model, prior_session, has_prior_canvas, force_new, allow_spatial, plan);
    }

    if (force_edit && !force_new)
        plan.is_edit = true;
    if (!used_ollama && plan.is_edit && !has_explicit_init && prior_session != nullptr && !force_new) {
        plan.enhanced_prompt = build_heuristic_edit_prompt(raw_prompt, prior_session);
    }

    // Apply explicit JSON regions or deterministic spatial decomposition for non-edit compositions
    const int req_spatial_steps  = body.contains("spatial_steps") && body["spatial_steps"].is_number_integer()
                                       ? body["spatial_steps"].get<int>()
                                       : -1;
    const float req_spatial_base = body.contains("spatial_base") && body["spatial_base"].is_number()
                                       ? body["spatial_base"].get<float>()
                                       : -1.0f;
    if (body.contains("regions") && body["regions"].is_array()) {
        std::string explicit_bg;
        auto req_regions = parse_spatial_regions_json(body["regions"], explicit_bg);
        if (!req_regions.empty()) {
            plan.regions         = std::move(req_regions);
            std::string backdrop = explicit_bg.empty() ? plan.enhanced_prompt : explicit_bg;
            plan.enhanced_prompt = format_spatial_region_markup(plan.regions, backdrop, req_spatial_steps, req_spatial_base);
        }
    } else if (allow_spatial && !plan.is_edit && !has_explicit_spatial_tags(plan.enhanced_prompt)) {
        if (plan.regions.size() >= 2) {
            plan.enhanced_prompt = format_spatial_region_markup(plan.regions, plan.enhanced_prompt, req_spatial_steps, req_spatial_base);
        } else {
            std::string backdrop;
            auto heur_regions = decompose_spatial_prompt_regions(raw_prompt, backdrop);
            if (heur_regions.size() >= 2) {
                plan.regions = std::move(heur_regions);
                plan.enhanced_prompt = format_spatial_region_markup(plan.regions, backdrop, req_spatial_steps, req_spatial_base);
            }
        }
    }
    // Side-by-side horizontal layouts naturally benefit from 3:2 framing when aspect is auto
    if (!plan.is_edit && plan.regions.size() >= 2 && plan.aspect_ratio == "1:1" &&
        (aspect.empty() || to_lower_ascii(aspect) == "auto") &&
        !body.contains("width") && !body.contains("height")) {
        bool has_left  = false;
        bool has_right = false;
        for (const auto& r : plan.regions) {
            if (r.box[2] <= 0.55f)
                has_left = true;
            if (r.box[0] >= 0.45f)
                has_right = true;
        }
        if (has_left && has_right) {
            resolve_nb_aspect_and_size("3:2", "", plan.preset, plan.width, plan.height, plan.aspect_ratio);
        }
    }
    if (body.contains("negative_prompt") && body["negative_prompt"].is_string() && !body["negative_prompt"].get<std::string>().empty())
        plan.negative_prompt = body["negative_prompt"].get<std::string>();
    if (body.contains("strength") && body["strength"].is_number()) {
        float s = body["strength"].get<float>();
        if (s > 0.0f && s <= 1.0f)
            plan.strength = s;
    }
    if (body.contains("width") && body["width"].is_number_integer() && body["width"].get<int>() >= 128)
        plan.width = body["width"].get<int>();
    if (body.contains("height") && body["height"].is_number_integer() && body["height"].get<int>() >= 128)
        plan.height = body["height"].get<int>();
    if (plan.is_edit && !has_explicit_init && prior_session != nullptr && !body.contains("width") && !body.contains("height") &&
        (aspect.empty() || to_lower_ascii(aspect) == "auto")) {
        plan.width        = prior_session->width;
        plan.height       = prior_session->height;
        plan.aspect_ratio = prior_session->last_aspect;
    }
    if (!used_ollama) {
        plan.caption = plan.is_edit
            ? "Edited canvas via Haven NB (" + plan.preset + ", " + plan.aspect_ratio + ")"
            : "Generated via Haven NB (" + plan.preset + ", " + plan.aspect_ratio + ")";
    }
    plan.director_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    return plan;
}

json nb_plan_to_json(const NbDirectorPlan& p) {
    json regions_arr = json::array();
    for (const auto& r : p.regions) {
        regions_arr.push_back({
            {"label", r.label},
            {"box", {r.box[0], r.box[1], r.box[2], r.box[3]}},
            {"prompt", r.prompt},
            {"weight", r.weight},
            {"feather", r.feather},
        });
    }
    return {
        {"original_prompt", p.original_prompt},
        {"enhanced_prompt", p.enhanced_prompt},
        {"negative_prompt", p.negative_prompt},
        {"preset", p.preset},
        {"aspect_ratio", p.aspect_ratio},
        {"width", p.width},
        {"height", p.height},
        {"is_edit", p.is_edit},
        {"strength", p.strength},
        {"caption", p.caption},
        {"director_source", p.director_source},
        {"llm_model", p.llm_model},
        {"director_ms", p.director_ms},
        {"spatial", !p.regions.empty() || has_explicit_spatial_tags(p.enhanced_prompt)},
        {"regions", regions_arr},
    };
}

bool resolve_gallery_file_path(const ServerRuntime& runtime,
                             const std::string& filename,
                             fs::path& out_target,
                             std::string& error_message) {
    if (filename.empty() || filename.find('/') != std::string::npos || filename.find('\\') != std::string::npos ||
        filename.find("..") != std::string::npos || !runtime.models) {
        error_message = "invalid gallery filename";
        return false;
    }
    const fs::path& out_dir = runtime.models->workspace_file_access.output;
    if (out_dir.empty()) {
        error_message = "gallery directory unconfigured";
        return false;
    }
    std::error_code ec;
    const fs::path canon_root = fs::canonical(out_dir, ec);
    if (ec) {
        error_message = "gallery directory unavailable";
        return false;
    }
    const fs::path target = fs::canonical(canon_root / fs::u8path(filename), ec);
    if (ec || !model_path_inside(canon_root, target) || !fs::is_regular_file(target, ec)) {
        error_message = "gallery image not found";
        return false;
    }
    out_target = target;
    return true;
}

bool read_gallery_image_bytes(const ServerRuntime& runtime,
                              const std::string& filename,
                              std::vector<uint8_t>& out_bytes,
                              std::string& error_message) {
    fs::path target;
    if (!resolve_gallery_file_path(runtime, filename, target, error_message)) {
        return false;
    }
    std::ifstream in(target, std::ios::binary | std::ios::ate);
    if (!in) {
        error_message = "failed to open gallery image";
        return false;
    }
    const auto sz = in.tellg();
    if (sz <= 0) {
        error_message = "gallery image is empty";
        return false;
    }
    out_bytes.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char*>(out_bytes.data()), sz);
    return in.good();
}

uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | static_cast<uint16_t>(p[1]));
}

uint32_t read_le24(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16);
}

/**
 * Parses Automatic1111 / stable-diffusion.cpp `parameters` text into structured JSON fields.
 */
json parse_a1111_infotext(const std::string& raw) {
    if (raw.empty()) {
        return json::object();
    }
    json meta = {{"raw", raw}};
    std::string body = raw;
    std::string settings_line;
    const size_t last_nl = raw.rfind('\n');
    const std::string tail = last_nl != std::string::npos ? raw.substr(last_nl + 1) : raw;
    if (tail.find("Steps:") != std::string::npos && (tail.find("CFG scale:") != std::string::npos || tail.find("Seed:") != std::string::npos || tail.find("Steps:") == 0)) {
        body          = last_nl != std::string::npos ? raw.substr(0, last_nl) : "";
        settings_line = tail;
    }
    const size_t neg_pos = body.find("\nNegative prompt:");
    if (neg_pos != std::string::npos) {
        meta["prompt"]          = trim_ascii(body.substr(0, neg_pos));
        meta["negative_prompt"] = trim_ascii(body.substr(neg_pos + 17));
    } else {
        meta["prompt"] = trim_ascii(body);
    }

    if (!settings_line.empty()) {
        std::vector<std::string> tokens;
        std::string cur;
        bool in_quotes = false;
        for (size_t i = 0; i < settings_line.size(); ++i) {
            const char ch = settings_line[i];
            if (ch == '"' && (i == 0 || settings_line[i - 1] != '\\')) {
                in_quotes = !in_quotes;
                cur += ch;
            } else if (ch == ',' && !in_quotes) {
                tokens.push_back(trim_ascii(cur));
                cur.clear();
            } else {
                cur += ch;
            }
        }
        if (!cur.empty()) {
            tokens.push_back(trim_ascii(cur));
        }
        for (const auto& tok : tokens) {
            const size_t colon = tok.find(':');
            if (colon == std::string::npos)
                continue;
            const std::string key = to_lower_ascii(trim_ascii(tok.substr(0, colon)));
            std::string val       = trim_ascii(tok.substr(colon + 1));
            if (val.size() >= 2 && val.front() == '"' && val.back() == '"') {
                try {
                    val = json::parse(val).get<std::string>();
                } catch (...) {
                    val = val.substr(1, val.size() - 2);
                }
            }
            if (key == "steps") {
                try { meta["steps"] = std::stoi(val); } catch (...) {}
            } else if (key == "cfg scale") {
                try { meta["cfg_scale"] = std::stof(val); } catch (...) {}
            } else if (key == "seed") {
                try { meta["seed"] = std::stoll(val); } catch (...) {}
            } else if (key == "sampler") {
                meta["sampler"] = val;
            } else if (key == "schedule type") {
                meta["scheduler"] = val;
            } else if (key == "model") {
                meta["model"] = val;
            }
        }
    }
    return meta;
}

struct ImageQuickInfo {
    int width  = 0;
    int height = 0;
    json meta  = json::object();
};

/**
 * Reads container header chunks (max 64 KB) to extract pixel dimensions and PNG parameters without decoding pixels.
 */
ImageQuickInfo extract_image_quick_info(const fs::path& file_path, const std::string& ext) {
    ImageQuickInfo info;
    std::ifstream in(file_path, std::ios::binary);
    if (!in)
        return info;
    std::vector<uint8_t> buf(65536);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const size_t n = static_cast<size_t>(in.gcount());
    buf.resize(n);

    if (ext == ".png" && n >= 24 && std::memcmp(buf.data(), "\x89PNG\r\n\x1a\n", 8) == 0) {
        size_t pos = 8;
        while (pos + 12 <= n) {
            const uint32_t len = read_be32(buf.data() + pos);
            const uint8_t* typ = buf.data() + pos + 4;
            const size_t data_pos = pos + 8;
            if (std::memcmp(typ, "IHDR", 4) == 0 && len >= 8 && data_pos + 8 <= n) {
                info.width  = static_cast<int>(read_be32(buf.data() + data_pos));
                info.height = static_cast<int>(read_be32(buf.data() + data_pos + 4));
            } else if (std::memcmp(typ, "tEXt", 4) == 0 && data_pos + len <= n) {
                const uint8_t* endp = buf.data() + data_pos + len;
                const uint8_t* nul  = static_cast<const uint8_t*>(std::memchr(buf.data() + data_pos, 0, len));
                if (nul && nul + 1 <= endp) {
                    const std::string kw(reinterpret_cast<const char*>(buf.data() + data_pos),
                                         reinterpret_cast<const char*>(nul));
                    if (to_lower_ascii(kw) == "parameters") {
                        const std::string val(reinterpret_cast<const char*>(nul + 1), reinterpret_cast<const char*>(endp));
                        info.meta = parse_a1111_infotext(val);
                    }
                }
            } else if (std::memcmp(typ, "iTXt", 4) == 0 && data_pos + len <= n) {
                const uint8_t* p    = buf.data() + data_pos;
                const uint8_t* endp = p + len;
                const uint8_t* nul1 = static_cast<const uint8_t*>(std::memchr(p, 0, len));
                if (nul1 && nul1 + 3 <= endp && to_lower_ascii(std::string(reinterpret_cast<const char*>(p), reinterpret_cast<const char*>(nul1))) == "parameters") {
                    if (nul1[1] == 0) {  // uncompressed UTF-8 iTXt
                        const uint8_t* nul2 = static_cast<const uint8_t*>(std::memchr(nul1 + 3, 0, static_cast<size_t>(endp - (nul1 + 3))));
                        const uint8_t* nul3 = nul2 ? static_cast<const uint8_t*>(std::memchr(nul2 + 1, 0, static_cast<size_t>(endp - (nul2 + 1)))) : nullptr;
                        if (nul3 && nul3 + 1 <= endp) {
                            const std::string val(reinterpret_cast<const char*>(nul3 + 1), reinterpret_cast<const char*>(endp));
                            info.meta = parse_a1111_infotext(val);
                        }
                    }
                }
            } else if (std::memcmp(typ, "IDAT", 4) == 0 || std::memcmp(typ, "IEND", 4) == 0) {
                break;
            }
            if (len > n || data_pos + len + 4 > n)
                break;
            pos = data_pos + len + 4;
        }
    } else if ((ext == ".jpg" || ext == ".jpeg") && n >= 4 && buf[0] == 0xFF && buf[1] == 0xD8) {
        size_t pos = 2;
        while (pos + 4 <= n) {
            if (buf[pos] != 0xFF)
                break;
            uint8_t marker = buf[pos + 1];
            while (marker == 0xFF && pos + 2 < n) {
                pos++;
                marker = buf[pos + 1];
            }
            if (marker == 0xD9 || marker == 0xDA)
                break;
            if (marker == 0x00 || (marker >= 0xD0 && marker <= 0xD7)) {
                pos += 2;
                continue;
            }
            if (pos + 4 > n)
                break;
            const uint16_t seg_len = read_be16(buf.data() + pos + 2);
            if (seg_len < 2 || pos + 2 + seg_len > n)
                break;
            if ((marker >= 0xC0 && marker <= 0xC3) && seg_len >= 7) {
                info.height = static_cast<int>(read_be16(buf.data() + pos + 5));
                info.width  = static_cast<int>(read_be16(buf.data() + pos + 7));
                break;
            }
            pos += 2 + seg_len;
        }
    } else if (ext == ".webp" && n >= 30 && std::memcmp(buf.data(), "RIFF", 4) == 0 && std::memcmp(buf.data() + 8, "WEBP", 4) == 0) {
        if (std::memcmp(buf.data() + 12, "VP8X", 4) == 0 && n >= 30) {
            info.width  = static_cast<int>(read_le24(buf.data() + 24) + 1);
            info.height = static_cast<int>(read_le24(buf.data() + 27) + 1);
        } else if (std::memcmp(buf.data() + 12, "VP8 ", 4) == 0 && n >= 30 && buf[23] == 0x9D && buf[24] == 0x01 && buf[25] == 0x2A) {
            info.width  = static_cast<int>((buf[26] | (buf[27] << 8)) & 0x3FFF);
            info.height = static_cast<int>((buf[28] | (buf[29] << 8)) & 0x3FFF);
        } else if (std::memcmp(buf.data() + 12, "VP8L", 4) == 0 && n >= 25 && buf[20] == 0x2F) {
            const uint32_t bits = static_cast<uint32_t>(buf[21]) | (static_cast<uint32_t>(buf[22]) << 8) |
                                  (static_cast<uint32_t>(buf[23]) << 16) | (static_cast<uint32_t>(buf[24]) << 24);
            info.width  = static_cast<int>((bits & 0x3FFF) + 1);
            info.height = static_cast<int>(((bits >> 14) & 0x3FFF) + 1);
        }
    }
    return info;
}

std::string resolve_upscaler_entry(ServerRuntime& runtime,
                                   const std::string& hint,
                                   int& out_scale,
                                   std::string& out_name,
                                   uint64_t& out_size) {
    refresh_upscaler_cache(runtime);
    std::lock_guard<std::mutex> lock(*runtime.upscaler_mutex);
    if (!runtime.upscaler_cache || runtime.upscaler_cache->empty())
        return "";
    std::string h_low = to_lower_ascii(hint);
    if (h_low == "auto" || h_low == "default")
        h_low.clear();

    const UpscalerEntry* chosen   = nullptr;
    int chosen_scale              = 0;
    const UpscalerEntry* fallback = nullptr;
    int fallback_scale            = 0;
    for (const auto& entry : *runtime.upscaler_cache) {
        const int probed_scale = probe_upscaler_scale_cached(entry);
        if (probed_scale <= 0)
            continue;
        if (!fallback) {
            fallback       = &entry;
            fallback_scale = probed_scale;
        }
        const std::string n_low = to_lower_ascii(entry.name);
        const std::string p_low = to_lower_ascii(entry.path);
        if (!h_low.empty()) {
            if (n_low == h_low || p_low == h_low) {
                chosen       = &entry;
                chosen_scale = probed_scale;
                break;
            }
            if ((h_low == "2x" && probed_scale == 2) || (h_low == "4x" && probed_scale == 4 && n_low.find("general-x4") != std::string::npos)) {
                chosen       = &entry;
                chosen_scale = probed_scale;
            } else if (!chosen && (n_low.find(h_low) != std::string::npos || p_low.find(h_low) != std::string::npos)) {
                chosen       = &entry;
                chosen_scale = probed_scale;
            }
        } else {
            // Default automatic priority: fast photoreal general-x4v3 > x2plus > anime_6B
            if (n_low.find("general-x4") != std::string::npos) {
                chosen       = &entry;
                chosen_scale = probed_scale;
            } else if (!chosen && (n_low.find("x2plus") != std::string::npos || n_low.find("anime_6b") != std::string::npos)) {
                chosen       = &entry;
                chosen_scale = probed_scale;
            }
        }
    }
    if (!chosen) {
        chosen       = fallback;
        chosen_scale = fallback_scale;
    }
    if (!chosen)
        return "";
    out_scale = chosen_scale > 0 ? chosen_scale : chosen->scale;
    out_name  = chosen->name;
    out_size  = static_cast<uint64_t>(chosen->file_size);
    return chosen->fullpath;
}

uint32_t png_crc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int k = 0; k < 8; ++k) {
            crc = (crc & 1u) ? (0xEDB88320u ^ (crc >> 1)) : (crc >> 1);
        }
    }
    return ~crc;
}

bool inject_png_parameters_text(std::vector<uint8_t>& png, const std::string& params_text) {
    if (params_text.empty() || png.size() < 33 || std::memcmp(png.data() + 12, "IHDR", 4) != 0)
        return false;
    std::string payload = std::string("parameters") + '\0' + params_text;
    const uint32_t plen = static_cast<uint32_t>(payload.size());
    std::vector<uint8_t> chunk;
    chunk.reserve(12 + plen);
    chunk.push_back(static_cast<uint8_t>((plen >> 24) & 0xFF));
    chunk.push_back(static_cast<uint8_t>((plen >> 16) & 0xFF));
    chunk.push_back(static_cast<uint8_t>((plen >> 8) & 0xFF));
    chunk.push_back(static_cast<uint8_t>(plen & 0xFF));
    chunk.insert(chunk.end(), {'t', 'E', 'X', 't'});
    chunk.insert(chunk.end(), payload.begin(), payload.end());
    const uint32_t crc = png_crc32(chunk.data() + 4, 4 + plen);
    chunk.push_back(static_cast<uint8_t>((crc >> 24) & 0xFF));
    chunk.push_back(static_cast<uint8_t>((crc >> 16) & 0xFF));
    chunk.push_back(static_cast<uint8_t>((crc >> 8) & 0xFF));
    chunk.push_back(static_cast<uint8_t>(crc & 0xFF));
    png.insert(png.begin() + 33, chunk.begin(), chunk.end());
    return true;
}

bool run_haven_upscale_image(ServerRuntime& runtime,
                             SDImage input_image,
                             const std::string& upscaler_hint,
                             int repeats,
                             int tile_size,
                             const std::string& output_format,
                             std::vector<uint8_t>& out_encoded,
                             int& out_w,
                             int& out_h,
                             int& out_scale,
                             std::string& out_upscaler_name,
                             std::string& error_message,
                             const std::string& parameters = "",
                             bool* out_cache_hit           = nullptr) {
    if (!input_image.data) {
        error_message = "invalid input image";
        return false;
    }
    int model_scale = 2;
    uint64_t file_size = 0;
    const std::string model_path = resolve_upscaler_entry(runtime, upscaler_hint, model_scale, out_upscaler_name, file_size);
    if (model_path.empty()) {
        error_message = "no ESRGAN upscaler models found in upscalers directory";
        return false;
    }
    const std::string lower_up = to_lower_ascii(out_upscaler_name);
    const bool is_compact_up   = lower_up.find("general") != std::string::npos || lower_up.find("animevideo") != std::string::npos;
    const int default_tile     = (model_scale <= 2 || is_compact_up) ? 512 : 256;
    const int eff_tile         = tile_size > 0 ? std::max(64, std::min(tile_size, 512)) : default_tile;
    const auto conv_direct_opt     = runtime.ctx_params->diffusion_conv_direct;
    const int conv_direct_state    = conv_direct_opt.has_value() ? (*conv_direct_opt ? 1 : 0) : -1;
    const bool linear_i8           = runtime.ctx_params->linear_type.has_value();
    const char* backend_ptr        = runtime.ctx_params->effective_backend.empty() ? nullptr : runtime.ctx_params->effective_backend.c_str();
    const char* pbackend_ptr       = runtime.ctx_params->effective_params_backend.empty() ? nullptr : runtime.ctx_params->effective_params_backend.c_str();

    sd_result_t* up_res = nullptr;
    {
        auto& cache = get_upscaler_cache();
        std::lock_guard<std::mutex> lock(cache.ctx_mutex);
        const bool cache_hit = cache.upscaler != nullptr &&
                               cache.cached_path == model_path &&
                               cache.cached_tile_size == eff_tile &&
                               cache.cached_conv_direct == conv_direct_state &&
                               cache.cached_linear_i8 == linear_i8 &&
                               cache.cached_size == file_size;
        if (out_cache_hit)
            *out_cache_hit = cache_hit;
        if (!cache_hit) {
            cache.upscaler.reset();
            cache.cached_path.clear();
            cache.cached_name.clear();
            cache.cached_scale = 0;
            UpscalerCtxPtr created(create_sd_upscaler(model_path.c_str(),
                                                      conv_direct_opt,
                                                      runtime.ctx_params->n_threads,
                                                      std::optional<int>(eff_tile),
                                                      backend_ptr,
                                                      pbackend_ptr,
                                                      runtime.ctx_params->linear_type));
            if (!created) {
                error_message = std::string("failed to initialize upscaler: ") + sd_get_last_error();
                return false;
            }
            cache.upscaler           = std::move(created);
            cache.cached_path        = model_path;
            cache.cached_name        = out_upscaler_name;
            cache.cached_tile_size   = eff_tile;
            cache.cached_scale       = model_scale;
            cache.cached_conv_direct = conv_direct_state;
            cache.cached_linear_i8   = linear_i8;
            cache.cached_size        = file_size;
            cache.misses++;
        } else {
            cache.hits++;
        }

        if (!upscale_sd_image(cache.upscaler.get(), input_image, &up_res, std::max(1, std::min(repeats, 2))) || !up_res) {
            error_message = std::string("upscale failed: ") + sd_get_last_error();
            if (up_res)
                sd_result_free(up_res);
            return false;
        }
    }
    SDResultPtr res_guard(up_res);
    SDImageOwner up_img(take_result_image(up_res, 0));
    if (!up_img.get().data) {
        error_message = "upscale produced empty image";
        return false;
    }

    out_w     = static_cast<int>(up_img.get().width);
    out_h     = static_cast<int>(up_img.get().height);
    out_scale = model_scale;
    const EncodedImageFormat fmt = output_format == "jpeg" ? EncodedImageFormat::JPEG
                                 : output_format == "webp" ? EncodedImageFormat::WEBP
                                                           : EncodedImageFormat::PNG;
    const bool is_dgl_meta = parameters.find("sample(") != std::string::npos;
    out_encoded = encode_image_to_vector(fmt, up_img.get().data, out_w, out_h, up_img.get().channel, is_dgl_meta ? parameters : "", 95);
    if (!out_encoded.empty() && !is_dgl_meta && !parameters.empty() && fmt == EncodedImageFormat::PNG) {
        inject_png_parameters_text(out_encoded, parameters);
    }
    if (out_encoded.empty()) {
        error_message = "failed to encode upscaled image";
        return false;
    }
    return true;
}

}  // namespace

void haven_record_job(bool success, int64_t elapsed_ms, const std::string& model_name, int width, int height) {
    auto& s = get_telemetry_state();
    s.jobs_total.fetch_add(1, std::memory_order_relaxed);
    if (success) {
        s.jobs_completed.fetch_add(1, std::memory_order_relaxed);
    } else {
        s.jobs_failed.fetch_add(1, std::memory_order_relaxed);
    }
    if (elapsed_ms >= 0) {
        s.last_job_ms.store(elapsed_ms, std::memory_order_relaxed);
        s.total_job_ms.fetch_add(elapsed_ms, std::memory_order_relaxed);
    }
    std::lock_guard<std::mutex> lock(s.info_mutex);
    if (!model_name.empty()) {
        s.last_job_model = model_name;
    }
    if (width > 0 && height > 0) {
        s.last_job_size = std::to_string(width) + "x" + std::to_string(height);
    }
}

std::string haven_save_gallery_image(const ServerRuntime& runtime, const std::vector<uint8_t>& bytes, const std::string& format) {
    if (bytes.empty() || !runtime.models) {
        return "";
    }
    const fs::path& out_dir = runtime.models->workspace_file_access.output;
    if (out_dir.empty()) {
        return "";
    }
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    if (ec) {
        return "";
    }

    const std::string ext = (format == "jpeg" || format == "jpg") ? "jpg" : (format == "webp" ? "webp" : "png");
    const uint64_t seq    = get_telemetry_state().gallery_seq.fetch_add(1, std::memory_order_relaxed);
    std::ostringstream oss;
    oss << "haven_" << unix_timestamp_now_ms() << "_" << std::setw(4) << std::setfill('0') << (seq % 10000) << "." << ext;
    const std::string filename = oss.str();
    const fs::path full_path   = out_dir / fs::u8path(filename);

    std::ofstream out(full_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return "";
    }
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out.good()) {
        return "";
    }
    return filename;
}

std::string haven_resolve_lora_path(ServerRuntime& runtime, const std::string& hint) {
    if (hint.empty() || !runtime.lora_cache || !runtime.lora_mutex) {
        return "";
    }
    refresh_lora_cache(runtime);

    // Strip directory prefixes if the caller passed a full or partial path
    std::string direct = get_lora_full_path(runtime, hint);
    if (!direct.empty()) {
        return direct;
    }

    const std::string needle_lower = to_lower_ascii(fs::u8path(hint).filename().u8string());
    const std::string stem_lower   = to_lower_ascii(fs::u8path(hint).stem().u8string());
    std::string matched_rel_path;
    std::string partial_rel_path;
    {
        std::lock_guard<std::mutex> lock(*runtime.lora_mutex);
        for (const auto& entry : *runtime.lora_cache) {
            const std::string rel_low  = to_lower_ascii(entry.path);
            const std::string name_low = to_lower_ascii(entry.name);
            const std::string st_low   = to_lower_ascii(fs::u8path(entry.name).stem().u8string());
            if (rel_low == needle_lower || name_low == needle_lower || st_low == stem_lower) {
                matched_rel_path = entry.path;
                break;
            }
            if (partial_rel_path.empty() &&
                (name_low.find(needle_lower) != std::string::npos || st_low.find(stem_lower) != std::string::npos)) {
                partial_rel_path = entry.path;
            }
        }
    }
    const std::string& resolved_key = !matched_rel_path.empty() ? matched_rel_path : partial_rel_path;
    if (resolved_key.empty()) {
        return "";
    }
    return get_lora_full_path(runtime, resolved_key);
}

void haven_normalize_generation_json(json& body) {
    if (!body.is_object()) {
        return;
    }
    if (!body.contains("init_image")) {
        if (body.contains("init_image_b64") && body["init_image_b64"].is_string()) {
            body["init_image"] = body["init_image_b64"];
        } else if (body.contains("image") && body["image"].is_string()) {
            body["init_image"] = body["image"];
        }
    }
    if (!body.contains("strength")) {
        if (body.contains("denoising_strength") && body["denoising_strength"].is_number()) {
            body["strength"] = body["denoising_strength"];
        } else if (body.contains("denoise") && body["denoise"].is_number()) {
            body["strength"] = body["denoise"];
        }
    }
    // Convert shorthand "lora": "name:0.7, other:0.5" string into standard JSON array
    if (body.contains("lora") && body["lora"].is_string()) {
        const std::string raw_spec = body["lora"].get<std::string>();
        const float default_mul    = body.contains("lora_weight") && body["lora_weight"].is_number()
                                         ? body["lora_weight"].get<float>()
                                         : 0.8f;
        json lora_arr              = json::array();
        std::stringstream ss(raw_spec);
        std::string token;
        while (std::getline(ss, token, ',')) {
            auto l = token.find_first_not_of(" \t");
            auto r = token.find_last_not_of(" \t");
            if (l == std::string::npos) {
                continue;
            }
            std::string trimmed = token.substr(l, r - l + 1);
            float mul           = default_mul;
            auto colon          = trimmed.rfind(':');
            if (colon != std::string::npos && colon > 0 && colon + 1 < trimmed.size()) {
                try {
                    mul     = std::stof(trimmed.substr(colon + 1));
                    trimmed = trimmed.substr(0, colon);
                } catch (...) {
                }
            }
            if (!trimmed.empty()) {
                lora_arr.push_back({{"path", trimmed}, {"multiplier", mul}});
            }
        }
        body["lora"] = std::move(lora_arr);
    } else if (body.contains("lora") && body["lora"].is_object()) {
        body["lora"] = json::array({body["lora"]});
    }
    // Normalize spatial regions array or "spatial": true into <region:...> tags before core prompt parsing
    if (body.contains("prompt") && body["prompt"].is_string()) {
        std::string cur_prompt  = body["prompt"].get<std::string>();
        const int sp_steps      = body.contains("spatial_steps") && body["spatial_steps"].is_number_integer()
                                      ? body["spatial_steps"].get<int>()
                                      : -1;
        const float sp_base     = body.contains("spatial_base") && body["spatial_base"].is_number()
                                      ? body["spatial_base"].get<float>()
                                      : -1.0f;
        if (body.contains("regions") && body["regions"].is_array() && !has_explicit_spatial_tags(cur_prompt)) {
            std::string explicit_bg;
            auto parsed_regions = parse_spatial_regions_json(body["regions"], explicit_bg);
            if (!parsed_regions.empty()) {
                std::string backdrop = explicit_bg.empty() ? cur_prompt : (explicit_bg + (cur_prompt.empty() ? "" : ", " + cur_prompt));
                body["prompt"]       = format_spatial_region_markup(parsed_regions, backdrop, sp_steps, sp_base);
            }
        } else if (body.value("spatial", false) && !has_explicit_spatial_tags(cur_prompt)) {
            std::string backdrop;
            auto parsed_regions = decompose_spatial_prompt_regions(cur_prompt, backdrop);
            if (parsed_regions.size() >= 2) {
                body["prompt"] = format_spatial_region_markup(parsed_regions, backdrop, sp_steps, sp_base);
            }
        } else if ((sp_steps > 0 || sp_base >= 0.0f) && has_explicit_spatial_tags(cur_prompt)) {
            if (sp_steps > 0) {
                cur_prompt += " <spatial_steps:" + std::to_string(sp_steps) + ">";
            }
            if (sp_base >= 0.0f) {
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(2) << sp_base;
                cur_prompt += " <spatial_base:" + oss.str() + ">";
            }
            body["prompt"] = std::move(cur_prompt);
        }
    }

    // Strip convenience fields unknown to upstream from_json_str unless standard
    body.erase("init_image_b64");
    body.erase("image");
    body.erase("denoising_strength");
    body.erase("denoise");
    body.erase("lora_weight");
    body.erase("spatial");
    body.erase("regions");
    body.erase("spatial_steps");
    body.erase("spatial_base");
}

bool haven_build_model_selection(ServerRuntime& runtime,
                                 const std::string& target,
                                 SDMode mode,
                                 ServerModelSelection& selection,
                                 std::string& resolved_label,
                                 std::string& error_message) {
    auto& models     = *runtime.models;
    PresetSpec spec  = parse_preset_target(target);
    std::string ckpt_id;
    std::string vae_id;
    std::string recipe_id = spec.recipe_id;

    {
        std::lock_guard<std::mutex> cat_lock(models.catalog_mutex);
        auto recipe_it = models.recipes.find(target);
        if (recipe_it != models.recipes.end()) {
            recipe_id = target;
            if (recipe_it->second.contains("models") && recipe_it->second["models"].is_object()) {
                ckpt_id = recipe_it->second["models"].value("model", "");
                vae_id  = recipe_it->second["models"].value("vae", "");
            }
        }
        if (ckpt_id.empty()) {
            ckpt_id = find_catalog_file(models, "checkpoints", spec.ckpt_hint);
        }
        if (ckpt_id.empty()) {
            error_message = "no matching checkpoint found for target: " + target;
            return false;
        }
        if (recipe_id.empty()) {
            const std::string ckpt_low = to_lower_ascii(ckpt_id);
            if (ckpt_low.find("sdxs") != std::string::npos) {
                recipe_id = "sdxs";
            } else if (ckpt_low.find("xl") != std::string::npos || ckpt_low.find("pony") != std::string::npos || ckpt_low.find("realvis") != std::string::npos) {
                recipe_id = "sdxl-checkpoint";
            } else {
                recipe_id = "sd1-checkpoint";
            }
        }
        if (recipe_id == "sdxl-checkpoint" && vae_id.empty()) {
            vae_id = find_catalog_file(models, "vae", spec.vae_hint.empty() ? "sdxl_vae" : spec.vae_hint);
        }
    }

    json model_body = {
        {"recipe", recipe_id},
        {"models", {{"model", ckpt_id}}},
    };
    if (!vae_id.empty()) {
        model_body["models"]["vae"] = vae_id;
    }

    selection = resolve_model_selection(runtime, model_body, mode);
    apply_tier_defaults_to_params(spec, selection.defaults);
    resolved_label = fs::u8path(ckpt_id).filename().u8string();
    return true;
}

bool haven_switch_model_by_name(ServerRuntime& runtime,
                                const std::string& target,
                                SDMode mode,
                                bool lock_ctx_mutex,
                                std::string& resolved_label,
                                std::string& error_message) {
    if (target.empty() || target == "sd-cpp-local" || target == "@current") {
        resolved_label = current_model_filename(runtime);
        return true;
    }

    ServerModelSelection selection;
    if (!haven_build_model_selection(runtime, target, mode, selection, resolved_label, error_message)) {
        return false;
    }

    auto& models = *runtime.models;
    std::unique_lock<std::mutex> ctx_lock(*runtime.sd_ctx_mutex, std::defer_lock);
    if (lock_ctx_mutex) {
        ctx_lock.lock();
    }

    if (paths_refer_to_same_file(runtime.ctx_params->model_path, selection.context.model_path) &&
        paths_refer_to_same_file(runtime.ctx_params->vae_path, selection.context.vae_path)) {
        std::unique_lock<std::shared_mutex> mod_lock(models.model_mutex);
        *runtime.default_gen_params = selection.defaults;
        return true;
    }

    if (!set_current_model(runtime, std::move(selection), mode, error_message)) {
        return false;
    }
    return true;
}

void register_haven_endpoints(httplib::Server& svr, ServerRuntime& rt) {
    ServerRuntime* runtime = &rt;

    svr.Get("/health", [runtime](const httplib::Request&, httplib::Response& res) {
        auto& s = get_telemetry_state();
        AsyncJobManager& mgr = *runtime->async_job_manager;
        size_t q_depth       = 0;
        bool busy            = false;
        {
            std::lock_guard<std::mutex> lock(mgr.mutex);
            q_depth = count_pending_jobs(mgr);
            busy    = q_depth > 0 || mgr.synchronous_jobs > 0;
        }

        std::string model_name;
        std::string recipe_id;
        uint64_t rev = 0;
        bool configured = false;
        {
            std::shared_lock<std::shared_mutex> lock(runtime->models->model_mutex);
            configured = has_current_model(*runtime);
            model_name = current_model_filename(*runtime);
            rev        = runtime->models->revision;
            if (!runtime->models->current_recipe.is_null()) {
                recipe_id = runtime->models->current_recipe.value("id", "");
            }
        }

        const uint64_t done   = s.jobs_completed.load(std::memory_order_relaxed);
        const uint64_t failed = s.jobs_failed.load(std::memory_order_relaxed);
        const int64_t total_t = s.total_job_ms.load(std::memory_order_relaxed);
        const int64_t uptime  = std::max<int64_t>(0, (unix_timestamp_now_ms() - s.start_ms.load()) / 1000);

        json out = {
            {"ok", true},
            {"status", "sovereign_online"},
            {"engine", "haven-sd-cpp"},
            {"version", version_string()},
            {"arch", "AVX2+FMA+F16C"},
            {"backend", "cpu_avx2"},
            {"threads", resolved_thread_count(*runtime)},
            {"state", configured ? "configured" : "empty"},
            {"model", model_name},
            {"recipe", recipe_id},
            {"revision", rev},
            {"busy", busy},
            {"queue_depth", q_depth},
            {"jobs_completed", done},
            {"jobs_failed", failed},
            {"last_gen_ms", s.last_job_ms.load(std::memory_order_relaxed)},
            {"avg_gen_ms", done + failed > 0 ? total_t / static_cast<int64_t>(done + failed) : 0},
            {"ram_mb", std::round(process_ram_mb() * 10.0) / 10.0},
            {"uptime_sec", uptime},
        };
        res.status = 200;
        res.set_content(out.dump(), "application/json; charset=utf-8");
    });

    svr.Get("/api/telemetry", [runtime](const httplib::Request&, httplib::Response& res) {
        auto& s = get_telemetry_state();
        AsyncJobManager& mgr = *runtime->async_job_manager;
        size_t q_depth       = 0;
        bool busy            = false;
        {
            std::lock_guard<std::mutex> lock(mgr.mutex);
            q_depth = count_pending_jobs(mgr);
            busy    = q_depth > 0 || mgr.synchronous_jobs > 0;
        }

        json checkpoints = json::array();
        json vaes        = json::array();
        json recipes     = json::array();
        json loras       = json::array();
        {
            std::lock_guard<std::mutex> cat_lock(runtime->models->catalog_mutex);
            for (const auto& entry : runtime->models->files) {
                if (entry.second.category == "checkpoints" || entry.second.category == "diffusion_models") {
                    checkpoints.push_back({{"id", entry.first}, {"name", entry.second.name}, {"category", entry.second.category}});
                } else if (entry.second.category == "vae") {
                    vaes.push_back({{"id", entry.first}, {"name", entry.second.name}});
                }
            }
            for (const auto& entry : runtime->models->recipes) {
                recipes.push_back(entry.first);
            }
        }
        refresh_lora_cache(*runtime);
        if (runtime->lora_cache && runtime->lora_mutex) {
            std::lock_guard<std::mutex> llock(*runtime->lora_mutex);
            for (const auto& entry : *runtime->lora_cache) {
                loras.push_back({{"id", entry.path}, {"name", entry.name}});
            }
        }
        refresh_upscaler_cache(*runtime);
        json upscalers = json::array();
        if (runtime->upscaler_cache && runtime->upscaler_mutex) {
            std::lock_guard<std::mutex> ulock(*runtime->upscaler_mutex);
            for (const auto& entry : *runtime->upscaler_cache) {
                const int pscale = probe_upscaler_scale_cached(entry);
                if (pscale > 0) {
                    upscalers.push_back({{"id", entry.name}, {"path", entry.path}, {"scale", pscale}, {"size_bytes", entry.file_size}});
                }
            }
        }
        json upscaler_cache_telemetry = json::object();
        {
            auto& cache = get_upscaler_cache();
            std::unique_lock<std::mutex> clock(cache.ctx_mutex, std::try_to_lock);
            if (clock.owns_lock()) {
                upscaler_cache_telemetry = {
                    {"loaded", cache.upscaler != nullptr},
                    {"upscaler", cache.cached_name},
                    {"tile_size", cache.cached_tile_size},
                    {"scale", cache.cached_scale},
                    {"hits", cache.hits},
                    {"misses", cache.misses},
                };
            } else {
                upscaler_cache_telemetry = {{"busy", true}};
            }
        }

        std::string model_name;
        std::string recipe_id;
        std::string last_model;
        std::string last_size;
        {
            std::shared_lock<std::shared_mutex> lock(runtime->models->model_mutex);
            model_name = current_model_filename(*runtime);
            if (!runtime->models->current_recipe.is_null()) {
                recipe_id = runtime->models->current_recipe.value("id", "");
            }
        }
        {
            std::lock_guard<std::mutex> lock(s.info_mutex);
            last_model = s.last_job_model;
            last_size  = s.last_job_size;
        }

        const uint64_t done   = s.jobs_completed.load(std::memory_order_relaxed);
        const uint64_t failed = s.jobs_failed.load(std::memory_order_relaxed);
        const int64_t total_t = s.total_job_ms.load(std::memory_order_relaxed);

        json out = {
            {"ok", true},
            {"status", "sovereign_online"},
            {"engine", "haven-sd-cpp"},
            {"cpu_arch", "AVX2+FMA+F16C"},
            {"threads", resolved_thread_count(*runtime)},
            {"ram_mb", std::round(process_ram_mb() * 10.0) / 10.0},
            {"uptime_sec", std::max<int64_t>(0, (unix_timestamp_now_ms() - s.start_ms.load()) / 1000)},
            {"active_model", model_name},
            {"active_recipe", recipe_id},
            {"vae_path", fs::u8path(runtime->ctx_params->vae_path).filename().u8string()},
            {"busy", busy},
            {"queue_depth", q_depth},
            {"jobs_completed", done},
            {"jobs_failed", failed},
            {"last_job_ms", s.last_job_ms.load(std::memory_order_relaxed)},
            {"avg_gen_ms", done + failed > 0 ? total_t / static_cast<int64_t>(done + failed) : 0},
            {"last_job_model", last_model},
            {"last_job_size", last_size},
            {"defaults", {
                {"width", runtime->default_gen_params->width.value_or(512)},
                {"height", runtime->default_gen_params->height.value_or(512)},
                {"steps", runtime->default_gen_params->sample_params.sample_steps.value_or(4)},
                {"cfg_scale", runtime->default_gen_params->sample_params.guidance.txt_cfg.value_or(1.0f)},
                {"sampling_method", runtime->default_gen_params->sample_params.sample_method.value_or("euler")},
                {"scheduler", runtime->default_gen_params->sample_params.scheduler.value_or("sgm_uniform")},
            }},
            {"presets", build_haven_presets_json()},
            {"checkpoints", checkpoints},
            {"vaes", vaes},
            {"loras", loras},
            {"upscalers", upscalers},
            {"upscaler_cache", upscaler_cache_telemetry},
            {"recipes", recipes},
            {"nb", {
                {"enabled", true},
                {"llm_url", nb_env_or("SD_NB_LLM_URL", "http://127.0.0.1:11434")},
                {"llm_model", nb_env_or("SD_NB_LLM_MODEL", "ssfdre38/gemma4-nano:e2b")},
                {"endpoints", {"/v1/nb/plan", "/v1/nb/generate", "/v1/nb/edit", "/v1/nb/session/reset", "/v1beta/models/nano-banana-local:generateContent", "/api/upscale"}},
            }},
        };
        res.status = 200;
        res.set_content(out.dump(), "application/json; charset=utf-8");
    });

    auto list_models_handler = [runtime](const httplib::Request&, httplib::Response& res) {
        std::string active;
        {
            std::shared_lock<std::shared_mutex> lock(runtime->models->model_mutex);
            active = current_model_filename(*runtime);
        }
        json ckpts = json::array();
        {
            std::lock_guard<std::mutex> cat_lock(runtime->models->catalog_mutex);
            for (const auto& entry : runtime->models->files) {
                if (entry.second.category == "checkpoints" || entry.second.category == "diffusion_models") {
                    ckpts.push_back({{"id", entry.first}, {"name", entry.second.name}, {"active", entry.second.name == active}});
                }
            }
        }
        json lora_list = json::array();
        refresh_lora_cache(*runtime);
        if (runtime->lora_cache && runtime->lora_mutex) {
            std::lock_guard<std::mutex> llock(*runtime->lora_mutex);
            for (const auto& entry : *runtime->lora_cache) {
                lora_list.push_back({{"id", entry.path}, {"name", entry.name}});
            }
        }
        res.status = 200;
        res.set_content(json({{"ok", true}, {"active_model", active}, {"presets", build_haven_presets_json()}, {"models", ckpts}, {"loras", lora_list}}).dump(),
                        "application/json; charset=utf-8");
    };
    svr.Get("/api/models", list_models_handler);
    svr.Get("/v1/models/directory", list_models_handler);

    auto load_model_handler = [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            if (req.body.empty()) {
                res.status = 400;
                res.set_content(R"({"ok":false,"error":"empty request body"})", "application/json");
                return;
            }
            const json body    = json::parse(req.body);
            const auto t_start = std::chrono::steady_clock::now();

            std::string target = body.value("preset", "");
            if (target.empty())
                target = body.value("model", "");
            if (target.empty())
                target = body.value("recipe", "");
            if (target.empty()) {
                res.status = 400;
                res.set_content(R"({"ok":false,"error":"missing 'preset', 'model', or 'recipe'"})", "application/json");
                return;
            }

            std::string resolved_label;
            std::string error_message;
            bool ok = false;
            if (body.contains("models") && body["models"].is_object() && body.contains("recipe")) {
                ServerModelSelection selection = resolve_model_selection(*runtime, body, IMG_GEN);
                std::lock_guard<std::mutex> lock(*runtime->sd_ctx_mutex);
                ok = set_current_model(*runtime, std::move(selection), IMG_GEN, error_message);
                resolved_label = current_model_filename(*runtime);
            } else {
                ok = haven_switch_model_by_name(*runtime, target, IMG_GEN, true, resolved_label, error_message);
            }

            if (!ok) {
                res.status = 400;
                res.set_content(json({{"ok", false}, {"error", error_message}}).dump(), "application/json");
                return;
            }

            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_start).count();
            res.status            = 200;
            res.set_content(json({{"ok", true}, {"model", resolved_label}, {"elapsed_ms", elapsed_ms}}).dump(),
                            "application/json; charset=utf-8");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    };
    svr.Post("/v1/models/load", load_model_handler);
    svr.Post("/api/models/load", load_model_handler);

    svr.Get("/api/gallery", [runtime](const httplib::Request& req, httplib::Response& res) {
        size_t limit = 48;
        if (req.has_param("limit")) {
            try {
                int v = std::stoi(req.get_param_value("limit"));
                limit = static_cast<size_t>(std::max(1, std::min(v, 200)));
            } catch (...) {
            }
        }
        const std::string query_low = req.has_param("q") ? to_lower_ascii(trim_ascii(req.get_param_value("q"))) : "";
        json items                  = json::array();
        const fs::path& out_dir     = runtime->models->workspace_file_access.output;
        std::error_code ec;
        if (!out_dir.empty() && fs::exists(out_dir, ec)) {
            struct FileItem {
                fs::path fullpath;
                std::string name;
                std::string ext;
                uintmax_t size;
                int64_t mtime;
            };
            std::vector<FileItem> found;
            for (const auto& entry : fs::directory_iterator(out_dir, ec)) {
                if (!entry.is_regular_file(ec))
                    continue;
                const std::string ext = to_lower_ascii(entry.path().extension().u8string());
                if (ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".webp")
                    continue;
                auto ftime = entry.last_write_time(ec);
                int64_t ts = std::chrono::duration_cast<std::chrono::milliseconds>(ftime.time_since_epoch()).count();
                found.push_back({entry.path(), entry.path().filename().u8string(), ext, entry.file_size(ec), ts});
            }
            std::sort(found.begin(), found.end(), [](const FileItem& a, const FileItem& b) { return a.mtime > b.mtime; });
            for (const auto& f : found) {
                if (items.size() >= limit)
                    break;
                const ImageQuickInfo qinfo = extract_image_quick_info(f.fullpath, f.ext);
                if (!query_low.empty()) {
                    const std::string name_low   = to_lower_ascii(f.name);
                    const std::string prompt_low = to_lower_ascii(qinfo.meta.value("prompt", ""));
                    if (name_low.find(query_low) == std::string::npos && prompt_low.find(query_low) == std::string::npos) {
                        continue;
                    }
                }
                json row = {
                    {"name", f.name},
                    {"ext", f.ext.empty() ? "" : f.ext.substr(1)},
                    {"size_bytes", f.size},
                    {"mtime_ms", f.mtime},
                    {"url", "/sdcpp/v1/view?root=output&path=" + f.name},
                };
                if (qinfo.width > 0 && qinfo.height > 0) {
                    row["width"]  = qinfo.width;
                    row["height"] = qinfo.height;
                }
                if (!qinfo.meta.empty()) {
                    row["meta"] = qinfo.meta;
                }
                items.push_back(std::move(row));
            }
        }
        res.status = 200;
        res.set_content(json({{"ok", true}, {"count", items.size()}, {"images", items}}).dump(), "application/json; charset=utf-8");
    });

    auto handle_gallery_delete = [runtime](const httplib::Request& req, httplib::Response& res) {
        std::string filename = req.has_param("name") ? req.get_param_value("name") : "";
        if (filename.empty() && !req.body.empty()) {
            try {
                const json body = json::parse(req.body);
                filename        = nb_json_str(body, "name");
                if (filename.empty())
                    filename = nb_json_str(body, "gallery_file");
            } catch (...) {
            }
        }
        fs::path target;
        std::string err;
        if (!resolve_gallery_file_path(*runtime, filename, target, err)) {
            const bool bad_name = err.find("invalid") != std::string::npos;
            res.status          = bad_name ? 400 : 404;
            res.set_content(json({{"ok", false}, {"error", err}}).dump(), "application/json");
            return;
        }
        const std::string ext = to_lower_ascii(target.extension().u8string());
        if (ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".webp") {
            res.status = 400;
            res.set_content(R"({"ok":false,"error":"only gallery image files may be deleted"})", "application/json");
            return;
        }
        std::error_code ec;
        if (!fs::remove(target, ec) || ec) {
            res.status = 500;
            res.set_content(json({{"ok", false}, {"error", ec ? ec.message() : "failed to delete file"}}).dump(), "application/json");
            return;
        }
        res.status = 200;
        res.set_content(json({{"ok", true}, {"deleted", filename}}).dump(), "application/json; charset=utf-8");
    };
    svr.Post("/api/gallery/delete", handle_gallery_delete);
    svr.Delete("/api/gallery", handle_gallery_delete);

    svr.Get(R"(/sdcpp/v1/jobs/([A-Za-z0-9_\-]+)/events)", [runtime](const httplib::Request& req, httplib::Response& res) {
        const std::string job_id = req.matches[1];
        res.set_header("Cache-Control", "no-store");
        res.set_content_provider("text/event-stream", [runtime, job_id](size_t, httplib::DataSink& sink) {
            AsyncJobManager& manager = *runtime->async_job_manager;
            while (sink.is_writable()) {
                json snapshot;
                bool done = false;
                {
                    std::lock_guard<std::mutex> lock(manager.mutex);
                    auto it = manager.jobs.find(job_id);
                    if (it == manager.jobs.end()) {
                        const std::string err = "event: error\ndata: {\"error\":\"job not found\"}\n\n";
                        sink.write(err.data(), err.size());
                        sink.done();
                        return true;
                    }
                    const auto& job = *it->second;
                    done            = job.status == AsyncJobStatus::Completed ||
                                      job.status == AsyncJobStatus::Failed ||
                                      job.status == AsyncJobStatus::Cancelled;
                    if (done) {
                        snapshot = make_async_job_json(manager, job);
                    } else {
                        std::lock_guard<std::mutex> plock(job.progress_mutex);
                        const auto now_tp = std::chrono::steady_clock::now();
                        snapshot          = {
                            {"id", job.id},
                            {"status", async_job_status_name(job.status)},
                            {"progress", {
                                {"stage", job.progress.stage},
                                {"detail", job.progress.detail},
                                {"completed", job.progress.total > 0 ? json(job.progress.completed) : json(nullptr)},
                                {"total", job.progress.total > 0 ? json(job.progress.total) : json(nullptr)},
                                {"unit", job.progress.unit},
                                {"elapsed_ms", job.started_at == 0 ? 0 : std::max<int64_t>(0, unix_timestamp_now_ms() - job.started_at)},
                                {"stage_elapsed_ms", std::chrono::duration_cast<std::chrono::milliseconds>(now_tp - job.progress.stage_started).count()},
                            }},
                        };
                    }
                }
                const std::string payload = std::string(done ? "event: complete\n" : "event: progress\n") +
                                            "data: " + snapshot.dump() + "\n\n";
                if (!sink.write(payload.data(), payload.size())) {
                    return false;
                }
                if (done) {
                    sink.done();
                    return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
            return true;
        });
    });

    svr.Post("/v1/nb/plan", [](const httplib::Request& req, httplib::Response& res) {
        try {
            if (req.body.empty()) {
                res.status = 400;
                res.set_content(R"({"ok":false,"error":"empty request body"})", "application/json");
                return;
            }
            const json body               = json::parse(req.body);
            const std::string session_id  = body.value("session_id", "");
            NbSessionState prior;
            const bool has_session        = nb_get_session(session_id, prior);
            const bool has_explicit_init  = (body.contains("init_image") && body["init_image"].is_string() && !body["init_image"].get<std::string>().empty()) ||
                                            (body.contains("image") && body["image"].is_string() && !body["image"].get<std::string>().empty()) ||
                                            (body.contains("gallery_file") && body["gallery_file"].is_string() && !body["gallery_file"].get<std::string>().empty());
            const NbDirectorPlan plan     = plan_nb_request(body, has_session ? &prior : nullptr, has_explicit_init);
            res.status = 200;
            res.set_content(json({{"ok", true}, {"plan", nb_plan_to_json(plan)}, {"has_session", has_session}}).dump(),
                            "application/json; charset=utf-8");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post("/v1/nb/session/reset", [](const httplib::Request& req, httplib::Response& res) {
        try {
            const json body              = req.body.empty() ? json::object() : json::parse(req.body);
            const std::string session_id = body.value("session_id", "default");
            const bool cleared           = nb_erase_session(session_id);
            res.status = 200;
            res.set_content(json({{"ok", true}, {"session_id", session_id}, {"cleared", cleared}}).dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post("/v1/nb/llm/chat/completions", [](const httplib::Request& req, httplib::Response& res) {
        try {
            if (req.body.empty()) {
                res.status = 400;
                res.set_content(R"({"error":{"message":"empty request body"}})", "application/json");
                return;
            }
            const json body = json::parse(req.body);
            if (!body.contains("messages") || !body["messages"].is_array()) {
                res.status = 400;
                res.set_content(R"({"error":{"message":"missing messages array"}})", "application/json");
                return;
            }
            const std::string llm_url = nb_env_or("SD_NB_LLM_URL", "http://127.0.0.1:11434");
            std::string host;
            int port = 11434;
            if (!parse_http_host_port(llm_url, host, port)) {
                res.status = 502;
                res.set_content(R"({"error":{"message":"invalid local LLM URL"}})", "application/json");
                return;
            }
            httplib::Client cli(host, port);
            cli.set_connection_timeout(1, 0);
            cli.set_read_timeout(45, 0);
            cli.set_write_timeout(2, 0);

            const std::string req_model = body.value("model", "auto");
            const std::vector<std::string> candidates = collect_nb_llm_candidates(cli, req_model);
            for (const auto& model_name : candidates) {
                json chat_req = {
                    {"model", model_name},
                    {"stream", false},
                    {"think", false},
                    {"keep_alive", "10m"},
                    {"options", {{"temperature", body.value("temperature", 0.4)}, {"num_predict", body.value("max_tokens", 280)}, {"num_ctx", 2048}}},
                    {"messages", body["messages"]},
                };
                auto llm_res = cli.Post("/api/chat", chat_req.dump(), "application/json");
                if (!llm_res) {
                    res.status = 504;
                    res.set_content(R"({"error":{"message":"Local Ollama timed out or is offline."}})", "application/json");
                    return;
                }
                if (llm_res->status == 404)
                    continue;
                if (llm_res->status != 200) {
                    res.status = 502;
                    res.set_content(json({{"error", {{"message", "Local Ollama returned HTTP " + std::to_string(llm_res->status)}}}}).dump(), "application/json");
                    return;
                }
                const json parsed = json::parse(llm_res->body);
                std::string content = parsed.contains("message") && parsed["message"].is_object()
                                          ? parsed["message"].value("content", "")
                                          : "";
                res.status = 200;
                res.set_content(json({
                    {"id", "haven-nb-llm"},
                    {"object", "chat.completion"},
                    {"model", model_name},
                    {"choices", json::array({
                        {
                            {"index", 0},
                            {"message", {{"role", "assistant"}, {"content", content}}},
                            {"finish_reason", "stop"},
                        }
                    })},
                }).dump(), "application/json; charset=utf-8");
                return;
            }
            res.status = 404;
            res.set_content(R"({"error":{"message":"No usable local Ollama model found."}})", "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
        }
    });

    auto handle_nb_request = [runtime](const json& raw_body, bool force_edit_route, bool gemini_envelope, httplib::Response& res) {
        try {
            json body = raw_body;
            std::string prompt = body.value("prompt", "");
            std::string explicit_init = body.value("init_image", body.value("init_image_b64", body.value("image", "")));
            std::string gallery_file  = body.value("gallery_file", "");

            if (gemini_envelope) {
                std::ostringstream text_acc;
                if (body.contains("systemInstruction") && body["systemInstruction"].is_object() &&
                    body["systemInstruction"].contains("parts") && body["systemInstruction"]["parts"].is_array()) {
                    for (const auto& p : body["systemInstruction"]["parts"]) {
                        if (p.is_object() && p.contains("text") && p["text"].is_string()) {
                            text_acc << p["text"].get<std::string>() << " ";
                        }
                    }
                }
                if (body.contains("contents") && body["contents"].is_array()) {
                    for (const auto& msg : body["contents"]) {
                        if (!msg.is_object() || !msg.contains("parts") || !msg["parts"].is_array())
                            continue;
                        for (const auto& part : msg["parts"]) {
                            if (!part.is_object())
                                continue;
                            if (part.contains("text") && part["text"].is_string()) {
                                if (text_acc.tellp() > 0)
                                    text_acc << " ";
                                text_acc << part["text"].get<std::string>();
                            }
                            if (part.contains("inlineData") && part["inlineData"].is_object()) {
                                const auto& inl = part["inlineData"];
                                const std::string b64 = inl.value("data", "");
                                if (!b64.empty())
                                    explicit_init = b64;
                            } else if (part.contains("inline_data") && part["inline_data"].is_object()) {
                                const auto& inl = part["inline_data"];
                                const std::string b64 = inl.value("data", "");
                                if (!b64.empty())
                                    explicit_init = b64;
                            }
                        }
                    }
                }
                if (prompt.empty())
                    prompt = text_acc.str();
                body["prompt"] = prompt;
                if (body.contains("generationConfig") && body["generationConfig"].is_object()) {
                    const auto& gc = body["generationConfig"];
                    if (gc.contains("imageConfig") && gc["imageConfig"].is_object()) {
                        const auto& ic = gc["imageConfig"];
                        if (ic.contains("aspectRatio") && ic["aspectRatio"].is_string())
                            body["aspect_ratio"] = ic["aspectRatio"];
                        if (ic.contains("imageSize") && ic["imageSize"].is_string()) {
                            const std::string sz = to_lower_ascii(ic["imageSize"].get<std::string>());
                            if (sz == "2k" || sz == "4k")
                                body["upscale"] = true;
                        }
                    }
                }
            }

            if (prompt.empty()) {
                res.status = 400;
                res.set_content(R"({"ok":false,"error":"prompt is required"})", "application/json");
                return;
            }
            if (force_edit_route)
                body["mode"] = "edit";

            if (explicit_init.empty() && !gallery_file.empty()) {
                std::vector<uint8_t> gal_bytes;
                std::string gal_err;
                if (!read_gallery_image_bytes(*runtime, gallery_file, gal_bytes, gal_err)) {
                    res.status = 400;
                    res.set_content(json({{"ok", false}, {"error", gal_err}}).dump(), "application/json");
                    return;
                }
                explicit_init = base64_encode(gal_bytes);
            }

            const std::string session_id = body.value("session_id", "");
            NbSessionState prior;
            const bool has_session       = nb_get_session(session_id, prior);
            const bool force_new         = body.value("new_canvas", false);
            const bool has_explicit_init = !explicit_init.empty();
            const NbDirectorPlan plan    = plan_nb_request(body, has_session ? &prior : nullptr, has_explicit_init);

            std::string active_init = explicit_init;
            if (active_init.empty() && plan.is_edit && !force_new && has_session) {
                active_init = prior.last_image_b64;
            }

            const std::string output_format = normalize_output_format(body.value("output_format", "png"));
            const int output_compression    = body.value("output_compression", 100);
            const bool do_upscale           = body.value("upscale", false);
            const std::string upscaler_hint = body.value("upscaler", "");
            const int upscale_repeats       = body.value("upscale_repeats", 1);
            const bool is_async             = !gemini_envelope && body.value("async", false);

            json gen_json = json::object();
            gen_json["prompt"]          = plan.enhanced_prompt;
            gen_json["negative_prompt"] = plan.negative_prompt;
            gen_json["width"]           = plan.width;
            gen_json["height"]          = plan.height;
            if (!active_init.empty()) {
                gen_json["init_image"] = active_init;
                gen_json["strength"]   = plan.strength;
            }
            if (body.contains("seed"))
                gen_json["seed"] = body["seed"];
            if (body.contains("lora"))
                gen_json["lora"] = body["lora"];
            if (body.contains("lora_weight"))
                gen_json["lora_weight"] = body["lora_weight"];
            if (body.contains("vae_tiling"))
                gen_json["vae_tiling"] = body["vae_tiling"];
            haven_normalize_generation_json(gen_json);

            auto apply_gen_overrides = [&](ImgGenJobRequest& req_out) {
                if (body.contains("steps") && body["steps"].is_number_integer())
                    req_out.gen_params.sample_params.sample_steps = body["steps"].get<int>();
                if (body.contains("cfg_scale") && body["cfg_scale"].is_number())
                    req_out.gen_params.sample_params.guidance.txt_cfg = body["cfg_scale"].get<float>();
                if (body.contains("sampling_method") && body["sampling_method"].is_string())
                    req_out.gen_params.sample_params.sample_method = body["sampling_method"].get<std::string>();
                if (body.contains("scheduler") && body["scheduler"].is_string())
                    req_out.gen_params.sample_params.scheduler = body["scheduler"].get<std::string>();
                if (plan.width > 1024 || plan.height > 1024)
                    req_out.gen_params.vae_tiling_params.enabled = true;
            };

            if (is_async) {
                auto selection = std::make_unique<ServerModelSelection>();
                std::string resolved_label;
                std::string sel_err;
                if (!haven_build_model_selection(*runtime, plan.preset, IMG_GEN, *selection, resolved_label, sel_err)) {
                    res.status = 400;
                    res.set_content(json({{"ok", false}, {"error", sel_err}}).dump(), "application/json");
                    return;
                }

                auto job             = std::make_shared<AsyncGenerationJob>();
                job->kind            = AsyncJobKind::ImgGen;
                job->img_gen.gen_params = selection->defaults;
                std::string err_msg;
                if (!assign_output_options(job->img_gen, output_format, output_compression, true, err_msg) ||
                    !job->img_gen.gen_params.from_json_str(gen_json.dump(), [&](const std::string& hint) {
                        return haven_resolve_lora_path(*runtime, hint);
                    })) {
                    res.status = 400;
                    res.set_content(json({{"ok", false}, {"error", err_msg.empty() ? "invalid generation parameters" : err_msg}}).dump(), "application/json");
                    return;
                }
                apply_gen_overrides(job->img_gen);
                if (!job->img_gen.gen_params.resolve_and_validate(IMG_GEN, "", runtime->ctx_params->hires_upscalers_dir, true) ||
                    !validate_server_img_gen_request(*runtime, job->img_gen, err_msg)) {
                    res.status = 400;
                    res.set_content(json({{"ok", false}, {"error", err_msg.empty() ? "invalid generation parameters" : err_msg}}).dump(), "application/json");
                    return;
                }
                job->model = std::move(selection);

                AsyncJobManager& mgr = *runtime->async_job_manager;
                {
                    std::lock_guard<std::mutex> lock(mgr.mutex);
                    purge_expired_jobs(mgr);
                    if (count_pending_jobs(mgr) >= mgr.max_pending_jobs) {
                        res.status = 429;
                        res.set_content(R"({"ok":false,"error":"job queue is full"})", "application/json");
                        return;
                    }
                    job->id           = make_async_job_id(mgr);
                    mgr.jobs[job->id] = job;
                    mgr.queue.push_back(job->id);
                }
                mgr.cv.notify_one();

                res.status = 202;
                res.set_content(json({
                    {"ok", true},
                    {"id", job->id},
                    {"status", "queued"},
                    {"poll_url", "/sdcpp/v1/jobs/" + job->id},
                    {"events_url", "/sdcpp/v1/jobs/" + job->id + "/events"},
                    {"session_id", session_id},
                    {"model", resolved_label},
                    {"plan", nb_plan_to_json(plan)},
                }).dump(), "application/json; charset=utf-8");
                return;
            }

            auto run_single_nb_pass = [&](const std::string& preset_target,
                                          const json& pass_json,
                                          bool allow_overrides,
                                          ImgGenJobRequest& req_out,
                                          SDImageVec& pass_results,
                                          std::string& pass_model_name,
                                          int& out_http_status,
                                          std::string& pass_err) -> bool {
                if (!haven_switch_model_by_name(*runtime, preset_target, IMG_GEN, false, pass_model_name, pass_err)) {
                    out_http_status = 400;
                    return false;
                }
                if (!has_current_model(*runtime) || !runtime_supports_generation_mode(*runtime, IMG_GEN)) {
                    out_http_status = 503;
                    pass_err        = "No image generation model is loaded";
                    return false;
                }
                req_out.gen_params = *runtime->default_gen_params;
                if (!assign_output_options(req_out, output_format, output_compression, true, pass_err) ||
                    !req_out.gen_params.from_json_str(pass_json.dump(), [&](const std::string& hint) {
                        return haven_resolve_lora_path(*runtime, hint);
                    })) {
                    out_http_status = 400;
                    if (pass_err.empty())
                        pass_err = "invalid generation parameters";
                    return false;
                }
                if (allow_overrides) {
                    apply_gen_overrides(req_out);
                } else {
                    const int w = pass_json.value("width", 512);
                    const int h = pass_json.value("height", 512);
                    if (w > 1024 || h > 1024)
                        req_out.gen_params.vae_tiling_params.enabled = true;
                }
                if (!req_out.gen_params.resolve_and_validate(IMG_GEN, "", runtime->ctx_params->hires_upscalers_dir, true) ||
                    !validate_server_img_gen_request(*runtime, req_out, pass_err)) {
                    out_http_status = 400;
                    if (pass_err.empty())
                        pass_err = "invalid generation parameters";
                    return false;
                }
                if (!generate_server_images(runtime->sd_ctx, req_out, pass_results, pass_err)) {
                    out_http_status = 500;
                    return false;
                }
                return true;
            };

            const bool use_progressive = !has_explicit_init && !plan.is_edit && body.value("progressive", false);
            float refine_strength      = body.contains("progressive_strength") && body["progressive_strength"].is_number()
                                             ? body["progressive_strength"].get<float>()
                                             : 0.55f;
            refine_strength            = std::max(0.35f, std::min(refine_strength, 0.75f));

            const auto t_gen_start = std::chrono::steady_clock::now();
            SDImageVec results;
            std::string resolved_model_name;
            std::string gen_error;
            ImgGenJobRequest request;
            std::string draft_model_name;
            int64_t draft_ms = 0;
            int draft_w      = 0;
            int draft_h      = 0;
            {
                NbSynchronousJobGuard sync_guard(*runtime);
                std::lock_guard<std::mutex> ctx_lock(*runtime->sd_ctx_mutex);

                int http_err = 500;
                if (use_progressive) {
                    // Stage 1: ultra-fast 1-step SDXS composition draft proportional to target aspect ratio.
                    std::string draft_aspect;
                    resolve_nb_aspect_and_size(plan.aspect_ratio, "", "fast", draft_w, draft_h, draft_aspect);
                    draft_w = std::max(256, ((draft_w * 3 / 4) / 64) * 64);
                    draft_h = std::max(256, ((draft_h * 3 / 4) / 64) * 64);
                    if (draft_w == draft_h) {
                        draft_w = 512;
                        draft_h = 512;
                    }
                    json draft_json = {
                        {"prompt", plan.enhanced_prompt},
                        {"negative_prompt", plan.negative_prompt},
                        {"width", draft_w},
                        {"height", draft_h},
                    };
                    if (body.contains("seed"))
                        draft_json["seed"] = body["seed"];
                    haven_normalize_generation_json(draft_json);

                    const auto t_draft_start = std::chrono::steady_clock::now();
                    ImgGenJobRequest draft_req;
                    SDImageVec draft_results;
                    if (run_single_nb_pass("fast", draft_json, false, draft_req, draft_results, draft_model_name, http_err, gen_error) &&
                        !draft_results.empty() && draft_results[0].data != nullptr) {
                        draft_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_draft_start).count();
                        const std::vector<uint8_t> draft_png = encode_image_to_vector(
                            EncodedImageFormat::PNG, draft_results[0].data, draft_results[0].width, draft_results[0].height, draft_results[0].channel, "", 95);
                        if (!draft_png.empty()) {
                            gen_json["init_image"] = base64_encode(draft_png);
                            gen_json["strength"]   = refine_strength;
                        }
                    } else {
                        LOG_WARN("Haven progressive Stage 1 draft skipped (%s); running direct pass", gen_error.c_str());
                        gen_error.clear();
                    }
                }

                const std::string target_preset = (use_progressive && plan.preset == "fast") ? "balanced" : plan.preset;
                if (!run_single_nb_pass(target_preset, gen_json, true, request, results, resolved_model_name, http_err, gen_error)) {
                    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_gen_start).count();
                    haven_record_job(false, elapsed_ms, resolved_model_name, plan.width, plan.height);
                    res.status = http_err;
                    res.set_content(json({{"ok", false}, {"error", gen_error}}).dump(), "application/json");
                    return;
                }
            }

            if (results.empty() || results[0].data == nullptr) {
                res.status = 500;
                res.set_content(R"({"ok":false,"error":"generation returned empty image"})", "application/json");
                return;
            }

            int final_w          = static_cast<int>(results[0].width);
            int final_h          = static_cast<int>(results[0].height);
            int upscale_factor   = 1;
            std::string upscaler_used;
            std::vector<uint8_t> image_bytes;
            const std::string gen_meta = request.gen_params.embed_image_metadata ? results.generation_info(0) : "";

            if (do_upscale) {
                std::string up_err;
                const int nb_tile = body.contains("tile_size") && body["tile_size"].is_number_integer() ? body["tile_size"].get<int>() : 0;
                if (run_haven_upscale_image(*runtime, results[0], upscaler_hint, upscale_repeats, nb_tile, output_format,
                                            image_bytes, final_w, final_h, upscale_factor, upscaler_used, up_err, gen_meta)) {
                    // Upscaled bytes ready
                } else {
                    LOG_WARN("Haven NB optional upscale skipped: %s", up_err.c_str());
                }
            }

            if (image_bytes.empty()) {
                const EncodedImageFormat fmt = output_format == "jpeg" ? EncodedImageFormat::JPEG
                                             : output_format == "webp" ? EncodedImageFormat::WEBP
                                                                       : EncodedImageFormat::PNG;
                image_bytes = encode_image_to_vector(fmt, results[0].data, results[0].width, results[0].height, results[0].channel, gen_meta, output_compression);
            }

            if (image_bytes.empty()) {
                res.status = 500;
                res.set_content(R"({"ok":false,"error":"failed to encode generated image"})", "application/json");
                return;
            }

            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_gen_start).count();
            haven_record_job(true, elapsed_ms, resolved_model_name, final_w, final_h);
            const std::string saved_name = haven_save_gallery_image(*runtime, image_bytes, output_format);
            const std::string b64_img    = base64_encode(image_bytes);

            if (!session_id.empty()) {
                NbSessionState next_state;
                next_state.last_image_b64    = b64_img;
                next_state.last_gallery_file = saved_name;
                next_state.last_prompt       = plan.enhanced_prompt;
                next_state.last_preset       = plan.preset;
                next_state.last_aspect       = plan.aspect_ratio;
                next_state.width             = final_w;
                next_state.height            = final_h;
                next_state.turn_count        = has_session ? prior.turn_count + 1 : 1;
                nb_put_session(session_id, std::move(next_state));
            }

            json plan_json = nb_plan_to_json(plan);
            plan_json["model"]       = resolved_model_name;
            plan_json["steps"]       = request.gen_params.sample_params.sample_steps.value_or(0);
            plan_json["cfg_scale"]   = request.gen_params.sample_params.guidance.txt_cfg.value_or(1.0f);
            plan_json["upscaled"]    = upscale_factor > 1;
            if (upscale_factor > 1) {
                plan_json["upscaler"]      = upscaler_used;
                plan_json["upscale_scale"] = upscale_factor;
            }
            if (use_progressive && !draft_model_name.empty()) {
                plan_json["progressive"] = {
                    {"enabled", true},
                    {"draft_model", draft_model_name},
                    {"draft_ms", draft_ms},
                    {"draft_size", std::to_string(draft_w) + "x" + std::to_string(draft_h)},
                    {"refine_strength", refine_strength},
                };
            }

            const std::string gallery_url = saved_name.empty() ? "" : ("/sdcpp/v1/view?root=output&path=" + saved_name);
            const std::string mime_type   = output_format == "jpeg" ? "image/jpeg" : (output_format == "webp" ? "image/webp" : "image/png");

            if (gemini_envelope) {
                json out = {
                    {"candidates", json::array({{
                        {"content", {
                            {"role", "model"},
                            {"parts", json::array({
                                {{"text", plan.caption}},
                                {{"inlineData", {{"mimeType", mime_type}, {"data", b64_img}}}},
                            })},
                        }},
                        {"finishReason", "STOP"},
                        {"index", 0},
                    }})},
                    {"modelVersion", resolved_model_name},
                    {"haven", {
                        {"ok", true},
                        {"elapsed_ms", elapsed_ms},
                        {"gallery_file", saved_name},
                        {"gallery_url", gallery_url},
                        {"session_id", session_id},
                        {"plan", plan_json},
                    }},
                };
                res.status = 200;
                res.set_content(out.dump(), "application/json; charset=utf-8");
            } else {
                json out = {
                    {"ok", true},
                    {"engine", "haven-nb-local"},
                    {"model", resolved_model_name},
                    {"output_format", output_format},
                    {"mime_type", mime_type},
                    {"b64_json", b64_img},
                    {"width", final_w},
                    {"height", final_h},
                    {"elapsed_ms", elapsed_ms},
                    {"gallery_file", saved_name},
                    {"gallery_url", gallery_url},
                    {"session_id", session_id},
                    {"turn", has_session ? prior.turn_count + 1 : 1},
                    {"plan", plan_json},
                };
                res.status = 200;
                res.set_content(out.dump(), "application/json; charset=utf-8");
            }
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    };

    svr.Post("/v1/nb/generate", [handle_nb_request](const httplib::Request& req, httplib::Response& res) {
        try {
            if (req.body.empty()) {
                res.status = 400;
                res.set_content(R"({"ok":false,"error":"empty request body"})", "application/json");
                return;
            }
            handle_nb_request(json::parse(req.body), false, false, res);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post("/v1/nb/edit", [handle_nb_request](const httplib::Request& req, httplib::Response& res) {
        try {
            if (req.body.empty()) {
                res.status = 400;
                res.set_content(R"({"ok":false,"error":"empty request body"})", "application/json");
                return;
            }
            handle_nb_request(json::parse(req.body), true, false, res);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post(R"(/v1beta/models/([A-Za-z0-9_.\-]+):generateContent)", [handle_nb_request](const httplib::Request& req, httplib::Response& res) {
        try {
            if (req.body.empty()) {
                res.status = 400;
                res.set_content(R"({"error":{"code":400,"message":"empty request body"}})", "application/json");
                return;
            }
            json body = json::parse(req.body);
            const std::string requested_model = req.matches.size() > 1 ? req.matches[1].str() : "";
            if (!requested_model.empty() && requested_model != "nano-banana-local" &&
                requested_model != "gemini-2.5-flash-image" && requested_model != "nano-banana-pro" &&
                !body.contains("preset") && !body.contains("style")) {
                body["style"] = requested_model;
            }
            handle_nb_request(body, false, true, res);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"error", {{"code", 400}, {"message", e.what()}}}}).dump(), "application/json");
        }
    });

    svr.Post("/api/upscale", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            if (req.body.empty()) {
                res.status = 400;
                res.set_content(R"({"ok":false,"error":"empty request body"})", "application/json");
                return;
            }
            const json body               = json::parse(req.body);
            std::string up_hint           = nb_json_str(body, "upscaler");
            if (up_hint.empty())
                up_hint = nb_json_str(body, "model");
            const int repeats             = body.contains("repeats") && body["repeats"].is_number_integer() ? body["repeats"].get<int>() : 1;
            const int tile_size           = body.contains("tile_size") && body["tile_size"].is_number_integer() ? body["tile_size"].get<int>() : 0;
            const std::string out_fmt     = normalize_output_format(nb_json_str(body, "output_format", "png"));
            std::string b64_input         = nb_json_str(body, "image");
            if (b64_input.empty())
                b64_input = nb_json_str(body, "init_image");
            if (b64_input.empty())
                b64_input = nb_json_str(body, "b64_json");
            const std::string gal_file    = nb_json_str(body, "gallery_file");

            SDImageOwner input_owner;
            std::string inherited_params;
            if (!b64_input.empty()) {
                if (!decode_base64_image(b64_input, 3, 0, 0, input_owner)) {
                    res.status = 400;
                    res.set_content(R"({"ok":false,"error":"failed to decode input base64 image"})", "application/json");
                    return;
                }
            } else if (!gal_file.empty()) {
                std::vector<uint8_t> gal_bytes;
                std::string gal_err;
                if (!read_gallery_image_bytes(*runtime, gal_file, gal_bytes, gal_err)) {
                    res.status = 400;
                    res.set_content(json({{"ok", false}, {"error", gal_err}}).dump(), "application/json");
                    return;
                }
                fs::path gal_path;
                if (resolve_gallery_file_path(*runtime, gal_file, gal_path, gal_err)) {
                    const ImageQuickInfo qinfo = extract_image_quick_info(gal_path, to_lower_ascii(gal_path.extension().u8string()));
                    inherited_params           = qinfo.meta.value("raw", "");
                }
                int w = 0, h = 0, ch = 3;
                uint8_t* raw = load_image_from_memory(reinterpret_cast<const char*>(gal_bytes.data()),
                                                      static_cast<int>(gal_bytes.size()), w, h, ch, 0, 0, 3);
                if (!raw) {
                    res.status = 400;
                    res.set_content(R"({"ok":false,"error":"failed to decode gallery image"})", "application/json");
                    return;
                }
                input_owner.reset({static_cast<uint32_t>(w), static_cast<uint32_t>(h), static_cast<uint32_t>(ch), raw});
            } else {
                res.status = 400;
                res.set_content(R"({"ok":false,"error":"provide 'image' (base64) or 'gallery_file'"})", "application/json");
                return;
            }

            const auto t0 = std::chrono::steady_clock::now();
            std::vector<uint8_t> encoded;
            int out_w = 0, out_h = 0, scale = 2;
            bool cache_hit = false;
            std::string upscaler_name;
            std::string up_err;
            {
                NbSynchronousJobGuard sync_guard(*runtime);
                if (!run_haven_upscale_image(*runtime, input_owner.get(), up_hint, repeats, tile_size, out_fmt,
                                             encoded, out_w, out_h, scale, upscaler_name, up_err, inherited_params, &cache_hit)) {
                    res.status = 500;
                    res.set_content(json({{"ok", false}, {"error", up_err}}).dump(), "application/json");
                    return;
                }
            }
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            const std::string saved_name = haven_save_gallery_image(*runtime, encoded, out_fmt);
            const std::string mime_type  = out_fmt == "jpeg" ? "image/jpeg" : (out_fmt == "webp" ? "image/webp" : "image/png");

            res.status = 200;
            res.set_content(json({
                {"ok", true},
                {"upscaler", upscaler_name},
                {"scale", scale},
                {"cache_hit", cache_hit},
                {"width", out_w},
                {"height", out_h},
                {"output_format", out_fmt},
                {"mime_type", mime_type},
                {"b64_json", base64_encode(encoded)},
                {"gallery_file", saved_name},
                {"gallery_url", saved_name.empty() ? "" : ("/sdcpp/v1/view?root=output&path=" + saved_name)},
                {"elapsed_ms", elapsed_ms},
            }).dump(), "application/json; charset=utf-8");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(json({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    });
}
