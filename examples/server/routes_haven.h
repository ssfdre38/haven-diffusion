#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "model_catalog.h"
#include "runtime.h"

namespace httplib {
class Server;
}

void haven_record_job(bool success, int64_t elapsed_ms, const std::string& model_name, int width, int height);
std::string haven_save_gallery_image(const ServerRuntime& runtime, const std::vector<uint8_t>& bytes, const std::string& format);
std::string haven_resolve_lora_path(ServerRuntime& runtime, const std::string& hint);
void haven_normalize_generation_json(json& body);
bool haven_build_model_selection(ServerRuntime& runtime,
                                 const std::string& target,
                                 SDMode mode,
                                 ServerModelSelection& selection,
                                 std::string& resolved_label,
                                 std::string& error_message);
bool haven_switch_model_by_name(ServerRuntime& runtime,
                                const std::string& target,
                                SDMode mode,
                                bool lock_ctx_mutex,
                                std::string& resolved_label,
                                std::string& error_message);
void register_haven_endpoints(httplib::Server& svr, ServerRuntime& rt);
