#include "routes.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <regex>

#include "common/common.h"
#include "common/media_io.h"
#include "common/resource_owners.hpp"
#include "routes_haven.h"

static std::string extract_and_remove_sd_cpp_extra_args(std::string& text) {
    std::regex re("<sd_cpp_extra_args>(.*?)</sd_cpp_extra_args>");
    std::smatch match;

    std::string extracted;
    if (std::regex_search(text, match, re)) {
        extracted = match[1].str();
        text      = std::regex_replace(text, re, "");
    }
    return extracted;
}

static bool build_openai_generation_request(const httplib::Request& req,
                                            ServerRuntime& runtime,
                                            ImgGenJobRequest& request,
                                            std::string& error_message) {
    if (req.body.empty()) {
        error_message = "empty body";
        return false;
    }

    json j = json::parse(req.body);
    std::string target_model;
    if (j.contains("preset") && j["preset"].is_string()) {
        target_model = j["preset"].get<std::string>();
    } else if (j.contains("model") && j["model"].is_string()) {
        target_model = j["model"].get<std::string>();
    }
    if (!target_model.empty() && target_model != "sd-cpp-local" && target_model != "@current") {
        std::string resolved_label;
        if (!haven_switch_model_by_name(runtime, target_model, IMG_GEN, false, resolved_label, error_message)) {
            return false;
        }
    }

    std::string prompt        = j.value("prompt", "");
    int n                     = std::max(1, j.value("n", 1));
    std::string size          = j.value("size", "");
    std::string output_format = j.value("output_format", "png");
    int output_compression    = j.value("output_compression", 100);

    request.gen_params = *runtime.default_gen_params;
    if (!assign_output_options(request, output_format, output_compression, true, error_message)) {
        return false;
    }

    // Normalize Img2Img / LoRA shorthand and resolve LoRAs via Haven fuzzy resolver
    json params_json = j;
    haven_normalize_generation_json(params_json);
    if (!request.gen_params.from_json_str(params_json.dump(), [&](const std::string& hint) {
            return haven_resolve_lora_path(runtime, hint);
        })) {
        error_message = "invalid generation parameters";
        return false;
    }

    auto width  = request.gen_params.width;
    auto height = request.gen_params.height;
    if (!size.empty()) {
        auto pos = size.find('x');
        if (pos != std::string::npos) {
            try {
                width  = std::stoi(size.substr(0, pos));
                height = std::stoi(size.substr(pos + 1));
            } catch (...) {
            }
        }
    }

    if (prompt.empty()) {
        error_message = "prompt required";
        return false;
    }

    request.gen_params.prompt      = params_json.contains("prompt") && params_json["prompt"].is_string()
                                         ? params_json["prompt"].get<std::string>()
                                         : prompt;
    request.gen_params.width       = width;
    request.gen_params.height      = height;
    request.gen_params.batch_count = n;

    // Top-level convenience aliases for OpenAI-style callers
    if (j.contains("negative_prompt") && j["negative_prompt"].is_string()) {
        request.gen_params.negative_prompt = j["negative_prompt"].get<std::string>();
    } else if (j.contains("neg_prompt") && j["neg_prompt"].is_string()) {
        request.gen_params.negative_prompt = j["neg_prompt"].get<std::string>();
    }
    if (j.contains("steps") && j["steps"].is_number_integer()) {
        request.gen_params.sample_params.sample_steps = j["steps"].get<int>();
    } else if (j.contains("sample_steps") && j["sample_steps"].is_number_integer()) {
        request.gen_params.sample_params.sample_steps = j["sample_steps"].get<int>();
    }
    if (j.contains("cfg_scale") && j["cfg_scale"].is_number()) {
        request.gen_params.sample_params.guidance.txt_cfg = j["cfg_scale"].get<float>();
    } else if (j.contains("guidance_scale") && j["guidance_scale"].is_number()) {
        request.gen_params.sample_params.guidance.txt_cfg = j["guidance_scale"].get<float>();
    }
    if (j.contains("sampling_method") && j["sampling_method"].is_string()) {
        request.gen_params.sample_params.sample_method = j["sampling_method"].get<std::string>();
    } else if (j.contains("sampler_name") && j["sampler_name"].is_string()) {
        request.gen_params.sample_params.sample_method = j["sampler_name"].get<std::string>();
    } else if (j.contains("sampler") && j["sampler"].is_string()) {
        request.gen_params.sample_params.sample_method = j["sampler"].get<std::string>();
    }
    if (j.contains("scheduler") && j["scheduler"].is_string()) {
        request.gen_params.sample_params.scheduler = j["scheduler"].get<std::string>();
    }
    if (j.contains("vae_tiling") && j["vae_tiling"].is_boolean()) {
        request.gen_params.vae_tiling_params.enabled = j["vae_tiling"].get<bool>();
    }

    std::string sd_cpp_extra_args_str = extract_and_remove_sd_cpp_extra_args(request.gen_params.prompt);
    if (!sd_cpp_extra_args_str.empty() &&
        !request.gen_params.from_json_str(sd_cpp_extra_args_str, [&](const std::string& hint) {
            return haven_resolve_lora_path(runtime, hint);
        })) {
        error_message = "invalid sd_cpp_extra_args";
        return false;
    }

    // Intentionally disable prompt-embedded LoRA tag parsing for server APIs.
    if (!request.gen_params.resolve_and_validate(IMG_GEN, "", runtime.ctx_params->hires_upscalers_dir, true)) {
        error_message = "invalid params";
        return false;
    }
    return validate_server_img_gen_request(runtime, request, error_message);
}

static bool build_openai_edit_request(const httplib::Request& req,
                                      ServerRuntime& runtime,
                                      ImgGenJobRequest& request,
                                      std::string& error_message) {
    if (!req.is_multipart_form_data()) {
        error_message = "Content-Type must be multipart/form-data";
        return false;
    }

    std::string prompt = req.form.get_field("prompt");
    if (prompt.empty()) {
        error_message = "prompt required";
        return false;
    }

    size_t image_count    = req.form.get_file_count("image[]");
    bool has_legacy_image = req.form.has_file("image");

    std::vector<std::vector<uint8_t>> images_bytes;
    for (size_t i = 0; i < image_count; ++i) {
        auto file = req.form.get_file("image[]", i);
        images_bytes.emplace_back(file.content.begin(), file.content.end());
    }
    if (image_count == 0 && has_legacy_image) {
        auto file = req.form.get_file("image");
        images_bytes.emplace_back(file.content.begin(), file.content.end());
    }

    std::vector<uint8_t> mask_bytes;
    if (req.form.has_file("mask")) {
        auto file = req.form.get_file("mask");
        mask_bytes.assign(file.content.begin(), file.content.end());
    }

    int n = 1;
    if (req.form.has_field("n")) {
        try {
            n = std::stoi(req.form.get_field("n"));
        } catch (...) {
        }
    }

    std::string size = req.form.get_field("size");
    auto width       = runtime.default_gen_params->width;
    auto height      = runtime.default_gen_params->height;
    if (!size.empty()) {
        auto pos = size.find('x');
        if (pos != std::string::npos) {
            try {
                width  = std::stoi(size.substr(0, pos));
                height = std::stoi(size.substr(pos + 1));
            } catch (...) {
            }
        }
    }

    std::string output_format = req.form.has_field("output_format")
                                    ? req.form.get_field("output_format")
                                    : "png";

    int output_compression = 100;
    try {
        output_compression = std::stoi(req.form.get_field("output_compression"));
    } catch (...) {
    }

    request.gen_params = *runtime.default_gen_params;
    if (!assign_output_options(request, output_format, output_compression, false, error_message)) {
        return false;
    }

    request.gen_params.prompt      = prompt;
    request.gen_params.width       = width;
    request.gen_params.height      = height;
    request.gen_params.batch_count = n;

    std::string sd_cpp_extra_args_str = extract_and_remove_sd_cpp_extra_args(request.gen_params.prompt);
    for (auto& bytes : images_bytes) {
        int img_w            = 0;
        int img_h            = 0;
        int resolved_channel = 0;
        uint8_t* raw_pixels  = load_image_from_memory(
            reinterpret_cast<const char*>(bytes.data()),
            static_cast<int>(bytes.size()),
            img_w, img_h, resolved_channel,
            0, 0,
            0);
        if (raw_pixels == nullptr) {
            continue;
        }

        SDImageOwner image_owner({(uint32_t)img_w, (uint32_t)img_h, (uint32_t)resolved_channel, raw_pixels});
        request.gen_params.set_width_and_height_if_unset(image_owner.get().width, image_owner.get().height);

        request.gen_params.ref_images.push_back(std::move(image_owner));
    }

    if (!mask_bytes.empty()) {
        int mask_w       = 0;
        int mask_h       = 0;
        int mask_channel = 0;

        uint8_t* mask_raw = load_image_from_memory(
            reinterpret_cast<const char*>(mask_bytes.data()),
            static_cast<int>(mask_bytes.size()),
            mask_w, mask_h, mask_channel,
            0, 0, 1);
        request.gen_params.mask_image.reset({(uint32_t)mask_w, (uint32_t)mask_h, 1, mask_raw});
        const SDImage& mask_image = request.gen_params.mask_image.get();
        request.gen_params.set_width_and_height_if_unset(mask_image.width, mask_image.height);
    } else {
        request.gen_params.mask_image.reset({
            (uint32_t)request.gen_params.get_requested_width(),
            (uint32_t)request.gen_params.get_requested_height(),
            1,
            nullptr,
        });
    }

    if (!sd_cpp_extra_args_str.empty() && !request.gen_params.from_json_str(sd_cpp_extra_args_str)) {
        error_message = "invalid sd_cpp_extra_args";
        return false;
    }
    if (images_bytes.empty() && request.gen_params.prompt_images.empty()) {
        error_message = "at least one image[] or prompt_images in sd_cpp_extra_args required";
        return false;
    }

    // Intentionally disable prompt-embedded LoRA tag parsing for server APIs.
    if (!request.gen_params.resolve_and_validate(IMG_GEN, "", runtime.ctx_params->hires_upscalers_dir, true)) {
        error_message = "invalid params";
        return false;
    }

    return validate_server_img_gen_request(runtime, request, error_message);
}

static bool execute_sync_img_gen_request(ServerRuntime& runtime,
                                         ImgGenJobRequest& request,
                                         SDImageVec& results,
                                         std::string& error_message) {
    return generate_server_images(runtime.sd_ctx, request, results, error_message);
}

void register_openai_api_endpoints(httplib::Server& svr, ServerRuntime& rt) {
    ServerRuntime* runtime = &rt;
    RuntimeRoutes routes(svr, rt);

    routes.get("/v1/models", [runtime](const httplib::Request&, httplib::Response& res) {
        json r;
        r["data"] = json::array();
        if (has_current_model(*runtime)) {
            r["data"].push_back({{"id", "sd-cpp-local"}, {"object", "model"}, {"owned_by", "local"}});
        }
        res.set_content(r.dump(), "application/json");
    });

    routes.post("/v1/images/generations", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            if (!runtime_supports_generation_mode(*runtime, IMG_GEN)) {
                res.status = 400;
                res.set_content(json({{"error", unsupported_generation_mode_error(IMG_GEN)}}).dump(), "application/json");
                return;
            }

            ImgGenJobRequest request;
            std::string error_message;
            if (!build_openai_generation_request(req, *runtime, request, error_message)) {
                res.status = 400;
                res.set_content(json({{"error", error_message}}).dump(), "application/json");
                return;
            }

            LOG_DEBUG("%s\n", request.gen_params.to_string().c_str());

            const auto t_start = std::chrono::steady_clock::now();
            SDImageVec results;
            const std::string model_name = !runtime->ctx_params->model_path.empty()
                                               ? std::filesystem::u8path(runtime->ctx_params->model_path).filename().u8string()
                                               : (!runtime->ctx_params->diffusion_model_path.empty()
                                                      ? std::filesystem::u8path(runtime->ctx_params->diffusion_model_path).filename().u8string()
                                                      : "sd-cpp-local");
            const int req_w = request.gen_params.get_requested_width();
            const int req_h = request.gen_params.get_requested_height();
            if (!execute_sync_img_gen_request(*runtime, request, results, error_message)) {
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_start).count();
                haven_record_job(false, elapsed_ms, model_name, req_w, req_h);
                res.status = 500;
                res.set_content(json({{"error", error_message}}).dump(), "application/json");
                return;
            }
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_start).count();
            haven_record_job(true, elapsed_ms, model_name, req_w, req_h);

            json out;
            out["created"]         = static_cast<long long>(std::time(nullptr));
            out["data"]            = json::array();
            out["output_format"]   = request.output_format;
            out["model"]           = model_name;
            out["elapsed_ms"]      = elapsed_ms;
            out["width"]           = req_w;
            out["height"]          = req_h;
            out["steps"]           = request.gen_params.sample_params.sample_steps.value_or(0);
            out["cfg_scale"]       = request.gen_params.sample_params.guidance.txt_cfg.value_or(1.0f);
            out["sampling_method"] = request.gen_params.sample_params.sample_method.value_or("default");
            out["scheduler"]       = request.gen_params.sample_params.scheduler.value_or("default");
            out["img2img"]         = request.gen_params.init_image.get().data != nullptr;
            out["loras_applied"]   = request.gen_params.lora_map.size() + request.gen_params.high_noise_lora_map.size();
            out["gallery_files"]   = json::array();

            int result_count = results.count();

            for (int i = 0; i < result_count; ++i) {
                if (results[i].data == nullptr) {
                    continue;
                }
                std::string params = request.gen_params.embed_image_metadata
                                         ? results.generation_info(i)
                                         : "";
                auto image_bytes   = encode_image_to_vector(request.output_format == "jpeg"
                                                                ? EncodedImageFormat::JPEG
                                                            : request.output_format == "webp"
                                                                ? EncodedImageFormat::WEBP
                                                                : EncodedImageFormat::PNG,
                                                            results[i].data,
                                                            results[i].width,
                                                            results[i].height,
                                                            results[i].channel,
                                                            params,
                                                            request.output_compression);
                if (image_bytes.empty()) {
                    LOG_ERROR("write image to mem failed");
                    continue;
                }

                const std::string saved_name = haven_save_gallery_image(*runtime, image_bytes, request.output_format);
                if (!saved_name.empty()) {
                    out["gallery_files"].push_back(saved_name);
                }

                json item;
                item["b64_json"]        = base64_encode(image_bytes);
                item["generation_info"] = results.generation_info(i);
                out["data"].push_back(item);
            }

            res.set_content(out.dump(), "application/json");
            res.status = 200;

        } catch (const std::exception& e) {
            res.status = 500;
            json err;
            err["error"]   = "server_error";
            err["message"] = e.what();
            res.set_content(err.dump(), "application/json");
        }
    });

    routes.post("/v1/images/edits", [runtime](const httplib::Request& req, httplib::Response& res) {
        try {
            if (!runtime_supports_generation_mode(*runtime, IMG_GEN)) {
                res.status = 400;
                res.set_content(json({{"error", unsupported_generation_mode_error(IMG_GEN)}}).dump(), "application/json");
                return;
            }

            ImgGenJobRequest request;
            std::string error_message;
            if (!build_openai_edit_request(req, *runtime, request, error_message)) {
                res.status = 400;
                res.set_content(json({{"error", error_message}}).dump(), "application/json");
                return;
            }

            LOG_DEBUG("%s\n", request.gen_params.to_string().c_str());

            SDImageVec results;
            if (!execute_sync_img_gen_request(*runtime, request, results, error_message)) {
                res.status = 500;
                res.set_content(json({{"error", error_message}}).dump(), "application/json");
                return;
            }

            json out;
            out["created"]       = static_cast<long long>(std::time(nullptr));
            out["data"]          = json::array();
            out["output_format"] = request.output_format;

            int result_count = results.count();

            for (int i = 0; i < result_count; ++i) {
                if (results[i].data == nullptr) {
                    continue;
                }
                std::string params = request.gen_params.embed_image_metadata
                                         ? results.generation_info(i)
                                         : "";
                auto image_bytes   = encode_image_to_vector(request.output_format == "jpeg" ? EncodedImageFormat::JPEG : EncodedImageFormat::PNG,
                                                            results[i].data,
                                                            results[i].width,
                                                            results[i].height,
                                                            results[i].channel,
                                                            params,
                                                            request.output_compression);
                json item;
                item["b64_json"]        = base64_encode(image_bytes);
                item["generation_info"] = results.generation_info(i);
                out["data"].push_back(item);
            }

            res.set_content(out.dump(), "application/json");
            res.status = 200;

        } catch (const std::exception& e) {
            res.status = 500;
            json err;
            err["error"]   = "server_error";
            err["message"] = e.what();
            res.set_content(err.dump(), "application/json");
        }
    });
}
