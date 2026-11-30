#include "dgl/ops/predictor.h"

#include <algorithm>
#include <cmath>

#include "dgl/models/animatediff.h"
#include "dgl/models/circular_axes.h"
#include "dgl/models/control.h"
#include "dgl/models/dit.h"
#include "dgl/models/fwd.h"
#include "dgl/models/ip_adapter.h"
#include "dgl/models/pulid.h"
#include "dgl/ops/spectrum_cache.h"
#include "runtime/sample-cache.h"

namespace sd::dgl::ops {
    float GuidanceBranches::scale_at(int step) const {
        const auto index = static_cast<size_t>(step - 1);
        return index < scale_schedule.size() ? scale_schedule[index] : scale;
    }

    bool StepWindow::active(const models::DiffusionPredictionStep& step) const {
        const auto size  = static_cast<float>(step.schedule_size);
        const auto start = static_cast<int>(start_fraction * size);
        const auto stop  = static_cast<int>(stop_fraction * size);
        return step.index > start && step.index < stop;
    }

    bool SkipLayerPredictor::active(float sigma, const models::DiffusionPredictionStep& step) const {
        return scale != 0.f && sigmas.active(sigma) && (!steps || steps->active(step));
    }

    static const GuidanceBranches* guidance_branches(const Predictor& predictor) {
        if (const auto* cfg = std::get_if<CfgPredictor>(&predictor.node))
            return &cfg->branches;
        if (const auto* apg = std::get_if<ApgPredictor>(&predictor.node))
            return &apg->branches;
        return nullptr;
    }

    static bool provides_unconditional(const Predictor& predictor, int first_step, int last_step) {
        if (const auto* branches = guidance_branches(predictor))
            return branches->negative && !branches->image_only;
        if (const auto* slg = std::get_if<SkipLayerPredictor>(&predictor.node))
            return provides_unconditional(*slg->base, first_step, last_step);
        if (const auto* transition = std::get_if<SwitchPredictor>(&predictor.node)) {
            if (transition->after_steps < first_step)
                return provides_unconditional(*transition->after, first_step, last_step);
            if (transition->after_steps >= last_step)
                return provides_unconditional(*transition->before, first_step, last_step);
            return provides_unconditional(*transition->before, first_step, transition->after_steps) &&
                   provides_unconditional(*transition->after, transition->after_steps + 1, last_step);
        }
        if (const auto* regional = std::get_if<RegionalPredictor>(&predictor.node))
            return provides_unconditional(*regional->base, first_step, last_step);
        return false;
    }

    static const Predictor& selected_predictor(const Predictor& predictor, float sigma, const models::DiffusionPredictionStep& step) {
        if (const auto* transition = std::get_if<SwitchPredictor>(&predictor.node))
            return selected_predictor(step.index > transition->after_steps ? *transition->after : *transition->before, sigma, step);
        if (const auto* slg = std::get_if<SkipLayerPredictor>(&predictor.node); slg && !slg->active(sigma, step))
            return selected_predictor(*slg->base, sigma, step);
        return predictor;
    }

    static const Predictor* unconditional_predictor(const Predictor& predictor, float sigma, const models::DiffusionPredictionStep& step) {
        const auto& selected = selected_predictor(predictor, sigma, step);
        if (const auto* branches = guidance_branches(selected))
            return branches->image_only ? nullptr : branches->negative.get();
        if (const auto* slg = std::get_if<SkipLayerPredictor>(&selected.node))
            return unconditional_predictor(*slg->base, sigma, step);
        if (const auto* regional = std::get_if<RegionalPredictor>(&selected.node))
            return unconditional_predictor(*regional->base, sigma, step);
        return nullptr;
    }

    static PredictorCacheKey active_prediction(const Predictor& root, float sigma, const models::DiffusionPredictionStep& step, bool need_unconditional) {
        PredictorCacheKey active;
        std::set<const Predictor*> visited;
        const auto collect = [&](const auto& self, const Predictor& predictor) -> void {
            if (!visited.insert(&predictor).second)
                return;
            const auto& selected = selected_predictor(predictor, sigma, step);
            if (&selected != &predictor) {
                if (std::holds_alternative<SwitchPredictor>(predictor.node))
                    active.switches.push_back(&selected);
                self(self, selected);
            } else if (const auto* model = std::get_if<ModelPredictor>(&predictor.node)) {
                active.models.push_back(model);
            } else if (const auto* guidance = guidance_branches(predictor)) {
                const auto scale = guidance->scale_at(step.index);
                active.guidance.emplace_back(&predictor, scale);
                self(self, *guidance->positive);
                if (scale != 1.f || guidance->image_only)
                    self(self, *guidance->negative);
                if (guidance->image_only)
                    self(self, *guidance->image_only);
            } else if (const auto* slg = std::get_if<SkipLayerPredictor>(&predictor.node)) {
                self(self, *slg->base);
                if (slg->active(sigma, step)) {
                    active.slg.emplace_back(&predictor, slg->scale);
                    self(self, *slg->positive);
                    self(self, *slg->skipped);
                }
            } else if (const auto* regional = std::get_if<RegionalPredictor>(&predictor.node)) {
                self(self, *regional->base);
                for (const auto& branch : regional->regions)
                    self(self, *branch.predictor);
            }
        };
        collect(collect, root);
        if (need_unconditional)
            if (const auto* unconditional = unconditional_predictor(root, sigma, step))
                collect(collect, *unconditional);
        return active;
    }

    template <class Binding>
    struct ConditioningWindow {
        const Binding* binding;
        SigmaWindow range;
    };

    struct ConditioningWindows {
        std::vector<ConditioningWindow<models::ControlBinding>> controls;
        std::vector<ConditioningWindow<IPAdapterBinding>> ip_adapters;
        std::vector<ConditioningWindow<PuLIDBinding>> pulid;
    };

    struct ActiveConditioning {
        std::vector<const models::ControlBinding*> controls;
        std::vector<const IPAdapterBinding*> ip_adapters;
        std::vector<const PuLIDBinding*> pulid;
    };

    struct EvaluationState {
        std::map<const models::DenoisingParameterization*, sd_sample::SampleStepCacheDispatcher> caches;
    };

    static bool compatible_condition_tensors(const Tensor<float>& positive, const Tensor<float>& negative, size_t rank) {
        if (positive.empty() || negative.empty())
            return positive.empty() && negative.empty();
        if ((positive.dim() != rank && positive.dim() != rank - 1) ||
            (negative.dim() != rank && negative.dim() != rank - 1))
            return false;
        auto positive_shape = positive.shape(), negative_shape = negative.shape();
        positive_shape.resize(rank, 1);
        negative_shape.resize(rank, 1);
        return positive_shape == negative_shape && positive_shape.back() == 1;
    }

    static Tensor<float> batch_condition_tensor(const Tensor<float>& positive, const Tensor<float>& negative, size_t rank) {
        if (positive.empty())
            return {};
        auto shape = positive.shape();
        shape.resize(rank, 1);
        shape.back() = 2;
        Tensor<float> result(shape);
        auto next = std::copy(positive.values().begin(), positive.values().end(), result.values().begin());
        std::copy(negative.values().begin(), negative.values().end(), next);
        return result;
    }

    struct RegionalWeightPlan {
        int64_t width    = 0;
        int64_t height   = 0;
        bool base_active = true;
        std::array<float, 4> base_box = {0.f, 0.f, 1.f, 1.f};
        std::vector<float> base;
        std::vector<float> inv_l2;
        std::vector<std::vector<float>> regions;
        std::vector<bool> region_active;
    };

    static float box_axis_weight(float u, float a, float b, float feather) {
        constexpr float kPi = 3.14159265358979323846f;
        const float half_f  = std::max(1e-4f, feather * 0.5f);
        float left_w        = 1.f;
        if (a > 0.001f) {
            const float t = std::clamp((u - (a - half_f)) / (2.f * half_f), 0.f, 1.f);
            left_w        = 0.5f - 0.5f * std::cos(kPi * t);
        }
        float right_w = 1.f;
        if (b < 0.999f) {
            const float t = std::clamp(((b + half_f) - u) / (2.f * half_f), 0.f, 1.f);
            right_w       = 0.5f - 0.5f * std::cos(kPi * t);
        }
        return left_w * right_w;
    }

    static RegionalWeightPlan build_regional_weights(const RegionalPredictor& node, int64_t width, int64_t height) {
        RegionalWeightPlan plan;
        plan.width  = width;
        plan.height = height;
        const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);
        const size_t count = node.regions.size();
        plan.base.assign(plane, 0.f);
        plan.inv_l2.assign(plane, 1.f);
        plan.regions.assign(count, std::vector<float>(plane, 0.f));
        plan.region_active.assign(count, false);

        std::vector<float> rx(plane ? count * static_cast<size_t>(width) : 0, 0.f);
        std::vector<float> ry(plane ? count * static_cast<size_t>(height) : 0, 0.f);
        for (size_t k = 0; k < count; ++k) {
            const auto& r = node.regions[k];
            for (int64_t ix = 0; ix < width; ++ix) {
                const float nx = (static_cast<float>(ix) + 0.5f) / static_cast<float>(width);
                rx[k * static_cast<size_t>(width) + static_cast<size_t>(ix)] = box_axis_weight(nx, r.box[0], r.box[2], r.feather);
            }
            for (int64_t iy = 0; iy < height; ++iy) {
                const float ny = (static_cast<float>(iy) + 0.5f) / static_cast<float>(height);
                ry[k * static_cast<size_t>(height) + static_cast<size_t>(iy)] = box_axis_weight(ny, r.box[1], r.box[3], r.feather);
            }
        }

        // Standard base weight <= 0.25 concentrates base on gaps & feather seams so region cores stay undiluted and base crops tightly.
        const bool gutter_only = node.base_weight <= 0.25f;
        bool any_base          = false;
        int64_t min_bx         = width;
        int64_t min_by         = height;
        int64_t max_bx         = -1;
        int64_t max_by         = -1;
        for (int64_t iy = 0; iy < height; ++iy) {
            for (int64_t ix = 0; ix < width; ++ix) {
                const size_t idx = static_cast<size_t>(iy) * static_cast<size_t>(width) + static_cast<size_t>(ix);
                float sum_r      = 0.f;
                for (size_t k = 0; k < count; ++k) {
                    const float w = rx[k * static_cast<size_t>(width) + static_cast<size_t>(ix)] *
                                    ry[k * static_cast<size_t>(height) + static_cast<size_t>(iy)] *
                                    node.regions[k].weight;
                    plan.regions[k][idx] = w;
                    sum_r += w;
                }
                const float gap    = std::max(0.f, 1.f - sum_r);
                const float seam   = (gutter_only && sum_r < 0.999f) ? node.base_weight : (gutter_only ? 0.f : node.base_weight);
                const float w_base = std::max(gap, seam);
                const float total  = sum_r + w_base;
                if (total > 1e-6f) {
                    const float inv = 1.f / total;
                    const float nb  = w_base * inv;
                    plan.base[idx]  = nb;
                    if (nb > 1e-5f) {
                        any_base = true;
                        min_bx   = std::min(min_bx, ix);
                        min_by   = std::min(min_by, iy);
                        max_bx   = std::max(max_bx, ix);
                        max_by   = std::max(max_by, iy);
                    }
                    float sum_sq = nb * nb;
                    for (size_t k = 0; k < count; ++k) {
                        const float nr       = plan.regions[k][idx] * inv;
                        plan.regions[k][idx] = nr;
                        sum_sq += nr * nr;
                        if (nr > 1e-5f)
                            plan.region_active[k] = true;
                    }
                    plan.inv_l2[idx] = std::min(1.35f, 1.f / std::sqrt(std::max(0.25f, sum_sq)));
                } else {
                    plan.base[idx]   = 1.f;
                    plan.inv_l2[idx] = 1.f;
                    any_base         = true;
                    min_bx           = std::min(min_bx, ix);
                    min_by           = std::min(min_by, iy);
                    max_bx           = std::max(max_bx, ix);
                    max_by           = std::max(max_by, iy);
                }
            }
        }
        plan.base_active = any_base;
        if (any_base && max_bx >= min_bx && max_by >= min_by) {
            plan.base_box = {
                static_cast<float>(min_bx) / static_cast<float>(width),
                static_cast<float>(min_by) / static_cast<float>(height),
                static_cast<float>(max_bx + 1) / static_cast<float>(width),
                static_cast<float>(max_by + 1) / static_cast<float>(height),
            };
        }
        return plan;
    }

    struct PredictionExecution::Resources {
        struct PreparedModel {
            models::Model::ExecutionScope scope;

            explicit PreparedModel(models::Model& model)
                : scope(model, false) { scope.require_ready(); }
        };

        const ModelPredictor& primary;
        const models::DenoisingParameterization& parameterization;
        const std::vector<float>& sigmas;
        const PredictionExecutionOptions options;
        std::map<models::Model*, PreparedModel> prepared;
        std::map<const ModelPredictor*, ConditioningWindows> windows;
        std::map<const ModelPredictor*, uint64_t> qwen_prefix_ids;
        std::map<const models::DenoisingParameterization*, sd_sample::ConditionCacheRuntime> caches;
        std::map<const ModelPredictor*, ActiveConditioning> previous_conditioning;
        IPAdapterCache ip_adapter_cache;
        PuLIDCache pulid_cache;
        SpectrumCache spectrum;
        std::map<std::pair<const ModelPredictor*, const ModelPredictor*>, SDCondition> batched_conditions;
        std::map<const RegionalPredictor*, RegionalWeightPlan> regional_weights;

        Resources(const ModelPredictor& primary, const std::vector<float>& sigmas, const PredictionExecutionOptions& options)
            : primary(primary), parameterization(primary.resolved_parameterization()), sigmas(sigmas), options(options), spectrum(options.cache, sigmas.size() - 1) {}

        void check_noise_convention(const ModelPredictor& leaf) const {
            if (!parameterization.compatible_noise(leaf.resolved_parameterization()))
                throw std::runtime_error("predictors in one sample must use compatible noise conventions");
        }

        void prepare_predictor(const ModelPredictor& leaf) {
            auto& model = leaf.dit();
            prepared.try_emplace(&model, model);
            const auto* parameterization = &leaf.resolved_parameterization();
            if (options.cache && options.cache->mode != SD_CACHE_DISABLED && options.cache->mode != SD_CACHE_SPECTRUM && !caches.count(parameterization)) {
                auto runtime = sd_sample::init_condition_cache_runtime(model.version(), options.cache, parameterization->native(), sigmas);
                caches.emplace(parameterization, std::move(runtime));
            }
        }

        template <class Bindings, class Windows>
        void add_windows(const Bindings& bindings, Windows& target) {
            if (!bindings)
                return;
            for (const auto& binding : bindings->entries) {
                if (binding.strength != 0.f)
                    target.push_back({&binding, {binding.start_sigma, binding.end_sigma}});
            }
        }

        models::DiffusionPrediction predict_model(const ModelPredictor& leaf, const Tensor<float>& x, float sigma, models::DiffusionPredictionStep step, EvaluationState& state);
        models::DiffusionPrediction predict_batch(const ModelPredictor& leaf, const SDCondition& condition, const Tensor<float>& x, float sigma, const models::DiffusionPredictionStep& step);
    };

    PredictionExecution::PredictionExecution(const Predictor& root, const std::vector<float>& sigmas, const PredictionExecutionOptions& options)
        : root_(root) {
        if (options.need_unconditional && !provides_unconditional(root, 1, static_cast<int>(sigmas.size() - 1)))
            throw std::runtime_error("CFG++ requires a predictor with an unconditional branch");
        resources_      = std::make_unique<Resources>(primary_predictor(root), sigmas, options);
        auto& resources = *resources_;
        std::set<const Predictor*> visited;
        std::set<models::DiT*> models;
        std::set<const models::DenoisingParameterization*> parameterizations;
        const auto collect = [&](const auto& self, const Predictor& predictor) -> void {
            if (!visited.insert(&predictor).second)
                return;
            if (const auto* model = std::get_if<ModelPredictor>(&predictor.node)) {
                models.insert(&model->dit());
                resources.check_noise_convention(*model);
                parameterizations.insert(&model->resolved_parameterization());
                if (model->controls || model->ip_adapters || model->pulid) {
                    auto& windows = resources.windows[model];
                    resources.add_windows(model->controls, windows.controls);
                    resources.add_windows(model->ip_adapters, windows.ip_adapters);
                    resources.add_windows(model->pulid, windows.pulid);
                } else if (model->dit().version() == VERSION_QWEN_IMAGE_2_1) {
                    // This leaf's text, image slots and references are fixed for the sample.
                    resources.qwen_prefix_ids.emplace(model, resources.qwen_prefix_ids.size() + 1);
                }
            } else if (const auto* branches = guidance_branches(predictor)) {
                self(self, *branches->positive);
                self(self, *branches->negative);
                if (branches->image_only)
                    self(self, *branches->image_only);
            } else if (const auto* slg = std::get_if<SkipLayerPredictor>(&predictor.node)) {
                self(self, *slg->base);
                if (slg->scale != 0.f) {
                    self(self, *slg->positive);
                    self(self, *slg->skipped);
                }
            } else if (const auto* regional = std::get_if<RegionalPredictor>(&predictor.node)) {
                self(self, *regional->base);
                for (const auto& branch : regional->regions)
                    self(self, *branch.predictor);
            } else {
                const auto& transition = std::get<SwitchPredictor>(predictor.node);
                self(self, *transition.before);
                self(self, *transition.after);
            }
        };
        collect(collect, root_);
        if (options.cache && options.cache->mode == SD_CACHE_SPECTRUM &&
            (options.need_unconditional || models.size() != 1 || parameterizations.size() != 1 || options.dual_schedule))
            throw std::runtime_error("Spectrum requires one denoiser, a single sigma schedule and a non-CFG++ sampler");
    }

    PredictionExecution::~PredictionExecution() = default;

    models::DiT& PredictionExecution::dit() const {
        return resources_->primary.dit();
    }

    const models::DenoisingParameterization& PredictionExecution::parameterization() const {
        return resources_->parameterization;
    }

    class IPAdapterAttention final : public AttentionProcessor {
        std::vector<std::pair<const ::IPAdapter::AttentionCache*, float>> adapters_;

    public:
        IPAdapterAttention(const std::vector<const IPAdapterBinding*>& bindings, IPAdapterCache& cache) {
            adapters_.reserve(bindings.size());
            for (const auto* binding : bindings) {
                auto& projections = cache[binding->model.get()];
                auto entry        = projections.find(binding->tokens.get());
                if (entry == projections.end()) {
                    auto& adapter = *binding->model;
                    models::Model::ExecutionScope scope(adapter, false);
                    scope.require_ready();
                    auto kv = adapter.ip_adapter->compute_attention(adapter.n_threads, *binding->tokens);
                    if (kv.empty())
                        throw std::runtime_error("IP-Adapter key/value projection failed");
                    entry = projections.emplace(binding->tokens.get(), std::move(kv)).first;
                }
                const auto projection = std::find_if(adapters_.begin(), adapters_.end(), [&](const auto& adapter) {
                    return adapter.first == &entry->second;
                });
                if (projection == adapters_.end()) {
                    adapters_.emplace_back(&entry->second, binding->strength);
                } else {
                    projection->second += binding->strength;
                }
            }
        }

        ggml_tensor* apply(GGMLRunnerContext& ctx, const std::string& layer, ggml_tensor* query, ggml_tensor* output, int64_t heads) const override {
            for (const auto& [cache, strength] : adapters_) {
                const auto entry = cache->find(layer);
                if (entry == cache->end())
                    continue;
                const auto& kv   = entry->second;
                const auto input = [&](const Tensor<float>& tensor) {
                    auto* value = sd::make_ggml_tensor(ctx.ggml_ctx, tensor, false);
                    ctx.set_backend_tensor_data(value, tensor.data());
                    if (value->ne[2] == query->ne[2])
                        return value;
                    if (value->ne[2] != 1)
                        throw std::runtime_error("IP-Adapter token batch must be one or match the UNet batch");
                    return ggml_repeat_4d(ctx.ggml_ctx, value, value->ne[0], value->ne[1], query->ne[2], 1);
                };
                auto* key   = input(kv.key);
                auto* value = input(kv.value);
                auto* image = ggml_ext_attention_ext(&ctx, query, key, value, heads, nullptr, false, ctx.flash_attn_enabled);
                output      = ggml_add(ctx.ggml_ctx, output, ggml_scale(ctx.ggml_ctx, image, strength));
            }
            return output;
        }
    };

    const models::DenoisingParameterization& ModelPredictor::resolved_parameterization() const {
        if (!parameterization)
            parameterization = dit().make_parameterization();
        return *parameterization;
    }

    const ModelPredictor& primary_predictor(const Predictor& predictor) {
        if (const auto* model = std::get_if<ModelPredictor>(&predictor.node))
            return *model;
        if (const auto* branches = guidance_branches(predictor))
            return primary_predictor(*branches->positive);
        if (const auto* slg = std::get_if<SkipLayerPredictor>(&predictor.node))
            return primary_predictor(*slg->base);
        if (const auto* regional = std::get_if<RegionalPredictor>(&predictor.node))
            return primary_predictor(*regional->base);
        return primary_predictor(*std::get<SwitchPredictor>(predictor.node).before);
    }

    models::DiT& primary_dit(const Predictor& predictor) {
        return primary_predictor(predictor).dit();
    }

    template <class Compatible>
    static const models::DenoisingParameterization& common_parameterization(const Predictor& predictor, Compatible compatible, const char* error) {
        const auto& parameterization = primary_predictor(predictor).resolved_parameterization();
        std::set<const Predictor*> visited;
        const auto check = [&](const auto& self, const Predictor& current) -> void {
            if (!visited.insert(&current).second)
                return;
            if (const auto* model = std::get_if<ModelPredictor>(&current.node)) {
                if (!compatible(parameterization, model->resolved_parameterization()))
                    throw std::runtime_error(error);
            } else if (const auto* branches = guidance_branches(current)) {
                self(self, *branches->positive);
                self(self, *branches->negative);
                if (branches->image_only)
                    self(self, *branches->image_only);
            } else if (const auto* slg = std::get_if<SkipLayerPredictor>(&current.node)) {
                self(self, *slg->base);
                if (slg->scale != 0.f) {
                    self(self, *slg->positive);
                    self(self, *slg->skipped);
                }
            } else if (const auto* regional = std::get_if<RegionalPredictor>(&current.node)) {
                self(self, *regional->base);
                for (const auto& branch : regional->regions)
                    self(self, *branch.predictor);
            } else {
                const auto& transition = std::get<SwitchPredictor>(current.node);
                self(self, *transition.before);
                self(self, *transition.after);
            }
        };
        check(check, predictor);
        return parameterization;
    }

    const models::DenoisingParameterization& sampling_parameterization(const Predictor& predictor) {
        return common_parameterization(
            predictor, [](const auto& a, const auto& b) { return a.compatible_noise(b); },
            "predictors must use compatible noise conventions");
    }

    const models::DenoisingParameterization& scaling_parameterization(const Predictor& predictor) {
        return common_parameterization(
            predictor, [](const auto& a, const auto& b) { return a.compatible_scalings(b); },
            "denoiser_scalings requires matching scaling rules across all branches; pass a model predictor");
    }

    const ModelPredictor& schedule_predictor(const Predictor& predictor) {
        common_parameterization(
            predictor, [](const auto& a, const auto& b) { return &a == &b; },
            "ambiguous schedule source: make_sigmas and t_to_sigma require one shared denoising parameterization; pass the model predictor that defines the schedule");
        return primary_predictor(predictor);
    }

    bool provides_model_output(const Predictor& predictor) {
        std::set<const Predictor*> visited;
        const auto check = [&](const auto& self, const Predictor& branch) -> bool {
            if (!visited.insert(&branch).second)
                return true;
            if (const auto* transition = std::get_if<SwitchPredictor>(&branch.node))
                return self(self, *transition->before) && self(self, *transition->after);
            return std::holds_alternative<ModelPredictor>(branch.node);
        };
        return check(check, predictor);
    }

    models::DiffusionPrediction PredictionExecution::Resources::predict_model(const ModelPredictor& leaf, const Tensor<float>& x, float sigma, models::DiffusionPredictionStep step, EvaluationState& state) {
        auto& engine = leaf.dit();
        prepare_predictor(leaf);
        models::CircularAxesScope circular_axes(engine, leaf.circular_x, leaf.circular_y);
        std::map<models::ControlNet*, models::CircularAxesScope> control_axes;
        if (auto* motion = leaf.model->motion.get()) {
            if (prepared.try_emplace(motion, *motion).second)
                motion->validate_latent(x);
            step.unet_block_processor = motion;
        }
        step.compute_controls = [&step](const Tensor<float>& input, const Tensor<float>& timesteps, const SDCondition& condition) {
            return compute_unet_controls(step.controls, input, timesteps, condition);
        };
        std::vector<const IPAdapterBinding*> active_adapters;
        std::vector<const PuLIDBinding*> active_pulid;
        const auto bindings = windows.find(&leaf);
        if (bindings != windows.end()) {
            for (const auto& window : bindings->second.controls) {
                if (window.range.active(sigma)) {
                    auto& model = *window.binding->model;
                    prepared.try_emplace(&model, model);
                    control_axes.try_emplace(&model, model, leaf.circular_x, leaf.circular_y);
                    step.controls.push_back(window.binding);
                }
            }
            for (const auto& window : bindings->second.ip_adapters)
                if (window.range.active(sigma))
                    active_adapters.push_back(window.binding);
            for (const auto& window : bindings->second.pulid) {
                if (window.range.active(sigma)) {
                    auto& model = *window.binding->model;
                    prepared.try_emplace(&model, model);
                    active_pulid.push_back(window.binding);
                }
            }
        }
        const auto cache = caches.find(&leaf.resolved_parameterization());
        if (cache != caches.end()) {
            step.cache = &state.caches.try_emplace(&leaf.resolved_parameterization(), cache->second, step.solver_index, sigma).first->second;
            if (bindings != windows.end()) {
                auto& previous = previous_conditioning[&leaf];
                if (previous.controls != step.controls || previous.ip_adapters != active_adapters || previous.pulid != active_pulid) {
                    step.cache->invalidate_condition(&leaf.condition);
                    previous = {step.controls, active_adapters, active_pulid};
                }
            }
        }
        IPAdapterAttention attention(active_adapters, ip_adapter_cache);
        if (!active_adapters.empty())
            step.attn2_processor = &attention;
        PuLIDAttention pulid(active_pulid, pulid_cache);
        if (!active_pulid.empty())
            step.flux_image_processor = &pulid;
        const auto prefix   = qwen_prefix_ids.find(&leaf);
        step.qwen_prefix_id = prefix == qwen_prefix_ids.end() ? 0 : prefix->second;
        sd::ParallelScope tensor_scope(engine.tensor_executor.get());
        auto prediction = engine.predict_diffusion(x, leaf.resolved_parameterization(), sigma, leaf.condition, leaf.references,
                                                   leaf.options, step);
        if (prediction.output.empty())
            throw std::runtime_error("diffusion prediction failed");
        return prediction;
    }

    models::DiffusionPrediction PredictionExecution::Resources::predict_batch(const ModelPredictor& leaf, const SDCondition& condition, const Tensor<float>& x, float sigma, const models::DiffusionPredictionStep& step) {
        auto& model = leaf.dit();
        prepare_predictor(leaf);
        models::CircularAxesScope circular_axes(model, leaf.circular_x, leaf.circular_y);
        sd::ParallelScope tensor_scope(model.tensor_executor.get());
        auto prediction = model.predict_diffusion(sd::ops::concat(x, x, 3), leaf.resolved_parameterization(), sigma, condition, {},
                                                  leaf.options, step);
        if (prediction.output.empty())
            throw std::runtime_error("batched diffusion prediction failed");
        return prediction;
    }

    class PredictionExecution::Evaluation {
        struct Result {
            models::DiffusionPrediction prediction;
            Tensor<float> denoised;
        };

        PredictionExecution& execution_;
        const Tensor<float>& x_;
        float sigma_;
        const models::DiffusionPredictionStep& step_;
        EvaluationState& state_;
        const Predictor* unconditional_;
        std::map<const Predictor*, Result> results_;

        const Predictor& active_branch(const Predictor& predictor) const {
            return selected_predictor(predictor, sigma_, step_);
        }

        void batch_cfg(const GuidanceBranches& branches) {
            auto& resources = *execution_.resources_;
            if (!resources.options.batched_cfg || branches.image_only || x_.dim() != 4 || x_.shape().back() != 1)
                return;
            const auto& positive = active_branch(*branches.positive);
            const auto& negative = active_branch(*branches.negative);
            if (&positive == &negative || results_.count(&positive) || results_.count(&negative))
                return;
            const auto* pos = std::get_if<ModelPredictor>(&positive.node);
            const auto* neg = std::get_if<ModelPredictor>(&negative.node);
            if (!pos || !neg || &pos->dit() != &neg->dit() || !sd_version_is_unet(pos->dit().version()) ||
                !pos->resolved_parameterization().compatible_forward(neg->resolved_parameterization()) ||
                pos->circular_x != neg->circular_x || pos->circular_y != neg->circular_y ||
                pos->model->motion || neg->model->motion || pos->controls || neg->controls ||
                pos->ip_adapters || neg->ip_adapters || pos->pulid || neg->pulid ||
                pos->options.transform || neg->options.transform ||
                !pos->references.empty() || !neg->references.empty() ||
                !pos->condition.c_ref_images.empty() || !neg->condition.c_ref_images.empty())
                return;

            if (pos && neg) {
                resources.prepare_predictor(*pos);
                resources.prepare_predictor(*neg);
                for (const auto* model : {pos, neg}) {
                    const auto cache = resources.caches.find(&model->resolved_parameterization());
                    if (cache != resources.caches.end() && cache->second.enabled())
                        return;
                }
            }
            const auto key = std::make_pair(pos, neg);
            auto packed    = resources.batched_conditions.find(key);
            if (packed == resources.batched_conditions.end()) {
                if (!compatible_condition_tensors(pos->condition.c_crossattn, neg->condition.c_crossattn, 3) ||
                    !compatible_condition_tensors(pos->condition.c_vector, neg->condition.c_vector, 2) ||
                    !compatible_condition_tensors(pos->condition.c_concat, neg->condition.c_concat, 4))
                    return;
                for (const auto* condition : {&pos->condition, &neg->condition}) {
                    if (condition->c_concat.empty())
                        continue;
                    const auto& shape = condition->c_concat.shape();
                    if (shape.size() != 4 || shape[0] != x_.shape()[0] || shape[1] != x_.shape()[1])
                        return;
                }
                SDCondition condition{batch_condition_tensor(pos->condition.c_crossattn, neg->condition.c_crossattn, 3),
                                      batch_condition_tensor(pos->condition.c_vector, neg->condition.c_vector, 2),
                                      batch_condition_tensor(pos->condition.c_concat, neg->condition.c_concat, 4)};
                packed = resources.batched_conditions.emplace(key, std::move(condition)).first;
                LOG_VERBOSE("batching compatible positive and negative UNet branches");
            }
            auto prediction = resources.predict_batch(*pos, packed->second, x_, sigma_, step_);
            auto parts      = sd::ops::chunk(prediction.output, 2, 3);
            results_.emplace(&positive, Result{{std::move(parts[0]), prediction.skip_scale, prediction.output_scale}});
            results_.emplace(&negative, Result{{std::move(parts[1]), prediction.skip_scale, prediction.output_scale}});
        }

        Tensor<float> to_denoised(const models::DiffusionPrediction& prediction, const Tensor<float>& raw) const {
            return x_ * prediction.skip_scale + raw * prediction.output_scale;
        }

        const Tensor<float>& denoised(Result& result) const {
            if (result.denoised.empty())
                result.denoised = to_denoised(result.prediction, result.prediction.output);
            return result.denoised;
        }

        const Tensor<float>& denoised(const Predictor& predictor) {
            return denoised(evaluate(predictor));
        }

        const Tensor<float>& matching_raw(const Predictor& predictor, const models::DiffusionPrediction& positive) {
            const auto& prediction = evaluate(predictor).prediction;
            if (prediction.output.empty())
                throw std::runtime_error("APG requires model outputs from each branch");
            if (prediction.skip_scale != positive.skip_scale || prediction.output_scale != positive.output_scale)
                throw std::runtime_error("APG predictors must use matching prediction scalings");
            return prediction.output;
        }

        Result cfg(const GuidanceBranches& branches) {
            const auto scale = branches.scale_at(step_.index);
            if (scale != 1.f || branches.negative.get() == unconditional_)
                batch_cfg(branches);
            const auto& pos = denoised(*branches.positive);
            if (branches.image_only) {
                const auto& neg = denoised(*branches.negative);
                const auto& img = denoised(*branches.image_only);
                return {{}, neg + (img - neg) * branches.image_scale + (pos - img) * scale};
            }
            if (scale == 1.f)
                return {{}, pos};
            const auto& neg = denoised(*branches.negative);
            return {{}, neg + (pos - neg) * scale};
        }

        Result apg(const ApgPredictor& node) {
            const auto& branches = node.branches;
            const auto scale     = branches.scale_at(step_.index);
            auto& positive       = evaluate(*branches.positive);
            if (scale == 1.f && !branches.image_only)
                return {{}, denoised(positive)};

            const auto& prediction = positive.prediction;
            if (prediction.output.empty())
                throw std::runtime_error("APG requires model outputs from each branch");
            const auto& neg = matching_raw(*branches.negative, prediction);
            const auto* img = branches.image_only ? &matching_raw(*branches.image_only, prediction) : nullptr;

            auto& guidance = execution_.apg_.try_emplace(&node, branches.scale, branches.image_scale, node.params).first->second;
            sd::guidance::GuidanceInput input;
            input.step            = step_.index;
            input.schedule_size   = step_.schedule_size;
            input.pred_cond       = &prediction.output;
            input.pred_uncond     = img ? img : &neg;
            input.pred_img_uncond = img ? &neg : nullptr;
            guidance.set_guidance_scale(scale);
            auto result = guidance.forward(input, {});
            return {{}, to_denoised(prediction, result.pred)};
        }

        Result slg(const SkipLayerPredictor& node) {
            auto& base          = evaluate(*node.base);
            const auto& pred    = denoised(base);
            const auto& pos     = denoised(*node.positive);
            const auto& skipped = denoised(*node.skipped);
            return {{}, pred + (pos - skipped) * node.scale};
        }

        static bool predictor_supports_tile_crop(const Predictor& predictor) {
            std::set<const Predictor*> visited;
            const auto check = [&](const auto& self, const Predictor& current) -> bool {
                if (!visited.insert(&current).second)
                    return true;
                if (const auto* m = std::get_if<ModelPredictor>(&current.node)) {
                    return sd_version_is_unet(m->dit().version()) &&
                           !m->model->motion &&
                           !m->controls &&
                           !m->ip_adapters &&
                           !m->pulid &&
                           m->references.empty() &&
                           m->condition.c_concat.empty();
                }
                if (const auto* branches = guidance_branches(current)) {
                    return self(self, *branches->positive) &&
                           self(self, *branches->negative) &&
                           (!branches->image_only || self(self, *branches->image_only));
                }
                if (const auto* slg_node = std::get_if<SkipLayerPredictor>(&current.node)) {
                    if (!self(self, *slg_node->base))
                        return false;
                    return slg_node->scale == 0.f || (self(self, *slg_node->positive) && self(self, *slg_node->skipped));
                }
                if (const auto* sw = std::get_if<SwitchPredictor>(&current.node)) {
                    return self(self, *sw->before) && self(self, *sw->after);
                }
                return false;
            };
            return check(check, predictor);
        }

        static Tensor<float> crop_spatial_tensor(const Tensor<float>& src, int64_t tx0, int64_t ty0, int64_t tw, int64_t th) {
            const auto& shape = src.shape();
            const int64_t width  = shape[0];
            const int64_t height = shape[1];
            const size_t plane   = static_cast<size_t>(width) * static_cast<size_t>(height);
            const size_t t_plane = static_cast<size_t>(tw) * static_cast<size_t>(th);
            const size_t outer   = static_cast<size_t>(src.numel()) / plane;
            auto tile_shape      = shape;
            tile_shape[0]        = tw;
            tile_shape[1]        = th;
            Tensor<float> x_tile(tile_shape);
            const float* sp0 = src.data();
            float* dp0       = x_tile.data();
            for (size_t s = 0; s < outer; ++s) {
                const float* sp = sp0 + s * plane;
                float* dp       = dp0 + s * t_plane;
                for (int64_t ly = 0; ly < th; ++ly) {
                    const float* row_src = sp + static_cast<size_t>(ty0 + ly) * static_cast<size_t>(width) + static_cast<size_t>(tx0);
                    float* row_dst       = dp + static_cast<size_t>(ly) * static_cast<size_t>(tw);
                    std::copy_n(row_src, static_cast<size_t>(tw), row_dst);
                }
            }
            return x_tile;
        }

        static bool compute_tile_crop_window(const std::array<float, 4>& box, float margin, int64_t width, int64_t height,
                                             int64_t& tx0, int64_t& ty0, int64_t& tw, int64_t& th) {
            constexpr int64_t kAlign   = 8;
            constexpr int64_t kMinTile = 24;
            const int64_t lx0 = std::max<int64_t>(0, static_cast<int64_t>(std::floor((box[0] - margin) * width)));
            const int64_t lx1 = std::min<int64_t>(width, static_cast<int64_t>(std::ceil((box[2] + margin) * width)));
            const int64_t ly0 = std::max<int64_t>(0, static_cast<int64_t>(std::floor((box[1] - margin) * height)));
            const int64_t ly1 = std::min<int64_t>(height, static_cast<int64_t>(std::ceil((box[3] + margin) * height)));
            auto snap_axis = [&](int64_t lo, int64_t hi, int64_t limit, int64_t& out_lo, int64_t& out_hi) {
                out_lo = (lo / kAlign) * kAlign;
                out_hi = std::min(limit, ((hi + kAlign - 1) / kAlign) * kAlign);
                if (out_hi - out_lo < kMinTile && limit >= kMinTile) {
                    const int64_t need   = kMinTile - (out_hi - out_lo);
                    const int64_t grow_l = std::min(out_lo, ((need / 2 + kAlign - 1) / kAlign) * kAlign);
                    out_lo -= grow_l;
                    out_hi = std::min(limit, out_lo + kMinTile);
                    out_lo = std::max<int64_t>(0, ((out_hi - kMinTile) / kAlign) * kAlign);
                }
            };
            int64_t tx1 = width, ty1 = height;
            snap_axis(lx0, lx1, width, tx0, tx1);
            snap_axis(ly0, ly1, height, ty0, ty1);
            tw = tx1 - tx0;
            th = ty1 - ty0;
            return tw >= kMinTile && th >= kMinTile &&
                   (tw % kAlign) == 0 && (th % kAlign) == 0 &&
                   static_cast<size_t>(tw * th * 4) <= static_cast<size_t>(width * height * 3);
        }

        struct SimpleTileCfg {
            const Predictor* predictor = nullptr;
            const ModelPredictor* pos  = nullptr;
            const ModelPredictor* neg  = nullptr;
            float scale                = 1.f;
            int64_t tx0                = 0;
            int64_t ty0                = 0;
            int64_t tw                 = 0;
            int64_t th                 = 0;
            const std::vector<float>* weight = nullptr;
        };

        bool extract_simple_tile_cfg(const Predictor& branch, SimpleTileCfg& out) const {
            const auto& selected = selected_predictor(branch, sigma_, step_);
            const auto* cfg_node = std::get_if<CfgPredictor>(&selected.node);
            if (!cfg_node || cfg_node->branches.image_only)
                return false;
            out.scale = cfg_node->branches.scale_at(step_.index);
            const auto& p_branch = active_branch(*cfg_node->branches.positive);
            const auto& n_branch = active_branch(*cfg_node->branches.negative);
            out.pos              = std::get_if<ModelPredictor>(&p_branch.node);
            out.neg              = std::get_if<ModelPredictor>(&n_branch.node);
            if (!out.pos || !out.neg || out.pos == out.neg ||
                &out.pos->dit() != &out.neg->dit() || !sd_version_is_unet(out.pos->dit().version()) ||
                !out.pos->resolved_parameterization().compatible_forward(out.neg->resolved_parameterization()) ||
                out.pos->circular_x != out.neg->circular_x || out.pos->circular_y != out.neg->circular_y ||
                out.pos->model->motion || out.neg->model->motion ||
                out.pos->controls || out.neg->controls ||
                out.pos->ip_adapters || out.neg->ip_adapters ||
                out.pos->pulid || out.neg->pulid ||
                out.pos->options.transform || out.neg->options.transform ||
                !out.pos->references.empty() || !out.neg->references.empty() ||
                !out.pos->condition.c_ref_images.empty() || !out.neg->condition.c_ref_images.empty() ||
                !out.pos->condition.c_concat.empty() || !out.neg->condition.c_concat.empty() ||
                !compatible_condition_tensors(out.pos->condition.c_crossattn, out.neg->condition.c_crossattn, 3) ||
                !compatible_condition_tensors(out.pos->condition.c_vector, out.neg->condition.c_vector, 2)) {
                return false;
            }
            return true;
        }

        static Tensor<float> concat_condition_list(const std::vector<const Tensor<float>*>& tensors, size_t rank) {
            if (tensors.empty() || tensors[0]->empty())
                return {};
            auto shape = tensors[0]->shape();
            shape.resize(rank, 1);
            shape.back() = static_cast<int64_t>(tensors.size());
            Tensor<float> result(shape);
            auto it = result.values().begin();
            for (const Tensor<float>* t : tensors)
                it = std::copy(t->values().begin(), t->values().end(), it);
            return result;
        }

        Result regional(const RegionalPredictor& node) {
            const auto& shape = x_.shape();
            if (x_.dim() < 2 || node.regions.empty())
                return {{}, denoised(*node.base)};
            const int64_t width  = shape[0];
            const int64_t height = shape[1];
            const size_t plane   = static_cast<size_t>(width) * static_cast<size_t>(height);
            if (plane == 0)
                return {{}, denoised(*node.base)};

            auto& cached = execution_.resources_->regional_weights[&node];
            if (cached.width != width || cached.height != height || cached.regions.size() != node.regions.size())
                cached = build_regional_weights(node, width, height);

            Tensor<float> blended(shape);
            const size_t outer = static_cast<size_t>(blended.numel()) / plane;
            auto accumulate    = [&](const Tensor<float>& pred, const std::vector<float>& w) {
                if (pred.shape() != shape)
                    throw std::runtime_error("spatial_blend branches must produce matching latent shapes");
                const float* src = pred.data();
                float* dst       = blended.data();
                for (size_t s = 0; s < outer; ++s) {
                    const float* sp = src + s * plane;
                    float* dp       = dst + s * plane;
                    for (size_t i = 0; i < plane; ++i)
                        dp[i] += w[i] * sp[i];
                }
            };

            auto accumulate_tile = [&](const Tensor<float>& tile_pred, int64_t tx0, int64_t ty0, int64_t tw, int64_t th, const std::vector<float>& w) {
                const size_t tile_plane = static_cast<size_t>(tw) * static_cast<size_t>(th);
                const float* src        = tile_pred.data();
                float* dst              = blended.data();
                for (size_t s = 0; s < outer; ++s) {
                    const float* sp = src + s * tile_plane;
                    float* dp       = dst + s * plane;
                    for (int64_t ly = 0; ly < th; ++ly) {
                        const size_t gy_off = static_cast<size_t>(ty0 + ly) * static_cast<size_t>(width) + static_cast<size_t>(tx0);
                        const size_t ly_off = static_cast<size_t>(ly) * static_cast<size_t>(tw);
                        for (int64_t lx = 0; lx < tw; ++lx) {
                            dp[gy_off + static_cast<size_t>(lx)] += w[gy_off + static_cast<size_t>(lx)] * sp[ly_off + static_cast<size_t>(lx)];
                        }
                    }
                }
            };

            auto eval_branch = [&](const Predictor& branch, const std::array<float, 4>& box, float margin, const std::vector<float>& w, bool allow_tile) {
                int64_t tx0 = 0, ty0 = 0, tw = width, th = height;
                if (allow_tile && compute_tile_crop_window(box, margin, width, height, tx0, ty0, tw, th) &&
                    predictor_supports_tile_crop(branch)) {
                    Tensor<float> x_tile = crop_spatial_tensor(x_, tx0, ty0, tw, th);
                    EvaluationState tile_state;
                    Evaluation tile_eval(execution_, x_tile, sigma_, step_, tile_state);
                    accumulate_tile(tile_eval.denoised(branch), tx0, ty0, tw, th, w);
                } else {
                    accumulate(denoised(branch), w);
                }
            };

            std::vector<SimpleTileCfg> batchable_tiles;
            auto enqueue_or_eval = [&](const Predictor& branch, const std::array<float, 4>& box, float margin, const std::vector<float>& w) {
                int64_t tx0 = 0, ty0 = 0, tw = width, th = height;
                if (execution_.resources_->options.batched_cfg && x_.dim() == 4 && x_.shape().back() == 1 &&
                    compute_tile_crop_window(box, margin, width, height, tx0, ty0, tw, th)) {
                    SimpleTileCfg cfg_tile;
                    if (extract_simple_tile_cfg(branch, cfg_tile)) {
                        cfg_tile.predictor = &branch;
                        cfg_tile.tx0       = tx0;
                        cfg_tile.ty0       = ty0;
                        cfg_tile.tw        = tw;
                        cfg_tile.th        = th;
                        cfg_tile.weight    = &w;
                        batchable_tiles.push_back(cfg_tile);
                        return;
                    }
                }
                eval_branch(branch, box, margin, w, true);
            };

            if (cached.base_active)
                enqueue_or_eval(*node.base, cached.base_box, 0.f, cached.base);
            for (size_t k = 0; k < node.regions.size(); ++k) {
                if (cached.region_active[k])
                    enqueue_or_eval(*node.regions[k].predictor, node.regions[k].box,
                                    std::max(1e-4f, node.regions[k].feather * 0.5f), cached.regions[k]);
            }

            // Group equal-sized sub-tile CFG calls into a single batched UNet pass to stream Q8 weights from DRAM once.
            std::vector<bool> handled(batchable_tiles.size(), false);
            for (size_t i = 0; i < batchable_tiles.size(); ++i) {
                if (handled[i])
                    continue;
                std::vector<size_t> group{i};
                const auto& ref = batchable_tiles[i];
                for (size_t j = i + 1; j < batchable_tiles.size(); ++j) {
                    if (!handled[j] &&
                        batchable_tiles[j].tw == ref.tw && batchable_tiles[j].th == ref.th &&
                        &batchable_tiles[j].pos->dit() == &ref.pos->dit() &&
                        batchable_tiles[j].pos->resolved_parameterization().compatible_forward(ref.pos->resolved_parameterization()) &&
                        batchable_tiles[j].pos->circular_x == ref.pos->circular_x &&
                        batchable_tiles[j].pos->circular_y == ref.pos->circular_y) {
                        group.push_back(j);
                    }
                }
                if (group.size() >= 2) {
                    auto& resources = *execution_.resources_;
                    std::vector<Tensor<float>> x_crops;
                    std::vector<const Tensor<float>*> cross_ptrs;
                    std::vector<const Tensor<float>*> vec_ptrs;
                    x_crops.reserve(group.size());
                    cross_ptrs.reserve(group.size() * 2);
                    vec_ptrs.reserve(group.size() * 2);
                    bool can_batch = true;
                    for (size_t idx : group) {
                        const auto& item = batchable_tiles[idx];
                        resources.prepare_predictor(*item.pos);
                        resources.prepare_predictor(*item.neg);
                        for (const auto* m : {item.pos, item.neg}) {
                            const auto c_it = resources.caches.find(&m->resolved_parameterization());
                            if (c_it != resources.caches.end() && c_it->second.enabled())
                                can_batch = false;
                        }
                        if (!can_batch)
                            break;
                        x_crops.push_back(crop_spatial_tensor(x_, item.tx0, item.ty0, item.tw, item.th));
                        cross_ptrs.push_back(&item.pos->condition.c_crossattn);
                        cross_ptrs.push_back(&item.neg->condition.c_crossattn);
                        if (!item.pos->condition.c_vector.empty()) {
                            vec_ptrs.push_back(&item.pos->condition.c_vector);
                            vec_ptrs.push_back(&item.neg->condition.c_vector);
                        }
                    }
                    if (can_batch) {
                        for (size_t idx : group)
                            handled[idx] = true;
                        std::vector<int64_t> batch_shape = x_crops[0].shape();
                        batch_shape.back()               = static_cast<int64_t>(group.size() * 2);
                        Tensor<float> x_batch(batch_shape);
                        auto x_it = x_batch.values().begin();
                        for (const auto& xt : x_crops) {
                            x_it = std::copy(xt.values().begin(), xt.values().end(), x_it);
                            x_it = std::copy(xt.values().begin(), xt.values().end(), x_it);
                        }
                        SDCondition cond{concat_condition_list(cross_ptrs, 3), concat_condition_list(vec_ptrs, 2), {}};
                        auto& dit = ref.pos->dit();
                        models::CircularAxesScope circular_axes(dit, ref.pos->circular_x, ref.pos->circular_y);
                        sd::ParallelScope tensor_scope(dit.tensor_executor.get());
                        auto pred = dit.predict_diffusion(x_batch, ref.pos->resolved_parameterization(), sigma_, cond, {},
                                                          ref.pos->options, step_);
                        if (pred.output.empty())
                            throw std::runtime_error("batched regional diffusion prediction failed");
                        auto chunks = sd::ops::chunk(pred.output, group.size() * 2, 3);
                        for (size_t g = 0; g < group.size(); ++g) {
                            const auto& item   = batchable_tiles[group[g]];
                            Tensor<float> pos_d = x_crops[g] * pred.skip_scale + chunks[g * 2] * pred.output_scale;
                            Tensor<float> neg_d = x_crops[g] * pred.skip_scale + chunks[g * 2 + 1] * pred.output_scale;
                            Tensor<float> gui_d = (item.scale == 1.f) ? std::move(pos_d) : (neg_d + (pos_d - neg_d) * item.scale);
                            accumulate_tile(gui_d, item.tx0, item.ty0, item.tw, item.th, *item.weight);
                        }
                        continue;
                    }
                }
                handled[i] = true;
                Tensor<float> x_tile = crop_spatial_tensor(x_, ref.tx0, ref.ty0, ref.tw, ref.th);
                EvaluationState tile_state;
                Evaluation tile_eval(execution_, x_tile, sigma_, step_, tile_state);
                accumulate_tile(tile_eval.denoised(*ref.predictor), ref.tx0, ref.ty0, ref.tw, ref.th, *ref.weight);
            }

            // Variance-preserving high-pass residual restoration across feathered blend overlaps.
            if (!cached.inv_l2.empty() && width >= 3 && height >= 3) {
                Tensor<float> sharp(blended);
                const float* src0 = blended.data();
                float* dst0       = sharp.data();
                for (size_t s = 0; s < outer; ++s) {
                    const float* sp = src0 + s * plane;
                    float* dp       = dst0 + s * plane;
                    for (int64_t iy = 1; iy + 1 < height; ++iy) {
                        const size_t row = static_cast<size_t>(iy) * static_cast<size_t>(width);
                        for (int64_t ix = 1; ix + 1 < width; ++ix) {
                            const size_t idx  = row + static_cast<size_t>(ix);
                            const float boost = cached.inv_l2[idx];
                            if (boost <= 1.01f)
                                continue;
                            const float mean3 = (sp[idx - width - 1] + sp[idx - width] + sp[idx - width + 1] +
                                                 sp[idx - 1]         + sp[idx]         + sp[idx + 1] +
                                                 sp[idx + width - 1] + sp[idx + width] + sp[idx + width + 1]) * (1.f / 9.f);
                            dp[idx]           = mean3 + boost * (sp[idx] - mean3);
                        }
                    }
                }
                blended = std::move(sharp);
            }
            return {{}, std::move(blended)};
        }

        Result& evaluate(const Predictor& predictor) {
            const auto& selected = selected_predictor(predictor, sigma_, step_);
            if (&selected != &predictor)
                return evaluate(selected);

            auto found = results_.find(&predictor);
            if (found != results_.end())
                return found->second;

            Result result;
            if (const auto* model = std::get_if<ModelPredictor>(&predictor.node)) {
                result.prediction = execution_.resources_->predict_model(*model, x_, sigma_, step_, state_);
            } else if (const auto* node = std::get_if<CfgPredictor>(&predictor.node)) {
                result = cfg(node->branches);
            } else if (const auto* node = std::get_if<ApgPredictor>(&predictor.node)) {
                result = apg(*node);
            } else if (const auto* node = std::get_if<RegionalPredictor>(&predictor.node)) {
                result = regional(*node);
            } else {
                result = slg(std::get<SkipLayerPredictor>(predictor.node));
            }
            return results_.emplace(&predictor, std::move(result)).first->second;
        }

    public:
        Evaluation(PredictionExecution& execution, const Tensor<float>& x, float sigma, const models::DiffusionPredictionStep& step, EvaluationState& state)
            : execution_(execution), x_(x), sigma_(sigma), step_(step), state_(state), unconditional_(execution.resources_->options.need_unconditional ? unconditional_predictor(execution.root_, sigma, step) : nullptr) {}

        sd::guidance::GuiderOutput run(bool need_unconditional) {
            auto& result = evaluate(execution_.root_);
            sd::guidance::GuiderOutput output;
            if (need_unconditional) {
                if (!unconditional_)
                    throw std::runtime_error("CFG++ requires a predictor with an unconditional branch");
                output.pred_uncond = denoised(*unconditional_);
            }
            denoised(result);
            output.pred = std::move(result.denoised);
            return output;
        }
    };

    sd::guidance::GuiderOutput PredictionExecution::evaluate(const Tensor<float>& x, float sigma, const models::DiffusionPredictionStep& step) {
        auto& resources = *resources_;
        EvaluationState state;
        if (!resources.options.cache || resources.options.cache->mode == SD_CACHE_DISABLED)
            return Evaluation(*this, x, sigma, step, state).run(resources.options.need_unconditional);
        auto active = active_prediction(root_, sigma, step, resources.options.need_unconditional);
        for (const auto* leaf : active.models) {
            const auto windows = resources.windows.find(leaf);
            if (windows != resources.windows.end()) {
                const auto append = [&](const auto& entries) {
                    for (const auto& entry : entries)
                        active.conditioning.push_back(entry.range.active(sigma));
                };
                append(windows->second.controls);
                append(windows->second.ip_adapters);
                append(windows->second.pulid);
            }
        }
        auto predicted = resources.spectrum.predict(active, x.shape(), step);
        if (!predicted.empty()) {
            sd::guidance::GuiderOutput result;
            result.pred = std::move(predicted);
            return result;
        }
        for (auto& [parameterization, cache] : resources.caches) {
            std::vector<const void*> conditions;
            for (const auto* leaf : active.models)
                if (&leaf->resolved_parameterization() == parameterization)
                    conditions.push_back(&leaf->condition);
            cache.retain_conditions(conditions);
            state.caches.try_emplace(parameterization, cache, step.solver_index, sigma);
        }
        auto result = Evaluation(*this, x, sigma, step, state).run(resources.options.need_unconditional);
        resources.spectrum.record(result.pred, step);
        return result;
    }

    void PredictionExecution::log_cache_summary() const {
        for (const auto& [parameterization, cache] : resources_->caches)
            sd_sample::log_condition_cache_summary(cache, resources_->sigmas.size() - 1);
        resources_->spectrum.log_summary();
    }
}  // namespace sd::dgl::ops
