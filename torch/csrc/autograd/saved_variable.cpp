#include <torch/csrc/autograd/saved_variable.h>

#include <torch/csrc/autograd/anomaly_mode.h>
#include <torch/csrc/autograd/edge.h>
#include <torch/csrc/autograd/engine.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/grad_mode.h>
#include <torch/csrc/autograd/variable.h>

#include <ATen/Tensor.h>

#include <memory>
#include <sstream>

#ifdef OVERTORCH_CUDA
#include <ATen/Functions.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <limits>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using c10::cuda::CUDAStream;
using at::cuda::CUDAEvent;

struct Settings {
  size_t offload_threshold_bytes;
  size_t pinned_host_budget_bytes;
  size_t warmup_retention_budget_bytes;
  size_t shared_gpu_budget_bytes;
  size_t prefetch_window;
  size_t prefetch_cache_max_entries;
};

struct Sample {
  size_t logical_bytes;
  size_t storage_bytes;

  bool operator==(const Sample& other) const {
    return logical_bytes == other.logical_bytes && storage_bytes == other.storage_bytes;
  }
};

struct Pattern {
  std::vector<Sample> saves;
  std::vector<size_t> requests;
};

struct Statistics {
  size_t retained_activation_count = 0;
  size_t d2h_count = 0;
  size_t pinned_d2h_count = 0;
  size_t prefetch_issued = 0;
  size_t prefetch_used = 0;
  size_t demand_restorations = 0;
  size_t peak_shared_gpu_bytes = 0;
  size_t peak_prefetch_entries = 0;
};

bool fits(size_t used, size_t bytes, size_t budget) {
  return used <= budget && bytes <= budget - used;
}

class PinnedHostPool {
 public:
  struct Buffer {
    void* data;
    size_t capacity;
    CUDAEvent pending;
    bool checked_out = true;
  };

  Buffer* acquire(size_t bytes, size_t pinned_host_budget_bytes) {
    if (bytes > pinned_host_budget_bytes) {
      return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& buffer : buffers_) {
      if (!buffer.checked_out && buffer.capacity >= bytes &&
          buffer.pending.query() && allocated_bytes_ <= pinned_host_budget_bytes) {
        buffer.checked_out = true;
        return &buffer;
      }
    }
    for (auto it = buffers_.begin();
         !fits(allocated_bytes_, bytes, pinned_host_budget_bytes) &&
         it != buffers_.end();) {
      if (it->checked_out || !it->pending.query()) {
        ++it;
        continue;
      }
      C10_CUDA_CHECK(cudaFreeHost(it->data));
      allocated_bytes_ -= it->capacity;
      it = buffers_.erase(it);
    }
    if (!fits(allocated_bytes_, bytes, pinned_host_budget_bytes)) {
      return nullptr;
    }

    buffers_.push_back({nullptr, bytes});
    auto& buffer = buffers_.back();
    auto status = cudaHostAlloc(&buffer.data, bytes, cudaHostAllocPortable);
    if (status != cudaSuccess) {
      buffers_.pop_back();
      if (status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported) {
        (void)cudaGetLastError();
        return nullptr;
      }
      C10_CUDA_CHECK(status);
    }
    allocated_bytes_ += bytes;
    return &buffer;
  }

  void trim() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = buffers_.begin(); it != buffers_.end();) {
      if (it->checked_out || !it->pending.query()) {
        ++it;
        continue;
      }
      C10_CUDA_CHECK(cudaFreeHost(it->data));
      allocated_bytes_ -= it->capacity;
      it = buffers_.erase(it);
    }
  }

  void release(Buffer* buffer, CUDAEvent&& pending) {
    std::lock_guard<std::mutex> lock(mutex_);
    buffer->pending = std::move(pending);
    buffer->checked_out = false;
  }

 private:
  std::mutex mutex_;
  std::list<Buffer> buffers_;
  size_t allocated_bytes_ = 0;
};

struct Iteration;

struct DeviceState {
  explicit DeviceState(c10::DeviceIndex index)
      : d2h(c10::cuda::getStreamFromPool(false, index)),
        h2d(c10::cuda::getStreamFromPool(false, index)) {}

  CUDAStream d2h;
  CUDAStream h2d;
  std::mutex mutex;
  size_t shared_gpu_bytes = 0;
  size_t prefetch_entries = 0;
  Pattern pattern_table;
  std::shared_ptr<Iteration> active;

  bool reserve(size_t bytes, size_t budget, bool prefetch, size_t entry_limit,
               Statistics& stats) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!fits(shared_gpu_bytes, bytes, budget) ||
        (prefetch && prefetch_entries >= entry_limit)) {
      return false;
    }
    shared_gpu_bytes += bytes;
    prefetch_entries += prefetch;
    stats.peak_shared_gpu_bytes =
        std::max(stats.peak_shared_gpu_bytes, shared_gpu_bytes);
    stats.peak_prefetch_entries =
        std::max(stats.peak_prefetch_entries, prefetch_entries);
    return true;
  }

  void release(size_t bytes, bool prefetch) {
    std::lock_guard<std::mutex> lock(mutex);
    shared_gpu_bytes -= bytes;
    prefetch_entries -= prefetch;
  }
};

struct Activation;

struct Iteration {
  Iteration(DeviceState& device, Settings settings, bool profiling, bool calibration)
      : device(device),
        settings(settings),
        profiling(profiling),
        calibration(calibration),
        expected(device.pattern_table),
        retain_plan(expected.saves.size(), false),
        request_position(expected.saves.size(), std::numeric_limits<size_t>::max()) {
    size_t bytes = 0;
    for (auto index : expected.requests) {
      const auto sample = expected.saves[index];
      if (profiling || sample.logical_bytes < settings.offload_threshold_bytes) {
        continue;
      }
      if (!fits(bytes, sample.storage_bytes, settings.shared_gpu_budget_bytes)) {
        break;
      }
      retain_plan[index] = true;
      bytes += sample.storage_bytes;
    }
    // Prefetch also needs the request positions after the retention prefix.
    for (size_t pos = 0; pos < expected.requests.size(); ++pos) {
      request_position[expected.requests[pos]] = pos;
    }
  }

  DeviceState& device;
  Settings settings;
  bool profiling;
  bool calibration;
  Pattern expected;
  std::vector<bool> retain_plan;
  std::vector<size_t> request_position;
  bool pattern_matches = true;
  Pattern observed;
  std::unordered_map<size_t, std::weak_ptr<Activation>> offload_map;
  std::mutex mutex;
  Statistics stats;
};

struct Runtime {
  std::mutex mutex;
  PinnedHostPool host_pool;
  std::unordered_map<int, std::unique_ptr<DeviceState>> devices;
};

Runtime& runtime() {
  // Runtime state has process lifetime, including during autograd teardown.
  static auto* state = new Runtime();
  return *state;
}

thread_local std::shared_ptr<Iteration> current_iteration;
thread_local std::vector<Sample> calibration_samples;
thread_local std::string runtime_error;

struct Activation {
  Activation(std::shared_ptr<Iteration> iteration, size_t index, const at::Tensor& tensor)
      : iteration(std::move(iteration)),
        index(index),
        sizes(tensor.sizes().vec()),
        strides(tensor.strides().vec()),
        options(tensor.options()),
        bytes(tensor.nbytes()) {}

  ~Activation() {
    if (retained_bytes) {
      iteration->device.release(retained_bytes, false);
    }
    if (prefetch_cache.defined()) {
      iteration->device.release(bytes, true);
    }
    if (host_buffer) {
      runtime().host_pool.release(host_buffer, h2d_done.isCreated()
          ? std::move(h2d_done) : std::move(d2h_done));
    }
  }

  std::shared_ptr<Iteration> iteration;
  size_t index;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  at::TensorOptions options;
  size_t bytes;
  bool requested = false;
  size_t retained_bytes = 0;
  at::Tensor retained;
  at::Tensor prefetch_cache;
  at::Tensor pageable_host;
  PinnedHostPool::Buffer* host_buffer = nullptr;
  CUDAEvent d2h_done;
  CUDAEvent h2d_done;

  void retain_on_gpu(const at::Tensor& tensor, CUDAStream compute, size_t storage_bytes) {
    retained_bytes = storage_bytes;
    retained = tensor.tensor_data();
    d2h_done.record(compute);
    ++iteration->stats.retained_activation_count;
  }

  void offload(const at::Tensor& tensor, CUDAStream compute) {
    auto& device = iteration->device;
    host_buffer = runtime().host_pool.acquire(bytes, iteration->settings.pinned_host_budget_bytes);
    if (!host_buffer) {
      pageable_host = at::empty({static_cast<int64_t>(bytes)}, at::TensorOptions().dtype(at::kByte));
    }
    CUDAEvent ready;
    ready.record(compute);
    ready.block(device.d2h);
    c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(), device.d2h);
    auto* destination = host_buffer ? host_buffer->data : pageable_host.data_ptr();
    C10_CUDA_CHECK(cudaMemcpyAsync(
        destination, tensor.const_data_ptr(), bytes, cudaMemcpyDeviceToHost, device.d2h));
    d2h_done.record(device.d2h);
    if (!host_buffer) {
      d2h_done.synchronize();
    }
    ++iteration->stats.d2h_count;
    iteration->stats.pinned_d2h_count += host_buffer != nullptr;
  }

  at::Tensor restore() {
    auto& device = iteration->device;
    c10::cuda::CUDAStreamGuard guard(device.h2d);
    auto result = at::empty_strided(sizes, strides, options);
    d2h_done.block(device.h2d);
    const auto* source = host_buffer ? host_buffer->data : pageable_host.const_data_ptr();
    C10_CUDA_CHECK(cudaMemcpyAsync(
        result.data_ptr(), source, bytes, cudaMemcpyHostToDevice, device.h2d));
    h2d_done.record(device.h2d);
    if (!host_buffer) {
      h2d_done.synchronize();
    }
    return result;
  }

  void prefetch() {
    auto& device = iteration->device;
    const auto& settings = iteration->settings;
    if (requested || retained.defined() || prefetch_cache.defined() || !host_buffer ||
        !device.reserve(bytes, settings.shared_gpu_budget_bytes, true,
                        settings.prefetch_cache_max_entries, iteration->stats)) {
      return;
    }
    try {
      prefetch_cache = restore();
      ++iteration->stats.prefetch_issued;
    } catch (const c10::OutOfMemoryError&) {
      device.release(bytes, true);
    } catch (...) {
      device.release(bytes, true);
      throw;
    }
  }

  at::Tensor unpack() {
    auto& step = *iteration;
    std::lock_guard<std::mutex> lock(step.mutex);
    const auto compute = c10::cuda::getCurrentCUDAStream(step.device.h2d.device_index());
    const bool first_request = !requested;
    requested = true;
    if (first_request && step.profiling) {
      step.observed.requests.push_back(index);
    }

    at::Tensor result;
    if (retained.defined()) {
      d2h_done.block(compute);
      result = retained;
    } else {
      if (prefetch_cache.defined()) {
        result = std::move(prefetch_cache);
        step.device.release(bytes, true);
        ++step.stats.prefetch_used;
      } else {
        result = restore();
        ++step.stats.demand_restorations;
      }
      h2d_done.block(compute);
    }
    c10::cuda::CUDACachingAllocator::recordStream(result.storage().data_ptr(), compute);

    if (first_request && !step.profiling && step.pattern_matches &&
        index < step.request_position.size()) {
      auto pos = step.request_position[index];
      const auto& requests = step.expected.requests;
      if (pos < requests.size()) {
        const auto window = std::min(step.settings.prefetch_window, requests.size() - pos - 1);
        for (size_t offset = 1; offset <= window; ++offset) {
          auto it = step.offload_map.find(requests[pos + offset]);
          if (it != step.offload_map.end()) {
            if (auto candidate = it->second.lock()) {
              candidate->prefetch();
            }
          }
        }
      }
    }
    return result;
  }
};

struct OverTorchHooks final : torch::autograd::SavedVariableHooks {
  explicit OverTorchHooks(std::shared_ptr<Activation> entry) : entry(std::move(entry)) {}

  void call_pack_hook(const at::Tensor&) override {
    TORCH_INTERNAL_ASSERT(false, "OverTorch stores activations during forward");
  }

  at::Tensor call_unpack_hook() override {
    return entry->unpack();
  }

  std::shared_ptr<Activation> entry;
};

std::unique_ptr<OverTorchHooks> save_activation(const at::Tensor& tensor) {
  auto step = current_iteration;
  if (!step || !tensor.is_cuda() || tensor.device().index() != step->device.d2h.device_index() ||
      tensor.layout() != c10::kStrided || !tensor.is_non_overlapping_and_dense() ||
      tensor.is_conj() || tensor.is_neg() || tensor.nbytes() == 0 ||
      tensor.storage().allocator() != c10::cuda::CUDACachingAllocator::get()) {
    return nullptr;
  }

  std::lock_guard<std::mutex> lock(step->mutex);
  const Sample sample{tensor.nbytes(), tensor.storage().nbytes()};
  const auto index = step->observed.saves.size();
  step->observed.saves.push_back(sample);
  step->pattern_matches = step->pattern_matches && index < step->expected.saves.size() &&
      sample == step->expected.saves[index];
  if (sample.logical_bytes < step->settings.offload_threshold_bytes) {
    return nullptr;
  }

  auto entry = std::make_shared<Activation>(step, index, tensor);
  c10::cuda::CUDAGuard guard(tensor.device());
  const auto compute = c10::cuda::getCurrentCUDAStream(tensor.device().index());
  auto& settings = step->settings;
  const bool planned = step->profiling || (step->pattern_matches && step->retain_plan[index]);
  const auto retention_budget = step->profiling
      ? std::min(settings.warmup_retention_budget_bytes, settings.shared_gpu_budget_bytes)
      : settings.shared_gpu_budget_bytes;
  if (planned && !step->calibration &&
      step->device.reserve(sample.storage_bytes, retention_budget, false,
                           settings.prefetch_cache_max_entries, step->stats)) {
    entry->retain_on_gpu(tensor, compute, sample.storage_bytes);
  } else {
    entry->offload(tensor, compute);
  }
  step->offload_map.emplace(index, entry);
  return std::make_unique<OverTorchHooks>(std::move(entry));
}

template <typename F>
int run_overtorch(F&& operation) {
  try {
    operation();
    return 0;
  } catch (const std::exception& error) {
    runtime_error = error.what();
    return -1;
  }
}

} // namespace

extern "C" TORCH_API const char* overtorch_error() {
  return runtime_error.c_str();
}

extern "C" TORCH_API int overtorch_begin_iteration(
    int device, int epoch, bool calibration, const Settings* settings) {
  return run_overtorch([&] {
    TORCH_CHECK(!current_iteration, "OverTorch iteration scopes cannot be nested");
    TORCH_CHECK(device >= 0 && device < c10::cuda::device_count(), "Invalid CUDA device");
    TORCH_CHECK(epoch >= 0 && (!calibration || epoch == 0), "Invalid OverTorch epoch");
    auto& state = runtime();
    std::lock_guard<std::mutex> lock(state.mutex);
    auto& slot = state.devices[device];
    if (!slot) {
      slot = std::make_unique<DeviceState>(static_cast<c10::DeviceIndex>(device));
    }
    TORCH_CHECK(!slot->active, "OverTorch supports one active iteration per CUDA device");
    current_iteration = std::make_shared<Iteration>(*slot, *settings, epoch == 0, calibration);
    slot->active = current_iteration;
  });
}

extern "C" TORCH_API int overtorch_end_iteration(
    bool completed, Statistics* stats, size_t* sample_count) {
  return run_overtorch([&] {
    TORCH_CHECK(current_iteration, "No active OverTorch iteration");
    auto step = std::move(current_iteration);
    std::lock_guard<std::mutex> state_lock(runtime().mutex);
    step->device.active.reset();
    std::lock_guard<std::mutex> step_lock(step->mutex);
    *stats = step->stats;
    *sample_count = 0;
    if (!completed) {
      return;
    }
    if (step->calibration) {
      calibration_samples = step->observed.saves;
      *sample_count = calibration_samples.size();
    }
    if (step->profiling && !step->observed.requests.empty() &&
        (step->calibration || step->device.pattern_table.requests.empty())) {
      step->device.pattern_table = std::move(step->observed);
    }
  });
}

extern "C" TORCH_API int overtorch_trim_pinned_pool() {
  return run_overtorch([] { runtime().host_pool.trim(); });
}

extern "C" TORCH_API void overtorch_calibration_data(Sample* samples) {
  std::copy(calibration_samples.begin(), calibration_samples.end(), samples);
  calibration_samples.clear();
}
#endif // OVERTORCH_CUDA

namespace torch::autograd {

SavedVariable::SavedVariable(
    const Variable& variable,
    bool is_output,
    bool is_inplace_on_view) {
  if (variable.defined()) {
    // Note [Inference tensor cannot be saved for backward]
    // Invariant:
    //   You can't save an inference tensor for backwards.
    // If an inference tensor was saved for backward in an autograd session and
    // then you reenter inference mode and make an inplace update to the tensor
    // without bumping version_counter, it'll lead to silent wrong result when
    // you do backward() for the previous autograd session.  Technically we
    // don't have to check here since it'll fail when querying `current_version`
    // on the inference tensor, but we can give a much better error message
    // here.
    //
    // Note in the documentation we say "inference tensor cannot participate
    // in autograd" which is more restrictive than the invariant.  In practice
    // the check is more permissive and only error out when an inference tensor
    // is saved for backward.  Whether a tensor is saved for backward is
    // determined by derivative formula and thus varies op by op, so by saying
    // "no inference tensor in autograd" it's easier for users to understand and
    // follow.
    TORCH_CHECK(
        !variable.is_inference(),
        "Inference tensors cannot be saved for backward. To work around "
        "you can make a clone to get a normal tensor and use it in autograd.")

    was_default_constructed_ = false;
    saved_version_ = variable._version();
    is_leaf_ = variable.is_leaf();
    is_output_ = is_output;
    is_inplace_on_view_ = is_inplace_on_view;

    if (is_inplace_on_view) {
      TORCH_INTERNAL_ASSERT(!is_leaf_ && is_output);
      weak_grad_fn_ = variable.grad_fn();
    }

    auto maybe_hooks = get_default_hooks();

    // Avoid wrapped numbers from being leaked to the user
    if (maybe_hooks && !variable.unsafeGetTensorImpl()->is_wrapped_number()) {
      save_metadata(variable);
      set_hooks_and_pack_data(std::move(maybe_hooks), variable);
      return;
    }

#ifdef OVERTORCH_CUDA
    if (!is_output && !is_leaf_ && variable.requires_grad()) {
      if (auto activation = save_activation(variable)) {
        save_metadata(variable);
        hooks_ = std::move(activation);
        is_offloaded_ = true;
        return;
      }
    }
#endif

    // If the variable is a leaf or is not an output, we can safely save the
    // original variable without running the risk of reference cycles.
    // 1. If the variable is not an output, its grad_fn has already been fully
    // created and in particular will be a different Node than the one
    // we are currently constructing (the one that owns this SavedVariable).
    // 2. If the variable is a leaf, it only has weak reference to the
    // grad_accumulator which cannot create a cycle. In those cases, we save the
    // original variable and don't need further processing.
    if (!is_output || is_leaf_) {
      saved_original_ = true;
      data_ = variable;
      return;
    }

    save_metadata(variable);

    // Only do this if we actually need to.
    data_ = variable.tensor_data();
  }
}

void SavedVariable::save_metadata(const Variable& data) {
  // Save output number, version counter and fw_grad if needed

  output_nr_ = data.output_nr();
  if (data.defined()) {
    version_counter_ = impl::version_counter(data);
  }

  if (is_leaf_) {
    grad_accumulator_ = impl::grad_accumulator(data);
    requires_grad_ = data.requires_grad();
  } else if (!is_output_) {
    grad_fn_ = data.grad_fn();
  }

  // TODO(albanD) This needs to be updated when moving to multiple levels
  const auto& fw_grad = data._fw_grad(/* level */ 0);
  if (fw_grad.defined()) {
    fw_grad_ = std::make_shared<ForwardGrad>();
    fw_grad_->set_value(fw_grad, /* level */ 0);
  }
}

std::unique_ptr<SavedVariableHooks> SavedVariable::get_default_hooks() {
  return Engine::get_default_engine().get_default_saved_variable_hooks();
}

void SavedVariable::reset_data() {
  hooks_.reset();
  is_offloaded_ = false;
  grad_fn_.reset();
  data_.reset();
}

SavedVariable::SavedVariable(
    const std::optional<Variable>& variable,
    bool is_output,
    bool is_inplace_on_view)
    : SavedVariable(
          variable.has_value() ? *variable : Variable(),
          is_output,
          is_inplace_on_view) {}

Variable SavedVariable::unpack(std::shared_ptr<Node> saved_for) const {
  if (was_default_constructed_) {
    return Variable();
  }

  if (!data_.defined()) {
    TORCH_CHECK(hooks_, ERR_BACKWARD_TWICE);
  }

  // We want grad_fn here to provide the most helpful debug message to the user
  // if versions don't match

  auto grad_fn = is_inplace_on_view_ ? weak_grad_fn_.lock()
      : !hooks_ ? saved_original_ ? data_.grad_fn() : nullptr
                : grad_fn_;

  if (!is_leaf_ && !grad_fn) {
    // This issue was introduced when we added logic to save the original
    // because now we rely on data_.grad_fn(), but can be unreliable if the
    // autograd_meta of that saved tensor is cleared with an in-place detach.
    // As a simple fix, we choose to disallow that behavior here even though
    // it makes behavior inconsistent depending on whether you are saving
    // input or output.
    TORCH_CHECK(
        saved_for,
        "Trying to use a saved tensor that has been detached in-place, i.e. with .detach_()."
        "This is not supported, please use out-of-place `.detach()` instead");
    grad_fn = std::move(saved_for);
  }

  if (is_offloaded_) {
    TORCH_CHECK(
        saved_version_ == version_counter_.current_version(),
        "one of the variables needed for gradient computation has been modified "
        "by an inplace operation: expected version ",
        saved_version_,
        ", found version ",
        version_counter_.current_version());
  }

  // Only check version counter in the case without hooks
  // If user provides hooks, we can't track versions through the hooks
  if (!hooks_) {
    auto current_version = impl::version_counter(data_).current_version();

    if (saved_version_ != current_version) {
      std::stringstream message;
      message
          << "one of the variables needed for gradient computation has been "
             "modified by an inplace operation: ["
          << data_.toString() << " ";
      if (data_.is_nested()) {
        message << data_._nested_tensor_size() << "]";
      } else {
        message << data_.sizes() << "]";
      }
      if (grad_fn) {
        message << ", which is output " << output_nr_ << " of "
                << grad_fn->name() << ",";
      }
      message << " is at version " << current_version << "; expected version "
              << saved_version_ << " instead.";
      if (!AnomalyMode::is_enabled()) {
        message << " Hint: enable anomaly detection to find the operation "
                   "that failed to compute its gradient, with torch.autograd."
                   "set_detect_anomaly(True).";
      } else {
        message
            << " Hint: the backtrace further above shows the operation "
               "that failed to compute its gradient. The variable in question "
               "was changed in there or anywhere later. Good luck!";
      }
      TORCH_CHECK(false, message.str());
    }
  }

  // The version counter is correct.
  // Additionally, if we deal with a non-leaf variable, we have its correct
  // grad_fn.

  // If we have the original variable, we simply return it
  if (!hooks_ && saved_original_) {
    return data_;
  }

  auto data = hooks_ ? hooks_->call_unpack_hook() : data_;

  if (!grad_fn && !requires_grad_ && !data.requires_grad() &&
      !(fw_grad_ && !fw_grad_->empty())) {
    // Avoid detaching if we don't need to.
    return data;
  }

  // NB: saved views are unpacked as normal Variables (not views) even though
  // they still share the same storage. This works only because we never call
  // in-place functions on unpacked variables.
  Variable var;
  if (grad_fn) {
    var = make_variable(data, Edge(std::move(grad_fn), output_nr_));
  } else {
    var = make_variable(data, requires_grad_);
  }

  impl::set_grad_accumulator(var, grad_accumulator_);
  impl::set_version_counter(
      var, is_offloaded_ ? version_counter_ : impl::version_counter(data));

  // NB: var here is never a view so there is no need to make anything special
  // for the case where the saved Tensor was a view. This whole argument relies
  // on the fact that the Tensor returned by this function is never
  // modified in-place.
  if (fw_grad_ && !fw_grad_->empty()) {
    // TODO(albanD) This needs to be updated when moving to multiple levels
    auto new_fw_grad = fw_grad_->value(/* level */ 0);
    var._set_fw_grad(new_fw_grad, /* level */ 0, /* is_inplace_op */ false);
  }

  return var;
}

void SavedVariable::set_hooks_and_pack_data(
    std::unique_ptr<SavedVariableHooks>&& hooks,
    const Variable& data) {
  hooks_ = std::move(hooks);
  at::NoGradGuard guard;
  const auto version = impl::version_counter(data).current_version();
  hooks_->call_pack_hook(saved_original_ ? data.detach() : data);
  TORCH_CHECK(
      version == impl::version_counter(data).current_version(),
      "A saved tensor pack hook is modifying its input in place. "
      "Tensors provided as input to pack hook can not be modified by "
      "in-place operations as this can lead to unexpected side-effects. "
      "Please open an issue if you need to perform in-place operations on "
      "the input to a pack hook.");
}

void SavedVariable::register_hooks(
    std::unique_ptr<SavedVariableHooks>&& hooks) {
  TORCH_INTERNAL_ASSERT(hooks);
  if (is_offloaded_) {
    auto data = unpack();
    hooks_.reset();
    is_offloaded_ = false;
    set_hooks_and_pack_data(std::move(hooks), data);
    return;
  }
  TORCH_CHECK(
      !hooks_,
      "Calling register_hooks on a saved tensor whose hooks have already been set. "
      "Hint: only one pair of hooks is allowed at a time.");
  if (!data_.defined()) {
    if (!was_default_constructed_) {
      TORCH_CHECK(
          false,
          "Calling register_hooks on a saved tensor after it has been freed. "
          "Saved intermediate values of the graph are freed when you call "
          ".backward() or autograd.grad(). Specify retain_graph=True if you "
          "need to backward through the graph a second time or if you need to "
          "access saved variables after calling backward.");
    } else {
      TORCH_CHECK(
          false,
          "Calling register_hooks on a saved tensor with value None is forbidden");
    }
  }
  // If we didn't save the original variable, we already saved metadata
  if (saved_original_) {
    save_metadata(data_);
  }
  set_hooks_and_pack_data(std::move(hooks), data_);
  data_.reset();
}

const char* ERR_BACKWARD_TWICE =
    "Trying to backward through the graph a second time (or directly access saved "
    "tensors after they have already been freed). Saved intermediate values "
    "of the graph are freed when you call .backward() or autograd.grad(). Specify "
    "retain_graph=True if you need to backward through the graph a second time or "
    "if you need to access saved tensors after calling backward.";

} // namespace torch::autograd
