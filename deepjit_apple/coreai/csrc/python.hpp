#pragma once

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <deep_jit/backend/coreai/backend.hpp>
#include "host.hpp"

namespace deep_jit::coreai {

inline py::module_ bridge() {
    return py::module_::import("deepjit_apple.coreai._bridge");
}

inline CompilerOptions::Author author(Handle builder) {
    return [builder = std::move(builder)](const auto& path, const auto& source, const auto& flags) {
        py::gil_scoped_acquire gil;
        if (!*builder)
            throw std::runtime_error("Core AI host is closed");
        bridge().attr("save")(path.string(), source, *builder, flags);
    };
}

inline Tensor tensor(const py::array& value) {
    auto array = py::array::ensure(value, py::array::c_style);
    if (!array || !array.dtype().attr("isnative").cast<bool>())
        throw py::type_error("expected a native-endian NumPy tensor");
    std::vector<std::ptrdiff_t> shape(array.shape(), array.shape() + array.ndim());
    return Tensor(py::str(array.dtype().attr("name")), shape, array.data(), array.nbytes());
}

// An SDK NDArray and a Swift NDArray cannot borrow each other's mutable
// storage. Only the explicit Python SDK adapter accepts SDK state.
struct PythonKernel {
    std::filesystem::path path;
    std::string device;
    std::shared_ptr<Kernel> native;
    Handle sdk;
    bool returned = false;

    const py::object& executable() const {
        if (!sdk || !*sdk)
            throw std::runtime_error("no live Python SDK model");
        return *sdk;
    }

    void launch(const LaunchOptions& options, const py::dict& inputs,
                const py::object& state, py::object* output) const {
        if (!native) {
            *output = executable().attr("invoke")(options.entry.value(), inputs, state);
            return;
        }
        Tensors x, s, y;
        for (auto [key, value] : inputs) {
            auto name = py::cast<std::string>(key);
            if (py::isinstance<Tensor>(value))
                x.emplace(name, py::cast<Tensor>(value));
            else if (py::isinstance<py::array>(value))
                x.emplace(name, tensor(py::reinterpret_borrow<py::array>(value)));
            else
                throw py::type_error("expected a native Tensor or NumPy input");
        }
        if (!state.is_none()) {
            for (auto [key, value] : py::cast<py::dict>(state)) {
                if (!py::isinstance<Tensor>(value))
                    throw py::type_error("state needs Runtime.tensor() or COREAI_JIT_EXECUTOR=python for SDK arrays");
                s.emplace(py::cast<std::string>(key), py::cast<Tensor>(value));
            }
        }
        try {
            py::gil_scoped_release release;
            native->launch(options, x, s, &y);
        } catch (const std::out_of_range& error) {
            throw py::key_error(error.what());
        }
        *output = py::cast(std::move(y));
    }
};

class PythonCoreAI : public CoreAI {
public:
    using Kernel = PythonKernel;
    bool use_sdk;

    static bool sdk_requested(const Env& env) {
        auto executor = env.get<std::string>("JIT_EXECUTOR", "native");
        if (executor != "native" && executor != "python")
            throw std::invalid_argument("expected JIT_EXECUTOR=native or python");
        return executor == "python";
    }

    explicit PythonCoreAI(const Env& env) : CoreAI(env), use_sdk(sdk_requested(env)) {
        py::gil_scoped_acquire gil;
        compiler_info.version = bridge().attr("compiler_info")(use_sdk).cast<std::string>();
    }

    // The binding supplies an already serialized JSON fragment, including
    // floats and arbitrary precision integers. Preserve it byte-for-byte.
    void compile_with_cache_key(const std::string& source, const std::filesystem::path& dir,
                                const Env&, const Config& config, const CompilerOptions& options,
                                const json& extra, const std::string& key) const {
        build_asset(source, dir, config, options, extra.is_null() ? "" : std::get<std::string>(extra.value), key);
    }

    std::shared_ptr<Kernel> load(const std::filesystem::path& dir, const Env& env,
                                 const DiskCache& cache) const {
        device.validate();
        if (!use_sdk) {
            GilScopedRelease release;
            return std::make_shared<Kernel>(Kernel{dir, device.preference, CoreAI::load(dir, env, cache), {}});
        }
        py::gil_scoped_acquire gil;
        auto model = py::module_::import("deepjit_apple.coreai._sdk").attr("load")(
            dir.string(), device.preference, compiler_info.version,
            env.get<bool>("JIT_DEBUG", false), deep_jit::detail::io_timeout().count());
        return std::make_shared<Kernel>(Kernel{dir, device.preference, {}, retain(std::move(model))});
    }
};

inline RuntimeOwner::RuntimeOwner(const Config& config) : runtime(std::make_unique<Jit>(config)) {}
inline RuntimeOwner::~RuntimeOwner() { close(); }

inline Jit& RuntimeOwner::get() const {
    if (!runtime)
        throw std::runtime_error("Core AI host is closed");
    return *runtime;
}

inline void RuntimeOwner::close() {
    if (!runtime)
        return;
    auto detached = std::move(runtime);
    GilScopedRelease release;
    detached.reset();
}

inline std::shared_ptr<RuntimeOwner> make_runtime(const Config& config) {
    auto owner = std::make_shared<RuntimeOwner>(config);
    host().track(owner);
    return owner;
}

}  // namespace deep_jit::coreai
