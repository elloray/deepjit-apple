#include <utility>

#include "python.hpp"

namespace py = pybind11;
namespace ca = deep_jit::coreai;
using Jit = ca::Jit;
using Owner = ca::RuntimeOwner;
using Kernel = Jit::Kernel;

PYBIND11_MODULE(_deepjit_apple_coreai, m) {
    py::register_local_exception<ca::LockTimeout>(m, "LockTimeout", PyExc_TimeoutError);
    auto failure = py::module_::import("deepjit_apple.coreai").attr("FunctionLoadError");
    py::register_local_exception<ca::FunctionLoadError>(m, "FunctionLoadError", failure.ptr());
    m.def("executor", [](const std::string& prefix) {
        return ca::PythonCoreAI::sdk_requested(deep_jit::Env(prefix)) ? "python" : "native";
    });
    m.def("verify", [](const std::string& path, const std::string& toolchain) {
        char* payload = nullptr;
        ca::detail::check(dj_coreai_verify, path.c_str(), toolchain.c_str(), &payload);
        return ca::detail::take(payload);
    }, py::call_guard<py::gil_scoped_release>());
    py::class_<ca::Tensor>(m, "Tensor")
        .def(py::init(&ca::tensor))
        .def_readonly("dtype", &ca::Tensor::dtype)
        .def_readonly("shape", &ca::Tensor::shape)
        .def_readonly("nbytes", &ca::Tensor::nbytes)
        .def("numpy", [](const ca::Tensor& tensor) {
            py::array value(py::dtype(tensor.dtype), tensor.shape);
            tensor.copy_to(value.mutable_data(), value.nbytes());
            return value;
        });

    py::class_<Kernel, std::shared_ptr<Kernel>>(m, "Kernel")
        .def_property_readonly("path", [](Kernel& k) { return k.path.string(); })
        .def_property_readonly("_executable", &Kernel::executable)
        .def_readonly("device", &Kernel::device)
        .def_property_readonly("executor", [](Kernel& k) { return k.native ? "native" : "python"; })
        .def_property_readonly("_description", [](Kernel& k) {
            if (!k.native)
                throw py::attribute_error("no native descriptor for SDK executors");
            return py::module_::import("json").attr("loads")(k.native->describe());
        });

    // Python serializes compilation per instance. Draining dry-run workers
    // must release the GIL, because those workers can still be authoring.
    py::class_<Owner, std::shared_ptr<Owner>>(m, "Runtime")
        .def(py::init([](std::string root, std::string prefix, std::string signature, std::string device) {
            auto owner = ca::make_runtime(deep_jit::Config(root, prefix, signature));
            auto& jit = owner->get();
            if (!device.empty())
                jit.backend.device.preference = device;
            jit.backend.device.validate();
            jit.device = jit.backend.device;
            auto& flags = jit.default_compiler_options.flags;
            if (flags != "{}")
                flags = py::module_::import("deepjit_apple.coreai").attr("_canonical_flags")(*flags).cast<std::string>();
            return owner;
        }))
        .def_property_readonly("compiler_info", [](Owner& owner) { return owner.get().backend.compiler_info.version; })
        .def_property_readonly("executor", [](Owner& owner) {
            return owner.get().backend.use_sdk ? "python" : "native";
        })
        .def("resolve_entry", [](const Owner& owner, const std::optional<std::string>& entry) {
            return owner.get().default_launch_options.override_with({entry}).entry.value();
        })
        .def("compile", [](Owner& owner, const std::string& source, py::object builder,
                           std::optional<std::string> flags, bool load,
                           const std::optional<std::string>& extra) -> py::tuple {
            auto& jit = owner.get();
            Jit::CompilerOptions opts{flags, ca::author(ca::retain(std::move(builder)))};
            if (!load) {
                const auto dir = jit.compile_without_load("coreai", source, opts, extra);
                return py::make_tuple(dir.string(), false);
            }
            auto kernel = jit.compile("coreai", source, opts, extra);
            return py::make_tuple(kernel, kernel && std::exchange(kernel->returned, true));
        })
        .def("load", [](Owner& owner, const std::string& dir) {
            auto& jit = owner.get();
            return jit.backend.load(dir, jit.env, jit.disk_cache);
        })
        .def("launch", [](Owner& owner, const std::shared_ptr<Kernel>& kernel,
                          const std::optional<std::string>& entry, const py::dict& inputs,
                          const py::object& state) {
            py::object result = py::none();
            owner.get().launch(kernel, {entry}, inputs, state, &result);
            return result;
        });
}
