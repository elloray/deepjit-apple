// A C++ consumer can pass any deep_jit::json, including a literal string.
#include <format>

#include "python.hpp"
#include <deep_jit/utils/lazy.hpp>

namespace py = pybind11;
namespace ca = deep_jit::coreai;
using Jit = ca::Jit;
using Lazy = deep_jit::LazyInit<ca::RuntimeOwner>;
inline Lazy owner(nullptr);

PYBIND11_MODULE(coreai_native_test, m) {
    py::class_<ca::RuntimeOwner, std::shared_ptr<ca::RuntimeOwner>>(m, "Runtime", py::module_local());
    m.def("get_jit", [] { return owner.get(); });
    m.def("start", [](const std::string& root) {
        owner = Lazy([root] { return ca::make_runtime(deep_jit::Config(root, "COREAI", "lazy-test")); });
    });
    m.def("run", [](const std::string& source, py::function builder, py::dict inputs, bool reset) {
        Jit::CompilerOptions options{std::nullopt, ca::author(ca::retain(std::move(builder)))};
        auto kernel = owner->get().compile("coreai", source, options);
        py::object result = py::none();
        owner->get().launch(kernel, {}, inputs, py::none(), &result);
        if (reset)  // Deliberately keep the GIL while a dry-run worker needs it.
            owner = Lazy(nullptr);
        return result;
    });
    m.def("keyed", [](const std::string& source, py::function builder) {
        Jit::CompilerOptions opts{std::nullopt, ca::author(ca::retain(std::move(builder)))};
        auto key = owner->get().cache_key(source, opts);
        return owner->get().compile("coreai", source, key, opts).string();
    });
    m.def("build", [](const std::string& root, const std::string& source, py::function builder) {
        using deep_jit::json;
        deep_jit::Runtime<deep_jit::CoreAI> j(deep_jit::Config(root, "COREAI", "native-test"));
        DJ_HOST_ASSERT(j.device.preference == j.backend.device.preference);
        auto fn = ca::author(ca::retain(std::move(builder)));
        py::list paths;
        int i = 0;
        for (const json& extra : json::array_t{nullptr, "label", "123", "null",
                                               json::object_t{{"id", 1}}, json::array_t{true, 2}}) {
            Jit::CompilerOptions options{std::format(R"({{"case":{}}})", i++), fn};
            const auto dir = i % 2 ? j.compile_without_load("coreai", source, options, extra)
                                   : j.compile("coreai", source, options, extra)->path;
            DJ_HOST_ASSERT(j.compile_without_load("coreai", source, options, "ignored") == dir);
            paths.append(dir.string());
        }
        return paths;
    });
}
