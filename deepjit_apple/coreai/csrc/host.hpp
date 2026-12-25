#pragma once

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <deep_jit/runtime/runtime.hpp>
#include <deep_jit/utils/gil.hpp>

#if DJ_DISABLE_GIL
#error "The optional Core AI Python binding requires DeepJIT GIL support"
#endif

namespace deep_jit::coreai {

namespace py = pybind11;
using Handle = std::shared_ptr<py::object>;

class PythonCoreAI;
using Jit = Runtime<PythonCoreAI>;

// The host owns the entire runtime. Its normal destructor joins the stock
// precompiler. Never hold the GIL when joining a graph authoring worker.
class RuntimeOwner {
    std::unique_ptr<Jit> runtime;

public:
    explicit RuntimeOwner(const Config& config);
    ~RuntimeOwner();
    Jit& get() const;
    void close();
};

// One Python-owned exit callback per extension. Weak references allow
// ordinary runtimes, builders and kernels to die at their last use.
struct Host {
    std::vector<std::weak_ptr<RuntimeOwner>> runtimes;
    std::vector<std::weak_ptr<py::object>> objects;
    bool closing = false;

    template <typename T>
    void track(const std::shared_ptr<T>& owner) {
        if (closing)
            throw std::runtime_error("Core AI host is closing");
        auto& refs = get_refs(owner.get());
        if (refs.size() == refs.capacity()) {
            std::erase_if(refs, [](const auto& ref) { return ref.expired(); });
            refs.reserve(2 * refs.size() + 16);
        }
        refs.emplace_back(owner);
    }

    void close() {
        if (closing)
            return;
        closing = true;
        for (auto& ref : runtimes)
            if (auto owner = ref.lock())
                owner->close();
        // Clear even handles retained by process-global C++ caches before
        // CPython destroys its thread state. Their later destructors are inert.
        for (auto& ref : objects)
            if (auto obj = ref.lock())
                *obj = py::object();
    }

private:
    auto& get_refs(RuntimeOwner*) { return runtimes; }
    auto& get_refs(py::object*) { return objects; }
};

// Called only with the GIL held. No static py::object may outlive Python.
inline Host& host() {
    static std::weak_ptr<Host> current;
    auto live = current.lock();
    if (!live) {
        live = std::make_shared<Host>();
        py::module_::import("atexit").attr("register")(py::cpp_function([live] { live->close(); }));
        current = live;
    }
    return *live;
}

inline Handle retain(py::object object) {
    auto handle = Handle(new py::object(std::move(object)), [](py::object* p) {
        if (!*p) {
            delete p;
            return;
        }
        py::gil_scoped_acquire gil;
        delete p;
    });
    host().track(handle);
    return handle;
}

}  // namespace deep_jit::coreai
