// RK1828 fixed-graph bridge. The caller serializes calls to one engine.
// Resolve only the requested SDK, so a machine with multiple installations
// never has to replace /usr/lib or change its system-wide loader path.
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <rknn3_api.h>

namespace {
using Error = std::runtime_error;
void check(const char *op, int status) {
    if (status != 0)
        throw Error(std::string(op) + " returned " + std::to_string(status) +
                    (status == -18 ? " (check firmware, proxy, runtime and model versions)" : ""));
}

// RKNN3 Toolkit Lite 1.0.0, rknn3_types.py, RKNN3TensorAttr (LP64).
// In 1.1 the original shape/layout was inserted immediately before core_id.
// Keep the complete queried bytes intact for rknn3_run, including padding.
struct alignas(8) Attr10 {
    unsigned char common[offsetof(rknn3_tensor_attr, n_orig_dims)];
    int32_t core_id;
};
static_assert(offsetof(Attr10, core_id) == 504 && sizeof(rknn3_tensor_attr) == 584);
static_assert(sizeof(Attr10) == 512);
static_assert(offsetof(rknn3_tensor_mem, virt_addr) == 0);

struct Tensor {
    rknn3_tensor_attr attr{};
    rknn3_tensor io{nullptr, &attr};
    size_t bytes = 0;

    int32_t core(bool legacy) const {
        if (!legacy)
            return attr.core_id;
        int32_t id;
        std::memcpy(&id, reinterpret_cast<const char *>(&attr) + offsetof(Attr10, core_id), sizeof(id));
        return id;
    }

    void validate(const uint32_t *shape, uint32_t rank) {
        const auto layout = rank == 4 ? RKNN3_TENSOR_NCHW : RKNN3_TENSOR_UNDEFINED;
        if (rank < 2 || rank > 4 || attr.n_dims != rank || attr.dtype != RKNN3_TENSOR_FLOAT32 ||
            attr.layout != layout || (attr.n_stride != rank && attr.n_stride != rank + 1))
            throw Error("unexpected tensor rank, dtype, layout or stride count");
        size_t n = 1;
        for (uint32_t i = rank; i > 0; --i) {
            if (!shape[i - 1] || attr.shape[i - 1] != shape[i - 1] ||
                attr.stride[attr.n_stride - rank + i - 1] != n || n > UINT32_MAX / shape[i - 1])
                throw Error("unexpected tensor dimensions or non-dense strides");
            n *= shape[i - 1];
        }
        bytes = n * sizeof(float);
        if (attr.n_elems != n || attr.aligned_size < bytes)
            throw Error("invalid tensor allocation size");
    }
};

struct Engine {
    void *lib = nullptr;
    bool legacy = false;
    rknn3_context ctx{};
    bool active = false;
    Tensor input, output;

#define DECLARE(name) decltype(&rknn3_##name) name = nullptr
    DECLARE(init);
    DECLARE(load_model_from_path);
    DECLARE(model_init);
    DECLARE(query);
    DECLARE(create_mem);
    DECLARE(mem_sync);
    DECLARE(run);
    DECLARE(destroy_mem);
    DECLARE(destroy);
#undef DECLARE

    void open(const char *path, const char *sdk) {
        legacy = !std::strcmp(sdk, "1.0.0");
        if (!legacy && std::strcmp(sdk, "1.1.0"))
            throw Error("unsupported SDK");
        lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!lib)
            throw Error(dlerror());
#define RESOLVE(name)                                                                                        \
    name = reinterpret_cast<decltype(name)>(dlsym(lib, "rknn3_" #name));                                     \
    if (!name)                                                                                               \
    throw Error("missing rknn3_" #name)
        RESOLVE(init);
        RESOLVE(load_model_from_path);
        RESOLVE(model_init);
        RESOLVE(query);
        RESOLVE(create_mem);
        RESOLVE(mem_sync);
        RESOLVE(run);
        RESOLVE(destroy_mem);
        RESOLVE(destroy);
#undef RESOLVE
    }

    void buffer(Tensor &t, rknn3_query_cmd cmd, const uint32_t *shape, uint32_t rank) {
        t.attr = {};
        check("query tensor", query(ctx, cmd, &t.attr, legacy ? sizeof(Attr10) : sizeof(t.attr)));
        t.validate(shape, rank);
        t.io.mem = create_mem(ctx, t.attr.aligned_size, t.core(legacy), RKNN3_FLAG_MEMORY_CACHEABLE);
        if (!t.io.mem || !t.io.mem->virt_addr)
            throw Error("RKNN3 buffer allocation failed");
    }

    void load(const char *graph, const char *weight, uint32_t side, const uint32_t *dims, uint32_t rank) {
        reset();
        check("init", init(&ctx, nullptr));
        active = true;
        check("load_model_from_path", load_model_from_path(ctx, graph, weight));
        rknn3_config config{};
        config.run_core_mask = 1;
        check("model_init", model_init(ctx, &config));
        rknn3_sdk_version v{};
        int status = query(ctx, RKNN3_QUERY_SDK_VERSION, &v, sizeof(v));
        // Some early 1.0 BSPs document two 64-byte strings.
        if (legacy && status)
            status = query(ctx, RKNN3_QUERY_SDK_VERSION, &v, 128);
        check("query SDK version", status);
        const std::string version(v.api_version, strnlen(v.api_version, sizeof(v.api_version)));
        const auto first = version.find(legacy ? "1.0.0" : "1.1.0");
        if (first == std::string::npos ||
            (first && std::isdigit(static_cast<unsigned char>(version[first - 1]))) ||
            (version.size() > first + 5 && std::isdigit(static_cast<unsigned char>(version[first + 5]))))
            throw Error("unexpected RKNN3 API version: " + version);
        rknn3_input_output_num count{};
        check("query I/O count", query(ctx, RKNN3_QUERY_IN_OUT_NUM, &count, sizeof(count)));
        if (count.n_input != 1 || count.n_output != 1)
            throw Error("expected one input and one output");
        const uint32_t src[] = {1, 3, side, side};
        buffer(input, RKNN3_QUERY_INPUT_ATTR, src, 4);
        buffer(output, RKNN3_QUERY_OUTPUT_ATTR, dims, rank);
    }

    void infer(const void *src, size_t nsrc, void *dst, size_t ndst) {
        if (!active || !input.io.mem || !output.io.mem || nsrc != input.bytes || ndst != output.bytes)
            throw Error("buffer size mismatch or graph not ready");
        std::memcpy(input.io.mem->virt_addr, src, nsrc);
        check("sync input", mem_sync(ctx, input.io.mem, RKNN3_MEMORY_SYNC_TO_DEVICE));
        check("run", run(ctx, &input.io, 1, &output.io, 1));
        check("sync output", mem_sync(ctx, output.io.mem, RKNN3_MEMORY_SYNC_FROM_DEVICE));
        std::memcpy(dst, output.io.mem->virt_addr, ndst);
    }

    void reset() {
        if (!active)
            return;
        for (Tensor *t : {&input, &output}) {
            if (t->io.mem)
                destroy_mem(ctx, t->io.mem);
            t->io.mem = nullptr;
        }
        destroy(ctx);
        ctx = {};
        active = false;
    }
    ~Engine() {
        reset();
        if (lib)
            dlclose(lib);
    }
};

thread_local char message[512];
template <class F> int guarded(F operation) noexcept {
    try {
        operation();
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(message, sizeof(message), "%s", e.what());
        return -1;
    }
}
} // namespace

extern "C" {
const char *vea_error() { return message; }
Engine *vea_open(const char *lib, const char *sdk) {
    Engine *result = nullptr;
    guarded([&] {
        auto e = std::make_unique<Engine>();
        e->open(lib, sdk);
        result = e.release();
    });
    return result;
}
int vea_load(Engine *e, const char *graph, const char *weight, uint32_t side, const uint32_t *dims,
             uint32_t rank) {
    int rc = guarded([&] { e->load(graph, weight, side, dims, rank); });
    if (rc)
        e->reset();
    return rc;
}
int vea_run(Engine *e, const void *src, size_t nsrc, void *dst, size_t ndst) {
    return guarded([&] { e->infer(src, nsrc, dst, ndst); });
}
void vea_close(Engine *e) { delete e; }
}
