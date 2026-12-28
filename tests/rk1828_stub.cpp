// Test only. No device access. Assert LP64 sizes and report a tiny CHW echo graph.
#include <cstdint>
#include <cstdlib>
#include <cstring>

struct Mem {
    void *addr;
};
struct Tensor {
    Mem *mem;
    void *attr;
};
namespace {
int live, buffers, loads, state;
bool legacy() { return std::strcmp(std::getenv("TEST_SDK"), "1.0.0") == 0; }
void put(void *dest, int offset, uint32_t data) { std::memcpy(static_cast<char *>(dest) + offset, &data, 4); }
} // namespace
extern "C" {
int test_live() { return live + buffers; }
int test_loads() { return loads; }
int rknn3_init(uint64_t *ctx, void *) {
    if (live || buffers)
        return -1;
    *ctx = ++live;
    return 0;
}
int rknn3_load_model_from_path(uint64_t, const char *graph, const char *weight) {
    if (!std::strstr(graph, ".rknn") || !std::strstr(weight, ".weight"))
        return -1;
    ++loads;
    return 0;
}
int rknn3_model_init(uint64_t, uint32_t *config) { return config[2] == 1 ? 0 : -1; }
int rknn3_query(uint64_t, int cmd, void *info, uint64_t size) {
    if (cmd == 5 && size == 512) {
        std::strcpy(static_cast<char *>(info), std::getenv("TEST_SDK"));
        return 0;
    }
    if (cmd == 0 && size == 8) {
        put(info, 0, 1);
        put(info, 4, 1);
        return 0;
    }
    if ((cmd != 1 && cmd != 2) || size != (legacy() ? 512 : 584))
        return -2;
    put(info, 260, 4);
    put(info, 264, 1);
    put(info, 268, 3);
    put(info, 272, 2);
    put(info, 276, 2);
    put(info, 328, 48);
    put(info, 336, legacy() ? 5 : 4);
    int stride = 344;
    if (legacy()) {
        put(info, stride, 12);
        stride += 8;
    }
    put(info, stride, 12);
    put(info, stride + 8, 4);
    put(info, stride + 16, 2);
    put(info, stride + 24, std::getenv("BAD_STRIDE") ? 2 : 1);
    put(info, 480, 12);
    put(info, 488, 1);
    put(info, legacy() ? 504 : 576, 7);
    return 0;
}
Mem *rknn3_create_mem(uint64_t, uint64_t size, int core, int flags) {
    if (size != 48 || core != 7 || flags != 1)
        return nullptr;
    ++buffers;
    return new Mem{std::calloc(1, size)};
}
int rknn3_mem_sync(uint64_t, Mem *, int mode) {
    if (state == 0 && mode == 1)
        state = 1;
    else if (state == 2 && mode == 2)
        state = 0;
    else
        return -3;
    return 0;
}
int rknn3_run(uint64_t, Tensor *src, uint32_t nin, Tensor *dst, uint32_t nout) {
    if (nin != 1 || nout != 1 || state != 1)
        return -1;
    if (std::getenv("BAD_RUN"))
        return -18;
    std::memcpy(dst->mem->addr, src->mem->addr, 48);
    state = 2;
    return 0;
}
int rknn3_destroy_mem(uint64_t, Mem *m) {
    std::free(m->addr);
    delete m;
    --buffers;
    return 0;
}
int rknn3_destroy(uint64_t) {
    --live;
    state = 0;
    return 0;
}
}
