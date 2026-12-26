// C ABI for a single RGB input and a single decoded NCHW/NCW output.
#include <rknn_api.h>
#include <cstring>
#include <new>

struct Model {
    rknn_context ctx{};
    int width;
    int elements;
    ~Model() { if (ctx) rknn_destroy(ctx); }
};

extern "C" void release_model(Model* model) { delete model; }

extern "C" Model* open_model(const char* path, int side, const int* shape, int rank) {
    auto* model = new (std::nothrow) Model;
    if (!model) return nullptr;
    rknn_input_output_num count{};
    rknn_tensor_attr in{}, out{};
    auto ctx = &model->ctx;
    if (rknn_init(ctx, const_cast<char*>(path), 0, 0, nullptr) ||
        rknn_query(*ctx, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)) ||
        count.n_input != 1 || count.n_output != 1 ||
        rknn_query(*ctx, RKNN_QUERY_INPUT_ATTR, &in, sizeof(in)) ||
        rknn_query(*ctx, RKNN_QUERY_OUTPUT_ATTR, &out, sizeof(out)) ||
        in.n_elems != unsigned(3*side*side) || out.n_dims != unsigned(rank)) {
        delete model;
        return nullptr;
    }
    for (int i=0; i<rank; ++i) {
        if (out.dims[i] != unsigned(shape[i])) {
            delete model;
            return nullptr;
        }
    }
    model->width = side;
    model->elements = out.n_elems;
    return model;
}

extern "C" int run_model(Model* model, float* rgb, float* dst) {
    if (!model || !rgb || !dst) return -1;
    rknn_input in{};
    in.buf = rgb;
    in.type = RKNN_TENSOR_FLOAT32;
    in.fmt = RKNN_TENSOR_NHWC;
    in.size = sizeof(float)*3*model->width*model->width;
    int ret = rknn_inputs_set(model->ctx, 1, &in);
    if (ret != 0) return ret;
    ret = rknn_run(model->ctx, nullptr);
    if (ret != 0) return ret;
    rknn_output out{};
    out.want_float = 1;
    ret = rknn_outputs_get(model->ctx, 1, &out, nullptr);
    if (ret != 0) return ret;
    const size_t n = sizeof(float)*model->elements;
    if (!out.buf || out.size != n) ret = -2;
    else std::memcpy(dst, out.buf, n);
    rknn_outputs_release(model->ctx, 1, &out);
    return ret;
}
