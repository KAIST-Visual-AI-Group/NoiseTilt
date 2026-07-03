#include <torch/extension.h>

int cub_temp_bytes_cuda(
    torch::Tensor& val1,
    torch::Tensor& row_index,
    torch::Tensor& offsets,
    torch::Tensor& val2,
    torch::Tensor& arg2,
    int num_items,
    int num_segments
);

void whiten_band_cuda(
    torch::Tensor& x,
    torch::Tensor& bounds,
    torch::Tensor& bound_base,
    torch::Tensor& row_index,
    torch::Tensor& row_index_base,
    torch::Tensor& offsets,
    torch::Tensor& offsets_base,
    torch::Tensor& val1,
    torch::Tensor& arg1,
    torch::Tensor& val2,
    torch::Tensor& arg2,
    torch::Tensor& temp,
    torch::Tensor& band_sizes,
    int height,
    int width,
    int query_start,
    int statistic,
    int temp_bytes,
    int num_bands
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cub_temp_bytes_cuda", &cub_temp_bytes_cuda);
    m.def("whiten_band_cuda", &whiten_band_cuda);
}
