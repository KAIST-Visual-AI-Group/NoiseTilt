#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/cub.cuh>

#include <cstdint>

#define CUDA_CHECK(err) TORCH_CHECK((err) == cudaSuccess, "CUDA error: ", cudaGetErrorString(err))
#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_FLOAT(x) TORCH_CHECK((x).scalar_type() == at::kFloat, #x " must be float32")
#define CHECK_INT(x) TORCH_CHECK((x).scalar_type() == at::kInt, #x " must be int32")
#define CHECK_BYTE(x) TORCH_CHECK((x).scalar_type() == at::kByte, #x " must be uint8")

namespace {

__device__ __forceinline__ int tile_addr(
    int tile_id,
    int elem_id,
    int height,
    int width,
    int tile_h,
    int tile_w
) {
    int tiles_per_row = width / tile_w;
    int tile_r = tile_id / tiles_per_row;
    int tile_c = tile_id % tiles_per_row;
    int in_r = elem_id / tile_w;
    int in_c = elem_id % tile_w;
    return (tile_r * tile_h + in_r) * width + (tile_c * tile_w + in_c);
}

__device__ __forceinline__ float clamp_value(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ bool greater_pair(float a, int ia, float b, int ib) {
    return (a > b) || (a == b && ia > ib);
}

template<int P>
__global__ void gather_sort_register(
    const float* __restrict__ x,
    float* __restrict__ val1,
    int32_t* __restrict__ arg1,
    int height,
    int width,
    int tile_h,
    int tile_w,
    int num_tiles
) {
    int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= num_tiles) return;

    int d = tile_h * tile_w;
    float v[P];
    int idx[P];
    #pragma unroll
    for (int i = 0; i < P; ++i) {
        v[i] = (i < d) ? x[tile_addr(tile, i, height, width, tile_h, tile_w)] : CUDART_INF_F;
        idx[i] = i;
    }

    #pragma unroll
    for (int k = 2; k <= P; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int lane = 0; lane < P; ++lane) {
                int peer = lane ^ j;
                if (peer > lane) {
                    bool ascending = ((lane & k) == 0);
                    bool swap = ascending ? greater_pair(v[lane], idx[lane], v[peer], idx[peer])
                                          : greater_pair(v[peer], idx[peer], v[lane], idx[lane]);
                    if (swap) {
                        float tv = v[lane];
                        v[lane] = v[peer];
                        v[peer] = tv;
                        int ti = idx[lane];
                        idx[lane] = idx[peer];
                        idx[peer] = ti;
                    }
                }
            }
        }
    }

    for (int i = 0; i < d; ++i) {
        val1[i * num_tiles + tile] = v[i];
        arg1[i * num_tiles + tile] = idx[i];
    }
}

__global__ void gather_sort_warp32(
    const float* __restrict__ x,
    float* __restrict__ val1,
    int32_t* __restrict__ arg1,
    int height,
    int width,
    int tile_h,
    int tile_w,
    int num_tiles
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile = blockIdx.x * 8 + warp;
    if (tile >= num_tiles) return;

    int d = tile_h * tile_w;
    unsigned mask = 0xffffffffu;
    float value = lane < d ? x[tile_addr(tile, lane, height, width, tile_h, tile_w)] : CUDART_INF_F;
    int index = lane;

    for (int k = 2; k <= 32; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            float other_value = __shfl_xor_sync(mask, value, j);
            int other_index = __shfl_xor_sync(mask, index, j);
            bool up = ((lane & k) == 0);
            bool low_lane = ((lane & j) == 0);
            bool other_greater = greater_pair(other_value, other_index, value, index);
            bool take_other = low_lane ? (up ? !other_greater : other_greater)
                                       : (up ? other_greater : !other_greater);
            if (take_other) {
                value = other_value;
                index = other_index;
            }
        }
    }

    if (lane < d) {
        val1[lane * num_tiles + tile] = value;
        arg1[lane * num_tiles + tile] = index;
    }
}

template<int P>
__global__ void gather_sort_shared(
    const float* __restrict__ x,
    float* __restrict__ val1,
    int32_t* __restrict__ arg1,
    int height,
    int width,
    int tile_h,
    int tile_w,
    int num_tiles
) {
    constexpr int GROUPS = 256 / P;
    int tid = threadIdx.x;
    int group = tid / P;
    int lane = tid - group * P;
    int tile = blockIdx.x * GROUPS + group;
    bool valid = tile < num_tiles;

    int d = tile_h * tile_w;
    __shared__ float values[256];
    __shared__ int indices[256];
    int base = group * P + lane;
    values[base] = (valid && lane < d) ? x[tile_addr(tile, lane, height, width, tile_h, tile_w)] : CUDART_INF_F;
    indices[base] = lane;
    __syncthreads();

    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int peer = lane ^ j;
            if (peer > lane) {
                int a_pos = group * P + lane;
                int b_pos = group * P + peer;
                float a = values[a_pos];
                float b = values[b_pos];
                int ia = indices[a_pos];
                int ib = indices[b_pos];
                bool ascending = ((lane & k) == 0);
                bool swap = ascending ? greater_pair(a, ia, b, ib) : greater_pair(b, ib, a, ia);
                if (swap) {
                    values[a_pos] = b;
                    values[b_pos] = a;
                    indices[a_pos] = ib;
                    indices[b_pos] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (valid && lane < d) {
        val1[lane * num_tiles + tile] = values[base];
        arg1[lane * num_tiles + tile] = indices[base];
    }
}

__global__ void clamp_scatter(
    float* __restrict__ x,
    const float* __restrict__ val2,
    const int32_t* __restrict__ arg2,
    const int32_t* __restrict__ arg1,
    const float* __restrict__ lo,
    const float* __restrict__ hi,
    int height,
    int width,
    int tile_h,
    int tile_w,
    int num_tiles
) {
    int flat = blockIdx.x * blockDim.x + threadIdx.x;
    int size = height * width;
    if (flat >= size) return;

    int rank = flat / num_tiles;
    int tile = arg2[flat];
    int elem = arg1[rank * num_tiles + tile];
    int dst = tile_addr(tile, elem, height, width, tile_h, tile_w);
    x[dst] = clamp_value(val2[flat], lo[flat], hi[flat]);
}

void gather_sort(
    torch::Tensor& x,
    torch::Tensor& val1,
    torch::Tensor& arg1,
    int height,
    int width,
    int tile_h,
    int tile_w
) {
    int tile_size = tile_h * tile_w;
    TORCH_CHECK(tile_size >= 1 && tile_size <= 256, "2OS chunk size must be in [1, 256]");
    TORCH_CHECK(height % tile_h == 0 && width % tile_w == 0, "height and width must be divisible by tile_h and tile_w");
    int num_tiles = (height * width) / tile_size;
    if (tile_size <= 4) {
        gather_sort_register<4><<<(num_tiles + 255) / 256, 256>>>(
            x.data_ptr<float>(),
            val1.data_ptr<float>(),
            arg1.data_ptr<int32_t>(),
            height,
            width,
            tile_h,
            tile_w,
            num_tiles
        );
    } else if (tile_size <= 8) {
        gather_sort_register<8><<<(num_tiles + 255) / 256, 256>>>(
            x.data_ptr<float>(),
            val1.data_ptr<float>(),
            arg1.data_ptr<int32_t>(),
            height,
            width,
            tile_h,
            tile_w,
            num_tiles
        );
    } else if (tile_size <= 16) {
        gather_sort_register<16><<<(num_tiles + 255) / 256, 256>>>(
            x.data_ptr<float>(),
            val1.data_ptr<float>(),
            arg1.data_ptr<int32_t>(),
            height,
            width,
            tile_h,
            tile_w,
            num_tiles
        );
    } else if (tile_size <= 32) {
        gather_sort_warp32<<<(num_tiles + 7) / 8, 256>>>(
            x.data_ptr<float>(),
            val1.data_ptr<float>(),
            arg1.data_ptr<int32_t>(),
            height,
            width,
            tile_h,
            tile_w,
            num_tiles
        );
    } else if (tile_size <= 64) {
        gather_sort_shared<64><<<(num_tiles + 3) / 4, 256>>>(
            x.data_ptr<float>(),
            val1.data_ptr<float>(),
            arg1.data_ptr<int32_t>(),
            height,
            width,
            tile_h,
            tile_w,
            num_tiles
        );
    } else if (tile_size <= 128) {
        gather_sort_shared<128><<<(num_tiles + 1) / 2, 256>>>(
            x.data_ptr<float>(),
            val1.data_ptr<float>(),
            arg1.data_ptr<int32_t>(),
            height,
            width,
            tile_h,
            tile_w,
            num_tiles
        );
    } else if (tile_size <= 256) {
        gather_sort_shared<256><<<num_tiles, 256>>>(
            x.data_ptr<float>(),
            val1.data_ptr<float>(),
            arg1.data_ptr<int32_t>(),
            height,
            width,
            tile_h,
            tile_w,
            num_tiles
        );
    } else {
        TORCH_CHECK(false, "CUDA whitening supports 2OS chunk sizes up to 256");
    }
}

void check_common(
    torch::Tensor& x,
    torch::Tensor& bounds,
    torch::Tensor& row_index,
    torch::Tensor& offsets,
    torch::Tensor& val1,
    torch::Tensor& arg1,
    torch::Tensor& val2,
    torch::Tensor& arg2,
    torch::Tensor& temp
) {
    CHECK_CUDA(x);
    CHECK_CUDA(bounds);
    CHECK_CUDA(row_index);
    CHECK_CUDA(offsets);
    CHECK_CUDA(val1);
    CHECK_CUDA(arg1);
    CHECK_CUDA(val2);
    CHECK_CUDA(arg2);
    CHECK_CUDA(temp);
    CHECK_CONTIGUOUS(x);
    CHECK_CONTIGUOUS(bounds);
    CHECK_CONTIGUOUS(row_index);
    CHECK_CONTIGUOUS(offsets);
    CHECK_CONTIGUOUS(val1);
    CHECK_CONTIGUOUS(arg1);
    CHECK_CONTIGUOUS(val2);
    CHECK_CONTIGUOUS(arg2);
    CHECK_CONTIGUOUS(temp);
    CHECK_FLOAT(x);
    CHECK_FLOAT(bounds);
    CHECK_FLOAT(val1);
    CHECK_FLOAT(val2);
    CHECK_INT(row_index);
    CHECK_INT(offsets);
    CHECK_INT(arg1);
    CHECK_INT(arg2);
    CHECK_BYTE(temp);
}

}  // namespace

int cub_temp_bytes_cuda(
    torch::Tensor& val1,
    torch::Tensor& row_index,
    torch::Tensor& offsets,
    torch::Tensor& val2,
    torch::Tensor& arg2,
    int num_items,
    int num_segments
) {
    CHECK_CUDA(val1);
    CHECK_CUDA(row_index);
    CHECK_CUDA(offsets);
    CHECK_CUDA(val2);
    CHECK_CUDA(arg2);
    CHECK_CONTIGUOUS(val1);
    CHECK_CONTIGUOUS(row_index);
    CHECK_CONTIGUOUS(offsets);
    CHECK_CONTIGUOUS(val2);
    CHECK_CONTIGUOUS(arg2);
    CHECK_FLOAT(val1);
    CHECK_FLOAT(val2);
    CHECK_INT(row_index);
    CHECK_INT(offsets);
    CHECK_INT(arg2);

    size_t temp_bytes = 0;
    auto err = cub::DeviceSegmentedRadixSort::SortPairs(
        nullptr,
        temp_bytes,
        val1.data_ptr<float>(),
        val2.data_ptr<float>(),
        row_index.data_ptr<int32_t>(),
        arg2.data_ptr<int32_t>(),
        num_items,
        num_segments,
        offsets.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>() + 1,
        0,
        8 * sizeof(float)
    );
    CUDA_CHECK(err);
    return static_cast<int>(temp_bytes);
}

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
) {
    check_common(x, bounds, row_index, offsets, val1, arg1, val2, arg2, temp);
    CHECK_CONTIGUOUS(bound_base);
    CHECK_CONTIGUOUS(row_index_base);
    CHECK_CONTIGUOUS(offsets_base);
    CHECK_CONTIGUOUS(band_sizes);
    CHECK_INT(bound_base);
    CHECK_INT(row_index_base);
    CHECK_INT(offsets_base);
    CHECK_INT(band_sizes);
    TORCH_CHECK(x.numel() >= height * width, "x is smaller than height * width");
    TORCH_CHECK(temp.numel() >= temp_bytes, "temp buffer is too small");

    int32_t* bound_base_ptr = bound_base.data_ptr<int32_t>();
    int32_t* row_index_base_ptr = row_index_base.data_ptr<int32_t>();
    int32_t* offsets_base_ptr = offsets_base.data_ptr<int32_t>();
    int32_t* band_sizes_ptr = band_sizes.data_ptr<int32_t>();
    int size = height * width;

    for (int band = 0; band < num_bands; ++band) {
        int tile_h = band_sizes_ptr[2 * band];
        int tile_w = band_sizes_ptr[2 * band + 1];
        int tile_size = tile_h * tile_w;
        int num_tiles = size / tile_size;

        gather_sort(x, val1, arg1, height, width, tile_h, tile_w);

        int qid = query_start + band;
        void* temp_ptr = temp.data_ptr<uint8_t>();
        size_t cub_bytes = static_cast<size_t>(temp_bytes);
        auto err = cub::DeviceSegmentedRadixSort::SortPairs(
            temp_ptr,
            cub_bytes,
            val1.data_ptr<float>(),
            val2.data_ptr<float>(),
            row_index.data_ptr<int32_t>() + row_index_base_ptr[qid],
            arg2.data_ptr<int32_t>(),
            tile_size * num_tiles,
            tile_size,
            offsets.data_ptr<int32_t>() + offsets_base_ptr[qid],
            offsets.data_ptr<int32_t>() + offsets_base_ptr[qid] + 1,
            0,
            8 * sizeof(float)
        );
        CUDA_CHECK(err);

        const float* lo = bounds.data_ptr<float>() + bound_base_ptr[qid] + 2 * statistic * size;
        const float* hi = lo + size;
        clamp_scatter<<<(size + 255) / 256, 256>>>(
            x.data_ptr<float>(),
            val2.data_ptr<float>(),
            arg2.data_ptr<int32_t>(),
            arg1.data_ptr<int32_t>(),
            lo,
            hi,
            height,
            width,
            tile_h,
            tile_w,
            num_tiles
        );
    }
}
