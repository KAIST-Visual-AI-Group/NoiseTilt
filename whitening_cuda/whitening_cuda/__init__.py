from __future__ import annotations

try:
    from . import _C
except ImportError:
    _C = None;


def is_available() -> bool:
    return _C is not None;


def _extension():
    if _C is None:
        raise RuntimeError(
            "whitening_cuda is not built. Install it with "
            "`pip install ./whitening_cuda` from the repository root."
        );
    return _C;


def cub_temp_bytes_cuda(val1, row_idx, offsets, val2, arg2, num_items: int, num_segments: int) -> int:
    return _extension().cub_temp_bytes_cuda(val1, row_idx, offsets, val2, arg2, num_items, num_segments);


def whiten_band_cuda(
    x,
    bounds,
    bound_base,
    row_index,
    row_index_base,
    offsets,
    offsets_base,
    val1,
    arg1,
    val2,
    arg2,
    temp,
    band_sizes,
    height: int,
    width: int,
    query_start: int,
    statistic: int,
    temp_bytes: int,
    num_bands: int,
) -> None:
    _extension().whiten_band_cuda(
        x,
        bounds,
        bound_base,
        row_index,
        row_index_base,
        offsets,
        offsets_base,
        val1,
        arg1,
        val2,
        arg2,
        temp,
        band_sizes,
        height,
        width,
        query_start,
        statistic,
        temp_bytes,
        num_bands,
    );
