from __future__ import annotations

import math

import numpy as np
import torch
from scipy.stats import beta, chi2

Tensor = torch.Tensor;
SQRT2 = 2.0**0.5;
Pair = tuple[int, int];
WhiteningConfig = dict[str, list[Pair] | list[int]];


def normal_icdf(p: Tensor) -> Tensor:
    p = p.clamp(1e-12, 1.0 - 1e-12);
    return SQRT2 * torch.erfinv(2.0 * p - 1.0);


def r_to_c(x: Tensor) -> Tensor:
    y = torch.fft.rfft(x, norm="ortho");
    y[1:-1] *= SQRT2;
    return torch.cat([y.real, y.imag[1:-1]], dim=0);


def c_to_r(y: Tensor) -> Tensor:
    n2 = y.shape[0] // 2;
    y = torch.cat((y[:1], torch.complex(y[1:n2], y[n2 + 1 :]) / SQRT2, y[n2 : n2 + 1]));
    return torch.fft.irfft(y, norm="ortho");


def _tile_forward(x: Tensor, height: int, width: int, tile_h: int, tile_w: int) -> Tensor:
    return x.reshape(height // tile_h, tile_h, width // tile_w, tile_w).permute(0, 2, 1, 3).reshape(
        -1, tile_h * tile_w
    );


def _tile_backward(x: Tensor, height: int, width: int, tile_h: int, tile_w: int) -> Tensor:
    return x.reshape(height // tile_h, width // tile_w, tile_h, tile_w).permute(0, 2, 1, 3).reshape(-1);


def _hadamard_step(x: Tensor, height: int, width: int, tile_h: int, tile_w: int) -> Tensor:
    d = tile_h * tile_w;
    x = _tile_forward(x, height, width, tile_h, tile_w);
    odd, even = x[:, 0::2], x[:, 1::2];
    x = torch.cat(((odd + even) / SQRT2, (odd - even) / SQRT2), dim=1);
    return _tile_backward(x, height, width, tile_h, tile_w);


def _hadamard_step_inv(y: Tensor, height: int, width: int, tile_h: int, tile_w: int) -> Tensor:
    d = tile_h * tile_w;
    y = _tile_forward(y, height, width, tile_h, tile_w);
    s, diff = y[:, : d // 2], y[:, d // 2 :];
    x = torch.empty_like(y);
    x[:, 0::2] = (s + diff) / SQRT2;
    x[:, 1::2] = (s - diff) / SQRT2;
    return _tile_backward(x, height, width, tile_h, tile_w);


def _shape_to_layout(shape: list[int] | tuple[int, ...] | torch.Size) -> tuple[int, int]:
    dims = list(shape);
    if len(dims) >= 3 and dims[0] == 1:
        dims = dims[1:];
    if len(dims) < 2:
        raise NotImplementedError(f"unsupported whitening shape: {list(shape)}");
    h = math.prod(dims[:-1]);
    w = dims[-1];
    if h * w % 2:
        raise ValueError(f"whitening requires an even latent size, got layout {(h, w)}");
    return h, w;


def _smallest_divisor_gt_1(n: int) -> int:
    if n <= 1:
        return 1;
    for d in range(2, int(n**0.5) + 1):
        if n % d == 0:
            return d;
    return n;


def _smallest_divisor_in_range(n: int, lo: int, hi: int, fallback: int = 1) -> int:
    return next((d for d in range(lo, hi + 1) if n % d == 0), fallback);


def _largest_divisor_in_range(n: int, lo: int, hi: int, fallback: int) -> int:
    return next((d for d in range(hi, lo - 1, -1) if n % d == 0), fallback);


def _manual_config(shape: list[int] | tuple[int, ...] | torch.Size) -> WhiteningConfig:
    h, w = _shape_to_layout(shape);
    a, b = _smallest_divisor_gt_1(h), _smallest_divisor_gt_1(w);
    hb, wb = h // a, w // b;
    small = (
        _smallest_divisor_in_range(hb, 2, 7),
        _smallest_divisor_in_range(wb, 2, 7),
    );
    large = (
        _largest_divisor_in_range(hb, 3, 15, small[0]),
        _largest_divisor_in_range(wb, 3, 15, small[1]),
    );
    bands = [small] if small == large else [small, large];
    return {
        "band": bands,
        "mvar": [(1, 1), (a, b)],
        "hada": [(h, w)],
        "mix": [2 * math.ceil(math.log2(h * w))],
    };


def _pairs(name: str, value: object) -> list[Pair]:
    try:
        pairs = [tuple(int(v) for v in pair) for pair in value];  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-empty list of positive HxW pairs") from exc;
    if not pairs or any(len(pair) != 2 or pair[0] < 1 or pair[1] < 1 for pair in pairs):
        raise ValueError(f"{name} must be a non-empty list of positive HxW pairs");
    return pairs;


def _resolve_config(
    shape: list[int] | tuple[int, ...] | torch.Size,
    config: WhiteningConfig | None,
) -> tuple[int, int, list[Pair], list[Pair], list[Pair], list[int]]:
    original_shape = list(shape);
    h, w = _shape_to_layout(shape);
    cfg = _manual_config((h, w));
    if config is not None:
        unknown = set(config) - {"band", "mvar", "hada", "mix"};
        if unknown:
            raise ValueError(f"unknown whitening config keys: {sorted(unknown)}");
        cfg.update(config);

    bands = _pairs("band", cfg["band"]);
    mvars = _pairs("mvar", cfg["mvar"]);
    hadas = _pairs("hada", cfg["hada"]);
    try:
        mix = [int(v) for v in cfg["mix"]];  # type: ignore[union-attr]
    except (TypeError, ValueError) as exc:
        raise ValueError("mix must be a non-empty list of positive integers") from exc;
    if len(hadas) != len(mix) or any(v < 1 for v in mix):
        raise ValueError(
            "hada and mix must have the same positive length, e.g. "
            "hada=[(1024, 64), (4, 4)] and mix=[32, 8]"
        );

    for stat_h, stat_w in mvars:
        if h % stat_h or w % stat_w:
            raise ValueError(
                f"mvar tile {(stat_h, stat_w)} must exactly divide whitening layout {(h, w)}. "
                f"This layout is derived from latent shape {original_shape}. "
                "Choose HxW values whose height and width divide the latent layout."
            );
        h0, w0 = h // stat_h, w // stat_w;
        for band_h, band_w in bands:
            if h0 % band_h or w0 % band_w:
                raise ValueError(
                    f"band tile {(band_h, band_w)} must exactly divide the layout {(h0, w0)} "
                    f"after mvar tile {(stat_h, stat_w)}. The original latent shape is {original_shape}. "
                    "Try a smaller divisor such as 2x2."
                );
    for tile_h, tile_w in hadas:
        if h % tile_h or w % tile_w or tile_h * tile_w % 2:
            raise ValueError(
                f"hada tile {(tile_h, tile_w)} must divide whitening layout {(h, w)} "
                f"derived from latent shape {original_shape}, and contain an even number of values."
            );
    return h, w, bands, mvars, hadas, mix;


def _check_cuda_config(bands: list[Pair]) -> None:
    for band_h, band_w in bands:
        d = band_h * band_w;
        if d > 256:
            raise ValueError(
                f"CUDA whitening supports band tile areas up to 256, got {(band_h, band_w)} "
                f"with area {d}. Use a smaller --whitening-band or omit --fast-whitening."
            );


def validate_whitening_config(
    shape: list[int] | tuple[int, ...] | torch.Size,
    *,
    alpha: float = 1e-4,
    fast: bool = False,
    config: WhiteningConfig | None = None,
) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError("whitening alpha must be in (0, 1)");
    _, _, bands, _, _, _ = _resolve_config(shape, config);
    if fast:
        _check_cuda_config(bands);


def _run_whitening_loop(operator, x: Tensor, height: int, width: int, hada_tiles: list[Pair], mix_times: list[int]) -> Tensor:
    shape = x.shape;
    dtype = x.dtype;
    x = x.reshape(-1).to(torch.float32);
    for (h, w), num_steps in zip(hada_tiles, mix_times):
        for _ in range(num_steps):
            x = _hadamard_step(x, height, width, h, w);
            x = operator.whiten_tile_mean_var(x);
            x = r_to_c(x);
            x = operator.whiten_tile_mean_var(x);
            x = c_to_r(x);
        for _ in range(num_steps):
            x = _hadamard_step_inv(x, height, width, h, w);
    return x.reshape(shape).to(dtype);


class Whitener:
    """NoiseTilt whitening operator.""";

    def __init__(
        self,
        shape: list[int] | tuple[int, ...] | torch.Size,
        device: str | torch.device = "cuda",
        alpha: float = 1e-4,
        config: WhiteningConfig | None = None,
    ) -> None:
        self.Lc: dict[tuple[int, int, int], Tensor] = {};
        self.Uc: dict[tuple[int, int, int], Tensor] = {};
        self.Lg: dict[tuple[int, int], Tensor] = {};
        self.Ug: dict[tuple[int, int], Tensor] = {};
        self.device = torch.device(device);
        (
            self.H,
            self.W,
            self.TILE_SIZE_BAND,
            self.TILE_SIZE_MVAR,
            self.TILE_SIZE_HADA,
            self.TILE_MIX_TIMES,
        ) = _resolve_config(shape, config);

        n = self.H * self.W;
        for band_h, band_w in self.TILE_SIZE_BAND:
            d = band_h * band_w;
            for stat_h, stat_w in self.TILE_SIZE_MVAR:
                f = stat_h * stat_w;
                m = n // d // f;
                ranks = np.arange(m, dtype=np.float64);
                p_lo = beta.ppf(alpha / 2.0, ranks + 1, m - ranks);
                p_hi = beta.ppf(1.0 - alpha / 2.0, ranks + 1, m - ranks);
                ranks = np.arange(d, dtype=np.float64).reshape(1, -1);
                lo, hi = p_lo.reshape(-1, 1), p_hi.reshape(-1, 1);
                lo2 = beta.ppf(lo, ranks + 1, d - ranks);
                hi2 = beta.ppf(hi, ranks + 1, d - ranks);
                self.Lg[(m, d)] = normal_icdf(torch.from_numpy(lo2)).to(device=self.device, dtype=torch.float32);
                self.Ug[(m, d)] = normal_icdf(torch.from_numpy(hi2)).to(device=self.device, dtype=torch.float32);
                if f == 1:
                    self.Lc[(m, d, f)] = torch.zeros_like(self.Lg[(m, d)]);
                    self.Uc[(m, d, f)] = torch.zeros_like(self.Ug[(m, d)]);
                else:
                    self.Lc[(m, d, f)] = torch.from_numpy(chi2.ppf(lo2, f - 1)).to(
                        device=self.device, dtype=torch.float32
                    );
                    self.Uc[(m, d, f)] = torch.from_numpy(chi2.ppf(hi2, f - 1)).to(
                        device=self.device, dtype=torch.float32
                    );

    def _whiten_band(
        self,
        x: Tensor,
        h0: int,
        w0: int,
        lower: dict[tuple[int, ...], Tensor],
        upper: dict[tuple[int, ...], Tensor],
        f: int | None = None,
    ) -> Tensor:
        for h, w in self.TILE_SIZE_BAND:
            d = h * w;
            x = _tile_forward(x, h0, w0, h, w);
            m = x.shape[0];
            key = (m, d) if f is None else (m, d, f);
            sorx1, agsx1 = torch.sort(x, dim=1);
            sorx0, agsx0 = torch.sort(sorx1, dim=0);
            sorx0 = torch.clamp(sorx0, lower[key], upper[key]);
            sorx1.scatter_(0, agsx0, sorx0);
            x.scatter_(1, agsx1, sorx1);
            x = _tile_backward(x, h0, w0, h, w);
        return x;

    def whiten_band_gaussian(self, x: Tensor, h0: int, w0: int) -> Tensor:
        return self._whiten_band(x, h0, w0, self.Lg, self.Ug);

    def whiten_band_chi(self, x: Tensor, h0: int, w0: int, f: int) -> Tensor:
        return self._whiten_band(x, h0, w0, self.Lc, self.Uc, f);

    def whiten_tile_mean_var(self, x: Tensor) -> Tensor:
        for h, w in self.TILE_SIZE_MVAR:
            if h == 1 and w == 1:
                x = self.whiten_band_gaussian(x, self.H, self.W);
                continue;
            d = h * w;
            k = d**0.5;
            h0, w0 = self.H // h, self.W // w;
            x = x.reshape(h0, h, w0, w).permute(0, 2, 1, 3).reshape(-1, d);
            sx = torch.mean(x, dim=1) * k;
            nx = self.whiten_band_gaussian(sx.clone(), h0, w0);
            vx = d * (torch.mean(x**2, dim=1) - torch.mean(x, dim=1) ** 2);
            mx = self.whiten_band_chi(vx.clone(), h0, w0, d);
            x = nx.unsqueeze(1) / k + (x - sx.unsqueeze(1) / k) * (
                (mx / torch.clamp(vx, min=1e-12)).unsqueeze(1) ** 0.5
            );
            x = x.reshape(h0, w0, h, w).permute(0, 2, 1, 3).reshape(-1);
        return x;

    def whiten(self, x: Tensor) -> Tensor:
        return _run_whitening_loop(self, x, self.H, self.W, self.TILE_SIZE_HADA, self.TILE_MIX_TIMES);


def _load_whitening_cuda():
    try:
        import whitening_cuda as module

        if hasattr(module, "is_available"):
            return module;
    except ImportError:
        pass;

    try:
        from whitening_cuda import whitening_cuda as module

        return module;
    except ImportError as exc:
        raise RuntimeError(
            "CUDA whitening extension is unavailable. Install it with "
            "`pip install ./whitening_cuda` from the repository root."
        ) from exc;


class WhitenerCuda:
    """CUDA-accelerated NoiseTilt whitening operator.

    The CUDA path accelerates the repeated order-statistic projection used by
    `whiten_tile_mean_var`.
    """;

    def __init__(
        self,
        shape: list[int] | tuple[int, ...] | torch.Size,
        device: str | torch.device = "cuda",
        alpha: float = 1e-4,
        config: WhiteningConfig | None = None,
    ) -> None:
        self.whitening_cuda = _load_whitening_cuda();
        if not self.whitening_cuda.is_available():
            raise RuntimeError(
                "CUDA whitening extension is not built. Install it with "
                "`pip install ./whitening_cuda` from the repository root."
            );

        self.device = torch.device(device);
        if self.device.type != "cuda":
            raise ValueError("WhitenerCuda requires a CUDA device");

        (
            self.H,
            self.W,
            self.TILE_SIZE_BAND,
            self.TILE_SIZE_MVAR,
            self.TILE_SIZE_HADA,
            self.TILE_MIX_TIMES,
        ) = _resolve_config(shape, config);
        _check_cuda_config(self.TILE_SIZE_BAND);

        self._prepare_bounds(alpha);
        self._prepare_workspaces();

    def _prepare_bounds(self, alpha: float) -> None:
        bounds: list[Tensor] = [];
        bound_base: list[int] = [];
        row_index: list[Tensor] = [];
        row_index_base: list[int] = [];
        offsets: list[Tensor] = [];
        offsets_base: list[int] = [];
        cur_bound = cur_row = cur_offset = 0;
        n = self.H * self.W;

        for stat_h, stat_w in self.TILE_SIZE_MVAR:
            f = stat_h * stat_w;
            size = n // f;
            for band_h, band_w in self.TILE_SIZE_BAND:
                d = band_h * band_w;
                m = size // d;
                ranks = np.arange(m, dtype=np.float64);
                p_lo = beta.ppf(alpha / 2.0, ranks + 1, m - ranks);
                p_hi = beta.ppf(1.0 - alpha / 2.0, ranks + 1, m - ranks);

                inner = np.arange(d, dtype=np.float64).reshape(-1, 1);
                lo = p_lo.reshape(1, -1);
                hi = p_hi.reshape(1, -1);
                lo2 = beta.ppf(lo, inner + 1, d - inner);
                hi2 = beta.ppf(hi, inner + 1, d - inner);

                g_lo = normal_icdf(torch.from_numpy(lo2)).to(device=self.device, dtype=torch.float32).reshape(-1);
                g_hi = normal_icdf(torch.from_numpy(hi2)).to(device=self.device, dtype=torch.float32).reshape(-1);
                if f == 1:
                    c_lo = torch.zeros_like(g_lo);
                    c_hi = torch.zeros_like(g_hi);
                else:
                    c_lo = torch.from_numpy(chi2.ppf(lo2, f - 1)).to(
                        device=self.device, dtype=torch.float32
                    ).reshape(-1);
                    c_hi = torch.from_numpy(chi2.ppf(hi2, f - 1)).to(
                        device=self.device, dtype=torch.float32
                    ).reshape(-1);

                bounds += [g_lo, g_hi, c_lo, c_hi];
                row_index.append(torch.arange(d * m, dtype=torch.int32, device=self.device) % m);
                offsets.append(torch.arange(d + 1, dtype=torch.int32, device=self.device) * m);

                bound_base.append(cur_bound);
                row_index_base.append(cur_row);
                offsets_base.append(cur_offset);
                cur_bound += 4 * size;
                cur_row += size;
                cur_offset += d + 1;

        band_sizes: list[int] = [];
        for h, w in self.TILE_SIZE_BAND:
            band_sizes.extend([h, w]);

        self.bounds = torch.cat(bounds, dim=0).contiguous();
        self.row_index = torch.cat(row_index, dim=0).contiguous();
        self.offsets = torch.cat(offsets, dim=0).contiguous();
        self.bound_base = torch.tensor(bound_base, dtype=torch.int32).contiguous();
        self.row_index_base = torch.tensor(row_index_base, dtype=torch.int32).contiguous();
        self.offsets_base = torch.tensor(offsets_base, dtype=torch.int32).contiguous();
        self.band_sizes = torch.tensor(band_sizes, dtype=torch.int32).contiguous();

    def _prepare_workspaces(self) -> None:
        n = self.H * self.W;
        self.val1 = torch.empty(n, dtype=torch.float32, device=self.device).contiguous();
        self.val2 = torch.empty(n, dtype=torch.float32, device=self.device).contiguous();
        self.arg1 = torch.empty(n, dtype=torch.int32, device=self.device).contiguous();
        self.arg2 = torch.empty(n, dtype=torch.int32, device=self.device).contiguous();

        max_bytes = 0;
        qid = 0;
        for stat_h, stat_w in self.TILE_SIZE_MVAR:
            size = (self.H * self.W) // (stat_h * stat_w);
            for band_h, band_w in self.TILE_SIZE_BAND:
                d = band_h * band_w;
                m = size // d;
                start = int(self.offsets_base[qid].item());
                row_start = int(self.row_index_base[qid].item());
                max_bytes = max(
                    max_bytes,
                    int(
                        self.whitening_cuda.cub_temp_bytes_cuda(
                            self.val1,
                            self.row_index[row_start : row_start + size].contiguous(),
                            self.offsets[start : start + d + 1].contiguous(),
                            self.val2,
                            self.arg2,
                            d * m,
                            d,
                        )
                    ),
                );
                qid += 1;
        self.temp_bytes = max_bytes;
        self.temp = torch.empty(max_bytes, dtype=torch.uint8, device=self.device).contiguous();

    def whiten_band_cuda(self, x: Tensor, height: int, width: int, mvar_id: int, statistic: int) -> Tensor:
        x = x.contiguous();
        query_start = mvar_id * len(self.TILE_SIZE_BAND);
        self.whitening_cuda.whiten_band_cuda(
            x,
            self.bounds,
            self.bound_base,
            self.row_index,
            self.row_index_base,
            self.offsets,
            self.offsets_base,
            self.val1,
            self.arg1,
            self.val2,
            self.arg2,
            self.temp,
            self.band_sizes,
            height,
            width,
            query_start,
            statistic,
            self.temp_bytes,
            len(self.TILE_SIZE_BAND),
        );
        return x;

    def whiten_tile_mean_var(self, x: Tensor) -> Tensor:
        for mvar_id, (h, w) in enumerate(self.TILE_SIZE_MVAR):
            if h == 1 and w == 1:
                x = self.whiten_band_cuda(x, self.H, self.W, mvar_id, 0);
                continue;

            d = h * w;
            k = d**0.5;
            h0, w0 = self.H // h, self.W // w;
            y = _tile_forward(x, self.H, self.W, h, w);
            sy = y.mean(dim=1) * k;
            vy = d * y.square().mean(dim=1) - sy.square();
            ny = self.whiten_band_cuda(sy.clone(), h0, w0, mvar_id, 0);
            my = self.whiten_band_cuda(vy.clone(), h0, w0, mvar_id, 1);
            y = ny.unsqueeze(1) / k + (y - sy.unsqueeze(1) / k) * (
                (my / torch.clamp(vy, min=1e-12)).unsqueeze(1).sqrt()
            );
            x = _tile_backward(y, self.H, self.W, h, w);
        return x;

    def whiten(self, x: Tensor) -> Tensor:
        return _run_whitening_loop(self, x, self.H, self.W, self.TILE_SIZE_HADA, self.TILE_MIX_TIMES);


def make_whitener(
    shape: list[int] | tuple[int, ...] | torch.Size,
    device: str | torch.device = "cuda",
    alpha: float = 1e-4,
    fast: bool = False,
    config: WhiteningConfig | None = None,
) -> Whitener | WhitenerCuda:
    if fast:
        return WhitenerCuda(shape, device=device, alpha=alpha, config=config);
    return Whitener(shape, device=device, alpha=alpha, config=config);
