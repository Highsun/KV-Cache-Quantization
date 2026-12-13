"""学生实现：真实 FP8 存储与反量化。"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor, dtype


@dataclass(frozen=True)
class QuantizedKV:
    codes: "Tensor"
    scale: "Tensor"


def quantize(x: "Tensor", granularity: str, fp8_dtype: "dtype") -> QuantizedKV:
    """量化 [Hkv, T, D] 的一个 K 或 V。

    granularity 为 tensor 或 head，分别返回标量 float32 scale 或 [Hkv,1,1] scale。
    fp8_dtype 支持 torch.float8_e4m3fn 与 torch.float8_e5m2。
    codes 形状和设备与 x 一致，dtype 为指定 FP8 格式；scale 有限且为正。
    输入须为非空的三维实数张量，转成 FP32 后各元素须有限。
    输入、粒度或格式不符合约定时抛出 ValueError。
    """
    import torch

    if not isinstance(x, torch.Tensor) or x.ndim != 3 or x.numel() == 0:
        raise ValueError("FP8 量化需要非空的 [Hkv, T, D] 张量")
    if x.layout != torch.strided or x.is_complex() or x.is_quantized:
        raise ValueError("FP8 量化需要普通的实数张量")
    if granularity not in ("tensor", "head"):
        raise ValueError("FP8 量化粒度必须为 tensor 或 head")
    if fp8_dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError("FP8 格式必须为 float8_e4m3fn 或 float8_e5m2")

    values = x.to(dtype=torch.float32)
    if granularity == "tensor":
        peak = values.abs().amax()
    else:
        peak = values.abs().amax(dim=(1, 2), keepdim=True)
    if not torch.isfinite(peak).all():
        raise ValueError("FP8 量化输入转成 FP32 后必须为有限值")

    max_code = torch.finfo(fp8_dtype).max
    # 极小的非零峰值也需要一个可作为除数的正 FP32 scale。
    nonzero_scale = (peak / max_code).clamp_min(torch.finfo(torch.float32).tiny)
    scale = torch.where(peak == 0, 1.0, nonzero_scale)
    normalized = (values / scale).clamp_(-max_code, max_code)
    return QuantizedKV(codes=normalized.to(dtype=fp8_dtype), scale=scale)


def dequantize(storage: QuantizedKV, output_dtype: "dtype") -> "Tensor":
    """在原设备恢复为指定 dtype，保留原始载荷。载荷或广播维度非法时抛出 ValueError。"""
    import torch

    if not isinstance(storage, QuantizedKV):
        raise ValueError("FP8 反量化需要 QuantizedKV 载荷")
    if not isinstance(output_dtype, torch.dtype):
        raise ValueError("FP8 反量化需要指定 PyTorch 输出 dtype")

    codes, scale = storage.codes, storage.scale
    if (not isinstance(codes, torch.Tensor) or codes.layout != torch.strided
            or codes.ndim != 3 or codes.numel() == 0
            or codes.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2)):
        raise ValueError("codes 必须为非空的 [Hkv, T, D] FP8 张量")
    if (not isinstance(scale, torch.Tensor) or scale.layout != torch.strided
            or scale.device != codes.device or scale.dtype != torch.float32
            or scale.shape not in ((), (codes.shape[0], 1, 1))):
        raise ValueError("scale 必须与 codes 同设备且为标量或 [Hkv, 1, 1] FP32 张量")

    values = codes.to(dtype=torch.float32)
    valid_scale = (torch.isfinite(scale) & (scale > 0)).all()
    if not (valid_scale & torch.isfinite(values).all()):
        raise ValueError("codes 和 scale 必须有限，且 scale 必须为正")
    return (values * scale).to(dtype=output_dtype)
