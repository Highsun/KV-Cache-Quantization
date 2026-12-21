"""教师 GPU 验证和测量：实验 01 · FP8 KV Cache。"""

import random
from contextlib import contextmanager
from functools import partial
from math import isfinite
from time import perf_counter

from .inference_lab_tools import capture_qwen_qkv, measure_cuda
from .lab01_quant import QuantizedKV, dequantize, quantize
from .results import checkpoint, progress


def seeded_ids(length, seed):
    return random.Random(seed).choices(range(1000, 12000), k=length)


def nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def sdpa(q, k, v):
    """连续参考；显式处理 GQA 和后缀 Query 的绝对位置。"""
    import torch

    s, n = k.shape[-2], q.shape[-2]
    mask = torch.arange(s, device=q.device) <= torch.arange(s - n, s, device=q.device)[:, None]
    groups = q.shape[0] // k.shape[0]
    return torch.nn.functional.scaled_dot_product_attention(
        q[None], k.repeat_interleave(groups, dim=0)[None],
        v.repeat_interleave(groups, dim=0)[None], attn_mask=mask,
    )[0]


GRAINS = ("tensor", "head")


@contextmanager
def start_case(out, case_id, **fields):
    started = perf_counter()
    case = {"id": case_id, **fields}
    out["cases"].append(case)
    progress(case_id=case_id, stage="correctness", repeat=None)
    try:
        yield case
    finally:
        case["wall_s"] = perf_counter() - started
        checkpoint()


def timed(case, stage, repeats, work=None, *, prepare=None, check=None):
    case[stage] = []

    def begin(warming, number):
        progress(case_id=case["id"], stage=f"{stage}.warmup" if warming else stage,
                 repeat=None if warming else number)

    def measured(row):
        case["pending"] = {"stage": stage, **row}
        checkpoint()

    def save(row):
        case.pop("pending", None)
        case[stage].append(row)
        checkpoint()

    measure_cuda(work, repeats=repeats, prepare=prepare or (lambda *_: (work, check)),
                 on_start=begin, on_measured=measured, on_sample=save)


def query_check(queries, lengths):
    if not 1 <= queries <= min(lengths):
        raise ValueError(f"Query 数必须在 1 至 {min(lengths)} 之间，实际为 {queries}")


def shape_fields(q, k, v):
    return {"queries": q.shape[-2], "q_shape": list(q.shape),
            "k_shape": list(k.shape), "v_shape": list(v.shape)}


def check_close(result, expected):
    import torch

    torch.testing.assert_close(result, expected, rtol=.03, atol=.03)


def validate_storage(storage, src, grain, dtype):
    import torch

    wanted_scale = () if grain == "tensor" else (src.shape[0], 1, 1)
    if not isinstance(storage, QuantizedKV):
        raise TypeError("实验 01 quantize 返回值须为 QuantizedKV")
    if not isinstance(storage.codes, torch.Tensor) or not isinstance(storage.scale, torch.Tensor):
        raise TypeError("实验 01 codes、scale 必须为张量")
    if (storage.codes.dtype != dtype or storage.codes.shape != src.shape
            or storage.scale.dtype != torch.float32 or storage.scale.shape != wanted_scale
            or not (storage.codes.device == storage.scale.device == src.device)
            or not torch.isfinite(storage.scale).all() or not (storage.scale > 0).all()):
        raise ValueError("实验 01 codes 或 scale 的类型、形状、设备或数值无效")


def error_norms(actual, reference):
    diff = (actual.float() - reference.float()).norm().item()
    norm = reference.float().norm().item()
    return {"diff_norm": diff if isfinite(diff) else None, "reference_norm": norm if isfinite(norm) else None}


def fp8_stage(case, q, k, v, expected, grain, dtype, limits, repeats, seed):
    import torch

    def encode(x, y):
        return quantize(x, grain, dtype), quantize(y, grain, dtype)

    def verify_storage(pair):
        for storage, src in zip(pair, (k, v), strict=True):
            validate_storage(storage, src, grain, dtype)

    def restore(pair):
        return tuple(dequantize(storage, src.dtype) for storage, src in zip(pair, (k, v), strict=True))

    payload = encode(k.clone(), v.clone())
    verify_storage(payload)
    dk, dv = restore(payload)
    for actual, gold in ((dk, k), (dv, v)):
        if not isinstance(actual, torch.Tensor) or (actual.dtype, actual.device, actual.shape) != (gold.dtype, gold.device, gold.shape):
            raise TypeError("实验 01 dequantize 返回值必须匹配 K/V 张量形状、设备和 dtype")
    dk, dv = dk.clone(), dv.clone()  # 保留独立的缓存命中基准，即便学生复用临时缓冲区。
    restored = sdpa(q, dk, dv)
    comparisons = {"k_rel_l2": (dk, k), "v_rel_l2": (dv, v), "attention_rel_l2": (restored, expected)}
    case["error_norms"] = {key: error_norms(*pair) for key, pair in comparisons.items()}
    correct = True
    for key, norms in case["error_norms"].items():
        value = None if None in norms.values() else norms["diff_norm"] / max(norms["reference_norm"], 1e-12)
        case[key] = value
        correct = correct and value is not None and value <= limits[key]
    case.update(correct=correct, stored_bytes=sum(nbytes(t) for p in payload for t in (p.codes, p.scale)))
    checkpoint()
    if not correct:
        return

    def prepare_encode(*_):
        return partial(encode, k.clone(), v.clone()), verify_storage

    rng = torch.Generator(device=k.device).manual_seed(seed)

    def prepare_read(with_attention, warming, number):
        # FP8 两种课程格式均用最高位表示符号；每次生成新的量化载荷，不调用学生解码预填答案。
        inputs, refs = [], []
        for storage, verified in zip(payload, (dk, dv), strict=True):
            mask = torch.randint(0, 2, storage.codes.shape, dtype=torch.uint8, device=k.device, generator=rng)
            bits = storage.codes.view(torch.uint8) ^ (mask << 7)
            inputs.append(QuantizedKV(bits.view(dtype), storage.scale.clone()))
            refs.append(torch.where(mask.bool(), -verified, verified))
        wanted = sdpa(q, *refs) if with_attention else refs

        def run():
            pair = restore(inputs)
            return sdpa(q, *pair) if with_attention else pair

        def validate(actual):
            if with_attention:
                check_close(actual, wanted)
            else:
                for found, ref in zip(actual, wanted, strict=True):
                    check_close(found, ref)

        return run, validate

    timed(case, "encode", repeats, prepare=prepare_encode)
    timed(case, "decode", repeats, prepare=partial(prepare_read, False))
    case["cached_bf16_stored_bytes"] = case["stored_bytes"] + nbytes(dk) + nbytes(dv)
    timed(case, "cached_bf16_attention", repeats, partial(sdpa, q, dk, dv), check=lambda x: check_close(x, restored))
    timed(case, "decode_then_attention", repeats, prepare=partial(prepare_read, True))


def lab01(model, args, out):
    import torch

    dtype = getattr(torch, args.fp8)
    kv_limit = {"float8_e4m3fn": .10, "float8_e5m2": .20}[args.fp8]
    limits = {"k_rel_l2": kv_limit, "v_rel_l2": kv_limit, "attention_rel_l2": .50}
    out["fp8_rel_l2_limits"] = limits
    lengths = (64,) if args.smoke else (512, 2048, 4096)
    query_check(args.queries, lengths)
    out["requests"] = [{"id": f"length-{n}", "prompt": seeded_ids(n, args.seed)} for n in lengths]
    for request in out["requests"]:
        ids = request["prompt"]
        for layer in args.layers[:1] if args.smoke else args.layers:
            progress(case_id=f"{len(ids)}-layer-{layer}", stage="capture", repeat=None)
            q, k, v = capture_qwen_qkv(model, ids, layer)
            q = q[:, -args.queries:]
            expected = sdpa(q, k, v)
            common = dict(length=len(ids), layer=layer, **shape_fields(q, k, v))
            name = f"{len(ids)}-layer-{layer}"
            with start_case(out, f"{name}-bf16", **common, variant="bf16", stored_bytes=nbytes(k) + nbytes(v)) as base:
                timed(base, "attention", args.repeats, partial(sdpa, q, k, v), check=partial(check_close, expected=expected))
            for grain in GRAINS:
                with start_case(out, f"{name}-{grain}", **common, variant=grain) as case:
                    fp8_stage(case, q, k, v, expected, grain, dtype, limits, args.repeats, args.seed)
    failed = [c["id"] for c in out["cases"] if c.get("correct") is False]
    if failed:
        progress(case_id=failed[0], failed_conditions=failed, stage="correctness", repeat=None)
        raise ValueError("FP8 正确性未通过：已保留各条件误差，失败条件未计时")
