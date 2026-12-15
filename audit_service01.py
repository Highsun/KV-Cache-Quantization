"""从 3 号原始 JSON 和服务日志独立复算，标准输出为逐轮 CSV。"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent


def require(ok, name):
    if not ok:
        raise ValueError(f"核验未通过：{name}")


def audit(folder, source):
    raw = (folder / "input.json").read_bytes()
    require(raw == source.read_bytes(), "与 2 号原始输入逐字节一致")
    local = json.loads(raw)
    requests = local["requests"]
    require(local["status"] == "completed" and not local["config"]["smoke"]
            and [len(q["prompt"]) for q in requests] == [512, 2048, 4096], "正式输入")
    rows, stats, capacity = [], {}, {}
    commands = []
    outputs = {}
    for label, dtype in (("bf16", "auto"), ("fp8", "fp8_e4m3")):
        args = shlex.split((folder / f"{label}.sh").read_text(encoding="utf8"))
        for key, value in {"--dtype": "bfloat16", "--kv-cache-dtype": dtype,
                           "--kv-cache-memory-bytes": "4294967296", "--block-size": "16",
                           "--max-model-len": "4608", "--tensor-parallel-size": "1",
                           "--attention-backend": "TRITON_ATTN"}.items():
            require(args[args.index(key)+1] == value, (label, key))
        require("--no-enable-prefix-caching" in args, "APC")
        args[args.index("--kv-cache-dtype")+1] = "KV"
        commands.append(args)
        log = (folder / f"{label}.log").read_text(encoding="utf8")
        for item in ("Using AttentionBackendEnum.TRITON_ATTN backend", "v0.32.0",
                     "VLLM_USE_FLASHINFER_SAMPLER=0", "speculative_config=None"):
            require(item in log, (label, item))
        caps = re.findall(r"GPU KV cache size:\s*([\d,]+) tokens", log)
        require(len(caps) == 1, label)
        capacity[label] = int(caps[0].replace(",", ""))
        data = json.loads((folder / f"{label}.json").read_bytes())
        require(data["status"] == "completed" and data["schema_version"] == 2
                and data["requests"] == requests, label)
        for k, v in dict(label=label, topic="serve", seed=42, apc="off", tokens=64,
                         repeats=3, smoke=False, served_model="Qwen/Qwen3-4B").items():
            require(data["config"][k] == v, (label, k))
        for q, case in zip(requests, data["cases"], strict=True):
            n = len(q["prompt"])
            samples = case["samples"]
            require(case["id"] == q["id"] and case["warmup"]["repeat"] == 0
                    and [s["repeat"] for s in samples] == [1, 2, 3], (label, n))
            for s in [case["warmup"], *samples]:
                req = s["request"]
                require(req["prompt_token_ids"] == q["prompt"] and len(req["output_ids"]) == 64,
                        (label, n, s["repeat"]))
                if not s["repeat"]:
                    continue
                require(s["apc"]["enabled"] is False and
                        s["apc"]["local_compute_tokens"]["value"] == n, "APC 实际工作量")
                first, last = req["first_packet_ms"], req["last_packet_ms"]
                batch = req["first_batch_tokens"]
                require(1 <= batch < 64 and 0 <= first <= last and math.isfinite(last), "时间窗口")
                tpot = (last - first) / (64 - batch)
                require(math.isclose(first, req["ttft_ms"]) and math.isclose(tpot, req["tpot_ms"]),
                        (label, n, "TTFT/TPOT"))
                outputs[label, n, s["repeat"]] = req["output_ids"]
                rows.append((label, n, s["repeat"], batch, first, last, tpot))
            stats[label, n] = tuple(median(row[i] for row in rows[-3:]) for i in (4, 6))
    require(commands[0] == commands[1], "两组命令仅 KV 格式有差异")
    print("SHA256", hashlib.sha256(raw).hexdigest(), file=sys.stderr)
    print(capacity, "FP8/BF16", capacity["fp8"]/capacity["bf16"], file=sys.stderr)
    for n in (512, 2048, 4096):
        matches = [sum(x == y for x, y in zip(outputs["bf16", n, r], outputs["fp8", n, r]))
                   for r in (1, 2, 3)]
        print(n, "same-position output matches / 64", matches, file=sys.stderr)
        for metric, b, f in zip(("TTFT", "TPOT"), stats["bf16", n], stats["fp8", n]):
            print(n, metric, f"BF16={b:.4f} FP8={f:.4f} change={f/b-1:+.2%}", file=sys.stderr)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "results/service-run-dv6hinpb")
    parser.add_argument("--input", type=Path, default=ROOT / "results/member2_1215/01-local.json")
    args = parser.parse_args()
    values = audit(args.folder, args.input)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["kv", "prompt_tokens", "repeat", "first_batch_tokens", "ttft_ms", "last_packet_ms", "tpot_ms"])
    writer.writerows(values)
