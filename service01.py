"""Lab 01 / 3 号。用课程客户端顺序测量两个独立的 vLLM 进程。"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import socket
from statistics import median
import subprocess as sp
import sys
import tempfile
import time
from urllib.request import build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from inference_labs.cli import TARGET_REV, read_requests
from inference_labs.kv_cases import seeded_ids

FORMATS = {"bf16": "auto", "fp8": "fp8_e4m3"}
LENGTHS = (512, 2048, 4096)
URL = "http://127.0.0.1:8000"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def requests():
    return [{"id": f"length-{n}", "prompt": seeded_ids(n, 42)} for n in LENGTHS]


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    check(data["schema_version"] == 2 and data["status"] == "completed"
          and data["config"]["smoke"] is False, f"{path} 不是已完成的正式结果")
    check(read_requests(path) == requests(), f"{path} 与默认正式请求不一致")
    return data


def validate_local(path):
    data = load(path)
    cfg = data["config"]
    check(cfg["topic"] == "01" and cfg["repeats"] >= 3 and cfg["seed"] == 42
          and cfg["fp8"] == "float8_e4m3fn" and cfg["model_revision"] == TARGET_REV,
          "请核对 2 号的模型、种子、格式和重复数")
    expected = {(n, layer, v) for n in LENGTHS for layer in (0, 18, 35)
                for v in ("bf16", "tensor", "head")}
    cases = data["cases"]
    check(len(cases) == 27 and {(c["length"], c["layer"], c["variant"]) for c in cases} == expected
          and all(c["correct"] is True for c in cases if c["variant"] != "bf16"),
          "正式矩阵不完整或 FP8 未通过")


def server(args, label):
    return [str(args.vllm), "serve", str(args.model), "--served-model-name", "Qwen/Qwen3-4B",
            "--dtype", "bfloat16", "--kv-cache-dtype", FORMATS[label],
            "--kv-cache-memory-bytes", "4294967296", "--block-size", "16",
            "--max-model-len", "4608", "--tensor-parallel-size", "1",
            "--generation-config", "vllm", "--no-enable-prefix-caching",
            "--host", "127.0.0.1", "--port", "8000", "--attention-backend", "TRITON_ATTN"]


def collect(folder, label, source, smoke):
    cmd = [sys.executable, "-m", "inference_labs", "serve", "--inputs", str(source),
           "--tokens", "64", "--repeats", "1" if smoke else "3", "--apc", "off",
           "--seed", "42", "--label", label, "--output", str(folder / f"{label}.json")]
    if smoke:
        cmd.append("--smoke")
    return cmd


def measure(args, folder, label, source):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 8000))
    start = server(args, label)
    client = collect(folder, label, source, args.mode == "trial")
    (folder / f"{label}.sh").write_text("VLLM_USE_FLASHINFER_SAMPLER=0 " + shlex.join(start) + "\n", encoding="utf-8")
    (folder / f"{label}-client.sh").write_text(shlex.join(client) + "\n", encoding="utf-8")
    log = folder / f"{label}.log"
    print("正在启动", label, log, flush=True)
    http = build_opener(ProxyHandler({}))
    with log.open("x") as stream:
        proc = sp.Popen(start, stdout=stream, stderr=sp.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                check(proc.poll() is None, f"服务退出，请检查 {log}")
                try:
                    with http.open(URL + "/health", timeout=3) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(3)
            else:
                raise TimeoutError(log)
            check(proc.poll() is None, "服务已退出")
            sp.run(client, check=True)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
                proc.wait(timeout=120)
    lines = log.read_text(errors="replace").splitlines()
    evidence_pattern = re.compile(
        r"GPU KV cache size|AttentionBackendEnum|VLLM_USE_FLASHINFER_SAMPLER|kv_cache_dtype|[kv]_scale",
        re.I,
    )
    evidence = [line for line in lines if evidence_pattern.search(line)]
    (folder / f"{label}-evidence.txt").write_text("\n".join(evidence), encoding="utf-8")


def summary(folder):
    validate_local(folder / "input.json")
    rows = ["|KV|输入 Token|轮数|TTFT 中位数 (ms)|TPOT 中位数 (ms/token)|",
            "|---|---:|---:|---:|---:|"]
    for label in FORMATS:
        data = load(folder / f"{label}.json")
        cfg = data["config"]
        check(all(cfg[k] == v for k, v in dict(topic="serve", label=label, repeats=3,
              tokens=64, apc="off", served_model="Qwen/Qwen3-4B", base_url=URL).items()), "采集参数异常")
        for row, case in zip(requests(), data["cases"], strict=True):
            samples = case["samples"]
            check(case["id"] == row["id"] and [s["repeat"] for s in samples] == [1, 2, 3], "条件或轮数异常")
            for trial in [case["warmup"], *samples]:
                req = trial["request"]
                check(req["prompt_token_ids"] == row["prompt"] and len(req["output_ids"]) == 64, "输入或输出长度异常")
            values = []
            for key in ("ttft_ms", "tpot_ms"):
                ms = [s["request"][key] for s in samples]
                check(all(x is None or (math.isfinite(x) and x >= 0) for x in ms), key)
                values.append("缺值，待核查" if None in ms else f"{median(ms):.4f}")
            rows.append(f"|{label}|{len(row['prompt'])}|3|{values[0]}|{values[1]}|")
    return "\n".join(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["plan", "trial", "run", "summary"])
    p.add_argument("--input", type=Path, default=ROOT / "results/member2_1215/01-local.json")
    p.add_argument("--folder", type=Path)
    p.add_argument("--model", type=Path, default=Path("/root/autodl-tmp/models/qwen3-4b"))
    p.add_argument("--vllm", default="/root/autodl-tmp/kv01-vllm/bin/vllm")
    p.add_argument("--fp8-first", action="store_true", help="按归档实验的顺序先运行 FP8")
    args = p.parse_args()
    order = ("fp8", "bf16") if args.fp8_first else ("bf16", "fp8")
    if args.mode == "summary":
        if not args.folder:
            p.error("summary 需要 --folder")
        print(summary(args.folder))
        return
    if args.mode == "plan":
        print("默认请求长度", [len(r["prompt"]) for r in requests()])
        for label in order:
            print(shlex.join(server(args, label)))
        if args.input.exists():
            validate_local(args.input)
            print("正式输入检查通过")
        else:
            print("等待正式输入", args.input)
        return
    raw = args.input.read_bytes() if args.mode == "run" else json.dumps(requests()).encode()
    base = ROOT / "results"
    base.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"service-{args.mode}-", dir=base))
    print(folder, flush=True)
    source = folder / "input.json"
    source.write_bytes(raw)
    if args.mode == "run":
        validate_local(source)
    # 采集器使用当前解释器，服务和编译工具使用独立环境。
    os.environ["PATH"] = str(Path(args.vllm).absolute().parent) + os.pathsep + os.environ["PATH"]
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "localhost,127.0.0.1"
    check((args.model / "config.json").exists(), "模型路径无效")
    with (folder / "environment.txt").open("x") as env:
        print("input SHA256", hashlib.sha256(raw).hexdigest(), "revision (expected)", TARGET_REV,
              sys.version, sys.executable, time.ctime(), os.getcwd(), file=env, flush=True)
        print("VLLM_USE_FLASHINFER_SAMPLER=0", file=env, flush=True)
        print("KV order:", *order, file=env, flush=True)
        sp.run(["nvidia-smi"], stdout=env, check=True)
        version = sp.check_output([args.vllm, "--version"], text=True, stderr=sp.STDOUT)
        print(version, file=env)
        check("0.32.0" in version.split(), "需使用 vLLM 0.32.0")
        sp.run([str(Path(args.vllm).with_name("python")), "-m", "pip", "list"], stdout=env, check=True)
    for label in order:
        measure(args, folder, label, source)
    if args.mode == "run":
        report = summary(folder)
        (folder / "summary.md").write_text(report + "\n", encoding="utf-8")
        print(report)
    print("请复核日志并备份结果。确认无人使用后可普通关机，保留实例。", folder)


if __name__ == "__main__":
    main()
