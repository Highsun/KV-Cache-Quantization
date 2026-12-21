"""实验 01：从原始记录复算。只需 Python 3.11+ 标准库，接受仓库目录或 GitHub ZIP。"""
from __future__ import annotations
import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import re
import shlex
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path
from statistics import median

HOME = Path(__file__).resolve().parents[1]
LOCAL = "results/member2_1215/"
SERVICE = "results/service-run-dv6hinpb/"
FAILED = "results/service-run-fcb8z8h3/"
FILES = {"E4M3FN": "01-local.json", "E5M2": "01-local-e5m2.json"}
LENGTHS, LAYERS = (512, 2048, 4096), (0, 18, 35)
GRAINS = ("tensor", "head")
METRICS = ("k_rel_l2", "v_rel_l2", "attention_rel_l2")
FULL, HIT = "decode_then_attention", "cached_bf16_attention"
STAGES = ("encode", "decode", FULL, HIT)
REV = "1cfa9a7208912126459214e8b04321603b3df60c"
COMMIT = "edd592a5565d1bd99045e8daf7009350f9c22c08"


def check(ok, where):
    if not ok:
        raise ValueError(f"证据核对不通过，停止输出统计表：{where}")


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def summary(values, key):
    v = list(values)
    check(v and all(math.isfinite(x) for x in v), key)
    return {key + "_" + k: f(v) for k, f in
            (("median", median), ("min", min), ("max", max))}


def csvout(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Source:
    """只读指定成员。Windows 检出时允许 CRLF，另记磁盘字节哈希。"""
    def __init__(self, path):
        self.path = Path(path)
        self.archive = None
        self.hashes = {}
        if self.path.is_file():
            self.archive = zipfile.ZipFile(self.path)
            suffix = LOCAL + FILES["E4M3FN"]
            roots = [n[:-len(suffix)] for n in self.archive.namelist() if n.endswith(suffix)]
            check(len(roots) == 1, "ZIP 内的根目录")
            self.prefix = roots[0]

    def data(self, name):
        b = (self.archive.read(self.prefix + name) if self.archive
             else (self.path / name).read_bytes())
        self.hashes[name] = hashlib.sha256(b).hexdigest()
        return b

    def text(self, name):
        return self.data(name).decode("utf-8-sig")

    def obj(self, name):
        return json.loads(self.text(name))

    def match(self, name, expected):
        b = self.data(name)
        return self.hashes[name] == expected or hashlib.sha256(
            b.replace(b"\r\n", b"\n")).hexdigest() == expected


def normal(d, name, topic, n=3, smoke=False):
    cfg = d["config"]
    check(d["schema_version"] == 2 and d["status"] == "completed" and
          not d.get("error") and cfg["topic"] == topic and cfg["repeats"] == n and
          cfg["smoke"] is smoke and cfg["seed"] == 42 and cfg["model_revision"] == REV,
          name + " / 完整性、配置、预期 revision")
    return cfg


def ratios(c, limits):
    values = {}
    for m in METRICS:
        item = c["error_norms"][m]
        a, b = item["diff_norm"], item["reference_norm"]
        check(all(isinstance(x, (float, int)) and math.isfinite(x) and x >= 0 for x in (a, b)),
              (c["id"], m, "范数"))
        rel = a / max(b, 1e-12)
        check(close(rel, c[m]) and rel <= limits[m] and c["correct"] is True, (c["id"], m))
        values[m] = rel
    return values


def local(src, tables):
    errors, storage, stages, rounds, pairs, detail = [], [], [], [], [], []
    vals, times, counts, elapsed = {}, {}, {}, {}
    smoke = src.obj(LOCAL + "01-smoke.json")
    sc = normal(smoke, "01-smoke", "01", 1, True)
    check(sc["fp8"] == "float8_e4m3fn" and len(smoke["cases"]) == 3, "smoke")
    trial = {}
    for c in smoke["cases"]:
        check((c["length"], c["layer"]) == (64, 0), c["id"])
        trial[c["variant"]] = dict(wall_s=c["wall_s"])
        if c["variant"] != "bf16":
            trial[c["variant"]].update(ratios(c, smoke["fp8_rel_l2_limits"]))
    trial["elapsed_s"] = (datetime.fromisoformat(smoke["finished_at"]) -
                          datetime.fromisoformat(smoke["started_at"])).total_seconds()
    prompts = [{"id": f"length-{t}", "prompt": random.Random(42).choices(
        range(1000, 12000), k=t)} for t in LENGTHS]
    for fmt, file in FILES.items():
        d = src.obj(LOCAL + file)
        cfg = normal(d, file, "01")
        elapsed[fmt] = (datetime.fromisoformat(d["finished_at"]) -
                        datetime.fromisoformat(d["started_at"])).total_seconds()
        check(cfg["fp8"] == "float8_" + fmt.lower() and cfg["queries"] == 4
              and cfg["layers"] == list(LAYERS) and d["requests"] == prompts, file)
        env = d["environment"]
        check(env["attention_backend"] == "sdpa" and env["dtype"] == "torch.bfloat16"
              and "4090 D" in env["gpu"], file + " / 环境")
        cap = 0.10 if fmt == "E4M3FN" else 0.20
        limits = dict(zip(METRICS, [cap, cap, .50]))
        check(d["fp8_rel_l2_limits"] == limits, file + " / 误差门槛")
        cases = {(c["length"], c["layer"], c["variant"]): c for c in d["cases"]}
        expected = set(itertools.product(LENGTHS, LAYERS, ("bf16", *GRAINS)))
        check(len(d["cases"]) == len(expected) and cases.keys() == expected, file + " / 矩阵")
        for (t, layer, grain), c in sorted(cases.items()):
            ident = f"{t}-layer-{layer}-{grain}"
            check(c["id"] == ident and not c.get("pending") and not c.get("error") and
                  c["q_shape"] == [32, 4, 128] and c["queries"] == 4 and
                  c["k_shape"] == c["v_shape"] == [8, t, 128], ident)
            key = dict(format=fmt, length=t, layer=layer, variant=grain, case_id=ident)
            base = cases[t, layer, "bf16"]["stored_bytes"]
            fp = grain != "bf16"
            scale = {"bf16": 0, "tensor": 8, "head": 64}[grain]
            stored = c["stored_bytes"]
            check(base == 4096*t and stored == (2048*t if fp else base)+scale, ident+" / 存储")
            if fp:
                check(c["cached_bf16_stored_bytes"] == base + stored, ident+" / 缓存命中")
                v = vals[fmt, t, layer, grain] = ratios(c, limits)
                errors.append(dict(**key, **v))
                for m in METRICS:
                    detail.append(dict(file=file, case=ident, metric=m, **c["error_norms"][m],
                                       recomputed=v[m], limit=limits[m]))
            storage.append(dict(**key, payload_bytes=stored-scale, scale_bytes=scale,
                                stored_bytes=stored, bf16_bytes=base, compression=base/stored,
                                saving_pct=100*(1-stored/base),
                                cached_bf16_stored_bytes=c.get("cached_bf16_stored_bytes", "")))
            for stage in STAGES if fp else ("attention",):
                items = c[stage]
                check(sorted(u["repeat"] for u in items) == [1, 2, 3], (ident, stage))
                rows = []
                for r in items:
                    extra = r["peak_allocated_bytes"] - r["allocated_before_bytes"]
                    check(extra >= 0 and r["cuda_ms"] > 0 and r["wall_ms"] > 0, (ident, stage))
                    rows.append(dict(**key, stage=stage, **r, extra_bytes=extra))
                rounds.extend(rows)
                row = dict(**key, stage=stage, n=len(rows))
                for m in ("cuda_ms", "wall_ms", "extra_bytes"):
                    row.update(summary((u[m] for u in rows), m))
                stages.append(row)
                times[fmt, t, layer, grain, stage] = row
        for t, layer, g in itertools.product(LENGTHS, LAYERS, GRAINS):
            b, a = times[fmt, t, layer, "bf16", "attention"], times[fmt, t, layer, g, FULL]
            row = dict(format=fmt, length=t, layer=layer, variant=g)
            for m in ("cuda_ms", "wall_ms"):
                x, y = b[m+"_median"], a[m+"_median"]
                row.update({"bf16_"+m: x, "fp8_"+m: y, m+"_ratio": y/x})
            pairs.append(row)
        counts[fmt] = {m: sum(vals[fmt,t,l,"head"][m] < vals[fmt,t,l,"tensor"][m]
                               for t,l in itertools.product(LENGTHS, LAYERS)) for m in METRICS}
    counts["E4_lower_than_E5"] = {m: sum(vals["E4M3FN",t,l,g][m] < vals["E5M2",t,l,g][m]
        for t,l,g in itertools.product(LENGTHS, LAYERS, GRAINS)) for m in METRICS}
    bylen, bygrain = [], []
    for fmt, g in itertools.product(FILES, GRAINS):
        a = [r for r in pairs if r["format"] == fmt and r["variant"] == g]
        v = [r for r in errors if r["format"] == fmt and r["variant"] == g]
        row = dict(format=fmt, variant=g, conditions=len(a))
        for m in METRICS:
            row.update(summary((r[m] for r in v), m))
        for m in ("cuda_ms_ratio","wall_ms_ratio"):
            row.update(summary((r[m] for r in a), m))
        bygrain.append(row)
    for fmt, t, g in itertools.product(FILES, LENGTHS, ("bf16", *GRAINS)):
        for s in (("attention",) if g=="bf16" else STAGES):
            row = dict(format=fmt, length=t, variant=g, stage=s, layers=3, repeats_per_layer=3)
            for m in ("cuda_ms", "wall_ms", "extra_bytes"):
                row.update(summary((times[fmt,t,l,g,s][m+"_median"] for l in LAYERS), m))
            bylen.append(row)
    tables.update(storage=storage, errors=errors, error_norms=detail, local_rounds=rounds,
                  stages=stages, read_ratios=pairs, by_variant=bygrain, stages_by_length=bylen)
    return prompts, dict(smoke=trial, lower_counts=counts, elapsed_s=elapsed)


def service(src, prompts, tables):
    check(src.data(SERVICE+"input.json") == src.data(LOCAL+FILES["E4M3FN"]), "服务输入副本不一致")
    cap, arg, starts, rounds, outputs, groups, delta = {}, {}, {}, [], {}, {}, []
    for label, dtype in (("bf16", "auto"), ("fp8", "fp8_e4m3")):
        cmd = shlex.split(src.text(SERVICE+label+".sh"))
        switches = {"--kv-cache-memory-bytes":"4294967296", "--block-size":"16",
                    "--max-model-len":"4608", "--tensor-parallel-size":"1", "--dtype":"bfloat16",
                    "--kv-cache-dtype":dtype, "--attention-backend":"TRITON_ATTN"}
        check(all(cmd[cmd.index(k)+1] == v for k,v in switches.items())
              and "--no-enable-prefix-caching" in cmd, label+" / 启动命令")
        cmd[cmd.index("--kv-cache-dtype")+1] = "KV_DTYPE"
        arg[label] = cmd
        log = src.text(SERVICE+label+".log")
        check(all(s in log for s in ["v0.32.0", "AttentionBackendEnum.TRITON_ATTN backend",
              "VLLM_USE_FLASHINFER_SAMPLER=0", "speculative_config=None", "dtype=torch.bfloat16"]),
              label+" / 后端")
        if label == "fp8":
            check("kv_cache_dtype=fp8_e4m3" in log and "quantization_config=None" in log,
                  "服务端 FP8 量化配置")
        hits = re.findall(r"GPU KV cache size: ([\d,]+) tokens", log)
        check(len(hits)==1, label+" / 容量")
        cap[label] = int(hits[0].replace(",", ""))
        d = src.obj(SERVICE+label+".json")
        cfg = normal(d, label, "serve")
        starts[label] = d["started_at"]
        check(cfg["tokens"]==64 and cfg["apc"]=="off" and cfg["label"]==label
              and d["requests"]==prompts and len(d["cases"])==3, label)
        cases = {c["id"]: c for c in d["cases"]}
        for prompt in prompts:
            ident = prompt["id"]
            c = cases[ident]
            t = len(prompt["prompt"])
            warm = c["warmup"]["request"]
            check(warm["prompt_token_ids"]==prompt["prompt"] and len(warm["output_ids"])==64
                  and not c.get("pending") and not c.get("error"), (label,ident,"预热或中断"))
            check(sorted(x["repeat"] for x in c["samples"]) == [1,2,3], (label,ident,"轮次"))
            rows = []
            for sample in c["samples"]:
                r, apc, rep = sample["request"], sample["apc"], sample["repeat"]
                n, k = len(r["output_ids"]), r["first_batch_tokens"]
                check(r["input_tokens"]==t and r["prompt_token_ids"]==prompt["prompt"]
                      and n==64 and k==1 and apc["enabled"] is False
                      and apc["local_compute_tokens"]["value"]==t, (label,ident,rep,"工作量"))
                first, last = r["first_packet_ms"], r["last_packet_ms"]
                tpot = (last-first)/(n-k)
                check(0 < first < last and close(first,r["ttft_ms"]) and close(tpot,r["tpot_ms"]),
                      (label,ident,rep,"时间"))
                outputs[label,t,rep] = r["output_ids"]
                rows.append(dict(label=label, length=t, case_id=ident, repeat=rep, output_tokens=n,
                                 first_batch_tokens=k, ttft_ms=first, last_packet_ms=last,
                                 tpot_ms=tpot, local_compute_tokens=apc["local_compute_tokens"]["value"]))
            rounds.extend(rows)
            groups[label,t] = dict(label=label, length=t, capacity_tokens=cap[label], n=len(rows),
                                   **summary((r["ttft_ms"] for r in rows),"ttft_ms"),
                                   **summary((r["tpot_ms"] for r in rows),"tpot_ms"))
    check(arg["fp8"] == arg["bf16"], "启动参数存在其他差异")
    for t in LENGTHS:
        a,b = groups["bf16",t],groups["fp8",t]
        delta.append(dict(length=t, **{m+"_pct": (b[m+"_median"]/a[m+"_median"]-1)*100
                                      for m in ("ttft_ms","tpot_ms")},
                          **{f"equal_ids_r{r}":sum(x==y for x,y in zip(outputs["bf16",t,r],
                              outputs["fp8",t,r], strict=True)) for r in (1,2,3)}))
    check("CUDA compiler and CUDA toolkit headers are incompatible" in src.text(FAILED+"fp8.log"),
          "历史失败日志")
    tables.update(service_rounds=rounds, service_summary=list(groups.values()), service_changes=delta)
    return dict(capacity_tokens=cap, capacity_ratio=cap["fp8"]/cap["bf16"],
                first_to_last=sorted(starts,key=starts.get), excluded=FAILED)


def measurement_sources(src):
    """Compare the recorded sources with the measurement snapshot, never rewrite it."""
    paths = {"src/inference_labs/" + name for name in
             ("lab01_quant.py", "cli.py", "kv_cases.py")}
    entries = re.findall(r"([a-f0-9]{64})  (src/inference_labs/\w+\.py)",
                         src.text(LOCAL + "environment.txt"))
    check(len(entries) == len(paths) and {f for _, f in entries} == paths,
          "测量源码清单")
    origins = {}
    for digest, name in entries:
        if src.match(name, digest):
            origins[name] = "input"
            continue
        # Only the two shared drivers were trimmed for the single-topic edition.
        check(name != "src/inference_labs/lab01_quant.py", "量化实现与测量记录不一致")
        message = f"{name} 已变化。请用 --source 指定原始 {COMMIT[:7]} 快照 ZIP，详见 report5/README.md"
        check(not src.archive and (src.path / ".git").exists(), message)
        try:
            original = subprocess.check_output(
                ["git", "cat-file", "blob", f"{COMMIT}:{name}"], cwd=src.path,
                stderr=subprocess.PIPE,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(message) from exc
        check(hashlib.sha256(original).hexdigest() == digest, name + " / 历史测量源码")
        origins[name] = COMMIT
        print(f"{name} 使用历史版本 {COMMIT[:7]} 核对，当前工作区文件与测量版本有差异。")
    return origins


def audit(src, tables):
    ref = src.obj("review4/audit.json")
    for f, digest in ref["hashes"].items():
        check(f in (LOCAL+FILES["E4M3FN"], LOCAL+FILES["E5M2"], SERVICE+"input.json",
                    SERVICE+"bf16.json", SERVICE+"fp8.json") and src.match(f, digest), f+" / 哈希")
    check(len(ref["hashes"])==5 and len(ref["checks"])==449 and
          all(v["passed"] is True for v in ref["checks"]), "review4 审计记录")
    origins = measurement_sources(src)
    check("22 passed" in src.text("review4/tests.log"), "CPU 测试日志")
    def read_csv(f):
        return list(csv.DictReader(src.text("review4/"+f).splitlines()))
    e = {(v["file"],v["case"],v["metric"]): float(v["recomputed"]) for v in read_csv("errors.csv")}
    s = {(v["label"],v["case"],int(v["repeat"])): float(v["tpot_recomputed"])
         for v in read_csv("service_rounds.csv")}
    check(len(e)==108 and len(s)==18, "4 号复算明细行数")
    for r in tables["error_norms"]:
        check(close(r["recomputed"],e[r["file"],r["case"],r["metric"]]), "4 号误差复算")
    for r in tables["service_rounds"]:
        check(close(r["tpot_ms"],s[r["label"],r["case_id"],r["repeat"]]), "4 号服务复算")
    return dict(cpu_log_passed=22, archived_checks=len(ref["checks"]),
                matched_errors=len(e), matched_tpot=len(s), matched_sources=len(origins),
                source_origins=origins,
                toy=src.obj("review4/three_heads.json"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=HOME.parent, help="仓库根目录或 GitHub ZIP")
    cli.add_argument("--out", type=Path, default=HOME/"tables")
    args = cli.parse_args()
    src = Source(args.source)
    tables = {}
    try:
        prompts, info = local(src,tables)
        info["service"] = service(src,prompts,tables)
        info["review"] = audit(src,tables)
        info["rows"] = {name:len(rows) for name,rows in tables.items()}
        info["input_sha256"] = dict(sorted(src.hashes.items()))
    finally:
        if src.archive:
            src.archive.close()
    args.out.mkdir(exist_ok=True,parents=True)
    for name, rows in tables.items():
        csvout(args.out/(name+".csv"), rows)
    (args.out/"checks.json").write_text(json.dumps(info,indent=2,ensure_ascii=False,
                                        allow_nan=False)+"\n",encoding="utf-8")
    print("通过核对，已输出：", info["rows"])
    print("逐 Head 误差更低的条件数及格式比较：", info["lower_counts"])
    print("服务：",info["service"])
    print("各组完整读取 / BF16 同文件基线：")
    for r in tables["by_variant"]:
        print(r["format"], r["variant"], *(round(r[m+"_ratio_median"],4)
                                           for m in ["cuda_ms","wall_ms"]))


if __name__ == "__main__":
    main()
