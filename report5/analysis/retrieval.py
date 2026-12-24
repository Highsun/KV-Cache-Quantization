"""复算实验四、五。只读取两份 JSONL，另与同目录的归档汇总表核对。"""
import argparse
import csv
import io
import json
import math
import re
from pathlib import Path
from statistics import mean, median

from analyze import HOME, LENGTHS, Source, check, csvout

VERSION = "9abe97443a84f271914b3f0d8f1b862255be89c2"
ROOT = "results/member6_1224/"
LABEL = {"bf16": "BF16", "e4t": "E4M3FN 逐张量", "e4h": "E4M3FN 逐头",
         "e5t": "E5M2 逐张量", "e5h": "E5M2 逐头",
         "recent": "最近块", "random": "随机选块", "attn": "按注意力"}
HYBRID = ("recent", "random", "attn")


def expected_bytes(t, mode):
    # 每层 K、V 各有 8 个头，混合策略另存每块一个 int64 逆序索引。
    elements = 2 * 8 * t * 128
    if mode == "bf16":
        return 36 * elements * 2
    if mode in HYBRID:
        return 36 * (elements * 5 // 4 + 64 + t // 16 * 8)
    return 36 * (elements + (64 if mode.endswith("h") else 8))


def read_cases(src, group):
    n = 3 if group == "basic" else 12
    data = {}
    for line in src.text(ROOT + group + "/records.jsonl").splitlines():
        r = json.loads(line)
        t, i, m = key = r["T"], r["case"], r["mode"]
        check(key not in data and t in LENGTHS and i in range(n) and m in LABEL, key)
        task = "basic" if n == 3 else ("twohop" if i % 2 else "direct")
        check(r.get("task", "basic") == task, key)
        check(r["label_tokens"] == 6 and r["active_layers"] == 36 and len(r["pred_ids"]) == 8, key)
        check(r["prefix_bytes"] == expected_bytes(t, m) and r["suffix_bytes"] == 36*8*4096, key)
        check(r["agree"] in range(7) and re.fullmatch("[0-9]{6}", r["answer"]), key)
        code = re.search(r"(?<![0-9])[0-9]{6}(?![0-9])", r["pred"])
        check(r["correct"] == int(bool(code and code[0] == r["answer"])), key)
        for field in ("kl", "nll", "pack_ms", "score_ms", "decode_ms_token", "prefill_ms"):
            check(math.isfinite(r[field]) and r[field] >= (-1e-6 if field == "kl" and n == 3 else 0),
                  (key, field))
        check((r["score_ms"] > 0) == (m == "attn") and r["decode_ms_token"] > 0, key)
        if m == "bf16":
            check(r["agree"] == 6 and abs(r["kl"]) < 1e-10, key)
        data[key] = r
    check(len(data) == len(LENGTHS)*n*len(LABEL), group + " 矩阵完整性")
    for (t, i, m), r in data.items():
        ref = data[t, i, "bf16"]
        check(all(r[k] == ref[k] for k in ("answer", "project", "seed", "position", "prefill_ms")),
              (group, t, i, m))
    return data


def aggregate(group, data):
    out = []
    for t in (*LENGTHS, "all"):
        for m in LABEL:
            a = [r for (length, _, mode), r in data.items() if mode == m and t in (length, "all")]
            def hits(task):
                return sum(r["correct"] for r in a if r.get("task") == task) if group == "dense" else ""
            row = dict(dataset=group, T=t, mode=m, n=len(a), hits=sum(r["correct"] for r in a),
                       direct_hits=hits("direct"), twohop_hits=hits("twohop"),
                       agree=sum(r["agree"] for r in a), positions=len(a)*6,
                       kl=mean(r["kl"] for r in a), nll=mean(r["nll"] for r in a))
            size = a[0]["prefix_bytes"]
            row["prefix_bytes"] = size if t != "all" else ""
            row["saving_pct"] = 100*(1-size/expected_bytes(t, "bf16")) if t != "all" else ""
            for field in ("pack_ms", "score_ms", "decode_ms_token"):
                for f in (median, min, max):
                    row[field+"_"+f.__name__] = f(r[field] for r in a) if t != "all" else ""
            out.append(row)
    return out


def verify(src, group, summary):
    # 原始 CSV 的表头随题集而变。按列名匹配，检出漏行、重复行及统计口径变化。
    source = csv.DictReader(io.StringIO(src.text(ROOT + group + "/summary.csv")))
    target = {(str(r["T"]), r["mode"]): r for r in summary if group == "dense" or r["T"] != "all"}
    prefix = "总" if group == "dense" else ""
    for row in source:
        key = row["前缀长度 T (token)"].replace("全部长度", "all"), row["mode"]
        check(key in target, key)
        r = target.pop(key)
        expected = {prefix+"命中数": r["hits"], prefix+"样本数": r["n"],
                    "预测位置数": r["positions"], "与 BF16 的 Top-1 一致率 (%)": 100*r["agree"]/r["positions"],
                    "每个答案 token 平均 KL (BF16‖方案，nat)": r["kl"],
                    "每个答案 token 平均 NLL (nat)": r["nll"]}
        if group == "dense":
            expected.update({"直接检索命中数": r["direct_hits"], "两跳检索命中数": r["twohop_hits"],
                             "与 BF16 的 Top-1 一致次数": r["agree"]})
        if r["T"] != "all":
            expected.update({"36 层前缀缓存 (B)": r["prefix_bytes"], "相对 BF16 节省 (%)": r["saving_pct"],
                             "pack_ms 中位数 (ms/请求)": r["pack_ms_median"],
                             "score_ms 中位数 (ms/请求)": r["score_ms_median"],
                             "decode_ms_token 中位数 (ms/token)": r["decode_ms_token_median"]})
        for field, value in expected.items():
            check(math.isclose(float(row[field]), value, rel_tol=1e-10,
                               abs_tol=1e-9 if "_ms" in field else 1e-13), (group, key, field))
    check(not target, group + " 汇总表缺行")


def comparisons(data):
    out = []
    for t in (*LENGTHS, "all"):
        for m in ("recent", "random", "e4h"):
            pairs = [(r["kl"], data[length, i, m]["kl"]) for (length, i, mode), r in data.items()
                     if mode == "attn" and t in (length, "all")]
            a, b = map(mean, zip(*pairs))
            out.append(dict(T=t, comparator=m, n=len(pairs), attention_kl=a, comparator_kl=b,
                            reduction_pct=100*(1-a/b), lower=sum(x < y for x, y in pairs),
                            equal=sum(x == y for x, y in pairs), higher=sum(x > y for x, y in pairs)))
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=HOME.parent)
    cli.add_argument("--out", type=Path, default=HOME/"tables")
    args = cli.parse_args()
    src = Source(args.source)
    tables = []
    try:
        for group in ("basic", "dense"):
            data = read_cases(src, group)
            summary = aggregate(group, data)
            verify(src, group, summary)
            tables.extend(summary)
            if group == "dense":
                paired = comparisons(data)
                for m in ("bf16", "e4t"):
                    r = data[4096, 2, m]
                    print(r["project"], m, r["pred"], "标准答案", r["answer"], "一致位置", r["agree"])
            print(group, len(data), "条记录通过，汇总与归档相符")
    finally:
        if src.archive:
            src.archive.close()
    args.out.mkdir(exist_ok=True, parents=True)
    csvout(args.out/"retrieval.csv", tables)
    csvout(args.out/"block_pairs.csv", paired)
    for r in paired:
        if r["T"] == "all":
            print("注意力相对", r["comparator"], "平均 KL 降幅 %.2f%%，逐题更低 %d/%d" %
                  (r["reduction_pct"], r["lower"], r["n"]))


if __name__ == "__main__":
    main()
