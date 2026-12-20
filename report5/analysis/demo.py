"""现场复算两个指标。只用 Python 标准库，不依赖缓存表格。"""
import argparse
from statistics import median
from pathlib import Path
from analyze import HOME, LOCAL, SERVICE, Source, check, close


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HOME.parent)
    src = Source(parser.parse_args().source)
    try:
        local = src.obj(LOCAL+"01-local.json")
        check(local["status"]=="completed" and not local["config"]["smoke"], "正式本地结果")
        case, = [c for c in local["cases"] if c["id"]=="4096-layer-35-head"]
        norms = case["error_norms"]["attention_rel_l2"]
        a, b = norms["diff_norm"], norms["reference_norm"]
        error = a / max(b, 1e-12)
        check(close(error,case["attention_rel_l2"]), case["id"])
        print("01-local.json /",case["id"],"/ Attention 相对 L2")
        print(f"{a} / {b} = {error:.8%}")
        prompt, = [q["prompt"] for q in local["requests"] if q["id"]=="length-4096"]
        med = {}
        for label in ("bf16","fp8"):
            data = src.obj(SERVICE+label+".json")
            check(data["status"]=="completed" and not data["config"]["smoke"], label)
            c, = [c for c in data["cases"] if c["id"]=="length-4096"]
            check(sorted(s["repeat"] for s in c["samples"])==[1,2,3], label)
            print(f"\n{label}.json / length-4096 / TPOT (ms/Token)")
            values = []
            for sample in c["samples"]:
                r = sample["request"]
                check(r["prompt_token_ids"]==prompt,label)
                first,last = r["first_packet_ms"],r["last_packet_ms"]
                n,k = len(r["output_ids"]),r["first_batch_tokens"]
                check(n==64 and n>k, label)
                value = (last-first)/(n-k)
                check(close(value,r["tpot_ms"]),label)
                print(f"#{sample['repeat']}  ({last:.6f} - {first:.6f}) / ({n} - {k}) = {value:.6f}")
                values.append(value)
            med[label] = median(values)
            print(f"中位数 {med[label]:.6f}")
        print(f"\nFP8 相对 BF16 的变化 = {med['fp8']/med['bf16']-1:+.4%}")
    finally:
        if src.archive:
            src.archive.close()


if __name__=="__main__":
    main()
