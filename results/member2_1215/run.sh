#!/bin/bash
set -eu
cd /root/autodl-tmp/KV-Cache-Quantization
source ../kv01-env/bin/activate
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
D=$(dirname "$(realpath "$0")")
echo $$ > "$D/pid"
stage=environment
trap 'rc=$?; if [ "$rc" != 0 ]; then echo "FAILED $stage exit=$rc $(date -Is)" | tee -a "$D/failures.log" > "$D/status"; fi' EXIT
{
date -Is
nvidia-smi
python -c 'import torch,transformers,sys; print(sys.version,torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),transformers.__version__)'
sha256sum src/inference_labs/{lab01_quant,kv_cases,cli}.py
} > "$D/environment.txt"
echo "pytest unavailable; student tests skipped" > "$D/tests.log"
run_case(){
stage=$1
shift
echo "RUNNING $stage $(date -Is)" | tee "$D/status"
python -m inference_labs 01 --model /root/autodl-tmp/models/qwen3-4b --seed 42 --output "$D/$stage.json" "$@" > "$D/$stage.log" 2>&1
python - "$D/$stage.json" <<'PY'
import sys,json,itertools
d=json.load(open(sys.argv[1]))
sm=d['config']['smoke']
cases=d['cases']
assert d['status']=='completed'
expected=set(itertools.product([64] if sm else [512,2048,4096],[0] if sm else [0,18,35],['bf16','tensor','head']))
assert len(cases)==len(expected) and {(c['length'],c['layer'],c['variant']) for c in cases}==expected
for c in cases:
    bf=c['variant']=='bf16'
    assert bf or c['correct'],c['id']
    for k in (['attention'] if bf else ['encode','decode','decode_then_attention']):
        assert len(c[k])==(1 if sm else 3),(c['id'],k)
print(sys.argv[1],len(cases),'cases OK')
PY
}
run_case 01-smoke --smoke --repeats 1 --fp8 float8_e4m3fn
run_case 01-local --repeats 3 --fp8 float8_e4m3fn
run_case 01-local-e5m2 --repeats 3 --fp8 float8_e5m2
echo "COMPLETED $(date -Is)" | tee "$D/status"
