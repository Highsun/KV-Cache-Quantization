"""Qwen3-4B 36 层 KV 实验。直接用小组 GPU 环境 python kv_live.py；不联网。"""
import os, sys, time, random, re, math, csv, json, statistics as st
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

# 本组实现，原样内嵌以防机器上的 inference_labs 不在当前解释器的搜索路径。
# https://github.com/Highsun/KV-Cache-Quantization/blob/c1a50e333cb72efdd6ba70900125430f0812922c/src/inference_labs/lab01_quant.py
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

import torch



class Packed:
    """只保留实际载荷、缩放因子和还原块顺序的索引。"""
    def __init__(self, mode):
        self.mode = mode
        self.rows = []
        self.nbytes = 0

    def _count(self, *xs):
        self.nbytes += sum(x.numel() * x.element_size() for x in xs)

    def restore(self, i):
        inverse, pair = self.rows[i]
        if self.mode == "bf16":
            return pair
        def read(entry):
            storage, high = entry
            low = dequantize(storage, torch.bfloat16)
            if inverse is None:
                return low.unsqueeze(0)
            h, _, d = low.shape
            blocks = torch.cat((high, low.reshape(h, -1, 16, d)), dim=1)
            return blocks.index_select(1, inverse).reshape(1, h, -1, d)
        return read(pair[0]), read(pair[1])


@torch.no_grad()
def pack(layers, mode, seed=42, scores=None):
    """每层 K/V 共享块选择，独立计算缩放。混合模式保留 floor(T/64) 个完整块。"""
    mixed = mode in ("recent", "random", "attn")
    if not mixed and mode not in ("bf16", "e4t", "e4h", "e5t", "e5h"):
        raise ValueError(mode)
    obj = Packed(mode)
    dtype = torch.float8_e5m2 if mode.startswith("e5") else torch.float8_e4m3fn
    grain = "head" if mixed or mode.endswith("h") else "tensor"
    for i, (k, v) in enumerate(layers):
        b, h, t, d = k.shape
        if b != 1 or k.shape != v.shape or k.dtype != torch.bfloat16 or v.dtype != k.dtype:
            raise ValueError("expected BF16 pairs [1, heads, tokens, dim]")
        if mode == "bf16":
            obj.rows.append((None, (k, v)))
            obj._count(k, v)
            continue
        inverse = None
        if mixed:
            if t % 16:
                raise ValueError("mixed policy requires a whole number of 16-token blocks")
            n = t // 16
            keep = n // 4
            if mode == "recent":
                order = torch.arange(n, device=k.device).roll(keep)
            elif mode == "random":
                gen = torch.Generator(device=k.device).manual_seed(seed + i)
                order = torch.randperm(n, device=k.device, generator=gen)
            else:
                if scores is None or scores[i].shape != (n,):
                    raise ValueError("expected one score per block per layer")
                order = scores[i].to(k.device).argsort(descending=True, stable=True)
            inverse = order.argsort()
            obj._count(inverse)
        pair = []
        for x in (k, v):
            high = None
            low = x[0]
            if mixed:
                blocks = low.reshape(h, n, 16, d)
                high = blocks.index_select(1, order[:keep])
                low = blocks.index_select(1, order[keep:]).reshape(h, -1, d)
                obj._count(high)
            storage = quantize(low, grain, dtype)
            obj._count(storage.codes, storage.scale)
            pair.append((storage, high))
        obj.rows.append((inverse, pair))
    return obj

import time
import torch
from transformers.models.qwen3.modeling_qwen3 import rotate_half


@torch.inference_mode()
def capture_prefill(model, ids):
    """单条无填充前缀；返回各层 BF16 KV、16 Token 块分数、前向和打分毫秒数。"""
    if ids.ndim != 2 or ids.shape[0] != 1 or not ids.is_cuda or ids.dtype != torch.long:
        raise ValueError("需要 CUDA 上的 [1,T] long 输入")
    T, device = ids.shape[1], ids.device
    attns = [layer.self_attn for layer in model.model.layers]
    if not T or T % 64 or len(attns) != 36 or model.training:
        raise ValueError("需要 eval 模式的 36 层模型，前缀长度须为 64 的正整数倍")
    if any(getattr(a, "sliding_window", None) for a in attns):
        raise ValueError("本实验只支持全因果注意力")
    q_tail, rope, hooks = [], [], []

    def save_q(module, args, out):
        # Qwen3 的 q_norm 输出已完成 q_proj 与逐头归一化，形状 [1,T,Hq,D]。
        q_tail.append(out[:, -16:].detach().clone())

    def save_rope(module, args, out):
        # Qwen3 的 36 层共用这一对 cos、sin。
        rope.extend(x[:, -16:].detach().clone().unsqueeze(1) for x in out)

    try:
        hooks.append(model.model.rotary_emb.register_forward_hook(save_rope))
        for a in attns:
            hooks.append(a.q_norm.register_forward_hook(save_q))
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        cache = model(input_ids=ids, use_cache=True, logits_to_keep=1,
                      return_dict=True, output_attentions=False).past_key_values
        torch.cuda.synchronize(device)
        ms_forward = 1000 * (time.perf_counter() - start)
    finally:
        for h in hooks:
            h.remove()
    if len(q_tail) != 36 or len(rope) != 2 or len(cache) != 36:
        raise RuntimeError("Qwen3 的 Q、RoPE 或 KV 捕获不完整")

    layers = [(layer.keys, layer.values) for layer in cache.layers]
    cos, sin = rope
    scores = []
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    pos = torch.arange(T, device=device)
    future = pos[None, :] > pos[-16:, None]
    for a, tail, (k, v) in zip(attns, q_tail, layers):
        q = tail.transpose(1, 2)
        q = q * cos + rotate_half(q) * sin
        groups = a.num_key_value_groups
        if (k.shape != v.shape or k.shape[-2] != T or k.shape[1] * groups != q.shape[1]
                or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16):
            raise RuntimeError("缓存维度、精度或 GQA 分组异常")
        # 按 KV 头合并同组查询，避免复制整段 K。每个查询头仅计最后 16 行。
        q = q.reshape(1, k.shape[1], groups * 16, k.shape[-1])
        logits = (q.float() @ k.float().transpose(-2, -1)) * a.scaling
        logits = logits.reshape(-1, 16, T).masked_fill_(future, -torch.inf)
        mass = logits.softmax(-1).mean(dim=(0, 1))
        scores.append(mass.reshape(T // 16, 16).sum(-1))
    torch.cuda.synchronize(device)
    ms_score = 1000 * (time.perf_counter() - start)
    return layers, scores, ms_forward, ms_score



class LiveCache(DynamicCache):
    """36 层均读取压缩历史。新生成部分保留 BF16，各策略相同。"""
    def __init__(self, base, length, config):
        super().__init__(config=config)
        self.base, self.history = base, length
        self.suffix = [None]*36
        self.calls = [0]*36

    def get_seq_length(self, layer_idx=0):
        x = self.suffix[layer_idx]
        return self.history + (0 if x is None else x[0].shape[-2])

    def get_mask_sizes(self, cache_position, layer_idx):
        return self.get_seq_length(layer_idx) + cache_position.shape[0], 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, **kw):
        i = layer_idx
        self.calls[i] += 1
        tail = self.suffix[i]
        now = (key_states.contiguous(), value_states.contiguous())
        if tail is not None:
            now = tuple(torch.cat((x, y), dim=-2) for x,y in zip(tail, now))
        self.suffix[i] = now
        return tuple(torch.cat((x, y), dim=-2) for x,y in zip(self.base.restore(i), now))


def modeldir():
    paths = [Path(os.environ.get("QWEN_MODEL", "/root/autodl-tmp/models/qwen3-4b")),
             Path("/root/autodl-tmp/Qwen3-4B"), Path("/root/autodl-tmp/models/Qwen3-4B")]
    for root in (Path("/root/autodl-tmp"),Path("/root/.cache/huggingface/hub"),Path("/root/.cache/modelscope/hub")):
        if root.exists():
            for pat in ("*/config.json","*/*/config.json","*/*/*/config.json","*/*/*/*/config.json","*/*/*/*/*/config.json"):
                paths.extend(f.parent for f in root.glob(pat) if 'qwen' in str(f).lower())
    for p in paths:
        try:
            c=json.loads((p/'config.json').read_text())
            if (c.get('model_type')=='qwen3' and c.get('num_hidden_layers')==36 and
                c.get('hidden_size')==2560 and list(p.glob('*.safetensors'))):
                return str(p)
        except (OSError,ValueError):
            continue
    raise RuntimeError("找不到 Qwen3-4B，设置 QWEN_MODEL 指向本地模型目录。")


def sample(tok,T,j):
    # 相似项目号检索，奇数编号要先从别名表得到项目号，然后再检索。
    rng=random.Random(20771+T*73+97*j)
    enc=lambda x:tok.encode(x,add_special_tokens=False)
    hop=bool(j%2)
    place=(0.1,0.5,0.9)[(j//2)%3]
    prefix='<|im_start|>system\nAnswer using only the requested six digits.<|im_end|>\n<|im_start|>user\n'
    a=enc(prefix+('Look up the alias to get a project, then find that project code.\nAlias to project:\n' if hop else 'Look up the exact project number and find its code.\n'))
    label='A0000' if hop else 'P0000'
    def end(name):
        return enc('\nWhat is the six-digit code for '+name+'? Answer with six digits only. /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    def record(k,v): return enc('P'+k+' = '+v+'\n')
    def link(y,k): return enc('A'+y+' = P'+k+'\n')
    b=enc('Project to code:\n')
    unit=len(record('0000','100000'))+(len(link('0000','0000')) if hop else 0)
    count=(T+1-len(a+b+end(label)))//unit
    assert 4<=count<=990
    keys=[str(x) for x in rng.sample(range(2000,3000),count)]
    alias=[str(x) for x in rng.sample(range(5000,6000),count)]
    codes=[str(x) for x in rng.sample(range(100000,1000000),count)]
    target=round((count-1)*place)
    ans=codes[target]
    project=('A'+alias[target]) if hop else ('P'+keys[target])
    indices=list(range(count))
    rng.shuffle(indices)
    lookup=sum([link(alias[i],keys[i]) for i in indices],[]) if hop else []
    records=sum([record(k,v) for k,v in zip(keys,codes)],[])
    z=end(project)
    seq=a+lookup+b+records
    gap=T+1-len(seq)-len(z)
    assert 0<=gap<unit and len(set(codes))==count
    seq+=enc('\n')*gap+z
    assert len(seq)==T+1
    return torch.tensor([seq],device='cuda'),ans,place,project

def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def measure(model,tok,layers,scores,mode,ids,ans,seed,steps):
    T=ids.size(1)-1
    gold=tok.encode(ans,add_special_tokens=False)
    t0=sync()
    base=pack(layers,mode,seed,scores)
    t1=sync()
    # 同一问题，给定相同的正确答案前缀。一次因果前向得到答案各位置分布。
    teacher=torch.tensor([[int(ids[0,-1])]+gold[:-1]],device=ids.device)
    cache=LiveCache(base,T,model.config)
    logp=model(input_ids=teacher,past_key_values=cache,use_cache=True,return_dict=True).logits[0].double().log_softmax(-1)
    assert logp.size(0)==len(gold) and cache.calls==[1]*36 and torch.isfinite(logp).all()
    nll=-logp[torch.arange(len(gold),device=ids.device),torch.tensor(gold,device=ids.device)].mean().item()
    del cache
    # 不读取参考答案，自回归实跑。压缩前缀后才喂入最后一个提示 Token。
    cache=LiveCache(base,T,model.config)
    inp=ids[:,-1:]
    generated=[]
    start=sync()
    for _ in range(steps):
        pred=model(input_ids=inp,past_key_values=cache,use_cache=True,return_dict=True,logits_to_keep=1)
        inp=pred.logits[:,-1,:].argmax(-1,keepdim=True)
        generated.append(inp)
        del pred
    ms=(sync()-start)*1000/steps
    assert cache.calls==[steps]*36 and cache.get_seq_length()==T+steps
    pred_ids=torch.cat(generated,dim=-1)[0].tolist()
    stop={tok.eos_token_id,tok.convert_tokens_to_ids('<|im_end|>')}
    ix=next((i for i,k in enumerate(pred_ids) if k in stop),len(pred_ids))
    answer=tok.decode(pred_ids[:ix],skip_special_tokens=True).strip()
    match=(re.search(r'(?<![0-9])[0-9]{6}(?![0-9])',answer))
    row=dict(mode=mode,T=T,answer=ans,pred=answer,pred_ids=pred_ids,correct=int(bool(match and match[0]==ans)),
             label_tokens=len(gold),nll=nll,prefix_bytes=base.nbytes,
             suffix_bytes=sum(t.numel()*t.element_size() for pair in cache.suffix for t in pair),
             pack_ms=(t1-t0)*1000,decode_ms_token=ms,active_layers=len(cache.calls))
    return row,logp


def report(rows,folder):
    result=[]
    print("T mode n hit top1% KL NLL MiB pack_ms score_ms ms/token",flush=True)
    for t in sorted({x['T'] for x in rows}):
        for mode in ['bf16','e4t','e4h','e5t','e5h','recent','random','attn']:
            a=[x for x in rows if x['T']==t and x['mode']==mode]
            if not a: continue
            med=lambda k:st.median(x[k] for x in a)
            total=sum(x['label_tokens'] for x in a)
            line=dict(T=t,mode=mode,n=len(a),hit=sum(x['correct'] for x in a),top1=100*sum(x['agree'] for x in a)/total,
                      KL=sum(x['kl']*x['label_tokens'] for x in a)/total,NLL=sum(x['nll']*x['label_tokens'] for x in a)/total,
                      MiB=med('prefix_bytes')/2**20,pack_ms=med('pack_ms'),score_ms=med('score_ms'),ms_token=med('decode_ms_token'))
            result.append(line)
            print(' '.join(str(round(x,6)) if isinstance(x,float) else str(x) for x in line.values()),flush=True)
    with open(folder/'summary.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    return result

@torch.inference_mode()
def run():
    if not torch.cuda.is_available():
        raise RuntimeError('请在小组 GPU 实例运行，本脚本不支持 CPU。')
    torch.manual_seed(42)
    gpu=torch.cuda.get_device_name()
    if '4090' not in gpu: raise RuntimeError('当前不是指定的 4090 系列实例：'+gpu)
    free=torch.cuda.mem_get_info()[0]/2**30
    if free<13: raise RuntimeError('空闲显存未达到 13 GiB，请先核实小组卡是否有人使用。')
    path=modeldir()
    folder=Path('/root/autodl-tmp')/('kv_dense_'+time.strftime('%m%d_%H%M%S')+'_'+str(os.getpid()))
    folder.mkdir(parents=True,exist_ok=False)
    meta=dict(model=path,gpu=gpu,free_GiB=free,torch=str(torch.__version__),transformers=transformers.__version__,
              tasks="dense: direct even, two-hop odd; relative position within code table",step_count=8,commit='c1a50e333cb72efdd6ba70900125430f0812922c',scope='36 layers, prompt KV only, 16-token blocks, decode tail BF16')
    print(meta,'OUTPUT',folder,flush=True)
    (folder/'meta.json').write_text(json.dumps(meta,indent=2))
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
    assert len(model.model.layers)==36 and model.config.num_key_value_heads==8
    rows=[]
    print('Warming up...',flush=True)
    ids,ans,_,_=sample(tok,256,0)
    layers,scores,_,_=capture_prefill(model,ids[:,:-1])
    normal=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].double().log_softmax(-1)
    primary=['bf16','e4t','e4h','e5t','e5h']
    extra=['recent','random','attn']
    for mode in primary+extra:
        entry,lp=measure(model,tok,layers,scores,mode,ids,ans,42,2)
        if mode=='bf16':
            warm_kl=float((normal.exp()*(normal-lp[0])).sum())
            print('BF16 cache sanity, KL vs unsplit:',warm_kl,flush=True)
            if not math.isfinite(warm_kl) or warm_kl>0.1: raise ValueError('BF16 check failed')
    del layers,scores,lp
    for T in (512,2048,4096):
        for j in range(12):
            ids,ans,place,project=sample(tok,T,j)
            layers,scores,fms,sms=capture_prefill(model,ids[:,:-1])
            assert all(x.shape==(1,8,T,128) for pair in layers for x in pair)
            seed=42+T*10+j*101
            rng=random.Random(seed)
            order=primary[1:].copy()
            rng.shuffle(order)
            tail=extra.copy()
            rng.shuffle(tail)
            for mode in ['bf16']+order+tail:
                row,lp=measure(model,tok,layers,scores,mode,ids,ans,seed,8)
                if mode=='bf16':
                    ref=lp
                row.update(case=j,task=('twohop' if j%2 else 'direct'),project=project,position=place,seed=seed,prefill_ms=fms,score_ms=sms if mode=='attn' else 0,
                           kl=float((ref.exp()*(ref-lp)).sum(-1).mean()),agree=int((ref.argmax(-1)==lp.argmax(-1)).sum()))
                rows.append(row)
                with (folder/'records.jsonl').open('a') as f:
                    print(json.dumps(row,allow_nan=False),file=f)
                if T==512 and j==0 and mode==order[-1]:
                    print('First comparison: one example only',flush=True)
                    report(rows,folder)
            assert len({r['prefix_bytes'] for r in rows[-3:]})==1
            print('Completed T',T,'sample',j+1,flush=True)
            del ref,lp,layers,scores
        report(rows,folder)
    assert len(rows)==288
    print('ALL: mode, correct/36, direct/18, twohop/18, agree/216, KL, NLL, wrong-to-right vs E4H, right-to-wrong vs E4H')
    h={(r['T'],r['case']):r['correct'] for r in rows if r['mode']=='e4h'}
    for m in primary+extra:
        a=[r for r in rows if r['mode']==m]
        hit=lambda p:sum(r['correct'] for r in a if r['case']%2==p)
        change=[r['correct']-h[(r['T'],r['case'])] for r in a]
        print(m,hit(0)+hit(1),hit(0),hit(1),sum(r['agree'] for r in a),st.mean(r['kl'] for r in a),st.mean(r['nll'] for r in a),change.count(1),change.count(-1),flush=True)
    print('DONE',folder,flush=True)

if __name__=='__main__':
    run()
