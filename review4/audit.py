"""独立复核，仅读取原始证据，标准库即可运行。仓库根目录执行。"""
import json,hashlib,math,itertools,csv,tempfile
from pathlib import Path
out=Path(tempfile.mkdtemp(prefix='recheck-',dir='review4'))
print('本次复核目录',out)
checks=[]; rows=[]; hashes={}
def check(name,ok,detail=''):
 checks.append({'check':name,'passed':bool(ok),'detail':detail})
def read(p):
 p=Path(p);hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
local=[]
for filename,limit in [('01-local.json',.1),('01-local-e5m2.json',.2)]:
 p=Path('results/member2_1215')/filename;d=read(p);local.append(d)
 check(filename+' completed',d['schema_version']==2 and d['status']=='completed')
 expected=set(itertools.product([512,2048,4096],[0,18,35],['bf16','tensor','head']))
 check(filename+' matrix',len(d['cases'])==27 and {(c['length'],c['layer'],c['variant']) for c in d['cases']}==expected)
 check(filename+' limits',d['fp8_rel_l2_limits']=={'k_rel_l2':limit,'v_rel_l2':limit,'attention_rel_l2':.5},str(d['fp8_rel_l2_limits']))
 for c in d['cases']:
  check(filename+' '+c['id']+' shapes',c['q_shape']==[32,4,128] and c['k_shape']==c['v_shape']==[8,c['length'],128])
  stages=['attention'] if c['variant']=='bf16' else ['encode','decode','decode_then_attention']
  for stage in stages:
   samples=c[stage];check(filename+' '+c['id']+' '+stage,len(samples)>=3 and len({s['repeat'] for s in samples})==len(samples) and all(math.isfinite(s['cuda_ms']) and s['cuda_ms']>=0 for s in samples))
  elements=2*8*c['length']*128
  expected_bytes=elements*2 if c['variant']=='bf16' else elements+(8 if c['variant']=='tensor' else 64)
  check(filename+' '+c['id']+' bytes',c['stored_bytes']==expected_bytes)
  if c['variant']!='bf16':
   check(filename+' '+c['id']+' correct',c['correct'] is True)
   for key in ['k_rel_l2','v_rel_l2','attention_rel_l2']:
    n=c['error_norms'][key];v=n['diff_norm']/max(n['reference_norm'],1e-12)
    check(filename+' '+c['id']+' '+key,math.isfinite(v) and v<=(.5 if key=='attention_rel_l2' else limit) and math.isclose(v,c[key],rel_tol=1e-10,abs_tol=1e-12))
    rows.append([filename,c['id'],key,n['diff_norm'],n['reference_norm'],v])
check('two formats identical requests',local[0]['requests']==local[1]['requests'])
folder=Path('results/service-run-dv6hinpb');inp=read(folder/'input.json');check('service input byte identical',hashes[str(folder/'input.json')]==hashes['results/member2_1215/01-local.json'])
services={k:read(folder/(k+'.json')) for k in ['bf16','fp8']}
service_rows=[]
for label,d in services.items():
 check(label+' service completed',d['schema_version']==2 and d['status']=='completed')
 check(label+' original requests',d['requests']==local[0]['requests'])
 check(label+' case ids',len(d['cases'])==3 and [c['id'] for c in d['cases']]==[r['id'] for r in d['requests']])
 for c,req in zip(d['cases'],d['requests']):
  check(label+' '+c['id']+' repeats',len(c['samples'])==3 and [s['repeat'] for s in c['samples']]==[1,2,3])
  for s in c['samples']:
   r=s['request'];n=len(r['output_ids']);t=(r['last_packet_ms']-r['first_packet_ms'])/(n-r['first_batch_tokens'])
   check(label+' '+c['id']+f" round{s['repeat']} tokens",r['prompt_token_ids']==req['prompt'] and r['input_tokens']==len(req['prompt']) and n==64 and r['first_batch_tokens']==1 and s['apc']['enabled'] is False)
   check(label+' '+c['id']+f" round{s['repeat']} timing",math.isclose(t,r['tpot_ms'],rel_tol=1e-10) and r['ttft_ms']==r['first_packet_ms'])
   service_rows.append([label,c['id'],s['repeat'],r['first_packet_ms'],r['last_packet_ms'],n,t])
for key in ['tokens','repeats','seed','served_model','apc','base_url']:
 check('shared service '+key,services['bf16']['config'][key]==services['fp8']['config'][key])
a=(folder/'bf16.sh').read_text().split();b=(folder/'fp8.sh').read_text().split();i=a.index('--kv-cache-dtype')+1
check('launch differs only kv dtype',a[:i]+a[i+1:]==b[:i]+b[i+1:] and a[i]=='auto' and b[i]=='fp8_e4m3')
for label,capacity in [('bf16','29,120'),('fp8','58,240')]:
 log=(folder/(label+'.log')).read_text();check(label+' actual backend/version/capacity',all(s in log for s in ['TRITON_ATTN','0.32.0',capacity+' tokens']))
(out/'audit.json').write_text(json.dumps({'checks':checks,'hashes':hashes},indent=2,ensure_ascii=False))
for name,data,header in [('errors.csv',rows,['file','case','metric','diff_norm','reference_norm','recomputed']),('service_rounds.csv',service_rows,['label','case','repeat','first_ms','last_ms','output_tokens','tpot_recomputed'])]:
 with (out/name).open('w') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(data)
record=next(r for r in rows if r[1]=='4096-layer-35-head' and r[2]=='attention_rel_l2')
(out/'recalculation.md').write_text('# 独立复算记录\n\n数据文件 `results/member2_1215/'+record[0]+'`\n\nSHA-256 `'+hashes['results/member2_1215/'+record[0]]+'`\n\n条件 `'+record[1]+'`，字段 `error_norms.attention_rel_l2`。\n\n公式 `diff_norm / max(reference_norm, 1e-12)`。\n\n代入 `'+str(record[3])+' / max('+str(record[4])+', 1e-12) = '+str(record[5])+'`，百分比为 '+str(record[5]*100)+'%。\n\n独立计算后与原始 attention_rel_l2 比较，并用 0.50 筛查门槛验收。原始分子分母均来自 JSON，未使用组员汇总值。\n')
print('checks',len(checks),'passed',sum(c['passed'] for c in checks));print('failures',[c for c in checks if not c['passed']]);print('record',record)
for file in ['01-local.json','01-local-e5m2.json']:
 print(file,{k:max(r[5] for r in rows if r[0]==file and r[2]==k) for k in ['k_rel_l2','v_rel_l2','attention_rel_l2']})
if not all(c['passed'] for c in checks):
 raise SystemExit('有检查未通过，请查看本次复核目录中的 audit.json')
