import json,torch
from inference_labs.lab01_quant import quantize,dequantize
x=torch.tensor([[[0.,0.],[0.,0.]],[[1e-4,-2e-4],[1e-4,0.]],[[30.,-60.],[30.,0.]]])
rows=[]
for fmt in [torch.float8_e4m3fn,torch.float8_e5m2]:
 for grain in ['tensor','head']:
  s=quantize(x,grain,fmt);y=dequantize(s,torch.float32);unclipped=x/s.scale;nonzero=x!=0
  rows.append(dict(format=str(fmt),grain=grain,scale=s.scale.tolist(),codes=s.codes.float().tolist(),restored=y.tolist(),relative_l2_per_head=[float((y[h]-x[h]).norm()/x[h].norm()) if x[h].norm() else 0 for h in range(3)],underflow_nonzero=int(((s.codes.float()==0)&nonzero).sum()),nonzero_count=int(nonzero.sum()),explicit_clip=int((unclipped.abs()>torch.finfo(fmt).max).sum()),single_tensor_bytes=s.codes.numel()+s.scale.numel()*4))
assert rows[0]['underflow_nonzero']==2
assert rows[1]['underflow_nonzero']==0
print(json.dumps(rows,indent=2))
