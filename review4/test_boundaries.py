import pytest
import torch
from inference_labs.lab01_quant import quantize,dequantize,QuantizedKV
pytestmark=pytest.mark.student
@pytest.mark.parametrize('fmt',[torch.float8_e4m3fn,torch.float8_e5m2])
@pytest.mark.parametrize('grain',['tensor','head'])
def test_noncontiguous_immutable(fmt,grain):
 x=torch.arange(-24,24,dtype=torch.float32).reshape(3,4,4).transpose(1,2); old=x.clone()
 s=quantize(x,grain,fmt); codes=s.codes.view(torch.uint8).clone(); scale=s.scale.clone()
 a=dequantize(s,torch.float32); b=dequantize(s,torch.bfloat16)
 assert a.shape==x.shape and b.dtype==torch.bfloat16
 assert torch.equal(x,old) and torch.equal(codes,s.codes.view(torch.uint8)) and torch.equal(scale,s.scale)
@pytest.mark.parametrize('value',[float('nan'),float('inf'),-float('inf')])
def test_nonfinite(value):
 with pytest.raises(ValueError):quantize(torch.full((3,1,1),value),'head',torch.float8_e4m3fn)
@pytest.mark.parametrize('shape',[(0,2,2),(2,0,2),(2,2),(1,1,1,1)])
def test_shape(shape):
 with pytest.raises(ValueError):quantize(torch.zeros(shape),'tensor',torch.float8_e4m3fn)
@pytest.mark.parametrize('scale',[torch.tensor(0.),torch.tensor(-1.),torch.tensor(float('nan')),torch.ones(3)])
def test_invalid_scale(scale):
 with pytest.raises(ValueError):dequantize(QuantizedKV(torch.zeros(3,1,1).to(torch.float8_e4m3fn),scale),torch.float32)
def test_subnormal_and_max():
 for v in [1e-40,torch.finfo(torch.float32).max]:
  s=quantize(torch.full((1,1,1),v),'tensor',torch.float8_e4m3fn)
  assert torch.isfinite(s.scale).all() and (s.scale>0).all()
  assert torch.isfinite(s.codes.float()).all()
def test_invalid_options():
 for g,f in [('bad',torch.float8_e4m3fn),('head',torch.float16)]:
  with pytest.raises(ValueError):quantize(torch.ones(1,1,1),g,f)
def test_changed_payload_is_read():
 s=quantize(torch.ones(1,1,1),'head',torch.float8_e4m3fn)
 changed=QuantizedKV((-s.codes.float()).to(s.codes.dtype),s.scale)
 assert dequantize(changed,torch.float32).item()==-dequantize(s,torch.float32).item()
