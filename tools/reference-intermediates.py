#!/usr/bin/env python3
"""Capture real reference layer outputs for a native numerical parity diagnosis."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--weights',required=True)
p.add_argument('--prompt',required=True)
p.add_argument('--out',required=True)
a=p.parse_args()
import mlx.core as mx
from omlx.utils.model_loading import load_text_model
from omlx.patches.inkling2.model import Inkling2Layer
model,_=load_text_model(a.weights)
import inspect
proj=model.model.layers[6].attn.in_proj
print('projection type',type(proj),flush=True)
print(inspect.getsource(type(proj).__call__),flush=True)
ids=json.loads(Path(a.prompt).read_text())['prompt_tokens']
x=mx.array([ids])
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
mx.save_safetensors(str(out/'embed.safetensors'),{'value':model.model.embed_norm(model.model.embed(x))})
original=Inkling2Layer.__call__
visit=0

def capture(self,*args,**kwargs):
 global visit
 value=original(self,*args,**kwargs)
 mx.save_safetensors(str(out/f'visit-{visit}.safetensors'),{'value':value})
 visit+=1
 return value

Inkling2Layer.__call__=capture
from omlx.patches.inkling2 import model as source
pre_original = Inkling2Layer._pre
post_original = Inkling2Layer._post
moe_original = source.Inkling2MoE.__call__
captured_loop = False
active_loop = False


def save(name, value):
 mx.save_safetensors(str(out/(name+'.safetensors')), {'value': value})


def pre_capture(self,h,blocks,ks,vs,tau=None,messages=None):
 global captured_loop,active_loop
 active_loop = self.layer_idx == 6 and messages is not None and not captured_loop
 if active_loop:
  captured_loop = True
  save('loop-message',messages)
  mixed=self.attn_input(blocks,source._unit_rms(h.astype(mx.float32)))
  q=k=v=mixed[:,:,0]
  xs=source._mix_messages(mx.stack([q,k,v]), messages[:,:,:3].transpose(2,0,1,3),
      self.loop_down[:3],self.loop_gain_forget[:3])
  for name,value in zip(['q','k','v'],xs):
   save('loop-'+name+'-input',source._norm(self.attn_norm,value).astype(h.dtype))
 result=pre_original(self,h,blocks,ks,vs,tau,messages)
 if active_loop:
  for name,value in zip(['q','k','v','rel','gate','sink'],result[:6]):
   if name in ['q','k','v']:value=value.transpose(0,2,1,3)
   save('loop-'+('projected-'+name if name in ['q','k','v'] else name),value)
 return result


def post_capture(self,out_value,gate,h,mlp_blocks,s2,s3,messages=None):
 global active_loop
 if active_loop:
  attention=self.attn.output(out_value,gate)
  save('loop-attention',attention)
  residual,_=source.kernels.short_conv(attention,self.attn_conv,s2,self._conv_scale,
      residual=None if self.is_boundary else h,out_dtype=mx.float32)
  save('loop-residual',residual)
 result=post_original(self,out_value,gate,h,mlp_blocks,s2,s3,messages)
 active_loop=False
 return result


def moe_capture(self,*args,**kwargs):
 result=moe_original(self,*args,**kwargs)
 if active_loop: save('loop-mlp',result)
 return result


short_original=source.kernels.short_conv
short_count=0

def short_capture(x,*args,**kwargs):
 global short_count
 if active_loop and x.shape[-1] == 1024:
  if short_count < 2:save('loop-raw-'+('k' if short_count == 0 else 'v'),x)
  short_count+=1
 return short_original(x,*args,**kwargs)

source.kernels.short_conv=short_capture
Inkling2Layer._pre=pre_capture
Inkling2Layer._post=post_capture
source.Inkling2MoE.__call__=moe_capture
logits=model(x,cache=model.make_cache())
mx.save_safetensors(str(out/'logits.safetensors'),{'value':logits})
print('captured',visit,'visits')
