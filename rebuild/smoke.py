"""Neutral deterministic compatibility check. Each inference stage runs as its own CPU process."""
import argparse, pathlib, numpy as np, sys, os,time, json, resource
import MNN, MNN.expr as F, MNN.nn as nn
p=argparse.ArgumentParser();p.add_argument("stage",choices=["check","clip","unet","vae"]);p.add_argument("--size",type=int,default=256);a=p.parse_args()
root=pathlib.Path(os.environ.get("RV_MODEL_DIR","backup_graph"));out=pathlib.Path(os.environ.get("RV_UNET_DIR","out"));w=pathlib.Path(os.environ.get("RV_TEST_DIR","test"));w.mkdir(exist_ok=True)
cfg={"backend":"CPU","numThread":2,"precision":2,"memory":2}
rt=nn.create_runtime_manager((cfg,))
rt.set_hint(3,0)  # MNN Interpreter::WINOGRAD_MEMORY_LEVEL
def load(file,ins,outs):
 return nn.load_module_from_file(str(file),ins,outs,runtime_manager=rt,memory_mode=F.MemoryMode.Low,precision_mode=F.PrecisionMode.Low,thread_num=2)
def forward(m,*arr):
 vs=[F.const(x,list(x.shape),F.NCHW,F.int if x.dtype==np.int32 else F.float) for x in arr]
 y=m.onForward(vs)[0];v=np.asarray(F.convert(y,F.NCHW).read()) if len(y.shape)==4 else np.asarray(y.read())
 assert v.size>0 and np.isfinite(v).all();return v.copy()
def clip_ids():
 # All words in this simple diagnostic have complete lexical entries in CLIP's BPE table.
 vocab=json.load(open(root/"vocab.json"))
 words="a red apple on a wooden table".split()
 ids=[vocab["<|startoftext|>"]]+[vocab[k+"</w>"] for k in words]+[vocab["<|endoftext|>"]]
 return np.array([ids+[vocab["<|endoftext|>"]]*(77-len(ids))],dtype=np.int32)
s=time.monotonic()
if a.stage in ("check","unet"):
 m=load(out/"unet.mnn",["sample","timestep","encoder_hidden_states"],["out_sample"])
 if a.stage=="check":
  inp=np.load("toolkit/reference_inputs.npz");ref=np.load("toolkit/reference_output.npy")
  y=forward(m,inp["sample"],inp["timestep"],inp["encoder_hidden_states"]);assert y.shape==ref.shape
  cos=float((ref*y).sum()/(np.linalg.norm(ref)*np.linalg.norm(y)))
  print("check",y.shape,"cos",cos,"relative_L2",np.linalg.norm(ref-y)/np.linalg.norm(ref),flush=True)
  assert cos>0.90, "UNet output deviates strongly from FP32 reference"
 else:
  c=np.load(w/"emb.npy")
  rng=np.random.default_rng(20261230);shape=(1,4,a.size//8,a.size//8);x=rng.standard_normal(shape,dtype=np.float32)
  al=np.loadtxt(root/"alphas.txt");ts=[999,759,499,259]
  for i,t in enumerate(ts):
   tsarray=np.array([t],dtype=np.int32)
   tile=int(os.environ.get("RV_TILE","0"))
   if not tile or tile>=x.shape[-1]:eps=forward(m,x,tsarray,c)
   else:
    assert tile%8==0 and tile>=16
    def offsets(n):return sorted(set([*range(0,n-tile+1,tile-8),n-tile]))
    def ramp(n):
     v=np.ones(n,dtype=np.float32);v[:8]=np.arange(1,9)/9;v[-8:]=v[:8][::-1];return v
    mask=(ramp(tile)[:,None]*ramp(tile)[None,:])[None,None];eps=np.zeros_like(x);norm=np.zeros_like(x[:,:1])
    for h in offsets(x.shape[-2]):
     for w0 in offsets(x.shape[-1]):
      sl=np.s_[:,:,h:h+tile,w0:w0+tile]
      eps[sl]+=mask*forward(m,np.ascontiguousarray(x[sl]),tsarray,c);norm[sl]+=mask
    eps/=norm
   assert eps.shape==x.shape,eps.shape
   at=al[t];x0=(x-np.sqrt(1-at)*eps)/np.sqrt(at)
   # diffusers LCMScheduler boundary scaling, epsilon prediction, no clipping or thresholding
   st=t*10.;cs=.25/(st*st+.25);co=st/np.sqrt(st*st+.25);den=cs*x+co*x0
   if i<len(ts)-1:
    ap=al[ts[i+1]];x=(np.sqrt(ap)*den+np.sqrt(1-ap)*rng.standard_normal(shape,dtype=np.float32)).astype(np.float32)
   else:x=den.astype(np.float32)
  np.save(w/("latent%d.npy"%a.size),x)
elif a.stage=="clip":
 m=load(root/"text_encoder.mnn",["input_ids"],["last_hidden_state"]);c=forward(m,clip_ids());assert c.shape==(1,77,768),c.shape
 np.save(w/"emb.npy",c.astype(np.float32))
elif a.stage=="vae":
 from PIL import Image
 m=load(root/"vae_decoder.mnn",["latent_sample"],["sample"]);x=np.load(w/("latent%d.npy"%a.size));y=forward(m,x/np.float32(.18215));assert y.shape==(1,3,a.size,a.size),y.shape
 rgb=np.uint8(np.clip(y[0].transpose(1,2,0)*.5+.5,0,1)*255)
 assert rgb.std()>5,"flat image";Image.fromarray(rgb).save(w/("apple-%d.png"%a.size))
print(json.dumps(dict(stage=a.stage,elapsed_s=round(time.monotonic()-s,3),peak_rss_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),resolution=a.size)),flush=True)
