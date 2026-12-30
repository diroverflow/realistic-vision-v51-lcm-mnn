import pathlib,os,time,resource,json
s=time.monotonic()
import numpy as np
from PIL import Image
import MNN,MNN.expr as F,MNN.nn as nn
root=pathlib.Path(os.environ["RV_MODEL_DIR"]);d=pathlib.Path(os.environ["RV_TEST_DIR"])
rt=nn.create_runtime_manager(({"backend":"CPU","numThread":2,"memory":2,"precision":2},))
rt.set_hint(3,0)
m=nn.load_module_from_file(str(root/"vae_decoder.mnn"),["latent_sample"],["sample"],runtime_manager=rt,memory_mode=F.MemoryMode.Low,precision_mode=F.PrecisionMode.Low,thread_num=2)
x=np.load(d/"latent512.npy")/np.float32(.18215)
def starts(n,t,overlap):return sorted(set([*range(0,n-t+1,t-overlap),n-t]))
t=32;ov=8;xs=starts(x.shape[-1],t,ov);ys=starts(x.shape[-2],t,ov)
a=np.arange(1,ov*8+1,dtype=np.float32)/(ov*8+1);v=np.ones(t*8,dtype=np.float32);v[:len(a)]=a;v[-len(a):]=a[::-1];mask=v[:,None]*v[None,:];Y=np.zeros((3,512,512),np.float32);W=np.zeros((512,512),np.float32)
for i in ys:
 for j in xs:
  X=np.ascontiguousarray(x[:,:,i:i+t,j:j+t]);V=F.const(X,list(X.shape),F.NCHW,F.float);A=np.asarray(F.convert(m.onForward([V])[0],F.NCHW).read())[0].copy()
  assert A.shape==(3,t*8,t*8) and np.isfinite(A).all()
  si=slice(i*8,(i+t)*8);sj=slice(j*8,(j+t)*8);Y[:,si,sj]+=A*mask;W[si,sj]+=mask
assert W.min()>0
Y/=W;rgb=np.uint8(np.clip(Y.transpose(1,2,0)*.5+.5,0,1)*255);assert rgb.std()>5;Image.fromarray(rgb).save(d/"apple-512-tiled.png")
print(json.dumps(dict(stage="vae-tile32",resolution=512,elapsed_s=round(time.monotonic()-s,3),peak_rss_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2))))
