from pathlib import Path
import numpy as np, torch, onnx, os,gc
from diffusers import UNet2DConditionModel, StableDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor
from safetensors.torch import load_file
from onnx import TensorProto
torch.set_num_threads(4)
torch.manual_seed(309)
import hashlib
def check(path,expected):
 with open(path,"rb") as f:
  h=hashlib.file_digest(f,"sha256").hexdigest()
 assert h==expected,(path,h)
 print("verified source",path,h,flush=True)
check("sources/unet/diffusion_pytorch_model.safetensors","4e0868e8fcae7d4ea8f8cdd3051704b3b47d741dc8e8629552d1a07f6efb8e32")
check("sources/lcm.safetensors","8f90d840e075ff588a58e22c6586e2ae9a6f7922996ee6649a7f01072333afe4")
u=UNet2DConditionModel.from_pretrained("sources/unet",torch_dtype=torch.float32,local_files_only=True).eval().requires_grad_(False)
d,a=StableDiffusionPipeline.lora_state_dict(load_file("sources/lcm.safetensors"))
assert d and any(x.startswith("unet.") for x in d),list(d)[:5]
StableDiffusionPipeline.load_lora_into_unet(d,a,u,adapter_name="lcm")
del d,a
lis=[(n,m) for n,m in u.named_modules() if hasattr(m,"lora_A") and "lcm" in m.lora_A]
assert len(lis)>10,len(lis)
print("lora targets",len(lis),flush=True)
n,m=lis[0];before=m.get_base_layer().weight.detach().clone()
u.fuse_lora(adapter_names=["lcm"]);diff=(m.get_base_layer().weight-before).abs().max().item()
print("first target",n,"max fused delta",diff,flush=True);assert diff>0
del lis,before,m
u.unload_lora();u.set_attn_processor(AttnProcessor());u.requires_grad_(False);gc.collect()
class Wrap(torch.nn.Module):
 def __init__(self,u):super().__init__();self.model=u
 def forward(self,sample,timestep,encoder_hidden_states):
  return self.model(sample,timestep,encoder_hidden_states,return_dict=False)[0]
model=Wrap(u).eval()
args=(torch.randn(1,4,32,32),torch.tensor([999],dtype=torch.int32),torch.randn(1,77,768))
np.savez("toolkit/reference_inputs.npz",sample=args[0].numpy(),timestep=args[1].numpy(),encoder_hidden_states=args[2].numpy())
with torch.inference_mode():
 np.save("toolkit/reference_output.npy",model(*args).numpy())
 torch.onnx.export(model,args,"toolkit/graph.onnx",input_names=["sample","timestep","encoder_hidden_states"],output_names=["out_sample"],dynamic_axes={"sample":{2:"h",3:"w"},"out_sample":{2:"h",3:"w"}},opset_version=17,export_params=False,do_constant_folding=False,dynamo=False)
g=onnx.load("toolkit/graph.onnx"); state=model.state_dict(); print("graph inputs",len(g.graph.input),"named tensors",len(state),flush=True)
external="fused-fp32.bin";base=Path("toolkit");skip={"sample","timestep","encoder_hidden_states"};used=[]
with (base/external).open("wb") as out:
 for var in list(g.graph.input):
  if var.name in skip:continue
  assert var.name in state,(var.name,list(state)[:5])
  arr=state[var.name].detach().cpu().contiguous().numpy()
  tensor=TensorProto();tensor.name=var.name;tensor.data_type=onnx.helper.np_dtype_to_tensor_dtype(arr.dtype);tensor.dims.extend(arr.shape)
  off=out.tell();out.write(memoryview(arr).cast("B"))
  for k,v in [("location",external),("offset",str(off)),("length",str(arr.nbytes))]:
   x=tensor.external_data.add();x.key=k;x.value=v
  tensor.data_location=TensorProto.EXTERNAL
  g.graph.initializer.append(tensor);g.graph.input.remove(var);used.append(var.name)
assert len(used)>300 and (base/external).stat().st_size>3_000_000_000
onnx.save(g,base/"fused.onnx")
print("fp32 external", (base/external).stat().st_size, "graph initializers",len(used),flush=True)
