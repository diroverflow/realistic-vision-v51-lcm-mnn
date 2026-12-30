import struct,sys
data=open(sys.argv[1],'rb').read()
def num(p,f='I'):return struct.unpack_from('<'+f,data,p)[0]
def rel(p):return p+num(p)
def fld(t,i):
 v=t-num(t,'i')
 return t+num(v+4+2*i,'H') if (4+i*2<num(v,'H') and num(v+4+2*i,'H')) else 0
def vec(p):
 if not p:return (0,0)
 a=rel(p);return a+4,num(a)
def string(p):
 a,n=vec(p);return data[a:a+n].decode()
root=num(0); a,n=vec(fld(root,3))
for i in range(n):
 op=rel(a+4*i); name=string(fld(op,3))
 if name in ('sample','timestep','encoder_hidden_states','out_sample'):
  par=rel(fld(op,2))
  if name !='out_sample':
   off,cnt=vec(fld(par,0));dims=[num(off+j*4,'i') for j in range(cnt)]
   dt=fld(par,1);dt=num(dt,'B') if dt else 1
   print(name,dims,dt)
  else:print(name)
