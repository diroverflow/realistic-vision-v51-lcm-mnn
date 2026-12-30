import sys
exec(open('toolkit/inputs.py').read().split('for i in range(n):')[0])
tn,k=vec(fld(root,7));names=[string(tn+4*i) for i in range(k)]
out,k=vec(fld(root,4));print('outputs declared:',[string(out+4*i) for i in range(k)])
used,produced=set(),set()
for i in range(n):
 o=rel(a+4*i);typ=num(fld(o,5),'i') if fld(o,5) else 0
 for ix,tab in [(0,used),(4,produced)]:
  v,numels=vec(fld(o,ix));tab.update(num(v+4*j,'i') for j in range(numels))
 if typ==34:
  par=rel(fld(o,2));dv,dc=vec(fld(par,0));dt=fld(par,1)
  print('input',string(fld(o,3)),[num(dv+4*j,'i') for j in range(dc)],num(dt,'B') if dt else 1)
print('outputs by reachability:',[names[k] for k in sorted(produced-used) if k>=0])
