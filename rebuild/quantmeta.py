import sys,collections
exec(open('toolkit/inputs.py').read().split('for i in range(n):')[0])
c=collections.Counter()
for i in range(n):
 op=rel(a+4*i);t=num(fld(op,5),'i') if fld(op,5) else 0
 if t not in (12,13):continue
 par=rel(fld(op,2));p=fld(par,3)
 if not p:continue
 q=rel(p)
 vs=[num(fld(q,k),'i') if fld(q,k) else 0 for k in [2,7,8,9]]
 c[tuple(vs)]+=1
print('conv quant tags (type,aMaxOrBits,aMin,readType) counts:',c)
