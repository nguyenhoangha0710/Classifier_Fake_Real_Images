import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
h=json.load(open('train.json'))['hist']; h=json.loads(h) if isinstance(h,str) else h
ve=[r['virtual_epoch'] for r in h]; v=[r['val_loss'] for r in h]
vn=[r['val_native']['loss'] for r in h]; vp=[r['val_processed']['loss'] for r in h]
for a in zip(ve,v,vn,vp): print(a)
f,a=plt.subplots(figsize=(5.2,3.4))
a.plot(ve,vp,'s--',color='#e8710a',lw=1.4,ms=5,label='Processed')
a.plot(ve,vn,'^--',color='#1a73e8',lw=1.4,ms=5,label='Native')
a.plot(ve,v,'o-',color='#202124',lw=2,ms=6,label='val_loss')
b=int(np.argmin(v)); a.plot(ve[b],v[b],'o',ms=13,mfc='none',mec='#d93025',mew=1.6)
a.annotate(f'best VE{ve[b]}',(ve[b],v[b]),xytext=(10,10),textcoords='offset points',ha='left',fontsize=9,color='#d93025')
a.set_xticks(ve,[f'VE{x}' for x in ve]); a.set_xlim(0.7,3.3); a.set_ylim(0,max(vp)*1.15)
a.set_ylabel('Validation loss'); a.legend(frameon=False,fontsize=9,loc='upper left')
f.tight_layout(); f.savefig('val_loss.png',dpi=200); f.savefig('val_loss.pdf')
