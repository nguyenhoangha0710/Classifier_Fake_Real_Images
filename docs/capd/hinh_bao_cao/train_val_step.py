import numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
J=json.load(open('train.json')); S=np.array(J['steps'],dtype=float)
gs,loss=S[:,1],S[:,2]
h=J['hist']; h=json.loads(h) if isinstance(h,str) else h
vx=[r['virtual_epoch']*3150 for r in h]; vy=[r['val_loss'] for r in h]   # val chỉ đo cuối mỗi VE
def ema(x,a=.98):
    y=np.empty_like(x); m=x[0]
    for i,v in enumerate(x): m=a*m+(1-a)*v; y[i]=m
    return y
f,a=plt.subplots(figsize=(7.5,3.6))
a.plot(gs,loss,color='#202124',alpha=.12,lw=.4)
a.plot(gs,ema(loss),color='#202124',lw=1.8,label='Train loss')
a.plot(vx,vy,'o-',color='#d93025',lw=1.6,ms=6,label='Validation loss',zorder=5)
for x,y in zip(vx,vy): a.annotate(f'{y:.4f}'.replace('.',','),(x,y),xytext=(-6,8),textcoords='offset points',ha='right',fontsize=8.5,color='#d93025')
a.set_xlim(0,9600); a.set_ylim(0,.6); a.set_xlabel('Bước huấn luyện'); a.set_ylabel('Loss')
a.yaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{v:.1f}'.replace('.',',')))
a.xaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{int(v):,}'.replace(',','.')))
a.legend(frameon=False,fontsize=9,loc='upper right')
f.tight_layout(); f.savefig('train_val_loss_theo_buoc.png',dpi=200); f.savefig('train_val_loss_theo_buoc.pdf')
