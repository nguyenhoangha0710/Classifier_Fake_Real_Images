import numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
J=json.load(open('train.json')); S=np.array(J['steps'],dtype=float)
ve,gs,loss,limg,lpix=S.T[:5]
def ema(x,a=.98):
    y=np.empty_like(x); m=x[0]
    for i,v in enumerate(x): m=a*m+(1-a)*v; y[i]=m
    return y
f,a=plt.subplots(figsize=(7.5,3.6))
for x,c in [(loss,'#202124'),(limg,'#9aa0a6'),(lpix,'#8ab4f8')]: a.plot(gs,x,color=c,alpha=.12,lw=.4)
a.plot(gs,ema(loss),color='#202124',lw=1.8,label='Loss tổng')
a.plot(gs,ema(limg),color='#5f6368',lw=1.4,ls='--',label='L_cls (BCE ảnh)')
a.plot(gs,ema(lpix),color='#1a73e8',lw=1.6,label='L_pix')
for b in [3150,6300]: a.axvline(b,color='#bdbdbd',lw=.8,ls=':')
for k,x in enumerate([1575,4725,7875]): a.text(x,.57,f'VE{k+1}',ha='center',fontsize=9,color='#5f6368')
a.set_xlim(0,9450); a.set_ylim(0,.6); a.set_xlabel('Bước huấn luyện'); a.set_ylabel('Loss')
a.yaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{v:.1f}'.replace('.',',')))
a.xaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{int(v):,}'.replace(',','.')))
a.legend(frameon=False,fontsize=9,loc='upper right',bbox_to_anchor=(1,.93))
f.tight_layout(); f.savefig('loss_theo_buoc.png',dpi=200); f.savefig('loss_theo_buoc.pdf')
