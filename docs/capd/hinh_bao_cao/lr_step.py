import numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
S=np.array(json.load(open('train.json'))['steps'],dtype=float)
gs,lrl,lrh=S[:,1],S[:,5],S[:,6]
f,a=plt.subplots(figsize=(7.5,3.4))
a.plot(gs,lrh,color='#5f6368',lw=1.8,label='Head (1e-3)')
a.plot(gs,lrl,color='#1a73e8',lw=1.8,label='LoRA (1e-4)')
a.set_yscale('log'); a.set_ylim(1e-6,2e-3)
a.axvspan(0,500,color='#f1f3f4',zorder=0); a.text(560,1.5e-6,'warmup tuyến tính 500 bước',ha='left',fontsize=8.5,color='#5f6368')
a.set_xlim(0,9450); a.set_xlabel('Bước huấn luyện'); a.set_ylabel('Learning rate')
a.xaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{int(v):,}'.replace(',','.')))
a.legend(frameon=False,fontsize=9,loc='lower right')
f.tight_layout(); f.savefig('learning_rate_theo_buoc.png',dpi=200); f.savefig('learning_rate_theo_buoc.pdf')
