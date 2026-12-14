import csv, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
D=np.array([[float(x) for x in r] for r in list(csv.reader(open('lr_cosine_steps.csv')))[1:]])  # từ sim_lr.py
gs,lrl,lrh=D[:,0],D[:,2],D[:,3]
f,a=plt.subplots(figsize=(7.5,3.6))
a.plot(gs,lrh,color='#5f6368',lw=1.9,label='Head: 1e-3 → 1e-5')
a.plot(gs,lrl,color='#1a73e8',lw=1.9,label='LoRA: 1e-4 → 1e-6')
a.set_yscale('log'); a.set_ylim(2e-7,2e-3)
a.axvspan(0,500,color='#f1f3f4',zorder=0); a.text(560,3e-7,'warmup 500 bước',ha='left',fontsize=8.5,color='#5f6368')
a.set_xlim(0,9450); a.set_xlabel('Bước huấn luyện'); a.set_ylabel('Learning rate')
a.xaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{int(v):,}'.replace(',','.')))
a.legend(frameon=False,fontsize=8.5,loc='lower left',bbox_to_anchor=(0.02,0.12))
f.tight_layout(); f.savefig('learning_rate_cosine.png',dpi=200); f.savefig('learning_rate_cosine.pdf')
