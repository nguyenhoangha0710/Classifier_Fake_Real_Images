import csv, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
D=np.array([[float(x) for x in r] for r in list(csv.reader(open('lr_cosine_steps.csv')))[1:]])  # từ sim_lr.py
gs=D[:,0]
f,axs=plt.subplots(1,2,figsize=(9,3.4))
for a,col,c,name,top in [(axs[0],3,'#5f6368','Head',1e-3),(axs[1],2,'#1a73e8','LoRA',1e-4)]:
    a.plot(gs,D[:,col],color=c,lw=1.9)
    a.axvspan(0,500,color='#f1f3f4',zorder=0)
    a.set_xlim(0,9450); a.set_ylim(0,top*1.08); a.set_title(name,fontsize=10.5)
    a.set_xlabel('Bước huấn luyện'); a.set_ylabel('Learning rate')
    a.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{int(v):,}'.replace(',','.')))
    a.text(560,top*0.06,'warmup',fontsize=8.5,color='#5f6368')
f.tight_layout(); f.savefig('learning_rate_cosine_tuyen_tinh.png',dpi=200); f.savefig('learning_rate_cosine_tuyen_tinh.pdf')
