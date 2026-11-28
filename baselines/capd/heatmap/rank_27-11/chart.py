import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
df=pd.read_csv('loc_iou_r4_r8_r16.csv');rng=np.random.default_rng(0)
br=[('SD2.1_inpainted_samecat_origBG','samecat_origBG'),('SD2.1_selfconditioned_origBG','selfcond_origBG'),('SD2.1_inpainted_diffcat_origBG','diffcat_origBG')]
R=['4','8','16'];C=['#9ecae1','#3182bd','#08519c']
df['bin']=pd.cut(df.frac,[0,0.15,0.3,1.0],labels=['5–15%','15–30%','>30%'])
f,ax=plt.subplots(1,2,figsize=(11,3.8),gridspec_kw=dict(width_ratios=[1,1.6]))
x=np.arange(3)
for j,r in enumerate(R):
    m=[];e=[]
    for b,_ in br:
        v=df[df.branch==b]['iou'+r].values;bs=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(1000)]
        m.append(v.mean());e.append([v.mean()-np.percentile(bs,2.5),np.percentile(bs,97.5)-v.mean()])
    ax[0].bar(x+(j-1)*0.26,m,0.26,color=C[j],yerr=np.array(e).T,capsize=2,label=f'r = {r}')
    for xi,mi in zip(x+(j-1)*0.26,m): ax[0].text(xi,mi+0.008,f'{mi:.3f}'.replace('.',','),ha='center',fontsize=7.5)
ax[0].set_xticks(x,[l for _,l in br]);ax[0].set_ylim(0.5,1.02);ax[0].set_ylabel('IoU trung bình');ax[0].legend(frameon=False,fontsize=9,loc='upper right');ax[0].set_title('(a) IoU theo nhánh B-Free',fontsize=10.5)
lab=[];k=0;xs=[]
for bi,(b,l) in enumerate(br):
    for qi,q in enumerate(['5–15%','15–30%','>30%']):
        g=df[(df.branch==b)&(df.bin==q)]
        for j,r in enumerate(R): ax[1].bar(k+(j-1)*0.26,g['iou'+r].mean(),0.26,color=C[j])
        lab.append(q);xs.append(k);k+=1
    k+=0.6
ax[1].set_xticks(xs,lab,fontsize=8.5);ax[1].set_ylim(0.5,1.0)
for bi,(_,l) in enumerate(br): ax[1].text(np.mean(xs[bi*3:bi*3+3]),0.46,l,ha='center',va='top',fontsize=9.5,transform=ax[1].get_xaxis_transform() if False else ax[1].transData)
ax[1].set_title('(b) IoU theo diện tích mask',fontsize=10.5)
for a in ax: a.spines[['top','right']].set_visible(False)
f.tight_layout();f.savefig('iou_rank_A2pix.png',dpi=200,bbox_inches='tight');f.savefig('iou_rank_A2pix.pdf',bbox_inches='tight')
