import numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
S=np.load('smaps.npz');df=pd.read_csv('loc_iou_r4_r8_r16.csv')
rows=[('581040','SD2.1_inpainted_samecat_origBG'),('356402','SD2.1_inpainted_samecat_origBG'),('181265','SD2.1_selfconditioned_origBG'),('338427','SD2.1_selfconditioned_origBG'),('276169','SD2.1_inpainted_diffcat_origBG'),('5564','SD2.1_inpainted_diffcat_origBG')]
lab={'SD2.1_inpainted_samecat_origBG':'samecat_origBG','SD2.1_selfconditioned_origBG':'selfcond_origBG','SD2.1_inpainted_diffcat_origBG':'diffcat_origBG'}
def up(s):
    p=1/(1+np.exp(-s));return np.array(Image.fromarray((p*255).astype(np.uint8)).resize((512,512),Image.BILINEAR))/255.
def fig(with_real,out):
    cols=(['Ảnh thật (COCO)'] if with_real else [])+['Ảnh đầu vào','Ground truth','LoRA r = 4','LoRA r = 8','LoRA r = 16']
    nc=len(cols);nr=len(rows)
    f,ax=plt.subplots(nr,nc,figsize=(1.9*nc,2.12*nr),gridspec_kw=dict(wspace=0.04,hspace=0.22))
    for i,(cc,b) in enumerate(rows):
        img=np.array(Image.open(f'img/{cc}_fake.jpg').convert('RGB'));m=np.array(Image.open(f'img/{cc}_mask.png').convert('L'))>127
        r=df[(df.coco==int(cc))&(df.branch==b)].iloc[0]
        panels=([('img',np.array(Image.open(f'img/{cc}_real.jpg').convert('RGB')))] if with_real else [])+[('img',img),('gt',m)]+[('hm',k) for k in ['r4','r8','r16']]
        for j,(t,v) in enumerate(panels):
            a=ax[i,j];a.set_xticks([]);a.set_yticks([])
            for sp in a.spines.values(): sp.set_linewidth(0.4)
            if t=='img': a.imshow(v)
            elif t=='gt': a.imshow(v,cmap='gray',vmin=0,vmax=1)
            else:
                h=up(S[f'{v}__{cc}__{b}']);g=img.mean(2)/255.
                a.imshow(g,cmap='gray',vmin=0,vmax=1);im=a.imshow(h,cmap='jet',vmin=0,vmax=1,alpha=0.5)
                a.set_xlabel(f"IoU {r['iou'+v[1:]]:.3f}".replace('.',','),fontsize=9,labelpad=2)
            if i==0: a.set_title(cols[j],fontsize=10.5)
        ax[i,0].set_ylabel(f"{lab[b]}\nCOCO {cc}",fontsize=9)
    cax=f.add_axes([0.915,0.3,0.008,0.4]);cb=f.colorbar(im,cax=cax);cb.set_ticks([0,0.5,1]);cb.ax.tick_params(labelsize=8);cb.solids.set_alpha(1)
    f.savefig(out+'.png',dpi=200,bbox_inches='tight');f.savefig(out+'.pdf',bbox_inches='tight');plt.close(f)
fig(False,'heatmap_rank_A2pix');fig(True,'heatmap_rank_A2pix_kem_anh_that')
