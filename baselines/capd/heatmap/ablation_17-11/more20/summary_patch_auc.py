"""Tong hop: luoi anh inpaint samecat_origBG (nhan + 4 model) va AUC patch tren moi anh."""
import json,sys,os,base64,io,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_auc_score
h=json.load(open(sys.argv[1]));out=sys.argv[2];IDS=h['IDS']
MOD=[('GSD','GSD-P2'),('CAPD','CAPD'),('A2','A2'),('A3','A3'),('A2CLIP','A2-CLIP'),('A2PIX','A2-pix')]
MOD=[m for m in MOD if m[0] in h['HM']]
rows={}
for b,bn in [('SD2.1_inpainted_samecat_origBG','inpaint samecat_origBG'),('SD2.1_selfconditioned_origBG','selfcond_origBG')]:
    fig,axes=plt.subplots(len(IDS),2+len(MOD),figsize=(1.75*(2+len(MOD)),1.8*len(IDS)))
    for r,id in enumerate(IDS):
        K=np.array(h['MK'][id]).reshape(32,32)
        axes[r,0].imshow(Image.open(io.BytesIO(base64.b64decode(h['IM'][f'{b}|{id}']['jpg']))))
        rgb=np.ones((32,32,3));rgb[:]=[0.75,0.85,1.0];rgb[K>=0.5]=[0.85,0.15,0.15];axes[r,1].imshow(rgb,interpolation='nearest')
        axes[r,0].set_ylabel(id[-6:],fontsize=8)
        for c,(k,kn) in enumerate(MOD):
            a=h['HM'][k][f'{b}|{id}'];S=np.array(a['data']).reshape(a['shape']);gy,gx=S.shape
            Mi=np.array(Image.fromarray((K*255).astype(np.uint8)).resize((gx,gy),Image.BILINEAR))/255
            inm,bg=Mi>=0.5,Mi<=0.02
            auc=roc_auc_score(inm[inm|bg].astype(int),S[inm|bg]) if inm.any() and bg.any() else np.nan
            rows.setdefault(b,{}).setdefault(k,[]).append(auc)
            lim=max(np.percentile(np.abs(S),99),1e-3)
            axes[r,2+c].imshow(S,cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
            if inm.any():axes[r,2+c].contour(Mi,levels=[0.5],colors='lime',linewidths=.8)
            z=h['z'][k][f'{b}|{id}']
            axes[r,2+c].set_title((kn+'\n' if r==0 else '')+f'z={z:+.1f}{" ✗" if z<0 else ""}  AUC {auc:.2f}',fontsize=7,color='red' if z<0 else 'black')
        if r==0:axes[r,0].set_title('Ảnh',fontsize=8);axes[r,1].set_title('Nhãn (đỏ = fake)',fontsize=8)
    for ax in axes.flat:ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle(f'{bn}: {len(IDS)} ảnh. Heatmap đỏ = model chấm fake; viền xanh lá = mask B-Free. AUC = patch trong mask so với nền (0,5 = ngẫu nhiên).',fontsize=10,fontweight='bold')
    fig.tight_layout(rect=[0,0,1,.985]);fig.savefig(os.path.join(out,f'summary_{bn.replace(" ","_")}.png'),dpi=110);plt.close(fig)
res={b:{k:[float(np.nanmedian(v)),float(np.nanmean(np.array(v)>0.5))] for k,v in d.items()} for b,d in rows.items()}
json.dump(res,open(os.path.join(out,'patch_auc_summary.json'),'w'),indent=1)
print(json.dumps(res,indent=1))
