"""Heatmap Tiny-GenImage: moi generator 1 hinh, hang = anh (real truoc, fake sau), cot = anh | 5 model."""
import json,sys,os,base64,io,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from PIL import Image
h=json.load(open(sys.argv[1]));out=sys.argv[2];os.makedirs(out,exist_ok=True)
MOD=[('GSD','GSD-P2'),('CAPD','CAPD'),('A2','A2'),('A3','A3'),('A2CLIP','A2-CLIP'),('A2PIX','A2-pix')]
GN={'adm':'ADM','biggan':'BigGAN','glide':'GLIDE','midjourney':'Midjourney','sd15':'SD 1.5','vqdm':'VQDM','wukong':'Wukong'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8})
lims={k:max(np.percentile(np.abs(np.concatenate([np.array(h['HM'][k][s]['data']) for s in h['sel']])),99),1e-3) for k,_ in MOD}
stats={}
for g in GN:
    ids=[s for s in h['sel'] if h['META'][s]['g']==g];ids=sorted(ids,key=lambda s:h['META'][s]['y'])
    if not ids:continue
    fig,axes=plt.subplots(len(ids),1+len(MOD),figsize=(1.7*(1+len(MOD)),1.75*len(ids)))
    for r,s in enumerate(ids):
        y=h['META'][s]['y']
        axes[r,0].imshow(Image.open(io.BytesIO(base64.b64decode(h['IM'][s]))))
        axes[r,0].set_ylabel('FAKE' if y else 'REAL',fontsize=9,fontweight='bold',color='#c0392b' if y else '#2471a3')
        for c,(k,kn) in enumerate(MOD):
            a=h['HM'][k][s];S=np.array(a['data']).reshape(a['shape']);z=h['Z'][k][s];ok=(z>=0)==bool(y)
            stats.setdefault(k,{}).setdefault(g,[]).append(ok)
            axes[r,1+c].imshow(S,cmap='RdBu_r',vmin=-lims[k],vmax=lims[k],interpolation='nearest')
            axes[r,1+c].set_title((kn+'\n' if r==0 else '')+f'z={z:+.1f} {"✓" if ok else "✗"}',fontsize=7,color='black' if ok else 'red')
        if r==0:axes[r,0].set_title('Ảnh',fontsize=8)
    for ax in axes.flat:ax.set_xticks([]);ax.set_yticks([])
    nr,nf=sum(1 for s in ids if h['META'][s]['y']==0),sum(1 for s in ids if h['META'][s]['y']==1)
    fig.suptitle(f'Tiny-GenImage {GN[g]}: {nr} real + {nf} fake\nĐỏ = patch bị chấm fake, xanh = real (thang riêng mỗi model)\n✓ / ✗ = đoán cả ảnh đúng / sai (ngưỡng 0,5)',fontsize=9,fontweight='bold')
    fig.tight_layout(rect=[0,0,1,1-0.9/fig.get_size_inches()[1]]);fig.savefig(os.path.join(out,f'tiny_heatmap_{g}.png'),dpi=110);plt.close(fig)
json.dump({k:{g:f'{sum(v)}/{len(v)}' for g,v in d.items()} for k,d in stats.items()},open(os.path.join(out,'tiny_heatmap_accuracy.json'),'w'),indent=1)
print(json.dumps({k:{g:f'{sum(v)}/{len(v)}' for g,v in d.items()} for k,d in stats.items()}))
