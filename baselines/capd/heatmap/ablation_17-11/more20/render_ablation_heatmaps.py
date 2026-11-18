import json,base64,io,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from PIL import Image
import sys,os
src=sys.argv[1] if len(sys.argv)>1 else 'hm.json'
out_dir=sys.argv[2] if len(sys.argv)>2 else '.'
os.makedirs(out_dir,exist_ok=True)
h=json.load(open(src))
IDS=h.get('IDS',['000000000400','000000001408','000000001906'])
BR=[('real','Real (COCO)'),('SD2.1_inpainted_samecat_origBG','Inpaint samecat_origBG'),('SD2.1_selfconditioned_origBG','Selfcond_origBG'),('SD2.1_selfconditioned','Selfcond (sinh toàn phần)')]
MOD_ALL=[('GSD','GSD-P2\n(CLIP full FT)'),('CAPD','CAPD\n(LoRA+PatchHead+LSE)'),('A2','A2\n(LoRA+GAP)'),('A3','A3\n(đóng băng+PatchHead)'),('A2CLIP','A2-CLIP\n(CLIP+LoRA+GAP)'),('A2PIX','A2-pix\n(A2 + L_pix)')]
MOD=[m for m in MOD_ALL if m[0] in h['HM']]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
for id in IDS:
    fig,axes=plt.subplots(len(BR),2+len(MOD),figsize=(2.3*(2+len(MOD)),2.45*len(BR)))
    for r,(b,bn) in enumerate(BR):
        im=Image.open(io.BytesIO(base64.b64decode(h['IM'][f'{b}|{id}']['jpg'])))
        axes[r,0].imshow(im);axes[r,0].set_ylabel(bn,fontsize=10,fontweight='bold')
        K=np.array(h['MK'][id]).reshape(32,32)
        if b=='real':
            rgb=np.ones((32,32,3));rgb[:]=[0.75,0.85,1.0];M=None
            axes[r,1].imshow(rgb);axes[r,1].set_title('Nhãn: toàn ảnh REAL',fontsize=8)
        elif 'origBG' in b:
            rgb=np.ones((32,32,3));rgb[:]=[0.75,0.85,1.0];rgb[K>=0.5]=[0.85,0.15,0.15];M=K
            axes[r,1].imshow(rgb,interpolation='nearest');axes[r,1].set_title('Nhãn: đỏ = FAKE, xanh = REAL',fontsize=8)
        else:
            rgb=np.ones((32,32,3));rgb[:]=[0.85,0.15,0.15];M=None
            axes[r,1].imshow(rgb);axes[r,1].set_title('Nhãn: toàn ảnh FAKE',fontsize=8)
        for c,(k,kn) in enumerate(MOD):
            a=h['HM'][k][f'{b}|{id}'];S=np.array(a['data']).reshape(a['shape'])
            allv=np.concatenate([np.abs(np.array(h['HM'][k][f'{bb}|{id}']['data'])) for bb,_ in BR])
            lim=max(np.percentile(allv,99),1e-3)
            ax=axes[r,2+c];ax.imshow(S,cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
            if M is not None and M.max()>0:
                gy,gx=S.shape;Mi=np.array(Image.fromarray((M*255).astype(np.uint8)).resize((gx,gy),Image.BILINEAR))/255
                ax.contour(Mi,levels=[0.5],colors='lime',linewidths=1.2)
            z=h['z'][k][f'{b}|{id}'];lab='fake' if z>=0 else 'real'
            ok=(lab=='real')==(b=='real')
            ax.set_title((kn+'\n' if r==0 else '')+f'z={z:+.1f} → {lab} '+('✓' if ok else '✗'),fontsize=8,color='black' if ok else 'red')
    for ax in axes.flat:ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle(f'B-Free coco {id}: điểm từng patch s_i (đỏ = fake, xanh dương = real; viền xanh lá = mask chính thức của B-Free)',fontsize=12,fontweight='bold')
    fig.text(.5,.005,'Thang màu đối xứng quanh 0, chung cho 4 ảnh của mỗi model (99 percentile |s_i|). Cột 2 = nhãn từ mask B-Free (mask/<id>.png): đỏ = pixel fake, xanh = pixel real.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.02,1,.97]);fig.savefig(os.path.join(out_dir,f'heatmap_bfree_{id}.png'),dpi=130);plt.close(fig)
print('ok')
