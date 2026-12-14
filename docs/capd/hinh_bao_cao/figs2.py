import numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from PIL import Image
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
vn=FuncFormatter(lambda v,p: (f'{v:g}').replace('.',','))
def clean(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(True); s.set_linewidth(.4)
I='img/'
# ---------- D1: B-Free branches
names=[('COCO_real_512','Ảnh thật (COCO)'),('SD2.1_selfconditioned','selfcond'),('SD2.1_inpainted_samecat','samecat'),('SD2.1_inpainted_diffcat','diffcat'),
       ('mask','Mask vùng sửa'),('SD2.1_selfconditioned_origBG','selfcond_origBG'),('SD2.1_inpainted_samecat_origBG','samecat_origBG (train)'),('SD2.1_inpainted_diffcat_origBG','diffcat_origBG')]
f,ax=plt.subplots(2,4,figsize=(8.4,4.6),gridspec_kw=dict(wspace=.04,hspace=.18))
for a,(k,t) in zip(ax.flat,names):
    a.imshow(Image.open(I+f'bf_{k}.'+('png' if k=='mask' else 'jpg')).convert('RGB')); clean(a); a.set_title(t,fontsize=9.5)
f.savefig('D1_bfree_cac_nhanh.png',dpi=200,bbox_inches='tight'); f.savefig('D1_bfree_cac_nhanh.pdf',bbox_inches='tight'); plt.close(f)
# ---------- D2: Tiny generators
gens=['adm','biggan','glide','sd15','vqdm','wukong']; gl={'adm':'ADM','biggan':'BigGAN','glide':'GLIDE','sd15':'SD 1.5','vqdm':'VQDM','wukong':'Wukong'}
f,ax=plt.subplots(2,6,figsize=(10,3.6),gridspec_kw=dict(wspace=.04,hspace=.08))
for j,gn in enumerate(gens):
    for i,lab in enumerate([0,1]):
        a=ax[i,j]; im=Image.open(I+f'tiny_{gn}_{lab}.jpg').convert('RGB'); w,h=im.size; s=min(w,h)
        a.imshow(im.crop(((w-s)//2,(h-s)//2,(w-s)//2+s,(h-s)//2+s))); clean(a)
        if i==0: a.set_title(gl[gn],fontsize=10)
ax[0,0].set_ylabel('Thật (ImageNet)',fontsize=9); ax[1,0].set_ylabel('Giả',fontsize=9)
f.savefig('D2_tiny_genimage_vi_du.png',dpi=200,bbox_inches='tight'); f.savefig('D2_tiny_genimage_vi_du.pdf',bbox_inches='tight'); plt.close(f)
# ---------- D3: patch labels
img=np.array(Image.open(I+'bf_SD2.1_inpainted_samecat_origBG.jpg').convert('RGB')); m=np.array(Image.open(I+'bf_mask.png').convert('L'))>127
P=img.shape[0]//32; fr=m[:P*32,:P*32].reshape(32,P,32,P).mean(axis=(1,3))
lab=np.full((32,32),-1); lab[fr>=.5]=1; lab[fr==0]=0
from matplotlib.colors import ListedColormap
cm=ListedColormap(['#bdbdbd','#1a73e8','#d93025'])
f,ax=plt.subplots(1,3,figsize=(9,3.2),gridspec_kw=dict(wspace=.06))
ax[0].imshow(img); ax[0].set_title('Ảnh giả (samecat_origBG)',fontsize=9.5)
ax[1].imshow(m,cmap='gray'); ax[1].set_title('Mask vùng sửa',fontsize=9.5)
ax[2].imshow(img.mean(2),cmap='gray',extent=(0,32,32,0)); ax[2].imshow(lab+1,cmap=cm,vmin=0,vmax=2,alpha=.55,extent=(0,32,32,0),interpolation='nearest')
for k in range(33): ax[2].axhline(k,color='white',lw=.25); ax[2].axvline(k,color='white',lw=.25)
ax[2].set_title('Nhãn patch 32 × 32',fontsize=9.5)
for a in ax: clean(a)
import matplotlib.patches as mp
ax[2].legend(handles=[mp.Patch(color='#d93025',label='giả (mask ≥ 50 %)'),mp.Patch(color='#1a73e8',label='thật (mask = 0)'),mp.Patch(color='#bdbdbd',label='bỏ qua (mép)')],loc='upper center',bbox_to_anchor=(.5,-.02),ncol=3,frameon=False,fontsize=8)
f.savefig('D3_nhan_patch.png',dpi=200,bbox_inches='tight'); f.savefig('D3_nhan_patch.pdf',bbox_inches='tight'); plt.close(f)
# ---------- T1: training curves
J=json.load(open('train.json')); S=np.array(J['steps'],dtype=float); H=json.loads(J['hist']) if isinstance(J['hist'],str) else J['hist']
ve,gs,loss,limg,lpix,lrl,lrh,gn=S.T
def ema(x,a=.98):
    y=np.empty_like(x); m=x[0]
    for i,v in enumerate(x): m=a*m+(1-a)*v; y[i]=m
    return y
f,ax=plt.subplots(1,3,figsize=(12,3.5),gridspec_kw=dict(width_ratios=[1.6,1,1]))
a=ax[0]
a.plot(gs,limg,color='#9aa0a6',alpha=.12,lw=.4); a.plot(gs,lpix,color='#8ab4f8',alpha=.12,lw=.4)
a.plot(gs,ema(limg),color='#3c4043',lw=1.6,label='L_cls (BCE ảnh)'); a.plot(gs,ema(lpix),color='#1a73e8',lw=1.6,label='L_pix')
for b in [3150,6300]: a.axvline(b,color='#bdbdbd',lw=.8,ls='--')
for k,x in enumerate([1575,4725,7875]): a.text(x,.37,f'VE{k+1}',ha='center',fontsize=8.5,color='#5f6368')
a.set_ylim(0,.4); a.set_xlabel('Bước huấn luyện'); a.set_ylabel('Loss'); a.legend(frameon=False,fontsize=8.5,loc='upper right',bbox_to_anchor=(1,.9)); a.set_title('(a) Loss huấn luyện (đường đậm: trung bình trượt)',fontsize=9.5,loc='left'); a.yaxis.set_major_formatter(vn)
a=ax[1]; x=[1,2,3]
vl=[h['val_loss'] for h in H]; vn_=[h['val_native']['loss'] for h in H]; vp=[h['val_processed']['loss'] for h in H]
a.plot(x,vn_,'o-',color='#9aa0a6',label='native'); a.plot(x,vp,'s-',color='#5f6368',label='processed'); a.plot(x,vl,'o-',color='#1a73e8',lw=2,label='val_loss (TB)')
a.scatter([2],[vl[1]],s=140,facecolors='none',edgecolors='#d93025',lw=1.5,zorder=5); a.text(2.08,vl[1]+.02,'chọn VE2',color='#d93025',fontsize=8.5)
a.set_xticks(x,['VE1','VE2','VE3']); a.set_title('(b) BCE ảnh trên validation',fontsize=9.5,loc='left'); a.legend(frameon=False,fontsize=8.5); a.yaxis.set_major_formatter(vn)
a=ax[2]
ban=[100*h['val_native']['balanced_accuracy'] for h in H]; bap=[100*h['val_processed']['balanced_accuracy'] for h in H]; rrp=[100*h['val_processed']['real_recall'] for h in H]; iou=[100*h['val_native']['pix']['iou_at0'] for h in H]
a.plot(x,ban,'o-',color='#9aa0a6',label='BA native'); a.plot(x,bap,'s-',color='#5f6368',label='BA processed'); a.plot(x,rrp,'^--',color='#d93025',label='Recall ảnh thật (processed)'); a.plot(x,iou,'o-',color='#1a73e8',label='Patch-IoU (native)')
a.set_xticks(x,['VE1','VE2','VE3']); a.set_ylabel('%'); a.set_ylim(80,101); a.legend(frameon=False,fontsize=7.8,loc='lower left'); a.set_title('(c) Chỉ số validation',fontsize=9.5,loc='left'); a.yaxis.set_major_formatter(vn)
f.tight_layout(); f.savefig('T1_qua_trinh_huan_luyen.png',dpi=200); f.savefig('T1_qua_trinh_huan_luyen.pdf'); plt.close(f)
# ---------- T2: LR schedule
f,a=plt.subplots(figsize=(5,2.6)); a.plot(gs,lrl,color='#1a73e8',label='LoRA'); a.plot(gs,lrh,color='#3c4043',label='Head')
a.set_yscale('log'); a.set_xlabel('Bước huấn luyện'); a.set_ylabel('Learning rate'); a.legend(frameon=False,fontsize=8.5); a.axvline(500,color='#bdbdbd',ls='--',lw=.8); a.text(560,2e-4,'hết warmup (500 bước)',fontsize=8)
f.tight_layout(); f.savefig('T2_learning_rate.png',dpi=200); f.savefig('T2_learning_rate.pdf'); plt.close(f)
# ---------- R1: B-Free per branch
br=['selfcond','selfcond\n_origBG','samecat','samecat\n_origBG','diffcat','diffcat\n_origBG']
D={'GSD (CLIP fine-tune)':[80.7,73.3,97.0,99.7,97.5,98.9],'LoRA-Lin':[94.3,75.0,99.8,99.8,99.8,99.7],'Ours':[96.0,84.2,99.8,99.9,99.8,99.9]}
cols={'GSD (CLIP fine-tune)':'#dadce0','LoRA-Lin':'#9aa0a6','Ours':'#1a73e8'}
f,a=plt.subplots(figsize=(8.6,3.4)); x=np.arange(6); w=.26
for j,(k,v) in enumerate(D.items()):
    a.bar(x+(j-1)*w,v,w,color=cols[k],label=k)
    for xi,vi in zip(x+(j-1)*w,v):
        if vi<99: a.text(xi,vi+.6,f'{vi:.1f}'.replace('.',','),ha='center',fontsize=7.5)
a.set_xticks(x,br,fontsize=9); a.set_ylim(60,102); a.set_ylabel('BA @0,5 (%)'); a.legend(frameon=False,fontsize=8.5,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.18))
a.set_title('B-Free theo nhánh: lợi thế lớn nhất ở hai nhánh selfcond; samecat_origBG là kiểu dữ liệu train',fontsize=10,loc='left')
f.tight_layout(); f.savefig('R1_bfree_theo_nhanh.png',dpi=200); f.savefig('R1_bfree_theo_nhanh.pdf'); plt.close(f)
# ---------- F1: failure cases
FS=np.load('fail_smaps.npz'); ch=J['changed']
def up(s):
    p=1/(1+np.exp(-s)); return np.array(Image.fromarray((p*255).astype(np.uint8)).resize((512,512),Image.BILINEAR))/255.
ids=['353666','354608','348838']; cols_=['Ảnh thật','Ảnh giả (selfcond_origBG)','|giả − thật| × 8','Mask vùng sửa','Bản đồ điểm (Ours)']
f,ax=plt.subplots(3,5,figsize=(10,6.3),gridspec_kw=dict(wspace=.04,hspace=.12))
for i,cc in enumerate(ids):
    fk=np.array(Image.open(I+f'fail_{cc}_fake.jpg').convert('RGB'))
    ims=[np.array(Image.open(I+f'fail_{cc}_real.jpg').convert('RGB')),fk,np.array(Image.open(I+f'fail_{cc}_diff.png').convert('L')),np.array(Image.open(I+f'fail_{cc}_mask.png').convert('L'))]
    for j in range(5):
        a=ax[i,j]; clean(a)
        if j<4: a.imshow(ims[j],cmap='gray' if j>=2 else None,vmin=0,vmax=255)
        else:
            a.imshow(fk.mean(2)/255.,cmap='gray',vmin=0,vmax=1); a.imshow(up(FS[cc]),cmap='jet',vmin=0,vmax=1,alpha=.5)
        if i==0: a.set_title(cols_[j],fontsize=9)
    ax[i,2].set_xlabel(f'{100*ch[cc]:.1f} % pixel đổi > 8'.replace('.',','),fontsize=8.5,labelpad=2)
f.savefig('F1_truong_hop_bo_sot.png',dpi=200,bbox_inches='tight'); f.savefig('F1_truong_hop_bo_sot.pdf',bbox_inches='tight'); plt.close(f)
