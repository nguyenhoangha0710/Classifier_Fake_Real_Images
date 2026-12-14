import numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({'axes.formatter.use_locale':False,'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
R='/home/claude/rankiou/'
A2=np.load('a2_smaps.npz'); PX=np.load(R+'smaps.npz')
def frac(cc):
    m=np.array(Image.open(f'{R}img/{cc}_mask.png').convert('L'))>127
    return m, m.reshape(32,16,32,16).mean(axis=(1,3))
def iou(s,fr):
    t=fr>=.5; v=(fr>=.5)|(fr==0); p=s>0
    return (p&t).sum()/((p|t)&v).sum()
def up(s):
    p=1/(1+np.exp(-s)); return np.array(Image.fromarray((p*255).astype(np.uint8)).resize((512,512),Image.BILINEAR))/255.
# ---------- H1: before / after L_pix
rows=[('581040','SD2.1_inpainted_samecat_origBG','samecat_origBG'),('356402','SD2.1_inpainted_samecat_origBG','samecat_origBG'),
      ('181265','SD2.1_selfconditioned_origBG','selfcond_origBG'),('338427','SD2.1_selfconditioned_origBG','selfcond_origBG'),
      ('5564','SD2.1_inpainted_diffcat_origBG','diffcat_origBG')]
cols=['Ảnh đầu vào','Ground truth','LoRA-Lin (không L_pix)','Ours (+ L_pix)']
f,ax=plt.subplots(len(rows),4,figsize=(8.2,2.15*len(rows)),gridspec_kw=dict(wspace=.04,hspace=.2))
for i,(cc,b,lab) in enumerate(rows):
    img=np.array(Image.open(f'{R}img/{cc}_fake.jpg').convert('RGB')); m,fr=frac(cc); g=img.mean(2)/255.
    sa=A2[f'{cc}__{b}']; sp=PX[f'r8__{cc}__{b}']
    for j in range(4):
        a=ax[i,j]; a.set_xticks([]); a.set_yticks([])
        for sp_ in a.spines.values(): sp_.set_visible(True); sp_.set_linewidth(.4)
        if j==0: a.imshow(img)
        elif j==1: a.imshow(m,cmap='gray')
        else:
            s=sa if j==2 else sp
            a.imshow(g,cmap='gray',vmin=0,vmax=1); im=a.imshow(up(s),cmap='jet',vmin=0,vmax=1,alpha=.5)
            a.set_xlabel(f'IoU {iou(s,fr):.2f}'.replace('.',','),fontsize=9,labelpad=2)
        if i==0: a.set_title(cols[j],fontsize=10)
    ax[i,0].set_ylabel(lab,fontsize=9)
cax=f.add_axes([.915,.3,.01,.4]); cb=f.colorbar(im,cax=cax); cb.set_ticks([0,.5,1]); cb.set_ticklabels(['0','0,5','1']); cb.solids.set_alpha(1); cb.ax.tick_params(labelsize=8)
f.savefig('H1_heatmap_truoc_sau_Lpix.png',dpi=200,bbox_inches='tight'); f.savefig('H1_heatmap_truoc_sau_Lpix.pdf',bbox_inches='tight'); plt.close(f)
# ---------- H2: robustness
conds=['Ảnh gốc','Fake\nJPEG96','JPEG90','JPEG80','Blur\nσ=1','Resize\n560','Resize\n256','Resize256\n+JPEG96']
# order native fj96 j90 j80 blur r560 r256 r256j96
D={'GSD (CLIP, fine-tune toàn bộ)':[.978,.970,.956,.934,.965,.970,.870,.864],
   'CLIP-LoRA':[.990,.982,.969,.953,.972,.984,.908,.896],
   'LoRA-MIL+Aux':[.985,.986,.984,.971,.979,.989,.971,.966],
   'LoRA-Lin':[.986,.987,.987,.982,.983,.990,.974,.971],
   'Ours':[.9877,.9882,.9886,.9856,.9853,.9891,.9714,.9679]}
sty={'GSD (CLIP, fine-tune toàn bộ)':dict(color='#9aa0a6',ls='--',marker='s'),'CLIP-LoRA':dict(color='#9aa0a6',ls='-',marker='^'),
     'LoRA-MIL+Aux':dict(color='#5f6368',ls=':',marker='o'),'LoRA-Lin':dict(color='#5f6368',ls='-',marker='o'),'Ours':dict(color='#1a73e8',ls='-',marker='o',lw=2.4)}
f,a=plt.subplots(figsize=(8.6,4.0)); x=np.arange(8)
a.axvspan(5.5,7.5,color='#f1f3f4',zorder=0)
for k,v in D.items():
    a.plot(x,v,label=k,ms=5,lw=sty[k].pop('lw',1.5),**sty[k])
a.set_xticks(x,conds,fontsize=9); a.set_ylabel('AUC'); a.set_ylim(.85,1.0); a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,p: f'{v:.2f}'.replace('.',',')))
a.set_title('Độ bền trên Tiny-GenImage: mô hình DINOv3 + LoRA giảm ≤ 0,02 AUC, mô hình CLIP giảm tới 0,11',fontsize=10.5,loc='left')
a.legend(frameon=False,fontsize=8.5,loc='lower left'); a.yaxis.grid(True,color='#e8eaed'); a.set_axisbelow(True)
a.text(6.5,.995,'thu nhỏ 256',ha='center',fontsize=8.5,color='#5f6368')
f.tight_layout(); f.savefig('H2_do_ben_Tiny.png',dpi=200); f.savefig('H2_do_ben_Tiny.pdf'); plt.close(f)
# ---------- H3: score distributions + thresholds
S=json.load(open('scores.json')); V=np.array(S['V'])
panels=[('B-Free validation (trong miền)',np.r_[V[:,0],V[:,2]],np.r_[V[:,1],V[:,3]]),
        ('Tiny – ảnh gốc (ngoài miền)',*[np.array([z for l,z in S['T']['native'] if l==c]) for c in (0,1)]),
        ('Tiny – resize 256 (ngoài miền, biến đổi)',*[np.array([z for l,z in S['T']['resize_square256'] if l==c]) for c in (0,1)])]
tau=-5.40; bins=np.linspace(-16,16,65)
f,ax=plt.subplots(1,3,figsize=(11,3.3),sharey=False)
for a,(t,r,fk) in zip(ax,panels):
    a.hist(r,bins=bins,color='#9aa0a6',alpha=.8,label='Ảnh thật',density=True)
    a.hist(fk,bins=bins,color='#1a73e8',alpha=.55,label='Ảnh giả',density=True)
    a.axvline(0,color='#202124',lw=1,ls='--'); a.axvline(tau,color='#d93025',lw=1.2)
    ba0=50*((fk>0).mean()+(r<=0).mean()); baT=50*((fk>tau).mean()+(r<=tau).mean())
    a.set_title(t,fontsize=9.5,loc='left'); a.set_xlabel('Logit ảnh z'); a.set_yticks([])
    a.text(.98,.95,(f'BA@0,5 = {ba0:.1f} %\nBA@τ = {baT:.1f} %').replace('.',','),transform=a.transAxes,ha='right',va='top',fontsize=8.5)
ax[0].legend(frameon=False,fontsize=8.5,loc='upper left')
ax[0].text(0.3,ax[0].get_ylim()[1]*.55,'ngưỡng 0,5\n(z = 0)',fontsize=8,color='#202124')
ax[0].text(tau-0.3,ax[0].get_ylim()[1]*.55,'τ = −5,40\n(FPR 5 %)',fontsize=8,color='#d93025',ha='right')
f.suptitle('Ngoài miền, điểm ảnh giả dịch về phía âm còn ảnh thật giữ nguyên; ngưỡng τ chọn từ ảnh thật trên validation bù lại phần dịch chuyển',fontsize=10,x=.01,ha='left')
f.tight_layout(); f.savefig('H3_phan_bo_diem_nguong.png',dpi=200); f.savefig('H3_phan_bo_diem_nguong.pdf'); plt.close(f)
