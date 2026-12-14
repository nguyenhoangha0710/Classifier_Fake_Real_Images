import numpy as np
rng=np.random.default_rng(0); c,n,r=3,64,2
W=rng.normal(size=(c*n,n)); Wc=W.reshape(c,n,n)
U,S,Vh=np.linalg.svd(Wc); U0,S0,V0=U[...,-r:],S[...,-r:],np.swapaxes(Vh[...,-r:,:],-1,-2)
Um,Vm=U[...,:-r],np.swapaxes(Vh[...,:-r,:],-1,-2); Wmain=Wc-np.einsum('cor,cr,cir->coi',U0,S0,V0)
# perturbed trainable params
Ut=U0+0.05*rng.normal(size=U0.shape); St=S0+0.3*rng.normal(size=S0.shape); Vt=V0+0.05*rng.normal(size=V0.shape)
# forward check
x=rng.normal(size=(5,n))
Uc=np.concatenate([Ut,U0],-1); Sc=np.concatenate([St,-S0],-1); Vc=np.concatenate([Vt,V0],-1)
h=np.einsum('bi,cir->bcr',x,Vc)*Sc; d=np.einsum('bcr,cor->bco',h,Uc).reshape(5,-1)
What=Wmain+np.einsum('cor,cr,cir->coi',Ut,St,Vt)
print('forward max err', np.abs(x@W.T+d - x@What.reshape(c*n,n).T).max())
# orth brute force
def orth_bf(Am,A):
    H=np.concatenate([Am,A],-1); G=np.swapaxes(H,-1,-2)@H; return ((G-np.eye(H.shape[-1]))**2).sum()
def orth_fast(A,A0):
    g=np.swapaxes(A,-1,-2)@A; cross=(A**2).sum((-1,-2))-((np.swapaxes(A0,-1,-2)@A)**2).sum((-1,-2))
    return (((g-np.eye(A.shape[-1]))**2).sum((-1,-2))+2*cross).sum()
print('orth bf', orth_bf(Um,Ut)+orth_bf(Vm,Vt), 'fast', orth_fast(Ut,U0)+orth_fast(Vt,V0))
# ksv
ksv_bf=sum(abs((What[k]**2).sum()-(Wc[k]**2).sum()) for k in range(c))
gram=lambda A,B: np.swapaxes(A,-1,-2)@B
uWv=np.einsum('cor,coi,cir->cr',Ut,Wc,Vt)
dw=np.einsum('ci,cij,cj->c',St,gram(Ut,Ut)*gram(Vt,Vt),St); d0=(S0**2).sum(-1)
d0dw=np.einsum('ci,cij,cj->c',S0,gram(U0,Ut)*gram(V0,Vt),St); inner=(St*uWv).sum(-1)-d0dw
print('ksv bf', ksv_bf, 'fast', np.abs(-d0+2*inner+dw).sum())
# init zero
uWv0=np.einsum('cor,coi,cir->cr',U0,Wc,V0); print('init ksv', np.abs(-d0+2*((S0*uWv0).sum(-1)-np.einsum('ci,cij,cj->c',S0,gram(U0,U0)*gram(V0,V0),S0))+np.einsum('ci,cij,cj->c',S0,gram(U0,U0)*gram(V0,V0),S0)).sum(), 'init orth', orth_fast(U0,U0)+orth_fast(V0,V0))
