"""Taches artificielles de surface connue sur feuilles saines reelles."""
from common import *
def tache(img,m,sev,rng):
    """Dessine des taches artificielles jusqu'a couvrir `sev` % de la feuille. Retourne image, masque exact."""
    h,w=m.shape; aire=m.sum(); inner=cv2.erode(m,np.ones((9,9),np.uint8)); gt_=np.zeros((h,w),np.uint8); out=img.astype(np.float32)
    ys,xs=np.nonzero(inner); cible=sev/100*aire; n=int(rng.integers(1,5)) if sev<2 else int(rng.integers(4,14)); r0=np.sqrt(cible/n/np.pi)
    kind=rng.integers(3); base=np.array([[120,82,48],[70,55,42],[176,160,62]][kind],float)+rng.normal(0,10,3)
    lum=img[m>0].mean()/105.; t=0
    while gt_.sum()<cible*.93 and t<80:
        t+=1; j=rng.integers(len(ys)); cy,cx=ys[j],xs[j]; r=max(1.6,r0*rng.uniform(.7,1.3))
        if gt_.sum()+3.14*r*r>cible*1.25: r=max(1.6,np.sqrt(max(cible-gt_.sum(),8)/3.14))
        th=np.linspace(0,2*np.pi,24,endpoint=False); rr=r*(1+.18*np.sin(th*rng.integers(2,5)+rng.uniform(0,6))+rng.normal(0,.05,24))
        P=np.stack([cx+rr*np.cos(th),cy+rr*np.sin(th)*rng.uniform(.7,1)],1)
        s=np.zeros((h,w),np.uint8); cv2.fillPoly(s,[np.round(P*16).astype(np.int32)],255,cv2.LINE_AA,4); s[m==0]=0
        a=cv2.GaussianBlur(s,(0,0),.7).astype(np.float32)[...,None]/255*rng.uniform(.75,.95)
        tex=base*lum+rng.normal(0,7,(h,w,1)); out=out*(1-a)+(tex*.8+out*.2)*a; gt_|=(s>127).astype(np.uint8)
    return np.clip(out,0,255).astype(np.uint8),gt_
