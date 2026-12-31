"""Mesures des lesions : Dice, rappel, fausses alertes, AUC."""
import sys; from lesgen import *; 
from agrivision import vision as V
import itertools
from sklearn.metrics import roc_auc_score
def build(sp,n,seed):
    rng=np.random.default_rng(seed); He=[];Di=[]
    H=[x for x in SEL if x[2]==sp and x[4] and 'healthy' in x[0]]; Q=[x for x in SEL if x[2]==sp and x[4] and 'healthy' not in x[0] and not any(k in x[0] for k in('Haunglong','mosaic','Curl'))]
    for l,o in((H,He),(Q,Di)):
        for i in rng.permutation(len(l)):
            x=l[i]; im=rd(D+'pv/'+x[3]); g=fill(gt(rd(D+'pv/'+x[4])))
            if .1<g.mean()<.95: o.append((im,g,x[0]))
            if len(o)>=n: break
    Sy=[]
    for im,g,c in He:
        for s in (.5,2,4,10): a,t=tache(im,g,s,rng); Sy.append((a,g,t,s,c))
    return He,Di,Sy
def dice(a,b): a=a>0;b=b>0; return 2*(a&b).sum()/max(1,a.sum()+b.sum())
def ev(f,data):
    He,Di,Sy=data; sh=np.array([f(im,g,c)[0] for im,g,c in He]); sd=np.array([f(im,g,c)[0] for im,g,c in Di]); r=[]
    for a,g,t,s,c in Sy:
        v,m=f(a,g,c); r.append((s,dice(m,t),((m>0)&(t>0)).sum()>.2*t.sum(),abs(v-100*t.sum()/g.sum())))
    r=np.array(r,float); return dict(fausses_alertes=float((sh>0).mean()),sev_sain=float(sh.mean()),auc=float(roc_auc_score([0]*len(sh)+[1]*len(sd),np.r_[sh,sd])),detect_reel=float((sd>0).mean()),
      **{f'dice_{s}':float(r[r[:,0]==s,1].mean()) for s in(.5,2,4,10)},**{f'rappel_{s}':float(r[r[:,0]==s,2].mean()) for s in(.5,2,4,10)},err=float(r[:,3].mean()))
o=old_sev()
def fold(im,g,c): r=o(im); return r[0],r[4]
def fnew(par=None,sen='Normale'):
    def f(im,g,c):
        r=V.analyser_lesions(im,g,sen,par); return r.severite,r.masque
    return f
P=lambda d:' '.join(f'{k}={v:.3f}' for k,v in d.items())
if __name__=='__main__':
    tr=build('train',160,1); print('OLD',P(ev(fold,tr)),flush=True)
    for s in V.SENSIBILITES: print(s,P(ev(fnew(None,s),tr)),flush=True)
    a,g,t,s,c=tr[2][5]
    T=[]
    for i in range(0,48,4):
        a,g,t,s,c=tr[2][i+(i//4)%4]; r=V.analyser_lesions(a,g); T.append(np.vstack([a,np.dstack([t*255]*3),np.dstack([fold(a,g,c)[1]]*3),V.dessiner(a,r)]))
    U=[]
    for im,g,c in tr[1][:12]:
        r=V.analyser_lesions(im,g); U.append(np.vstack([im,np.dstack([fold(im,g,c)[1]]*3),V.dessiner(im,r)]))
    cv2.imwrite('les.png',cv2.resize(np.vstack([np.hstack(T),np.hstack(U)])[:,:,::-1],None,fx=.55,fy=.55,interpolation=cv2.INTER_AREA))
