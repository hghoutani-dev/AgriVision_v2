"""Toutes les mesures du rapport (hors classification)."""
from lestest import *
from agrivision.moteur import Moteur
import time
M=Moteur(); O=old_sev(); rng=np.random.default_rng(11); res={}
# 1. masque de feuille (feuilles test, fonds test)
T=[x for x in SEL if x[2]=='test' and x[4]]; T=[T[i] for i in rng.permutation(len(T))[:400]]; BGt=NEG[::2]
A={k:[] for k in('Seuils fixes','GrabCut','U-Net')};Bx={k:[] for k in A}; ex=[]
for i,x in enumerate(T):
    im=rd(D+'pv/'+x[3]); g=fill(gt(rd(D+'pv/'+x[4])))
    if not .08<g.mean()<.95: continue
    c,gc=comp(im,g,rd(BGt[i%len(BGt)]),rng); row=[c,gc*255]
    for k in A: a=M.masque_feuille(im,k);b=M.masque_feuille(c,k);A[k].append(iou(a,g));Bx[k].append(iou(b,gc));row.append(b*255)
    if len(ex)<8: ex.append(row)
di=lambda v:float(np.mean([2*t/(1+t) for t in v]))
res['feuille']={k:dict(labo_iou=float(np.mean(A[k])),labo_dice=di(A[k]),cplx_iou=float(np.mean(Bx[k])),cplx_dice=di(Bx[k])) for k in A}; res['feuille_n']=len(A['GrabCut']); print(json.dumps(res,indent=1),flush=True)
cv2.imwrite('ex_feuille.png',np.hstack([np.vstack([z if z.ndim==3 else np.dstack([z]*3) for z in r]) for r in ex])[:,:,::-1])
# 2. lesions
te=build('test',150,5); res['les_n']=[len(t) for t in te]
res['lesions']={'v1':ev(fold,te),**{'v2 '+s:ev(fnew(None,s),te) for s in V.SENSIBILITES}}; print(json.dumps(res['lesions'],indent=1),flush=True)
# ablation
B0=dict(V.SENSIBILITES['Normale']); res['ablation']={}
for n,ch in {'complet':{},'sans contraste local':{'k_loc':-9},'sans filtre des reflets':{'reflet':1e9},'sans chlorose':{'k_b':1e9}}.items(): res['ablation'][n]=ev(fnew({**B0,**ch}),te)
print({k:(round(np.mean([v[f'dice_{s}'] for s in(.5,2,4,10)]),3),round(v['fausses_alertes'],3),round(v['auc'],3)) for k,v in res['ablation'].items()},flush=True)
# 3. chaine complete : une feuille malade debutante est-elle signalee ?
hs=lambda p:'healthy' in M.classes[int(p.argmax())]
def v1(im): return not hs(M.classer(im,'Laboratoire')[0])
def v2(im,mode):
    r=M.analyser(im,mode); return r.alerte, r.statut
R3={}
for nm,l in (('sain',[(a,None) for a,_,_ in te[0]]),('malade_reel',[(a,None) for a,_,_ in te[1]]),*[(f'tache_{s}',[(a,None) for a,g,t,z,c in te[2] if z==s]) for s in(.5,2,4,10)]):
    R3[nm]=dict(v1=float(np.mean([v1(a) for a,_ in l])),v2T=float(np.mean([v2(a,'Terrain')[0] for a,_ in l])),v2L=float(np.mean([v2(a,'Laboratoire')[0] for a,_ in l])),n=len(l)); print(nm,R3[nm],flush=True)
res['chaine']=R3
# terrain PlantDoc : sain/malade
ys=[(rd(p),'healthy' in CLS[c]) for p,c in pd_list('test')]
res['terrain_alerte']={('sain' if h else 'malade'):float(np.mean([M.analyser(a).alerte for a,k in ys if k==h])) for h in(True,False)}; print(res['terrain_alerte'])
# 4. flou
q0=[V.controler_qualite(a,g).ok for a,g,_ in te[0]+te[1]]; res['nettete']={'nettes_acceptees':float(np.mean(q0)),**{f'flou_{s}':float(np.mean([V.controler_qualite(cv2.GaussianBlur(a,(0,0),s),g).ok for a,g,_ in te[0]+te[1]])) for s in(1,2,3,4)}}; print(res['nettete'])
# 5. temps
im=cv2.resize(rd(R+'image_test.JPG'),(640,480)); M.analyser(im); t={}
for k,f in dict(classer=lambda:M.classer(im),masque=lambda:M.masque_feuille(im),lesions=lambda:V.analyser_lesions(im,mk),total=lambda:M.analyser(im)).items():
    mk=M.masque_feuille(im); t0=time.perf_counter(); [f() for _ in range(30)]; t[k]=(time.perf_counter()-t0)/30*1000
res['ms']=t; print(t)
json.dump(res,open('res_final.json','w'),indent=1)
