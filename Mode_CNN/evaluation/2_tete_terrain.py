"""Entraine la tete finale et le filtre feuille / non-feuille, puis mesure v1 et v2."""
from tete import *
o=k.models.load_model(R+'plant_disease_model_optimized.h5',compile=False)
def orig(F):  # tete v1 sur les memes features GAP finales
    x=k.Input((1024,)); y=o.layers[2](x); y=o.layers[4](y); return k.Model(x,y).predict(F[:,:1024],verbose=0)
c=np.arange(X.shape[1]); print('dims',X.shape)
def pr(a,F): m,mu,sd=a; return m.predict((F-mu)/sd,verbose=0)
Fv,Yv=d['pd_train'][0][val],d['pd_train'][1][val]
a=fit(X[keep],yf[keep],w[keep],1e-4,dr=.6)
def temp(P,Y):
    best=min(((-(lambda q:np.log(q[np.arange(len(Y)),Y]+1e-9).mean())((lambda z:z/z.sum(1,keepdims=True))(P**(1/T)))),T) for T in np.arange(.4,2.5,.05)); return best[1]
pv_=pr(a,Fv); T=temp(pv_,Yv); print('temperature',T)
for al in (0,.1,.2,.3,.5):
    f=lambda F:np.log(pr(a,F)+1e-9)*(1-al)+np.log(orig(F)+1e-9)*al
    print('melange',al,'val %.3f'%(f(Fv).argmax(1)==Yv).mean(),'pv %.3f'%(f(d['pv_test'][0]).argmax(1)==d['pv_test'][1]).mean(),flush=True)
# modele final : tout pd_train
A=fit(X,yf,w,1e-4,dr=.6); m,mu,sd=A; W,b=m.layers[-1].get_weights()
# filtre feuille / pas feuille
Fp=np.concatenate([d[n][0] for n in('pd_train','pd_aug','pv_train','comp_train')]);Fn=d['neg_train'][0]
s1=np.random.default_rng(0).permutation(len(Fp))[:6000]; XX=np.concatenate([Fp[s1],Fn]); yy=np.r_[np.ones(6000),np.zeros(len(Fn))]
G=LogisticRegression(C=.003,max_iter=500,class_weight='balanced').fit((XX-mu)/sd,yy)
sc=lambda F:G.predict_proba((F-mu)/sd)[:,1]
np.savez(R+'modeles/tete_terrain.npz',W=W.astype('f4'),b=b.astype('f4'),mu=mu.astype('f4'),sd=sd.astype('f4'),T=np.float32(T),porte_w=G.coef_[0].astype('f4'),porte_b=np.float32(G.intercept_[0]))
res={}
for n in('pd_test','pv_test'):
    F,Y=d[n]; P0=orig(F);P1=pr(A,F); z=P1**(1/T);z/=z.sum(1,keepdims=True); hs=np.array(['healthy' in x for x in CLS])
    for nm,P_ in(('v1',P0),('v2',z)):
        t=P_.argsort(1)[:,::-1]; ok=t[:,0]==Y; res[n+'_'+nm]=dict(n=len(Y),top1=float(ok.mean()),top3=float((t[:,:3]==Y[:,None]).any(1).mean()),conf=float(P_.max(1).mean()),sain_malade=float((hs[t[:,0]]==hs[Y]).mean()),rappel_malade=float((~hs[t[:,0]])[~hs[Y]].mean()),f1=float(f1_score(Y,t[:,0],average='macro',labels=np.unique(Y),zero_division=0)))
        res[n+'_'+nm]['conf60']=dict(part=float((P_.max(1)>=.6).mean()),juste=float(ok[P_.max(1)>=.6].mean()))
        np.save(f'P_{n}_{nm}.npy',P_)
    res[n+'_accepte']=float((sc(F)>.5).mean())
res['neg_accepte_v2']=float((sc(d['neg_test'][0])>.5).mean()); res['neg_n']=len(d['neg_test'][1]); res['neg_v1_conf60']=float((orig(d['neg_test'][0]).max(1)>.6).mean()); res['porte_auc_terrain']=float(roc_auc_score(np.r_[np.ones(236),np.zeros(len(d['neg_test'][1]))],np.r_[sc(d['pd_test'][0]),sc(d['neg_test'][0])]))
json.dump(res,open('res_cls.json','w'),indent=1); print(json.dumps(res,indent=1))
