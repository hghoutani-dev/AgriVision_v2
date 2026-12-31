"""Extrait les caracteristiques MobileNet (3 niveaux) des images d'entrainement et de test."""
from common import *
import tf_keras as k, tensorflow as tf, time
m=k.models.load_model(R+'plant_disease_model_optimized.h5',compile=False); bb=m.layers[0]
g=k.layers.GlobalAveragePooling2D()
f=k.Model(bb.input,[g(bb.output),g(bb.get_layer('conv_pw_11_relu').output),g(bb.get_layer('conv_pw_8_relu').output)])
tff=tf.function(lambda x:f(x,training=False))
rng=np.random.default_rng(7)
def aug(a):
    h,w=a.shape[:2]; s=rng.uniform(.65,1); hh,ww=int(h*s),int(w*s); y=rng.integers(0,h-hh+1);x=rng.integers(0,w-ww+1); a=a[y:y+hh,x:x+ww]
    if rng.random()<.5:a=a[:,::-1]
    a=cv2.resize(a,(224,224),interpolation=cv2.INTER_AREA).astype('float32')
    return np.clip(a*rng.uniform(.75,1.25)*rng.uniform(.93,1.07,3),0,255).astype('uint8')
rz=lambda a:cv2.resize(a,(224,224),interpolation=cv2.INTER_AREA)
out={}
def go(n,gen,N):
    t=time.time();F=[[],[],[]];Y=[];B=[]
    def fl():
        r=tff(tf.constant(np.stack(B).astype('float32')/255)); [F[i].append(r[i].numpy()) for i in range(3)]; B.clear()
    for a,y in gen:
        B.append(a);Y.append(y)
        if len(B)==32: fl()
    if B: fl()
    out[n]=np.concatenate([np.concatenate(z) for z in F],1).astype('float32'); out[n+'_y']=np.array(Y); np.savez(D+'f2_'+n+'.npz',F=out[n],Y=out[n+'_y']); print(n,len(Y),round(time.time()-t),flush=True)
def simple(l,fn,rep=1):
    for p,y in l:
        a=rd(p)
        if a is None: continue
        if max(a.shape)>900: s=900/max(a.shape); a=cv2.resize(a,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
        for _ in range(rep): yield fn(a),y
te=[(D+'pv/'+x[3],CI[x[0]]) for x in SEL if x[2]=='test']; tr=[(D+'pv/'+x[3],CI[x[0]]) for x in SEL if x[2]=='train']
go('pd_test',simple(pd_list('test'),rz),0)
go('neg_test',simple([(p,-1) for p in NEG[::2]],rz),0); go('neg_train',simple([(p,-1) for p in NEG[1::2]],aug,3),0)
go('pd_train',simple(pd_list('train'),rz),0)
go('pv_test',simple(te,rz),0)
def comps():
    s=[x for x in SEL if x[2]=='train' and x[4]]; bg=[rd(p) for p in NEG[1::2]]
    for i in rng.permutation(len(s))[:2500]:
        x=s[i]; im=rd(D+'pv/'+x[3]); g_=fill(gt(rd(D+'pv/'+x[4])))
        if g_.mean()<.05: continue
        c,_=comp(im,g_,bg[rng.integers(len(bg))],rng,224); yield c,CI[x[0]]
go('comp_train',comps(),0)
go('pd_aug',simple(pd_list('train'),aug,3),0)
go('pv_train',simple(tr[::2],rz),0)
