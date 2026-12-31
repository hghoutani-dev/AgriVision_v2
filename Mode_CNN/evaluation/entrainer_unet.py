"""Entraine le U-Net de segmentation de feuille sur des collages (feuille + fond reel)."""
from common import *
import tf_keras as k, tensorflow as tf, time
L=k.layers; tf.random.set_seed(0); rng=np.random.default_rng(3); S=128
tr=[x for x in SEL if x[2]=='train' and x[4]]; tr=[tr[i] for i in rng.permutation(len(tr))[:3600]]
bg=[cv2.resize(rd(p),(256,256),interpolation=cv2.INTER_AREA) for p in NEG[1::2]]
fo=[]
for p,_ in [pd_list('train')[i] for i in rng.permutation(len(pd_list('train')))[:300]]:
    a=rd(p)
    if a is not None: fo.append(cv2.GaussianBlur(cv2.resize(a,(256,256),interpolation=cv2.INTER_AREA),(0,0),rng.uniform(2,6)))
X=[];Y=[]
def jit(a): return np.clip(a.astype('float32')*rng.uniform(.6,1.3)*rng.uniform(.9,1.1,3)+rng.normal(0,3),0,255).astype('uint8')
def add(a,m):
    if rng.random()<.5: a,m=a[:,::-1],m[:,::-1]
    X.append(jit(cv2.resize(a,(S,S),interpolation=cv2.INTER_AREA))); Y.append(cv2.resize(m,(S,S),interpolation=cv2.INTER_AREA) if m.any() else np.zeros((S,S),np.uint8))
for x in tr:
    im=rd(D+'pv/'+x[3]); g=fill(gt(rd(D+'pv/'+x[4])))
    if not .08<g.mean()<.95: continue
    if rng.random()<.5: add(im,g*255)
    for j in range(2):
        b=fo[rng.integers(len(fo))] if rng.random()<.4 else bg[rng.integers(len(bg))]
        c,m=comp(im,g,b,rng,192,.4,1.05); add(c,m*255)
for b in bg: add(b,np.zeros((256,256),np.uint8))
X=np.stack(X);Y=np.stack(Y)[...,None]; print(X.shape,flush=True)
def cb(x,f): 
    for _ in range(2): x=L.Conv2D(f,3,padding='same',use_bias=False)(x);x=L.BatchNormalization()(x);x=L.ReLU()(x)
    return x
i=L.Input((S,S,3)); x=L.Rescaling(1/127.5,-1)(i); x0=L.Conv2D(12,3,padding='same',activation='relu')(x); x=L.Conv2D(16,3,strides=2,padding='same',activation='relu')(x0); sk=[]
for f in (16,32,64): x=cb(x,f); sk.append(x); x=L.MaxPool2D()(x)
x=cb(x,96)
for f,s in zip((64,32,16),sk[::-1]): x=L.UpSampling2D(interpolation='bilinear')(x); x=L.Concatenate()([x,s]); x=cb(x,f)
x=L.UpSampling2D(interpolation='bilinear')(x); x=L.Concatenate()([x,x0]); x=L.Conv2D(12,3,padding='same',activation='relu')(x)
o=L.Conv2D(1,1,activation='sigmoid')(x); m=k.Model(i,o); print(m.count_params())
def loss(t,p): 
    t=tf.cast(t,tf.float32); inter=tf.reduce_sum(t*p,(1,2,3)); d=1-(2*inter+20)/(tf.reduce_sum(t,(1,2,3))+tf.reduce_sum(p,(1,2,3))+20)
    return tf.reduce_mean(k.losses.binary_crossentropy(t,p))+tf.reduce_mean(d)
E_=int(os.environ.get('EP','9')); B=32; st=len(X)//B
m.compile(k.optimizers.Adam(k.optimizers.schedules.CosineDecay(2e-3,E_*st)),loss)
ds=tf.data.Dataset.from_tensor_slices((X,Y)).shuffle(4000).batch(B,drop_remainder=True).map(lambda a,b:(tf.cast(a,tf.float32),tf.cast(b,tf.float32)/255)).prefetch(2)
for a,b in ds.take(2): m.train_on_batch(a,b)
T=time.time()
for a,b in ds.take(5): m.train_on_batch(a,b)
print('s/etape',(time.time()-T)/5,st,flush=True)
class C(k.callbacks.Callback):
    def on_epoch_end(s,e,l=None): print(e,l,round(time.time()-T),flush=True); s.model.save(R+'modeles/unet_feuille.h5',include_optimizer=False)
T=time.time(); m.fit(ds,epochs=E_,verbose=0,callbacks=[C()])
