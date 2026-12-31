"""Entrainement de la tete Terrain (softmax lineaire sur les caracteristiques)."""
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,f1_score
g=lambda n:(lambda z:(z['F'],z['Y']))(np.load(D+f'f2_{n}.npz'))
d={n:g(n) for n in('pd_test','neg_test','neg_train','pd_train','pd_aug','pv_test','pv_train','comp_train')}
Xf=[d['pd_train'][0],d['pd_aug'][0],d['pv_train'][0],d['comp_train'][0]]; yf=np.concatenate([d[n][1] for n in('pd_train','pd_aug','pv_train','comp_train')]); X=np.concatenate(Xf)
w=np.r_[np.ones(len(d['pd_train'][1])),np.ones(len(d['pd_aug'][1]))*.6,np.ones(len(d['pv_train'][1]))*.4,np.ones(len(d['comp_train'][1]))*.4]
import tf_keras as k, tensorflow as tf
def fit(Xs,ys,ws,reg,seed=0,ep=30,dr=.5):
    tf.random.set_seed(seed); mu,sd=Xs.mean(0),Xs.std(0)+1e-3
    i=k.Input((Xs.shape[1],)); x=k.layers.Dropout(dr)(i); o=k.layers.Dense(38,activation='softmax',kernel_regularizer=k.regularizers.l2(reg))(x); m=k.Model(i,o)
    n=len(Xs)//128; m.compile(k.optimizers.Adam(k.optimizers.schedules.CosineDecay(1e-3,ep*n)),k.losses.CategoricalCrossentropy(label_smoothing=.05)); m.fit((Xs-mu)/sd,np.eye(38)[ys],sample_weight=ws,batch_size=128,epochs=ep,verbose=0); return m,mu,sd
# validation interne: 20% de pd_train (l'augmentation suit l'image d'origine)
n=len(d['pd_train'][1]); r=np.random.default_rng(0).permutation(n); val=np.zeros(n,bool); val[r[:n//5]]=1; keep=np.r_[~val,np.repeat(~val,3),np.ones(len(X)-4*n,bool)]
acc=lambda m,mu,sd,F,Y,c:(m.predict((F[:,c]-mu)/sd,verbose=0).argmax(1)==Y).mean()
if __name__=='__main__':
    for nm,c in dict(final=np.arange(1024),f11=np.arange(X.shape[1]-512) if X.shape[1]>1536 else np.arange(X.shape[1]),tout=np.arange(X.shape[1])).items():
        for reg in(1e-5,1e-4):
            for dr in (.3,.6):
                a=fit(X[keep][:,c],yf[keep],w[keep],reg,dr=dr); print(nm,reg,dr,'val terrain %.3f'%acc(*a,d['pd_train'][0][val],d['pd_train'][1][val],c),'pv_test %.3f'%acc(*a,*d['pv_test'],c),flush=True)
