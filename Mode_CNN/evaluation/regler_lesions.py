"""Recherche des seuils sur les images d'entrainement."""
from lestest import *
tr=build('train',90,1); B=V.SENSIBILITES['Normale']; R_=[]
for ka,kl,kb,rf,am in itertools.product((.5,.6,.75),(.25,.35,.45),(18,24,32),(12,20),(.0006,)):
    d=ev(fnew(dict(k_a=ka,k_loc=kl,k_b=kb,reflet=rf,aire_min=am)),tr); dm=np.mean([d[f'dice_{s}'] for s in(.5,2,4,10)]); R_.append((dm+.35*d['auc']-.15*d['fausses_alertes'],ka,kl,kb,rf,d))
R_.sort(key=lambda t:-t[0])
for r in R_[:6]+R_[-1:]: print(r[:5],P(r[5]))
