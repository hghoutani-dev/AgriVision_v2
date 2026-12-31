"""Mesure avec les masques U-Net et ecriture de resultats/metriques.json."""
from lestest import *
from agrivision.moteur import Moteur
M=Moteur(); te=build('test',150,5)
def f(im,g,c): r=V.analyser_lesions(im,M.masque_feuille(im)); return r.severite,r.masque
e=ev(f,te); r=json.load(open('res_final.json')); r['lesions']['v2 Normale (masque U-Net)']=e; json.dump(r,open('res_final.json','w'),indent=1); print(P(e))
C=json.load(open('res_cls.json')); print(P({k:v for k,v in r['ablation']['sans filtre des reflets'].items()}))
q=lambda v:f'{100*v:.1f} %'.replace('.',','); d=lambda v:f'{v:.2f}'.replace('.',','); F=r['feuille']; L=r['lesions']; H=r['chaine']; mo=lambda x:np.mean([x[f'dice_{s}'] for s in(.5,2,4,10)])
T=[('Classification, photos de terrain (PlantDoc, 236 images)',q(C['pd_test_v1']['top1']),q(C['pd_test_v2']['top1'])),('Classification, laboratoire (PlantVillage, 2 860 images)',q(C['pv_test_v1']['top1']),q(C['pv_test_v2']['top1'])+' (mode Laboratoire : '+q(C['pv_test_v1']['top1'])+')'),
('Images sans feuille acceptées (490 images)','100 %',q(C['neg_accepte_v2'])),('Masque de feuille, fond complexe (IoU)',d(F['Seuils fixes']['cplx_iou']),d(F['U-Net']['cplx_iou'])),('Masque de feuille, fond uni (IoU)',d(F['Seuils fixes']['labo_iou']),d(F['U-Net']['labo_iou'])),('Segmentation des taches ajoutées (Dice moyen)',d(mo(L['v1'])),d(mo(e))),
('Feuilles à taches de 0,5 % signalées',q(H['tache_0.5']['v1']),q(H['tache_0.5']['v2T'])),('Fausses alertes sur feuilles saines',q(H['sain']['v1']),q(H['sain']['v2T']))]
out=dict(tableau=[{'Mesure':a,'Méthode de base':b,'Méthode proposée':c} for a,b,c in T],classification=C,vision=r)
json.dump(out,open(R+'resultats/metriques.json','w'),indent=1,ensure_ascii=False)
for t in T: print(t)
