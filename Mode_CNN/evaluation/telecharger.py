"""Telecharge les images d'evaluation (environ 1,3 Go) depuis GitHub.

    python telecharger.py [dossier]      (par defaut : evaluation/donnees)

Sources : spMohanty/PlantVillage-Dataset, pratikkayal/PlantDoc-Dataset,
EliSchwartz/imagenet-sample-images. git doit etre installe.
"""
import os,sys
ICI=os.path.dirname(os.path.abspath(__file__)); D=sys.argv[1] if len(sys.argv)>1 else os.path.join(ICI,'donnees')
os.makedirs(D,exist_ok=True); os.chdir(D)
import subprocess
for n,u in (('pv','spMohanty/PlantVillage-Dataset'),('pd','pratikkayal/PlantDoc-Dataset'),('neg','EliSchwartz/imagenet-sample-images')):
    if not os.path.exists(n): subprocess.run(['git','clone','--depth','1','--filter=blob:none','--no-checkout','https://github.com/'+u,n],check=True)
import os,sys,urllib.parse,requests,subprocess
from concurrent.futures import ThreadPoolExecutor
S=requests.Session(); S.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=32,max_retries=3))
def g(a):
    u,o=a
    if os.path.exists(o) and os.path.getsize(o)>0: return 1
    os.makedirs(os.path.dirname(o),exist_ok=True)
    try:
        r=S.get(u,timeout=30)
        if r.status_code!=200: return 0
        open(o,'wb').write(r.content); return 1
    except Exception: return 0
q=urllib.parse.quote
g(('https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/leaf-map.json','pv/leaf-map.json'))
import json,random,collections
ls=[p for p in subprocess.run(['git','-C','pv','ls-tree','-r','-z','--name-only','HEAD'],capture_output=True).stdout.decode().split('\0') if p]
col=collections.defaultdict(dict); seg=collections.defaultdict(dict)
for f in ls:
    p=f.split('/')
    if len(p)==4 and p[1] in('color','segmented'):
        s=os.path.splitext(p[3])[0].replace('_final_masked','')
        (col if p[1]=='color' else seg)[p[2]][s]=f
lm=json.load(open('pv/leaf-map.json'))
# leaf id for each color image
def lid(c,s):
    k=s.split('___')[-1].lower().strip()
    for kk in (k,k.replace(' copy','')):
        for v in lm.get(kk,[]):
            if v.startswith(c+':::'): return v
    return None
fetch=g; n=m=0; groups=collections.defaultdict(list)
for c in col:
    for s in col[c]:
        n+=1; l=lid(c,s)
        if l: m+=1
        groups[(c,l or 'solo_'+s)].append(s)
print('images',n,'mapped',m,'leaves',len(groups))
cnt=[len(g) for g in groups.values()]
# expected share of random-test images having >=1 sibling photo in a random 70% train
import statistics; print('tailles groupes',collections.Counter(min(k,12) for k in cnt).most_common(12), max(cnt))
e=sum(k*(1-.3**(k-1)) for k in cnt)/n
print('attendu: part des images test dont la feuille est aussi en train: %.3f'%e, 'multi',sum(k for k in cnt if k>1)/n)
random.seed(1); sel=[]
for c in sorted(col):
    gs=[(k,g) for k,g in groups.items() if k[0]==c]; random.shuffle(gs)
    tot=sum(len(g) for _,g in gs); target=min(300,tot); got=0; tr=0
    for k,g in gs:
        if got>=target: break
        sp='test' if got<target*.25 else 'train'
        for s in g[:6]:
            sel.append((c,s,sp,col[c][s],seg[c].get(s))); got+=1
json.dump(sel,open('pvsel.json','w'))
base='https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/'
J=[(base+q(p),'pv/'+p) for x in sel for p in x[3:] if p]
neg=[p for p in subprocess.run(['git','-C','neg','ls-tree','-r','-z','--name-only','HEAD'],capture_output=True).stdout.decode().split('\0') if p.lower().endswith(('jpeg','jpg'))]
J+=[('https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/'+q(p),'neg/'+p) for p in neg]
with ThreadPoolExecutor(32) as e: r=list(e.map(fetch,J))
print(len(J),sum(r),collections.Counter(x[2] for x in sel))

J=[('https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/master/'+q(p),'pd/'+p) for p in subprocess.run(['git','-C','pd','ls-tree','-r','-z','--name-only','HEAD'],capture_output=True).stdout.decode().split('\0') if '/' in p]
with ThreadPoolExecutor(24) as e: r=list(e.map(fetch,J))
print('PlantDoc',len(J),sum(r))
