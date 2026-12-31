"""Fonctions communes aux scripts d'evaluation : donnees, masques de reference, collages."""
import os,sys,json,re,glob
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import numpy as np, cv2
ICI=os.path.dirname(os.path.abspath(__file__)); R=os.path.dirname(ICI)+'/'
D=os.environ.get('AGRI_EVAL',ICI+'/donnees')+'/'   # dossier rempli par telecharger.py
sys.path.insert(0,R)
SEL=json.load(open(D+'pvsel.json')); CLS=sorted({x[0] for x in SEL}); CI={c:i for i,c in enumerate(CLS)}
PDMAP={'Apple Scab Leaf':'Apple___Apple_scab','Apple leaf':'Apple___healthy','Apple rust leaf':'Apple___Cedar_apple_rust','Bell_pepper leaf':'Pepper,_bell___healthy','Bell_pepper leaf spot':'Pepper,_bell___Bacterial_spot','Blueberry leaf':'Blueberry___healthy','Cherry leaf':'Cherry_(including_sour)___healthy','Corn Gray leaf spot':'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot','Corn leaf blight':'Corn_(maize)___Northern_Leaf_Blight','Corn rust leaf':'Corn_(maize)___Common_rust_','Peach leaf':'Peach___healthy','Potato leaf early blight':'Potato___Early_blight','Potato leaf late blight':'Potato___Late_blight','Raspberry leaf':'Raspberry___healthy','Soyabean leaf':'Soybean___healthy','Squash Powdery mildew leaf':'Squash___Powdery_mildew','Strawberry leaf':'Strawberry___healthy','Tomato Early blight leaf':'Tomato___Early_blight','Tomato Septoria leaf spot':'Tomato___Septoria_leaf_spot','Tomato leaf':'Tomato___healthy','Tomato leaf bacterial spot':'Tomato___Bacterial_spot','Tomato leaf late blight':'Tomato___Late_blight','Tomato leaf mosaic virus':'Tomato___Tomato_mosaic_virus','Tomato leaf yellow virus':'Tomato___Tomato_Yellow_Leaf_Curl_Virus','Tomato mold leaf':'Tomato___Leaf_Mold','Tomato two spotted spider mites leaf':'Tomato___Spider_mites Two-spotted_spider_mite','grape leaf':'Grape___healthy','grape leaf black rot':'Grape___Black_rot'}
def rd(p):
    a=cv2.imread(p,cv2.IMREAD_COLOR); return None if a is None else a[:,:,::-1].copy()
def pd_list(sp): return [(p,CI[PDMAP[p.split('/')[-2]]]) for p in sorted(glob.glob(D+f'pd/{sp}/*/*')) if p.split('/')[-2] in PDMAP]
NEG=[p for p in sorted(glob.glob(D+'neg/*')) if not re.match(r'n(0771|0772|11|12|13133)',os.path.basename(p))]
def gt(seg):  # masque de reference depuis l'image "segmented" (fond noir)
    m=(seg.max(2)>12).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); o=np.zeros_like(m)
    if c:
        big=max(map(cv2.contourArea,c))
        cv2.drawContours(o,[x for x in c if cv2.contourArea(x)>max(60,.03*big)],-1,1,-1)
    return o
def old_sev():
    from PIL import Image
    src=open(ICI+'/app_v1.py',encoding='utf-8').read(); s=src[src.index('SENSITIVITY_PRESETS'):]; s=s[:s.index('\n}')+2]
    f=src[src.index('def compute_robust_severity'):src.index('def predict_image')]
    ns={'np':np,'cv2':cv2}; exec(s+'\n'+f,ns); g=ns['compute_robust_severity']
    return lambda a,h=False: g(Image.fromarray(a),h)
def fill(m):
    c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); o=np.zeros_like(m); cv2.drawContours(o,c,-1,1,-1); return o
def comp(img,m,bg,rng,S=256,lo=.45,hi=1.0):
    """colle la feuille (masque m) sur un fond reel, echelle/rotation aleatoires"""
    s=rng.uniform(lo,hi)*S/256; an=rng.uniform(-40,40); M=cv2.getRotationMatrix2D((128,128),an,s)
    M[0,2]+=S/2-128+rng.uniform(-.12,.12)*S; M[1,2]+=S/2-128+rng.uniform(-.12,.12)*S
    er=cv2.erode(m,np.ones((3,3),np.uint8))
    A=cv2.warpAffine((er*255),M,(S,S),flags=cv2.INTER_LINEAR); I=cv2.warpAffine(img,M,(S,S),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    h,w=bg.shape[:2]; k=int(min(h,w)*rng.uniform(.6,1)); y=rng.integers(0,h-k+1); x=rng.integers(0,w-k+1)
    B=cv2.resize(bg[y:y+k,x:x+k],(S,S),interpolation=cv2.INTER_AREA)
    a=(cv2.GaussianBlur(A,(3,3),0)/255.)[...,None]
    return (I*a+B*(1-a)).astype(np.uint8),(A>127).astype(np.uint8)
def iou(a,b): a=a>0;b=b>0; u=(a|b).sum(); return (a&b).sum()/u if u else 1.
