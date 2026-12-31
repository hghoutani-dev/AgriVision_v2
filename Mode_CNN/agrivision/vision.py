"""Vision par ordinateur classique : qualité d'image, masque de feuille, lésions.

Toutes les fonctions prennent des images RGB uint8 (H, W, 3) et ne dépendent
que de NumPy et d'OpenCV, pour pouvoir être testées sans TensorFlow.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

TAILLE_ANALYSE = 512  # plus grand côté utilisé pour l'analyse des lésions

# k_a     : écart de couleur au tissu sain de LA MÊME feuille (0 = vert sain, 1 = plus de vert)
# k_loc   : contraste minimal avec le voisinage ; k_b : jaunissement (unités b* OpenCV)
# aire_min: taille minimale d'une lésion, en fraction de la surface foliaire
# Valeurs réglées sur des feuilles d'entraînement (evaluation/evaluer_lesions.py).
SENSIBILITES = {
    "Faible": {"k_a": 0.62, "k_loc": 0.30, "k_b": 22.0, "reflet": 20.0, "aire_min": 0.0010,
               "desc": "Ne garde que les lésions franches (moins de fausses alertes)."},
    "Normale": {"k_a": 0.50, "k_loc": 0.25, "k_b": 18.0, "reflet": 20.0, "aire_min": 0.0006,
                "desc": "Compromis entre petites taches et fausses alertes."},
    "Élevée": {"k_a": 0.42, "k_loc": 0.18, "k_b": 16.0, "reflet": 20.0, "aire_min": 0.0004,
               "desc": "Cherche les toutes premières taches (plus de fausses alertes)."},
}


# ------------------------------------------------------------------ outils
def redimensionner(img: np.ndarray, cote: int) -> np.ndarray:
    """Réduit l'image pour que son plus grand côté fasse au plus `cote` px."""
    h, w = img.shape[:2]
    s = cote / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def _ellipse(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def remplir(masque: np.ndarray) -> np.ndarray:
    """Bouche les trous internes d'un masque binaire (0/1)."""
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    plein = np.zeros_like(masque)
    cv2.drawContours(plein, contours, -1, 1, -1)
    return plein


# ------------------------------------------------------ 1. qualité d'image
@dataclass
class Qualite:
    nettete: float
    luminosite: float
    ok: bool
    message: str


def controler_qualite(img: np.ndarray, masque: np.ndarray | None = None,
                      seuil_nettete: float = 60.0) -> Qualite:
    """Netteté (variance du Laplacien) et exposition, sur la feuille si connue."""
    petit = redimensionner(img, 256)
    gris = cv2.cvtColor(petit, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gris, cv2.CV_32F)
    zone = np.ones(gris.shape, bool)
    if masque is not None and masque.any():
        m = cv2.resize(masque, gris.shape[::-1], interpolation=cv2.INTER_NEAREST)
        m = cv2.erode(m, _ellipse(5)) > 0
        if m.sum() > 200:
            zone = m
    nettete = float(lap[zone].var())
    lum = float(gris[zone].mean())
    if lum < 35:
        return Qualite(nettete, lum, False, "Image trop sombre : ajoutez de la lumière.")
    if lum > 225:
        return Qualite(nettete, lum, False, "Image surexposée : évitez le soleil direct.")
    if nettete < seuil_nettete:
        return Qualite(nettete, lum, False, "Image floue : stabilisez la caméra et refaites la mise au point.")
    return Qualite(nettete, lum, True, "Qualité suffisante.")


# --------------------------------------------------- 2. masque de la feuille
def masque_seuils(img: np.ndarray) -> np.ndarray:
    """Méthode de base (ExG + Lab + HSV), conservée comme référence."""
    f = img.astype(np.float32)
    exg = 2 * f[..., 1] - f[..., 0] - f[..., 2]
    A = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 1]
    H, S, V = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
    m = (((exg > 0) | (A < 124) | ((S > 35) & (H >= 15) & (H <= 90))) & (V > 15) & (V < 250)).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    mini = 0.02 * m.size
    cv2.drawContours(out, [c for c in contours if cv2.contourArea(c) > mini], -1, 1, -1)
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, _ellipse(11))


def masque_grabcut(img: np.ndarray, iterations: int = 3) -> np.ndarray:
    """GrabCut initialisé par la végétation proche du centre de l'image."""
    petit = redimensionner(img, 256)
    h, w = petit.shape[:2]
    A = cv2.cvtColor(petit, cv2.COLOR_RGB2LAB)[..., 1]
    yy, xx = np.mgrid[:h, :w]
    centre = ((xx - w / 2) / (0.42 * w)) ** 2 + ((yy - h / 2) / (0.42 * h)) ** 2 < 1
    coeur = ((xx - w / 2) / (0.12 * w)) ** 2 + ((yy - h / 2) / (0.12 * h)) ** 2 < 1
    g = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    g[centre] = cv2.GC_PR_FGD
    g[centre & (A < 122)] = cv2.GC_PR_FGD
    g[coeur] = cv2.GC_FGD
    b = 3
    g[:b], g[-b:], g[:, :b], g[:, -b:] = (cv2.GC_BGD,) * 4
    cv2.setRNGSeed(0)
    cv2.grabCut(petit[..., ::-1].copy(), g, None, np.zeros((1, 65)), np.zeros((1, 65)), iterations, cv2.GC_INIT_WITH_MASK)
    m = np.isin(g, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    m = nettoyer_masque(m)
    return cv2.resize(m, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)


def nettoyer_masque(m: np.ndarray, aire_min: float = 0.02) -> np.ndarray:
    """Garde la plus grande région et bouche ses trous."""
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _ellipse(3))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.zeros_like(m)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < aire_min * m.size:
        return np.zeros_like(m)
    return remplir((lab == i).astype(np.uint8))


def boite(masque: np.ndarray, marge: float = 0.08) -> tuple[int, int, int, int] | None:
    """Rectangle (x0, y0, x1, y1) autour du masque, avec une marge."""
    if not masque.any():
        return None
    x, y, w, h = cv2.boundingRect(masque.astype(np.uint8))
    mx, my = int(w * marge), int(h * marge)
    H, W = masque.shape
    return max(0, x - mx), max(0, y - my), min(W, x + w + mx), min(H, y + h + my)


# ------------------------------------------------------ 3. lésions
@dataclass
class Lesions:
    severite: float            # % de la surface foliaire
    nombre: int                # nombre de taches
    plus_grande: float         # % de la surface foliaire
    aire_feuille: int          # px, à l'échelle d'analyse
    aire_lesions: int
    masque: np.ndarray = field(repr=False)
    masque_feuille: np.ndarray = field(repr=False)
    details: list = field(default_factory=list, repr=False)


def analyser_lesions(img: np.ndarray, masque: np.ndarray, sensibilite: str = "Normale",
                     params: dict | None = None) -> Lesions:
    """Segmente les lésions par écart au tissu sain de la feuille analysée.

    La méthode de base compare chaque pixel à des seuils Lab fixes. Ici la couleur
    de référence est estimée sur les pixels les plus verts de la feuille : le
    résultat dépend beaucoup moins de l'éclairage et de l'espèce.
    """
    p = params or SENSIBILITES[sensibilite]
    a_img = redimensionner(img, TAILLE_ANALYSE)
    h, w = a_img.shape[:2]
    feuille = (cv2.resize(masque.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    aire = int(feuille.sum())
    vide = np.zeros((h, w), np.uint8)
    if aire < 200:
        return Lesions(0.0, 0, 0.0, aire, 0, vide, feuille)

    lab = cv2.cvtColor(cv2.medianBlur(a_img, 3), cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = cv2.split(lab)
    r = max(3, int(round(0.012 * np.sqrt(aire))) | 1)
    dedans = cv2.erode(feuille, _ellipse(2 * r + 1)) > 0
    if dedans.sum() < 200:
        dedans = feuille > 0

    # tissu sain = moitié la plus verte (a* le plus bas) de la feuille
    va = A[dedans]
    sain = dedans & (A <= np.percentile(va, 50))
    ref_l, ref_a, ref_b = (float(np.median(c[sain])) for c in (L, A, B))
    ref_a = min(ref_a, 121.0)  # feuille presque toute nécrosée ou jaune :
    ref_b = min(ref_b, 158.0)  # on revient à un vert de référence générique

    # Écarts normalisés : 0 = vert sain de cette feuille, 1 = plus aucun vert (a* = 129)
    ampl = max(129.0 - ref_a, 6.0)
    da, db, dl = (A - ref_a) / ampl, B - ref_b, ref_l - L
    # contraste local : une petite tache se détache de son voisinage immédiat
    k = min(2 * int(0.10 * np.sqrt(aire)) + 1, 61)
    fond = cv2.blur(np.where(dedans, da, 0), (k, k)) / np.maximum(cv2.blur(dedans.astype(np.float32), (k, k)), 1e-3)
    local = da - fond
    # reflet : nettement plus clair que la feuille et presque gris
    chroma = np.hypot(A - 128.0, B - 128.0)
    reflet = cv2.dilate(((dl < -p["reflet"]) & (chroma < 0.75 * np.hypot(ref_a - 128.0, ref_b - 128.0))).astype(np.uint8), _ellipse(3)) > 0

    necrose = (da > p["k_a"]) & (local > p["k_loc"])
    chlorose = (db > p["k_b"]) & (da > 0.5 * p["k_a"])
    etendue = da > p["k_a"] + 0.35            # grande nécrose : pas de contraste local requis
    brut = ((necrose | chlorose | etendue) & dedans & ~reflet).astype(np.uint8)
    brut = cv2.morphologyEx(brut, cv2.MORPH_OPEN, _ellipse(3))
    brut = cv2.morphologyEx(brut, cv2.MORPH_CLOSE, _ellipse(3))

    n, lab_im, st, _ = cv2.connectedComponentsWithStats(brut)
    mini = max(6, p["aire_min"] * aire)
    final, details = vide.copy(), []
    for i in range(1, n):
        s = int(st[i, cv2.CC_STAT_AREA])
        if s < mini:
            continue
        x, y, bw, bh = st[i, :4]
        reg = lab_im[y:y + bh, x:x + bw] == i
        # nervure : région très fine et allongée
        cs, _ = cv2.findContours(reg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        (_, (d1, d2), _) = cv2.minAreaRect(max(cs, key=len))
        court, long_ = sorted((max(d1, 1.0), max(d2, 1.0)))
        if long_ / court > 6 and s < 0.02 * aire:
            continue
        final[y:y + bh, x:x + bw][reg] = 1
        ma, mb, ml = (float(c[y:y + bh, x:x + bw][reg].mean()) for c in (da, db, dl))
        genre = "chlorose" if mb > 0.7 * p["k_b"] and ml < 10 else ("tache sombre" if ml > 35 else "nécrose")
        details.append({"aire_pct": 100.0 * s / aire, "type": genre,
                        "x": int(x), "y": int(y), "w": int(bw), "h": int(bh)})
    details.sort(key=lambda d: -d["aire_pct"])
    al = int(final.sum())
    return Lesions(100.0 * al / aire, len(details), details[0]["aire_pct"] if details else 0.0,
                   aire, al, final, feuille, details)


def dessiner(img: np.ndarray, les: Lesions) -> np.ndarray:
    """Superpose contour de feuille (vert) et lésions (rouge, contour jaune)."""
    out = redimensionner(img, TAILLE_ANALYSE).copy()
    m = les.masque > 0
    out[m] = (0.5 * out[m] + 0.5 * np.array([235, 45, 45])).astype(np.uint8)
    for masque, couleur in ((les.masque_feuille, (34, 197, 94)), (les.masque, (255, 235, 20))):
        c, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, c, -1, couleur, 1)
    return out
