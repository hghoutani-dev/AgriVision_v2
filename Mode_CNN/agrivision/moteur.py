"""Moteur d'analyse : réseaux de neurones + vision classique + décision."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

from . import vision as V

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODES = ("Terrain", "Laboratoire")
SEUIL_FEUILLE = 0.5        # score minimal « c'est une feuille »
SEUIL_CONFIANCE = 0.60     # en dessous : espèce / maladie à confirmer
SEUIL_SUSPECT = 0.3        # % de surface lésée qui suffit à douter d'une « feuille saine »


@dataclass
class Resultat:
    statut: str                       # rejet | sain | suspect | precoce | modere | critique | sans_tache
    message: str
    score_feuille: float
    qualite: V.Qualite
    top: list = field(default_factory=list)      # [(classe, probabilité)] x 3
    incertain: bool = False
    lesions: V.Lesions | None = None
    masque: np.ndarray | None = field(default=None, repr=False)
    probas: np.ndarray | None = field(default=None, repr=False)
    carte: np.ndarray | None = field(default=None, repr=False)

    @property
    def classe(self) -> str | None:
        return self.top[0][0] if self.top else None

    @property
    def alerte(self) -> bool:
        return self.statut in ("suspect", "precoce", "modere", "critique", "sans_tache")


def decider(classe: str, les: V.Lesions, seuil_precoce: float = 5.0, seuil_modere: float = 20.0) -> tuple[str, str]:
    """Croise le réseau (nom de la maladie) et la vision classique (taches mesurées)."""
    s = les.severite
    if "healthy" in classe:
        if s >= SEUIL_SUSPECT and les.nombre >= 1:
            return "suspect", (f"Le réseau juge la feuille saine, mais {les.nombre} tache(s) couvrent {s:.1f} % "
                               "de la surface. Reprenez une photo dans 2 à 3 jours.")
        return "sain", "Aucun symptôme visible mesuré."
    if s < 0.05:
        return "sans_tache", ("Maladie reconnue sans tache mesurable (virus, oïdium ou décoloration diffuse) : "
                              "à confirmer visuellement.")
    if s < seuil_precoce:
        return "precoce", f"Premiers symptômes : {les.nombre} tache(s), {s:.1f} % de la surface."
    if s < seuil_modere:
        return "modere", f"Maladie installée : {les.nombre} tache(s), {s:.1f} % de la surface."
    return "critique", f"Atteinte étendue : {s:.1f} % de la surface."


class Moteur:
    """Charge les modèles une seule fois, puis analyse des images RGB uint8."""

    def __init__(self, racine: str = RACINE):
        try:
            import tf_keras as keras
        except ImportError:  # TensorFlow < 2.16
            from tensorflow import keras
        import tensorflow as tf

        self._tf = tf
        with open(os.path.join(racine, "class_names.json"), encoding="utf-8") as f:
            self.classes = json.load(f)
        self.sain = np.array(["healthy" in c for c in self.classes])

        m = keras.models.load_model(os.path.join(racine, "plant_disease_model_optimized.h5"), compile=False)
        socle = m.layers[0]
        cartes = keras.Model(socle.input, [socle.output] + [socle.get_layer(n).output for n in ("conv_pw_11_relu", "conv_pw_8_relu")])
        self._cartes = tf.function(lambda x: cartes(x, training=False),
                                   input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.float32)])
        # tête d'origine (Dense 512 + Dense 38), recalculée en NumPy
        self._d1, self._d2 = m.layers[2].get_weights(), m.layers[4].get_weights()

        z = np.load(os.path.join(racine, "modeles", "tete_terrain.npz"))
        self._t = {k: z[k] for k in z.files}
        u = keras.models.load_model(os.path.join(racine, "modeles", "unet_feuille.h5"), compile=False)
        self._unet = tf.function(lambda x: u(x, training=False),
                                 input_signature=[tf.TensorSpec((None, 128, 128, 3), tf.float32)])

    # ------------------------------------------------------------ réseaux
    def classer(self, img: np.ndarray, mode: str = "Terrain"):
        """Renvoie (probabilités, score « feuille », cartes de caractéristiques)."""
        x = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)[None] / 255.0
        cartes = [c.numpy()[0] for c in self._cartes(self._tf.constant(x))]
        v = np.concatenate([c.mean((0, 1)) for c in cartes])
        n = (v - self._t["mu"]) / self._t["sd"]
        feuille = float(1 / (1 + np.exp(-(n @ self._t["porte_w"] + self._t["porte_b"]))))
        if mode == "Laboratoire":
            h = np.maximum(v[:1024] @ self._d1[0] + self._d1[1], 0)
            logits = h @ self._d2[0] + self._d2[1]
        else:
            logits = (n @ self._t["W"] + self._t["b"]) / self._t["T"]
        e = np.exp(logits - logits.max())
        return e / e.sum(), feuille, cartes

    def carte_activation(self, cartes, k: int) -> np.ndarray:
        """Class Activation Map de la tête Terrain (linéaire, donc décomposition exacte)."""
        w = self._t["W"][:, k] / self._t["sd"]
        out, i = np.zeros((56, 56), np.float32), 0
        for c in cartes:
            d = c.shape[-1]
            out += cv2.resize((c @ w[i:i + d]).astype(np.float32), (56, 56), interpolation=cv2.INTER_CUBIC)
            i += d
        out = np.maximum(out - np.percentile(out, 30), 0)
        return out / (out.max() + 1e-6)

    def masque_feuille(self, img: np.ndarray, methode: str = "U-Net") -> np.ndarray:
        if methode == "Seuils fixes":
            return V.masque_seuils(img)
        if methode == "GrabCut":
            return V.masque_grabcut(img)
        x = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)[None]
        p = self._unet(self._tf.constant(x)).numpy()[0, ..., 0]
        g = V.redimensionner(img, 512).shape[:2]
        m = V.nettoyer_masque((cv2.resize(p, g[::-1], interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8))
        return cv2.resize(m, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)

    # ------------------------------------------------------------ analyse complète
    def analyser(self, img: np.ndarray, mode: str = "Terrain", sensibilite: str = "Normale",
                 methode: str = "U-Net", seuil_precoce: float = 5.0, seuil_modere: float = 20.0,
                 avec_carte: bool = False) -> Resultat:
        img = V.redimensionner(img, 1280)
        p, feuille, cartes = self.classer(img, mode)
        if feuille < SEUIL_FEUILLE:
            return Resultat("rejet", "Aucune feuille reconnue : cadrez une seule feuille, bien au centre.",
                            feuille, V.controler_qualite(img))
        masque = self.masque_feuille(img, methode)
        if not masque.any():
            masque = V.masque_grabcut(img)
        q = V.controler_qualite(img, masque)
        les = V.analyser_lesions(img, masque, sensibilite)
        ordre = np.argsort(p)[::-1][:3]
        top = [(self.classes[i], float(p[i])) for i in ordre]
        statut, msg = decider(top[0][0], les, seuil_precoce, seuil_modere)
        r = Resultat(statut, msg, feuille, q, top, top[0][1] < SEUIL_CONFIANCE, les, masque, p)
        if avec_carte:
            r.carte = self.carte_activation(cartes, int(ordre[0]))
        return r


def superposer_carte(img: np.ndarray, carte: np.ndarray) -> np.ndarray:
    a = V.redimensionner(img, V.TAILLE_ANALYSE)
    c = np.clip(cv2.resize(carte, a.shape[1::-1], interpolation=cv2.INTER_CUBIC), 0, 1)
    chaud = cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    return cv2.addWeighted(a, 0.55, chaud.copy(), 0.45, 0)
