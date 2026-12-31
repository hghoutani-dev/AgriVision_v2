"""Analyse d'un flux vidéo : lissage temporel et incrustation à l'écran."""
from __future__ import annotations

import time
import unicodedata
from collections import deque

import cv2
import numpy as np

from . import vision as V
from .moteur import SEUIL_CONFIANCE, SEUIL_FEUILLE, Moteur, decider

COULEURS = {"attente": (148, 163, 184), "rejet": (148, 163, 184), "sain": (34, 197, 94), "suspect": (250, 204, 21),
            "precoce": (250, 204, 21), "sans_tache": (250, 204, 21), "modere": (249, 115, 22), "critique": (239, 68, 68)}
LIBELLES = {"attente": "Analyse...", "rejet": "Pas de feuille", "sain": "Saine", "suspect": "SUSPECT",
            "precoce": "PRECOCE", "sans_tache": "Sans tache mesurable", "modere": "MODERE", "critique": "CRITIQUE"}


def ascii_(t: str) -> str:
    """Les polices d'OpenCV ne connaissent pas les accents."""
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()


class SuiviTempsReel:
    """Analyse une image sur `pas` et ne conclut que si le résultat est stable.

    - image floue ou mal exposée : ignorée, un conseil s'affiche ;
    - probabilités et sévérité : médiane / moyenne sur les `fenetre` dernières images nettes ;
    - verdict affiché seulement après `minimum` images nettes et 60 % d'accord.
    """

    def __init__(self, moteur: Moteur, mode="Terrain", sensibilite="Normale", fenetre=12, minimum=5, pas=2, nommer=None):
        self.moteur, self.mode, self.sensibilite = moteur, mode, sensibilite
        self.minimum, self.pas, self.nommer = minimum, max(1, pas), nommer or (lambda c: c.replace("___", " - ").replace("_", " "))
        self.probas, self.mesures = deque(maxlen=fenetre), deque(maxlen=fenetre)
        self.i, self.absences, self.ms = 0, 0, 0.0
        self.les = None
        self.etat = {"statut": "attente", "conseil": "Cadrez une feuille au centre."}
        self.derniere_nette = None

    def reinitialiser(self):
        self.probas.clear(); self.mesures.clear(); self.les = None
        self.derniere_nette = None

    def traiter(self, img: np.ndarray) -> np.ndarray:
        self.i += 1
        petit = V.redimensionner(img, 640)
        if (self.i - 1) % self.pas == 0:
            t = time.perf_counter()
            self._analyser(petit)
            self.ms = 0.8 * self.ms + 0.2 * 1000 * (time.perf_counter() - t) if self.ms else 1000 * (time.perf_counter() - t)
        return self._incruster(petit)

    def _analyser(self, img):
        p, feuille, _ = self.moteur.classer(img, self.mode)
        if feuille < SEUIL_FEUILLE:
            self.absences += 1
            self.les = None
            if self.absences >= 3:
                self.reinitialiser()
                self.etat = {"statut": "rejet", "conseil": "Cadrez une seule feuille au centre."}
            return
        self.absences = 0
        masque = self.moteur.masque_feuille(img)
        q = V.controler_qualite(img, masque)
        if not q.ok or not masque.any():
            if self.etat["statut"] == "rejet":
                self.etat = {"statut": "attente"}
            self.etat = {**self.etat, "conseil": q.message if not q.ok else "Rapprochez la feuille."}
            return
        self.les = V.analyser_lesions(img, masque, self.sensibilite)
        self.probas.append(p)
        self.mesures.append((self.les.severite, self.les.nombre))
        self.derniere_nette = img.copy()
        if len(self.probas) < self.minimum:
            self.etat = {"statut": "attente", "conseil": f"Gardez la feuille immobile ({len(self.probas)}/{self.minimum})"}
            return
        moy = np.mean(self.probas, axis=0)
        k = int(moy.argmax())
        accord = float(np.mean([int(q_.argmax()) == k for q_ in self.probas]))
        sev, nb = np.median(np.array(self.mesures), axis=0)
        synth = V.Lesions(float(sev), int(round(nb)), 0.0, self.les.aire_feuille, 0, self.les.masque, self.les.masque_feuille)
        classe = self.moteur.classes[k]
        statut, _ = decider(classe, synth)
        self.etat = {"statut": statut, "classe": classe, "confiance": float(moy[k]), "accord": accord,
                     "severite": float(sev), "taches": int(round(nb)),
                     "stable": bool(accord >= 0.6 and moy[k] >= SEUIL_CONFIANCE), "conseil": ""}

    def _incruster(self, img):
        out = img.copy()
        e, c = self.etat, COULEURS[self.etat["statut"]]
        h, w = out.shape[:2]
        if self.les is not None:
            for m, col in ((self.les.masque_feuille, c), (self.les.masque, (255, 60, 60))):
                g = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                cs, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out, cs, -1, col, 2)
        out[:58] = (out[:58] * 0.25).astype(np.uint8)
        titre = LIBELLES[e["statut"]]
        if "classe" in e:
            titre += " | " + (ascii_(self.nommer(e["classe"])) if e["stable"] else "maladie a confirmer")
        ech = 0.62
        while cv2.getTextSize(titre, cv2.FONT_HERSHEY_SIMPLEX, ech, 2)[0][0] > w - 20 and ech > 0.35:
            ech -= 0.04
        cv2.putText(out, titre, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, ech, c, 2, cv2.LINE_AA)
        bas = (f"{e['taches']} tache(s)  {e['severite']:.1f} %  confiance {100 * e['confiance']:.0f} %" if "classe" in e and not e["conseil"]
               else ascii_(e["conseil"]))
        cv2.putText(out, bas, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, f"{self.ms:.0f} ms", (w - 70, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return out
