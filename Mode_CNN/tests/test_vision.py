"""Tests rapides, sans TensorFlow : python -m pytest tests"""
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agrivision import historique, vision as V  # noqa: E402
from split_dataset import repartir  # noqa: E402


def feuille(taches=()):
    rng = np.random.default_rng(0)
    img = np.full((256, 256, 3), (165, 160, 170), np.uint8)
    m = np.zeros((256, 256), np.uint8)
    cv2.ellipse(m, (128, 128), (70, 100), 0, 0, 360, 1, -1)
    img[m > 0] = (70, 120, 50)
    for x, y, r in taches:
        cv2.circle(img, (x, y), r, (120, 80, 45), -1)
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8), m


def test_feuille_saine_sans_tache():
    img, m = feuille()
    assert V.analyser_lesions(img, m).nombre == 0


def test_deux_petites_taches():
    img, m = feuille([(110, 100, 5), (150, 160, 6)])
    r = V.analyser_lesions(img, m)
    vrai = 100 * np.pi * (25 + 36) / m.sum()
    assert r.nombre == 2 and abs(r.severite - vrai) < 0.4


def test_eclairage_faible_ne_change_pas_le_compte():
    img, m = feuille([(110, 100, 6), (150, 160, 6)])
    assert V.analyser_lesions((img * 0.7).astype(np.uint8), m).nombre == 2


def test_flou_detecte():
    img, m = feuille([(110, 100, 6)])
    assert not V.controler_qualite(cv2.GaussianBlur(img, (0, 0), 5), m).ok


def test_masque_vide():
    img, m = feuille()
    assert V.analyser_lesions(img, m * 0).severite == 0


def test_historique(tmp_path):
    p = str(tmp_path / "h.csv")
    historique.ajouter(p, "A", "x", "precoce", 1.0, 2, 0.9)
    historique.ajouter(p, "A", "x", "modere", 6.0, 7, 0.9)
    assert historique.tendance(historique.lire(p, "A"))[0] == "alerte"


def test_une_feuille_un_seul_sous_ensemble():
    fichiers = [f"id{i}_{k}___F {i}.JPG" for i in range(40) for k in range(4)]
    carte = {f"f {i}": [f"C:::{i}"] for i in range(40)}
    plan = repartir(fichiers, "C", carte, rng=random.Random(0))
    for i in range(40):
        assert len({plan[f"id{i}_{k}___F {i}.JPG"] for k in range(4)}) == 1
    assert set(plan.values()) == {"Train", "Valid", "Test"}
