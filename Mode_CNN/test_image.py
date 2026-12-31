"""Analyse d'une image en ligne de commande : python test_image.py [image] [--mode Terrain|Laboratoire]"""
import argparse
import os

import numpy as np
from PIL import Image, ImageOps

from agrivision.moteur import MODES, Moteur

a = argparse.ArgumentParser()
a.add_argument("image", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "image_test.JPG"))
a.add_argument("--mode", default="Terrain", choices=MODES)
o = a.parse_args()

r = Moteur().analyser(np.array(ImageOps.exif_transpose(Image.open(o.image)).convert("RGB")), mode=o.mode)
print(f"\nImage   : {o.image}\nStatut  : {r.statut} - {r.message}\nQualité : {r.qualite.message}")
for c, p in r.top:
    print(f"  {100 * p:5.1f} %  {c}")
if r.lesions:
    print(f"Taches  : {r.lesions.nombre}, surface {r.lesions.severite:.2f} %")
