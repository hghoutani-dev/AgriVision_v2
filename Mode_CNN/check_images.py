"""Répartition des images par classe : python check_images.py <dossier>"""
import os
import sys

import matplotlib.pyplot as plt

dossier = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "Train")
if not os.path.isdir(dossier):
    raise SystemExit(f"Dossier introuvable : {dossier}")
n = {c: len(os.listdir(os.path.join(dossier, c))) for c in sorted(os.listdir(dossier)) if os.path.isdir(os.path.join(dossier, c))}
for c, v in n.items():
    print(f"{c:60s} {v}")
print("Total :", sum(n.values()))
plt.figure(figsize=(12, 6))
plt.bar(list(n), list(n.values()))
plt.xticks(rotation=90)
plt.ylabel("Nombre d'images")
plt.tight_layout()
plt.show()
