"""Découpage Train / Valid / Test PAR FEUILLE.

PlantVillage contient souvent plusieurs photos de la même feuille. Un tirage au
hasard image par image en place dans Train ET dans Test, ce qui gonfle le score.
Ici toutes les photos d'une feuille vont dans le même sous-ensemble, grâce au
fichier leaf-map.json fourni par le dépôt PlantVillage-Dataset.

    python split_dataset.py <dossier color> <dossier sortie> --leaf-map leaf-map.json
"""
import argparse
import json
import os
import random
import shutil
from collections import defaultdict


def identifiant_feuille(classe, fichier, carte):
    cle = os.path.splitext(fichier)[0].split("___")[-1].lower().strip()
    for c in (cle, cle.replace(" copy", "")):
        for v in carte.get(c, []):
            if v.startswith(classe + ":::"):
                return v
    return "seule:::" + fichier


def repartir(fichiers, classe, carte, ratios=(0.70, 0.15), rng=random):
    """Renvoie {fichier: 'Train' | 'Valid' | 'Test'}, une feuille = un seul sous-ensemble."""
    groupes = defaultdict(list)
    for f in sorted(fichiers):
        groupes[identifiant_feuille(classe, f, carte)].append(f)
    listes = list(groupes.values())
    rng.shuffle(listes)
    total, vus, out = len(fichiers), 0, {}
    for g in listes:
        part = vus / total
        nom = "Train" if part < ratios[0] else "Valid" if part < sum(ratios) else "Test"
        out.update({f: nom for f in g})
        vus += len(g)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("source")
    a.add_argument("sortie")
    a.add_argument("--leaf-map", required=True)
    a.add_argument("--graine", type=int, default=42)
    o = a.parse_args()
    rng = random.Random(o.graine)
    with open(o.leaf_map, encoding="utf-8") as f:
        carte = json.load(f)
    for classe in sorted(os.listdir(o.source)):
        d = os.path.join(o.source, classe)
        if not os.path.isdir(d):
            continue
        plan = repartir(os.listdir(d), classe, carte, rng=rng)
        for f, nom in plan.items():
            cible = os.path.join(o.sortie, nom, classe)
            os.makedirs(cible, exist_ok=True)
            shutil.copy(os.path.join(d, f), os.path.join(cible, f))
        print(classe, {n: list(plan.values()).count(n) for n in ("Train", "Valid", "Test")})


if __name__ == "__main__":
    main()
