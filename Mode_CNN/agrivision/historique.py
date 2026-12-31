"""Suivi d'une même plante dans le temps (fichier CSV local)."""
from __future__ import annotations

import csv
import os
from datetime import datetime

CHAMPS = ["date", "plante", "classe", "statut", "severite", "taches", "confiance"]


def ajouter(chemin: str, plante: str, classe: str, statut: str, severite: float, taches: int, confiance: float, date=None):
    nouveau = not os.path.exists(chemin)
    with open(chemin, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nouveau:
            w.writerow(CHAMPS)
        w.writerow([(date or datetime.now()).strftime("%Y-%m-%d %H:%M"), plante.strip(), classe, statut,
                    f"{severite:.2f}", int(taches), f"{confiance:.3f}"])


def lire(chemin: str, plante: str | None = None) -> list[dict]:
    if not os.path.exists(chemin):
        return []
    with open(chemin, newline="", encoding="utf-8") as f:
        lignes = [{**l, "severite": float(l["severite"]), "taches": int(l["taches"])} for l in csv.DictReader(f)]
    return [l for l in lignes if plante is None or l["plante"] == plante]


def tendance(lignes: list[dict], hausse: float = 1.0) -> tuple[str, str]:
    """Compare la dernière mesure à la précédente (hausse en points de %)."""
    if len(lignes) < 2:
        return "info", "Ajoutez au moins deux mesures pour suivre l'évolution."
    a, b = lignes[-2], lignes[-1]
    d, n = b["severite"] - a["severite"], b["taches"] - a["taches"]
    if d >= hausse or n >= 3:
        return "alerte", f"Progression : {d:+.1f} point(s) de surface et {n:+d} tache(s) depuis la mesure précédente."
    if d <= -hausse:
        return "ok", f"Recul : {d:+.1f} point(s) de surface depuis la mesure précédente."
    return "ok", "Stable depuis la mesure précédente."
