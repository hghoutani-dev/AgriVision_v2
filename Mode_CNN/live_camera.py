"""Détection en direct dans une fenêtre OpenCV (sans navigateur).

    python live_camera.py                    # webcam par défaut
    python live_camera.py --source 1         # deuxième caméra
    python live_camera.py --source video.mp4 --sortie resultat.mp4 --sans-fenetre

Touches : q quitter | s enregistrer l'image nette | r recommencer l'analyse
"""
import argparse
import os
import time

import cv2

from agrivision.direct import SuiviTempsReel
from agrivision.moteur import MODES, Moteur
from agrivision.vision import SENSIBILITES


def main():
    a = argparse.ArgumentParser(description="AgriVision : détection en direct")
    a.add_argument("--source", default="0", help="numéro de caméra, fichier vidéo ou URL")
    a.add_argument("--mode", default="Terrain", choices=MODES)
    a.add_argument("--sensibilite", default="Normale", choices=list(SENSIBILITES))
    a.add_argument("--pas", type=int, default=2, help="analyser une image sur N")
    a.add_argument("--sortie", help="enregistrer la vidéo annotée (.mp4)")
    a.add_argument("--sans-fenetre", action="store_true")
    o = a.parse_args()

    cap = cv2.VideoCapture(int(o.source) if o.source.isdigit() else o.source)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la source « {o.source} ». Vérifiez la caméra et ses autorisations.")
    suivi = SuiviTempsReel(Moteur(), o.mode, o.sensibilite, pas=o.pas)
    ecrivain, n, t0 = None, 0, time.perf_counter()
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            vue = suivi.traiter(bgr[..., ::-1].copy())[..., ::-1].copy()
            n += 1
            if o.sortie:
                if ecrivain is None:
                    ecrivain = cv2.VideoWriter(o.sortie, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 25, vue.shape[1::-1])
                ecrivain.write(vue)
            if not o.sans_fenetre:
                cv2.imshow("AgriVision - q pour quitter", vue)
                t = cv2.waitKey(1) & 0xFF
                if t == ord("q"):
                    break
                if t == ord("r"):
                    suivi.reinitialiser()
                if t == ord("s") and suivi.derniere_nette is not None:
                    os.makedirs("captures", exist_ok=True)
                    nom = time.strftime("captures/%Y%m%d_%H%M%S.jpg")
                    cv2.imwrite(nom, suivi.derniere_nette[..., ::-1])
                    print("Enregistré :", nom)
    finally:
        cap.release()
        if ecrivain is not None:
            ecrivain.release()
        if not o.sans_fenetre:
            cv2.destroyAllWindows()
    print(f"{n} images, {n / (time.perf_counter() - t0):.1f} images/s, dernier état : {suivi.etat}")


if __name__ == "__main__":
    main()
