# AgriVision : détection précoce des maladies des feuilles

Projet du module Vision par ordinateur (Master 2 IA). L'application isole une feuille, mesure ses taches, propose les 3 maladies les plus probables et suit la plante dans le temps, à partir d'une photo ou d'une caméra en direct.

## Démarrer

```bash
cd Mode_CNN
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux / macOS : source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py              # application web
python live_camera.py             # caméra dans une fenêtre
python test_image.py photo.jpg    # une image en ligne de commande
```

## Résultats

| Mesure | Méthode de base | Méthode proposée |
|---|---|---|
| Classification, photos de terrain (PlantDoc, 236 images) | 28,8 % | **57,2 %** |
| Classification, laboratoire (PlantVillage) | 98,8 % | 95,3 % (98,8 % en mode Laboratoire) |
| Images sans feuille acceptées | 100 % | **5,1 %** |
| Masque de feuille sur fond complexe (IoU) | 0,44 | **0,90** |
| Feuilles à taches de 0,5 % signalées (taches artificielles) | 1,3 % | **78,7 %** |
| Fausses alertes sur feuilles saines | **1,3 %** | 18,0 % |

Méthode et limites : `rapport/AgriVision_Rapport.pdf`.

## Contenu

```text
Mode_CNN/
  app.py                 application Streamlit (5 onglets)
  live_camera.py         détection en direct, fenêtre OpenCV
  agrivision/            vision.py (OpenCV), moteur.py (réseaux, décision), direct.py (vidéo), historique.py
  modeles/               U-Net de feuille, tête Terrain et filtre
  plant_disease_model_optimized.h5, class_names.json
  train_model.py, split_dataset.py    entraînement, découpage par feuille
  evaluation/            scripts des mesures
  resultats/             metriques.json
  tests/                 python -m pytest tests
rapport/                 sources LaTeX, PDF, Word, figures
```

## Refaire les mesures

```bash
cd Mode_CNN/evaluation
python telecharger.py            # environ 1,3 Go
python entrainer_unet.py         # facultatif : environ 25 min sur 2 cœurs
python 1_caracteristiques.py
python 2_tete_terrain.py
python 3_evaluation_finale.py
python 4_tableau_resultats.py
```

Les scripts 2 et `entrainer_unet.py` remplacent les fichiers de `modeles/`. De petits écarts sont normaux d'une exécution à l'autre.

## Données

PlantVillage (Hughes et Salathé, 2015), PlantDoc (Singh et al., 2020, licence CC BY 4.0), images d'exemple ImageNet pour le filtre. Aucune de ces bases n'est incluse.

Outil d'aide au dépistage : le résultat doit être confirmé avant tout traitement.
