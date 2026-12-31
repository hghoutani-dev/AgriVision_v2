import html
import json
import os
import random
import textwrap
from datetime import datetime

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from agrivision import historique
from agrivision import vision as V
from agrivision.direct import SuiviTempsReel
from agrivision.moteur import MODES, Moteur, superposer_carte

# -------------------------------------------------------------
# CONFIGURATION DE LA PAGE
# -------------------------------------------------------------
st.set_page_config(
    page_title="AgriVision AI — Diagnostic & Sévérité des Maladies Foliaires",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------------------------------------------
# CONSTANTES & RÉPERTOIRES
# -------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "plant_disease_model_optimized.h5")
TRAIN_DIR = os.path.join(BASE_DIR, "Train")
VALID_DIR = os.path.join(BASE_DIR, "Valid")
TEST_DIR = os.path.join(BASE_DIR, "Test")
SAMPLE_IMG_PATH = os.path.join(BASE_DIR, "image_test.JPG")
TRAINING_CURVES_PATH = os.path.join(BASE_DIR, "training_curves.png")
CONFUSION_MATRIX_PATH = os.path.join(BASE_DIR, "confusion_matrix.png")
METRIQUES_PATH = os.path.join(BASE_DIR, "resultats", "metriques.json")
HISTORIQUE_PATH = os.path.join(BASE_DIR, "historique.csv")

PLANT_TRANSLATIONS = {
    "Apple": "Pommier",
    "Blueberry": "Myrtillier",
    "Cherry (including sour)": "Cerisier",
    "Corn (maize)": "Maïs",
    "Grape": "Vigne",
    "Orange": "Oranger",
    "Peach": "Pêcher",
    "Pepper, bell": "Poivron",
    "Potato": "Pomme de terre",
    "Raspberry": "Framboisier",
    "Soybean": "Soja",
    "Squash": "Courge",
    "Strawberry": "Fraisier",
    "Tomato": "Tomate",
}

DISEASE_TRANSLATIONS = {
    "healthy": "Feuillage sain",
    "Apple scab": "Tavelure du pommier",
    "Black rot": "Pourriture noire (Black rot)",
    "Cedar apple rust": "Rouille grillagée",
    "Powdery mildew": "Oïdium",
    "Cercospora leaf spot Gray leaf spot": "Cercosporiose grise",
    "Common rust": "Rouille commune",
    "Northern Leaf Blight": "Helminthosporiose du nord",
    "Esca (Black Measles)": "Esca (Black Measles)",
    "Leaf blight (Isariopsis Leaf Spot)": "Brûlure foliaire (Isariopsis)",
    "Haunglongbing (Citrus greening)": "Huanglongbing (Citrus greening)",
    "Bacterial spot": "Tache bactérienne",
    "Early blight": "Alternariose (Early blight)",
    "Late blight": "Mildiou (Late blight)",
    "Leaf scorch": "Brûlure des feuilles",
    "Leaf Mold": "Moisissure des feuilles",
    "Septoria leaf spot": "Septoriose",
    "Spider mites Two-spotted spider mite": "Acarien tétranyque à deux points",
    "Target Spot": "Tache cible (Corynespora)",
    "Tomato Yellow Leaf Curl Virus": "Virus de l'enroulement jaune (TYLCV)",
    "Tomato mosaic virus": "Virus de la mosaïque de la tomate",
}

# -------------------------------------------------------------
# STYLES CSS PERSONNALISÉS (DESIGN SYSTEM AGRIVISION)
# -------------------------------------------------------------
def inject_custom_css():
    css = textwrap.dedent("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .stApp {
        background-color: #F4F7F5;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1340px;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F4F9F5 100%);
        border-right: 1px solid #E2E8F0;
    }

    .sidebar-brand {
        background: linear-gradient(135deg, #0F3D24 0%, #166534 100%);
        color: #FFFFFF;
        padding: 1.05rem 1.1rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(20, 83, 45, 0.16);
    }
    .sidebar-brand-title {
        font-size: 1.15rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        color: #FFFFFF;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        color: #BBF7D0;
        margin-top: 0.2rem;
    }

    .sidebar-section-label {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #15803D;
        margin: 0.8rem 0 0.35rem 0;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0B311D 0%, #14532D 52%, #15803D 100%);
        border-radius: 18px;
        padding: 1.65rem 2rem;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 30px rgba(15, 61, 36, 0.16);
        position: relative;
        overflow: hidden;
    }
    .hero-top-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #DCFCE7;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.75rem;
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0 0 0.4rem 0;
        color: #FFFFFF;
        line-height: 1.18;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #E2F5E9;
        margin: 0 0 1.1rem 0;
        max-width: 850px;
        line-height: 1.5;
    }
    .hero-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem;
    }
    .hero-chip {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 10px;
        padding: 0.45rem 0.85rem;
        font-size: 0.82rem;
        color: #FFFFFF;
    }
    .hero-chip strong {
        color: #86EFAC;
        font-weight: 700;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background-color: #E8EFEA;
        padding: 0.35rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 0.5rem 1.1rem;
        font-weight: 600;
        color: #334155;
        background-color: transparent;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #14532D !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
    }

    /* Cards & Containers */
    .agri-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.9rem;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        padding: 0.45rem 0.65rem !important;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    }
    .card-header-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.65rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }

    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #15803D;
        border-radius: 14px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.32rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.2;
        margin-bottom: 0.25rem;
        word-break: break-word;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #475569;
    }

    /* Status Diagnosis Banner */
    .status-banner {
        border-radius: 14px;
        padding: 1.1rem 1.35rem;
        margin-bottom: 1rem;
        border-left: 6px solid;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    }
    .status-green {
        background: linear-gradient(90deg, #ECFDF5 0%, #FFFFFF 100%);
        border-color: #16A34A;
        border-top: 1px solid #BBF7D0;
        border-right: 1px solid #BBF7D0;
        border-bottom: 1px solid #BBF7D0;
    }
    .status-orange {
        background: linear-gradient(90deg, #FFFBEB 0%, #FFFFFF 100%);
        border-color: #D97706;
        border-top: 1px solid #FDE68A;
        border-right: 1px solid #FDE68A;
        border-bottom: 1px solid #FDE68A;
    }
    .status-red {
        background: linear-gradient(90deg, #FEF2F2 0%, #FFFFFF 100%);
        border-color: #DC2626;
        border-top: 1px solid #FECACA;
        border-right: 1px solid #FECACA;
        border-bottom: 1px solid #FECACA;
    }
    .status-pill {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
    .pill-green { background: #DCFCE7; color: #166534; }
    .pill-orange { background: #FEF3C7; color: #92400E; }
    .pill-red { background: #FEE2E2; color: #991B1B; }

    /* Severity Clinical Gauge */
    .gauge-track {
        position: relative;
        height: 16px;
        border-radius: 999px;
        overflow: visible;
        display: flex;
        margin: 1.1rem 0 0.55rem 0;
        background: #E2E8F0;
    }
    .gauge-seg-early {
        background: #22C55E;
        border-radius: 999px 0 0 999px;
        height: 100%;
    }
    .gauge-seg-mod {
        background: #F59E0B;
        height: 100%;
    }
    .gauge-seg-crit {
        background: #EF4444;
        border-radius: 0 999px 999px 0;
        height: 100%;
    }
    .gauge-pin {
        position: absolute;
        top: -6px;
        width: 4px;
        height: 28px;
        background: #0F172A;
        border-radius: 2px;
        transform: translateX(-50%);
        box-shadow: 0 0 0 2px #FFFFFF;
    }
    .gauge-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.76rem;
        color: #475569;
        font-weight: 600;
    }

    /* Pixel Breakdown Bar */
    .pixel-bar-wrap {
        background: #FEE2E2;
        border-radius: 999px;
        height: 12px;
        overflow: hidden;
        margin: 0.45rem 0;
    }
    .pixel-bar-healthy {
        background: linear-gradient(90deg, #16A34A, #22C55E);
        height: 100%;
    }

    /* Top-3 Probability Rows */
    .prob-row {
        margin-bottom: 0.7rem;
    }
    .prob-head {
        display: flex;
        justify-content: space-between;
        font-size: 0.84rem;
        font-weight: 600;
        color: #1E293B;
        margin-bottom: 0.25rem;
    }
    .prob-track {
        background: #E2E8F0;
        border-radius: 999px;
        height: 9px;
        overflow: hidden;
    }
    .prob-fill-primary {
        background: linear-gradient(90deg, #15803D, #22C55E);
        height: 100%;
        border-radius: 999px;
    }
    .prob-fill-alt {
        background: #94A3B8;
        height: 100%;
        border-radius: 999px;
    }

    /* Action Cards */
    .action-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #15803D;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        height: 100%;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .action-num {
        font-size: 0.72rem;
        font-weight: 800;
        text-transform: uppercase;
        color: #15803D;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    .action-body {
        font-size: 0.88rem;
        color: #1E293B;
        line-height: 1.45;
    }

    /* Onboarding Step Cards */
    .step-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem;
        height: 100%;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.03);
    }
    .step-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 28px;
        height: 28px;
        border-radius: 8px;
        background: #DCFCE7;
        color: #166534;
        font-weight: 800;
        font-size: 0.85rem;
        margin-bottom: 0.6rem;
    }
    .species-chip {
        display: inline-block;
        background: #F1F5F9;
        border: 1px solid #CBD5E1;
        color: #1E293B;
        border-radius: 999px;
        padding: 0.28rem 0.7rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.2rem 0.2rem 0.2rem 0;
    }

    /* Climate Card in Sidebar */
    .climate-card {
        border-radius: 12px;
        padding: 0.75rem 0.85rem;
        margin-top: 0.45rem;
        border: 1px solid;
        font-size: 0.82rem;
    }
    .climate-green { background: #ECFDF5; border-color: #86EFAC; color: #14532D; }
    .climate-orange { background: #FFFBEB; border-color: #FCD34D; color: #78350F; }
    .climate-red { background: #FEF2F2; border-color: #FCA5A5; color: #7F1D1D; }
    </style>
    """).strip()
    st.markdown(css, unsafe_allow_html=True)


# -------------------------------------------------------------
# CHARGEMENT DU MODÈLE & MÉTADONNÉES DATASET
# -------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement des modèles...")
def charger_moteur():
    return Moteur()


@st.cache_data
def lire_metriques():
    if os.path.exists(METRIQUES_PATH):
        with open(METRIQUES_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def get_dataset_overview():
    """Calcule dynamiquement les effectifs si Train/Valid/Test sont présents."""
    splits = {}
    classes = []
    for name, path in [("Train", TRAIN_DIR), ("Valid", VALID_DIR), ("Test", TEST_DIR)]:
        if os.path.exists(path):
            dirs = sorted([d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))])
            if not classes and dirs:
                classes = dirs
            splits[name] = sum(len(os.listdir(os.path.join(path, d))) for d in dirs)
    total = sum(splits.values())
    return splits, classes, total


@st.cache_data
def list_test_images_by_class():
    mapping = {}
    if os.path.exists(TEST_DIR):
        for cls_name in sorted(os.listdir(TEST_DIR)):
            cls_path = os.path.join(TEST_DIR, cls_name)
            if os.path.isdir(cls_path):
                files = sorted([
                    f for f in os.listdir(cls_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ])
                if files:
                    mapping[cls_name] = files
    return mapping


def parse_class_name(raw_name):
    parts = raw_name.split("___")
    plant_en = parts[0].replace("_", " ").strip()
    disease_en = parts[1].replace("_", " ").strip() if len(parts) > 1 else "Inconnu"
    is_healthy = "healthy" in disease_en.lower() or "healthy" in plant_en.lower()
    plant_fr = PLANT_TRANSLATIONS.get(plant_en, plant_en)
    disease_fr = DISEASE_TRANSLATIONS.get(disease_en, disease_en)
    return {
        "plant_en": plant_en,
        "plant_fr": plant_fr,
        "disease_en": disease_en,
        "disease_fr": disease_fr,
        "is_healthy": is_healthy,
    }


def nom_court(classe):
    p = parse_class_name(classe)
    return f"{p['plant_fr']} - {p['disease_fr']}"


# -------------------------------------------------------------
# DÉCISION CLINIQUE
# -------------------------------------------------------------
def get_early_stage_diagnosis(statut, severity_ratio, message, early_threshold=5.0, moderate_threshold=20.0):
    """Texte et actions associés au statut calculé par agrivision.moteur.decider."""
    if statut == "sain":
        return {
            "badge": "Plante Saine",
            "emoji": "🟢",
            "badge_color": "green",
            "stage": "Aucun symptôme visible",
            "description": "Aucune tache mesurée. Une infection sans symptôme visible reste possible : une caméra classique ne peut pas la voir.",
            "actions": [
                "Poursuivre la surveillance visuelle régulière sur la parcelle.",
                "Privilégier l'arrosage au pied des plants sans mouiller le feuillage.",
                "Maintenir une aération optimale entre les rangs pour prévenir l'humidité stagnante.",
            ],
        }
    if statut in ("suspect", "sans_tache"):
        return {
            "badge": "À surveiller : signes possibles" if statut == "suspect" else "À confirmer : pas de tache mesurable",
            "emoji": "🟡",
            "badge_color": "orange",
            "stage": "Doute à lever",
            "description": message,
            "actions": [
                "Reprendre une photo nette de la même feuille dans 2 à 3 jours (onglet Suivi dans le temps).",
                "Regarder aussi le dessous de la feuille et les plants voisins.",
                "Ne pas traiter sur ce seul résultat : demander l'avis d'un technicien si les taches s'étendent.",
            ],
        }

    if severity_ratio < early_threshold:
        return {
            "badge": "Détection Précoce — Stade 1 (Initial)",
            "emoji": "🟡",
            "badge_color": "orange",
            "stage": f"Stade Précoce (< {early_threshold:.1f}% de surface affectée)",
            "description": "Infection débutante avec micro-lésions localisées. Fenêtre d'intervention idéale pour stopper la propagation avant dissémination.",
            "actions": [
                "Éliminer manuellement les feuilles isolées atteintes afin de couper la source d'inoculum.",
                "Appliquer un traitement biologique doux (purin de prêle ou bicarbonate de potassium).",
                "Améliorer la ventilation du couvert végétal pour réduire l'hygrométrie foliaire.",
                "Inspecter attentivement les plants voisins dans un rayon de 5 mètres.",
            ],
        }
    elif severity_ratio < moderate_threshold:
        return {
            "badge": "Stade Modéré — Stade 2 (Installé)",
            "emoji": "🟡",
            "badge_color": "orange",
            "stage": f"Stade Modéré ({early_threshold:.1f}% à {moderate_threshold:.1f}% de surface affectée)",
            "description": "La pathologie est bien implantée sur les tissus foliaires. Une intervention curative ciblée est requise.",
            "actions": [
                "Déployer un traitement curatif ciblé (bio-contrôle ou fongicide/bactéricide homologué).",
                "Tailler les parties fortement nécrosées et les évacuer hors parcelle (ne pas composter).",
                "Stopper l'irrigation par aspersion et basculer vers le goutte-à-goutte.",
            ],
        }
    else:
        return {
            "badge": "Stade Avancé — Stade 3 (Critique)",
            "emoji": "🔴",
            "badge_color": "red",
            "stage": f"Stade Critique (≥ {moderate_threshold:.1f}% de surface affectée)",
            "description": "Nécroses étendues avec perte fonctionnelle importante du limbe foliaire et fort risque épidémique sur la parcelle.",
            "actions": [
                "Isoler ou arracher immédiatement les pieds massivement atteints.",
                "Détruire ou incinérer les résidus infectés pour éviter la contamination du sol.",
                "Appliquer une protection préventive renforcée sur les plants sains avoisinants.",
            ],
        }


def compute_climate_risk(temperature, humidity):
    if humidity >= 80 and 16 <= temperature <= 28:
        return (
            "Élevé",
            "Conditions chaudes et humides optimales pour la germination des spores fongiques.",
            "red",
        )
    elif humidity >= 65 and 14 <= temperature <= 32:
        return (
            "Modéré",
            "Humidité favorable au développement foliaire : surveillance rapprochée conseillée.",
            "orange",
        )
    return (
        "Faible",
        "Microclimat peu favorable à la dissémination épidémique des agents pathogènes.",
        "green",
    )


def build_text_report(parsed, top_conf, top_preds, sev_ratio, total_leaf, lesion_px, diag, risk_lvl, temp_in, hum_in, sensitivity, source_label, mode, nb_taches):
    lines = [
        "=============================================================",
        "AGRIVISION AI — RAPPORT DE DIAGNOSTIC PHYTOSANITAIRE",
        "=============================================================",
        f"Date d'analyse       : {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}",
        f"Source de l'image    : {source_label}",
        f"Sensibilité CV       : {sensitivity}",
        f"Mode du classifieur  : {mode}",
        "",
        "--- 1. IDENTIFICATION IA (MOBILENET) ---",
        f"Espèce végétale      : {parsed['plant_fr']} ({parsed['plant_en']})",
        f"Diagnostic           : {parsed['disease_fr']} ({parsed['disease_en']})",
        f"Confiance du modèle  : {top_conf * 100:.2f} %",
        "",
        "Top 3 des prédictions :",
    ]
    for cls_name, prob in top_preds:
        p = parse_class_name(cls_name)
        lines.append(f"  - {p['plant_fr']} | {p['disease_fr']} : {prob * 100:.2f} %")

    lines.extend([
        "",
        "--- 2. QUANTIFICATION COMPUTER VISION (U-Net + CIE-Lab adaptatif) ---",
        f"Surface foliaire     : {total_leaf:,} px",
        f"Surface lésée        : {lesion_px:,} px",
        f"Surface saine        : {max(total_leaf - lesion_px, 0):,} px",
        f"Indice de sévérité   : {sev_ratio:.2f} %",
        f"Nombre de taches     : {nb_taches}",
        "",
        "--- 3. DÉCISION CLINIQUE & CONTEXTE AGRO-CLIMATIQUE ---",
        f"Statut               : {diag['badge']}",
        f"Stade                : {diag['stage']}",
        f"Synthèse             : {diag['description']}",
        f"Risque climatique    : {risk_lvl} (T° = {temp_in} °C, Humidité = {hum_in} %)",
        "",
        "Actions recommandées :",
    ])
    for idx, act in enumerate(diag["actions"], start=1):
        lines.append(f"  {idx}. {act}")
    lines.append("")
    lines.append("Aide à la décision uniquement : à confirmer par un technicien agricole avant tout traitement.")
    lines.append("=============================================================")
    return "\n".join(lines)


# -------------------------------------------------------------
# INITIALISATION
# -------------------------------------------------------------
inject_custom_css()

moteur = charger_moteur()
splits_stats, _, total_dataset_imgs = get_dataset_overview()
metriques = lire_metriques()

if "source_mode_radio" not in st.session_state:
    st.session_state["source_mode_radio"] = "📤 Téléverser une photo"
if st.session_state.pop("pending_demo", False):
    st.session_state["source_mode_radio"] = "🧪 Image d'exemple (image_test.JPG)"
if "test_sample_idx" not in st.session_state:
    st.session_state["test_sample_idx"] = 0

# -------------------------------------------------------------
# HERO HEADER
# -------------------------------------------------------------
st.markdown(textwrap.dedent(f"""
<div class="hero-banner">
<div class="hero-title">🌿 AgriVision AI — Détection Précoce des Maladies Foliaires</div>
<div class="hero-subtitle">
Caméra en direct, <strong>segmentation de la feuille (U-Net)</strong>, <strong>analyse des taches (OpenCV, CIE-Lab)</strong>
et <strong>identification de la maladie (MobileNet)</strong> avec suivi de la plante dans le temps.
</div>
<div class="hero-chips">
<div class="hero-chip"><strong>{len(moteur.classes)}</strong> Classes phytosanitaires</div>
<div class="hero-chip"><strong>14</strong> Espèces végétales</div>
<div class="hero-chip"><strong>3,77 M</strong> Paramètres MobileNet</div>
<div class="hero-chip"><strong>54 305</strong> Images PlantVillage</div>
</div>
</div>
""").strip(), unsafe_allow_html=True)

# -------------------------------------------------------------
# BARRE LATÉRALE (CENTRE DE CONTRÔLE)
# -------------------------------------------------------------
test_images_map = list_test_images_by_class()

with st.sidebar:
    st.markdown(textwrap.dedent("""
    <div class="sidebar-brand">
    <div class="sidebar-brand-title">⚙️ AgriVision Control</div>
    <div class="sidebar-brand-sub">Paramètres CV, seuils cliniques & climat</div>
    </div>
    """).strip(), unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">1. Source de l\'échantillon</div>', unsafe_allow_html=True)
    source_options = ["📤 Téléverser une photo", "📷 Prendre une photo (caméra)", "🧪 Image d'exemple (image_test.JPG)"]
    if test_images_map:
        source_options.append("🗂️ Explorer le jeu Test (38 classes)")

    if st.session_state["source_mode_radio"] not in source_options:
        st.session_state["source_mode_radio"] = source_options[0]

    source_mode = st.radio(
        "Mode d'entrée",
        options=source_options,
        key="source_mode_radio",
        label_visibility="collapsed",
    )

    st.markdown('<div class="sidebar-section-label">2. Sensibilité Computer Vision</div>', unsafe_allow_html=True)
    cv_sensitivity = st.select_slider(
        "Sensibilité de détection des lésions",
        options=["Faible", "Normale", "Élevée"],
        value="Normale",
        help="Ajuste l'écart de couleur accepté par rapport au tissu sain de la feuille et la taille minimale des taches.",
    )
    st.caption(V.SENSIBILITES[cv_sensitivity]["desc"])
    mode_cnn = st.radio(
        "Conditions de prise de vue", options=list(MODES), horizontal=True,
        help="Terrain : photos réelles, fond quelconque. Laboratoire : modèle d'origine, feuille seule sur fond uni.",
    )
    methode_masque = st.selectbox("Isolation de la feuille", ["U-Net", "GrabCut", "Seuils fixes"],
                                  help="Permet de comparer les trois méthodes sur la même image.")

    st.markdown('<div class="sidebar-section-label">3. Seuils Cliniques de Précocité</div>', unsafe_allow_html=True)
    early_thresh = st.slider("Seuil max Stade Précoce (%)", 1.0, 10.0, 5.0, 0.5)
    min_mod = max(early_thresh + 2.0, 10.0)
    mod_thresh = st.slider("Seuil max Stade Modéré (%)", min_mod, 45.0, max(20.0, min_mod), 1.0)

    st.markdown('<div class="sidebar-section-label">4. Simulateur Agro-Climatique</div>', unsafe_allow_html=True)
    temp_in = st.slider("Température ambiante (°C)", 5, 45, 23)
    hum_in = st.slider("Humidité relative (%)", 20, 100, 80)
    risk_lvl, risk_txt, risk_clr = compute_climate_risk(temp_in, hum_in)
    st.markdown(textwrap.dedent(f"""
    <div class="climate-card climate-{risk_clr}">
    <strong>Risque Spores : {risk_lvl}</strong><br/>
    {html.escape(risk_txt)}
    </div>
    """).strip(), unsafe_allow_html=True)


# -------------------------------------------------------------
# ONGLETS PRINCIPAUX
# -------------------------------------------------------------
tab_diag, tab_live, tab_suivi, tab_arch, tab_guide = st.tabs([
    "🔬 Diagnostic & Sévérité",
    "🎥 Caméra en direct",
    "📈 Suivi dans le temps",
    "🧠 Architecture & Performances",
    "📖 Guide Clinique & Méthodologie",
])

# =============================================================
# ONGLET 2 : CAMÉRA EN DIRECT
# =============================================================
with tab_live:
    st.markdown("**Dépistage en direct.** Présentez une feuille au centre et gardez-la immobile une seconde. "
                "Le verdict ne s'affiche qu'après plusieurs images nettes et concordantes.")
    try:
        import av
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
    except ImportError:
        st.info("Installez `streamlit-webrtc` pour le direct dans le navigateur, ou lancez `python live_camera.py`.")
    else:
        class TraitementVideo:
            def __init__(self):
                self.suivi = SuiviTempsReel(moteur, nommer=nom_court)

            def recv(self, trame):
                vue = self.suivi.traiter(trame.to_ndarray(format="rgb24"))
                return av.VideoFrame.from_ndarray(vue, format="rgb24")

        ctx = webrtc_streamer(
            key="direct", mode=WebRtcMode.SENDRECV, video_processor_factory=TraitementVideo,
            media_stream_constraints={"video": {"width": {"ideal": 1280}, "facingMode": "environment"}, "audio": False},
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            async_processing=True,
        )
        if ctx.video_processor:
            ctx.video_processor.suivi.mode = mode_cnn
            ctx.video_processor.suivi.sensibilite = cv_sensitivity
            if st.button("📸 Analyser en détail la dernière image nette"):
                nette = ctx.video_processor.suivi.derniere_nette
                if nette is None:
                    st.warning("Aucune image nette pour l'instant.")
                else:
                    r = moteur.analyser(nette, mode=mode_cnn, sensibilite=cv_sensitivity,
                                        seuil_precoce=early_thresh, seuil_modere=mod_thresh)
                    if r.statut == "rejet":
                        st.warning(r.message)
                    else:
                        c1, c2 = st.columns(2)
                        c1.image(V.dessiner(nette, r.lesions), use_container_width=True)
                        c2.markdown(f"**{nom_court(r.classe)}** ({100 * r.top[0][1]:.0f} %)\n\n{r.message}")
        st.caption("En ligne, le navigateur exige HTTPS pour accéder à la caméra ; certains réseaux demandent aussi un serveur TURN.")


# =============================================================
# ONGLET 3 : SUIVI DANS LE TEMPS
# =============================================================
with tab_suivi:
    lignes = historique.lire(HISTORIQUE_PATH)
    if not lignes:
        st.info("Aucune mesure enregistrée. Analysez une feuille, puis cliquez sur « Enregistrer la mesure ».")
    else:
        choix = st.selectbox("Plante suivie", sorted({l["plante"] for l in lignes}))
        serie = [l for l in lignes if l["plante"] == choix]
        niveau, texte = historique.tendance(serie)
        {"alerte": st.error, "ok": st.success, "info": st.info}[niveau](texte)
        st.line_chart({"Surface lésée (%)": [l["severite"] for l in serie]}, x_label="Mesure n°", y_label="%")
        st.dataframe([{"Date": l["date"], "Maladie probable": nom_court(l["classe"]), "Surface lésée (%)": l["severite"],
                       "Taches": l["taches"]} for l in serie], use_container_width=True, hide_index=True)
        with open(HISTORIQUE_PATH, "rb") as f:
            st.download_button("📥 Télécharger l'historique (.csv)", f.read(), "historique.csv", "text/csv")


# =============================================================
# ONGLET 4 : ARCHITECTURE & PERFORMANCES DU MODÈLE
# =============================================================
with tab_arch:
    st.markdown(textwrap.dedent("""
    <div class="agri-card">
    <div class="card-header-title">🏗️ Architecture Hybride : Deep Learning + Vision par Ordinateur</div>
    <p style="color:#475569; font-size:0.92rem; margin-bottom:0;">
    AgriVision associe un classifieur léger (MobileNet) à une chaîne de vision qui isole la feuille puis mesure les taches.
    Les deux résultats sont croisés : une feuille jugée saine mais tachée est signalée comme suspecte.
    </p>
    </div>
    """).strip(), unsafe_allow_html=True)

    # Dataset KPIs
    d1, d2, d3, d4 = st.columns(4)
    train_n = splits_stats.get("Train", 37997)
    valid_n = splits_stats.get("Valid", 8146)
    test_n = splits_stats.get("Test", 8162)
    tot_n = total_dataset_imgs if total_dataset_imgs > 0 else 54305

    with d1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">📚 Volume Dataset</div><div class="kpi-value">{tot_n:,}</div><div class="kpi-sub">Images RGB 256×256 px</div></div>', unsafe_allow_html=True)
    with d2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">🧩 Jeu Train (70%)</div><div class="kpi-value">{train_n:,}</div><div class="kpi-sub">Avec Data Augmentation</div></div>', unsafe_allow_html=True)
    with d3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">🧪 Validation (15%)</div><div class="kpi-value">{valid_n:,}</div><div class="kpi-sub">Contrôle EarlyStopping</div></div>', unsafe_allow_html=True)
    with d4:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">🎯 Jeu Test (15%)</div><div class="kpi-value">{test_n:,}</div><div class="kpi-sub">Tirage aléatoire</div></div>', unsafe_allow_html=True)

    st.write("")

    a_col1, a_col2 = st.columns(2)
    with a_col1:
        st.markdown(textwrap.dedent("""
        <div class="agri-card">
        <div class="card-header-title">🧠 Pipeline Deep Learning (MobileNet)</div>
        <ul style="color:#334155; font-size:0.88rem; line-height:1.65; padding-left:1.2rem;">
        <li><strong>Entrée :</strong> tenseur normalisé <code>224 × 224 × 3</code> dans <code>[0, 1]</code>.</li>
        <li><strong>Backbone :</strong> <code>MobileNet</code> pré-entraîné sur ImageNet (convolutions séparables en profondeur).</li>
        <li><strong>Tête de classification :</strong> <code>GlobalAveragePooling2D</code> → <code>Dense(512, ReLU)</code> → <code>Dropout(0.3)</code> → <code>Dense(38, Softmax)</code>.</li>
        <li><strong>Complexité totale :</strong> <strong>3 773 158 paramètres</strong>.</li>
        <li><strong>Entraînement en 2 phases :</strong> 20 époques backbone gelé (<code>Adam lr=1e-3</code>) puis 10 époques de Fine-Tuning sur les 20 dernières couches (<code>Adam lr=1e-4</code>) avec pondération <code>class_weights</code>.</li>
        </ul>
        </div>
        """).strip(), unsafe_allow_html=True)
    with a_col2:
        st.markdown(textwrap.dedent("""
        <div class="agri-card">
        <div class="card-header-title">🔬 Pipeline Computer Vision (OpenCV)</div>
        <ul style="color:#334155; font-size:0.88rem; line-height:1.65; padding-left:1.2rem;">
        <li><strong>Étape 1 — Qualité :</strong> netteté (variance du Laplacien) et exposition ; rejet des images sans feuille.</li>
        <li><strong>Étape 2 — Feuille :</strong> U-Net léger entraîné sur fonds variés ; GrabCut en secours.</li>
        <li><strong>Étape 3 — Taches :</strong> écart de couleur CIE-Lab au tissu sain <em>de la même feuille</em>, contraste local, retrait des reflets et des nervures.</li>
        <li><strong>Étape 4 — Mesure :</strong> nombre, taille et surface des taches par composantes connexes.</li>
        </ul>
        </div>
        """).strip(), unsafe_allow_html=True)

    if metriques:
        st.markdown('<div class="card-header-title">📏 Mesures comparatives (voir le rapport)</div>', unsafe_allow_html=True)
        st.dataframe(metriques["tableau"], use_container_width=True, hide_index=True)

    c_col1, c_col2 = st.columns(2)
    with c_col1:
        with st.container(border=True):
            st.markdown('<div class="card-header-title">📈 Courbes d\'Entraînement (30 époques)</div>', unsafe_allow_html=True)
            if os.path.exists(TRAINING_CURVES_PATH):
                st.image(TRAINING_CURVES_PATH, caption="Évolution de la précision et de la perte (Phase 1 + Fine-Tuning à partir de l'époque 20).", use_container_width=True)
            else:
                st.info("Fichier `training_curves.png` non trouvé.")

    with c_col2:
        with st.container(border=True):
            st.markdown('<div class="card-header-title">🟦 Matrice de Confusion (Jeu Test — 38 classes)</div>', unsafe_allow_html=True)
            if os.path.exists(CONFUSION_MATRIX_PATH):
                st.image(CONFUSION_MATRIX_PATH, caption="Modèle d'origine, 8 162 images PlantVillage (fond uni). Ce score ne reflète pas les photos de terrain.", use_container_width=True)
            else:
                st.info("Fichier `confusion_matrix.png` non trouvé.")


# =============================================================
# ONGLET 5 : GUIDE CLINIQUE & MÉTHODOLOGIE
# =============================================================
with tab_guide:
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown(textwrap.dedent(f"""
        <div class="status-banner status-green" style="height:100%;">
        <span class="status-pill pill-green">🟢 Stade 1 — Précoce</span>
        <div style="font-weight:800; color:#0F172A; margin-bottom:0.35rem;">Surface lésée &lt; {early_thresh:.1f} %</div>
        <div style="font-size:0.86rem; color:#334155; line-height:1.5;">
        Micro-lésions localisées. Intervention mécanique (effeuillage sélectif) et bio-contrôle doux souvent suffisants à ce stade.
        </div>
        </div>
        """).strip(), unsafe_allow_html=True)
    with g2:
        st.markdown(textwrap.dedent(f"""
        <div class="status-banner status-orange" style="height:100%;">
        <span class="status-pill pill-orange">🟡 Stade 2 — Modéré</span>
        <div style="font-weight:800; color:#0F172A; margin-bottom:0.35rem;">{early_thresh:.1f} % à {mod_thresh:.1f} %</div>
        <div style="font-size:0.86rem; color:#334155; line-height:1.5;">
        Foyer actif sur la feuille. Nécessite une taille sanitaire des zones nécrosées, l'arrêt de l'aspersion et un traitement curatif homologué ciblé.
        </div>
        </div>
        """).strip(), unsafe_allow_html=True)
    with g3:
        st.markdown(textwrap.dedent(f"""
        <div class="status-banner status-red" style="height:100%;">
        <span class="status-pill pill-red">🔴 Stade 3 — Critique</span>
        <div style="font-weight:800; color:#0F172A; margin-bottom:0.35rem;">Surface lésée ≥ {mod_thresh:.1f} %</div>
        <div style="font-size:0.86rem; color:#334155; line-height:1.5;">
        Atteinte sévère compromettant la photosynthèse. Isolement ou arrachage du pied, destruction des résidus et traitement préventif de voisinage.
        </div>
        </div>
        """).strip(), unsafe_allow_html=True)

    st.write("")
    st.markdown(textwrap.dedent("""
    <div class="agri-card">
    <div class="card-header-title">🔬 Fondements Colorimétriques & Agronomiques</div>
    <ul style="color:#334155; font-size:0.9rem; line-height:1.7; padding-left:1.2rem;">
    <li><strong>Excess Green Index (ExG = 2G - R - B) :</strong> met en évidence les tissus riches en chlorophylle tout en atténuant les fonds neutres (blanc, gris, sol sombre).</li>
    <li><strong>Espace perceptuel CIE-Lab :</strong> découple la luminance (<code>L*</code>) de la chrominance vert-rouge (<code>a*</code>) et bleu-jaune (<code>b*</code>), permettant d'isoler les nécroses brunes/rouilles (hausse de <code>a*</code>) et les chloroses (hausse de <code>b*</code>).</li>
    <li><strong>Simulateur Agro-Climatique :</strong> croise température et humidité relative afin d'alerter lorsque le microclimat entre dans la fenêtre optimale de sporulation (<code>HR ≥ 80 %</code> et <code>16 °C ≤ T ≤ 28 °C</code>).</li>
    </ul>
    </div>
    """).strip(), unsafe_allow_html=True)


# =============================================================
# ONGLET 1 : DIAGNOSTIC & SÉVÉRITÉ (écrit en dernier : st.stop() ne doit pas vider les autres onglets)
# =============================================================
with tab_diag:
    uploaded_img = None
    source_label = ""

    if source_mode == "📤 Téléverser une photo":
        file = st.file_uploader(
            "Téléversez une photographie de feuille (formats JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
        )
        if file is not None:
            uploaded_img = Image.open(file)
            source_label = f"Fichier téléversé ({file.name})"

    elif source_mode == "📷 Prendre une photo (caméra)":
        cliche = st.camera_input("Cadrez une seule feuille, bien au centre et bien éclairée")
        if cliche is not None:
            uploaded_img = Image.open(cliche)
            source_label = "Photo prise avec la caméra"

    elif source_mode == "🧪 Image d'exemple (image_test.JPG)":
        if os.path.exists(SAMPLE_IMG_PATH):
            uploaded_img = Image.open(SAMPLE_IMG_PATH)
            source_label = "Échantillon intégré (image_test.JPG — Fraisier)"
        else:
            st.warning("Le fichier d'exemple `image_test.JPG` est introuvable dans le répertoire du projet.")

    elif source_mode == "🗂️ Explorer le jeu Test (38 classes)" and test_images_map:
        sel_col1, sel_col2 = st.columns([3, 1])
        all_test_classes = list(test_images_map.keys())
        with sel_col1:
            selected_raw_cls = st.selectbox(
                "Sélectionnez une classe du jeu de Test indépendant :",
                options=all_test_classes,
                format_func=lambda c: f"{parse_class_name(c)['plant_fr']} — {parse_class_name(c)['disease_fr']} ({c})",
            )
        cls_files = test_images_map[selected_raw_cls]
        with sel_col2:
            st.write("")
            st.write("")
            if st.button("🎲 Image aléatoire", use_container_width=True):
                st.session_state["test_sample_idx"] = random.randint(0, len(cls_files) - 1)

        img_idx = st.session_state["test_sample_idx"] % len(cls_files)
        chosen_file = cls_files[img_idx]
        chosen_path = os.path.join(TEST_DIR, selected_raw_cls, chosen_file)
        uploaded_img = Image.open(chosen_path)
        source_label = f"Jeu Test : {selected_raw_cls} / {chosen_file}"

    if uploaded_img is not None:
        uploaded_img = ImageOps.exif_transpose(uploaded_img).convert("RGB")

    # --- ÉTAT D'ACCUEIL (AVANT CHARGEMENT) ---
    if uploaded_img is None:
        st.markdown(textwrap.dedent("""
        <div class="agri-card">
        <div class="card-header-title">👋 Bienvenue sur l'interface de diagnostic AgriVision</div>
        <p style="color:#475569; font-size:0.93rem; margin-bottom:0.2rem;">
        Importez une image ci-dessus ou choisissez un échantillon depuis la barre latérale pour déclencher simultanément la
        classification par réseau de neurones convolutifs (MobileNet) et la segmentation colorimétrique des lésions.
        </p>
        </div>
        """).strip(), unsafe_allow_html=True)

        w1, w2, w3 = st.columns(3)
        with w1:
            st.markdown(textwrap.dedent("""
            <div class="step-card">
            <div class="step-badge">1</div>
            <div style="font-weight:700; color:#0F172A; margin-bottom:0.3rem;">Acquisition de la feuille</div>
            <div style="font-size:0.85rem; color:#475569; line-height:1.45;">
            Chargez une photo, prenez-la avec la caméra, ou ouvrez l'onglet Caméra en direct.
            </div>
            </div>
            """).strip(), unsafe_allow_html=True)
        with w2:
            st.markdown(textwrap.dedent("""
            <div class="step-card">
            <div class="step-badge">2</div>
            <div style="font-weight:700; color:#0F172A; margin-bottom:0.3rem;">Reconnaissance MobileNet</div>
            <div style="font-size:0.85rem; color:#475569; line-height:1.45;">
            Les images sans feuille sont écartées, puis le modèle propose les 3 maladies les plus probables parmi 38 classes.
            </div>
            </div>
            """).strip(), unsafe_allow_html=True)
        with w3:
            st.markdown(textwrap.dedent("""
            <div class="step-card">
            <div class="step-badge">3</div>
            <div style="font-weight:700; color:#0F172A; margin-bottom:0.3rem;">Sévérité & Plan d'Action</div>
            <div style="font-size:0.85rem; color:#475569; line-height:1.45;">
            Mesure du nombre et de la surface des taches, estimation du stade et recommandations.
            </div>
            </div>
            """).strip(), unsafe_allow_html=True)

        st.write("")
        species_chips = "".join(
            f'<span class="species-chip">🌱 {html.escape(fr)}</span>'
            for fr in PLANT_TRANSLATIONS.values()
        )
        st.markdown(textwrap.dedent(f"""
        <div class="agri-card">
        <div class="card-header-title">🌍 14 Cultures Prises en Charge par le Modèle</div>
        <div>{species_chips}</div>
        </div>
        """).strip(), unsafe_allow_html=True)

        if os.path.exists(SAMPLE_IMG_PATH):
            cta_col1, cta_col2, cta_col3 = st.columns([1, 2, 1])
            with cta_col2:
                if st.button("🚀 Lancer une démonstration avec image_test.JPG", type="primary", use_container_width=True):
                    st.session_state["pending_demo"] = True
                    st.rerun()

    # --- AFFICHAGE DU DIAGNOSTIC COMPLET ---
    else:
        img_np = np.array(uploaded_img)
        with st.spinner("Analyse en cours..."):
            res = moteur.analyser(img_np, mode=mode_cnn, sensibilite=cv_sensitivity, methode=methode_masque,
                                  seuil_precoce=early_thresh, seuil_modere=mod_thresh, avec_carte=True)
        if res.statut == "rejet":
            st.warning(f"🚫 {res.message} (score « feuille » : {100 * res.score_feuille:.0f} %)")
            st.image(uploaded_img, width=420)
            st.stop()
        if not res.qualite.ok:
            st.warning(f"📷 {res.qualite.message} Le résultat ci-dessous est moins fiable.")
        if res.incertain:
            st.info("🤔 Le réseau hésite sur le nom de la maladie : comparez les 3 propositions. La mesure des taches reste utilisable.")

        top_preds = res.top
        top_class, top_conf = top_preds[0]
        parsed = parse_class_name(top_class)
        sev_ratio, total_leaf, lesion_px = res.lesions.severite, res.lesions.aire_feuille, res.lesions.aire_lesions
        diag = get_early_stage_diagnosis(res.statut, sev_ratio, res.message, early_thresh, mod_thresh)

        # 1. BANNIÈRE STATUT CLINIQUE
        clr = diag["badge_color"]
        st.markdown(textwrap.dedent(f"""
        <div class="status-banner status-{clr}">
        <span class="status-pill pill-{clr}">{diag['emoji']} {html.escape(diag['badge'])}</span>
        <div style="font-size:1.18rem; font-weight:800; color:#0F172A; margin-bottom:0.25rem;">
        {html.escape(parsed['plant_fr'])} — {html.escape(parsed['disease_fr'])}
        <span style="font-weight:500; font-size:0.9rem; color:#475569;">({html.escape(diag['stage'])})</span>
        </div>
        <div style="font-size:0.92rem; color:#334155;">{html.escape(diag['description'])}</div>
        </div>
        """).strip(), unsafe_allow_html=True)

        # 2. CARTES KPI PRINCIPALES
        conf_pct = top_conf * 100.0
        conf_label = "Confiance élevée" if conf_pct >= 85 else ("Confiance modérée" if conf_pct >= 60 else "Prédiction incertaine")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(textwrap.dedent(f"""
            <div class="kpi-card">
            <div class="kpi-label">🌱 Espèce Végétale</div>
            <div class="kpi-value">{html.escape(parsed['plant_fr'])}</div>
            <div class="kpi-sub">Classe : {html.escape(parsed['plant_en'])}</div>
            </div>
            """).strip(), unsafe_allow_html=True)
        with k2:
            st.markdown(textwrap.dedent(f"""
            <div class="kpi-card">
            <div class="kpi-label">🦠 Pathologie la plus probable</div>
            <div class="kpi-value">{html.escape(parsed['disease_fr'])}</div>
            <div class="kpi-sub">{html.escape(parsed['disease_en'])}</div>
            </div>
            """).strip(), unsafe_allow_html=True)
        with k3:
            st.markdown(textwrap.dedent(f"""
            <div class="kpi-card">
            <div class="kpi-label">🎯 Confiance MobileNet</div>
            <div class="kpi-value">{conf_pct:.1f} %</div>
            <div class="kpi-sub">{conf_label}</div>
            </div>
            """).strip(), unsafe_allow_html=True)
        with k4:
            st.markdown(textwrap.dedent(f"""
            <div class="kpi-card">
            <div class="kpi-label">📐 Surface Infectée</div>
            <div class="kpi-value">{sev_ratio:.2f} %</div>
            <div class="kpi-sub">{res.lesions.nombre} tache(s), la plus grande : {res.lesions.plus_grande:.2f} %</div>
            </div>
            """).strip(), unsafe_allow_html=True)

        st.write("")

        # 3. GALERIE COMPARATIVE & SEGMENTATION MULTI-VUES
        col_left, col_right = st.columns([1, 1.15])
        img_w, img_h = uploaded_img.size

        with col_left:
            with st.container(border=True):
                st.markdown('<div class="card-header-title">📸 Photographie d\'Origine</div>', unsafe_allow_html=True)
                st.image(uploaded_img, use_container_width=True)
                st.caption(f"Source : {source_label}  •  Résolution : {img_w} × {img_h} px")

        with col_right:
            with st.container(border=True):
                st.markdown('<div class="card-header-title">🔬 Cartographie & Segmentation Computer Vision</div>', unsafe_allow_html=True)
                view_mode = st.radio(
                    "Calque affiché",
                    ["Cartographie des lésions", "Masque de la feuille", "Masque des lésions", "Zones regardées par le réseau"],
                    horizontal=True,
                    label_visibility="collapsed",
                )
                if view_mode == "Cartographie des lésions":
                    st.image(V.dessiner(img_np, res.lesions), use_container_width=True)
                    st.caption("Contour vert : feuille. Rouge et jaune : taches détectées.")
                elif view_mode == "Masque de la feuille":
                    st.image(res.masque * 255, use_container_width=True)
                    st.caption(f"Feuille isolée par la méthode {methode_masque}.")
                elif view_mode == "Masque des lésions":
                    st.image(res.lesions.masque * 255, use_container_width=True)
                    st.caption("Taches retenues après filtrage des reflets, des nervures et du bruit.")
                else:
                    st.image(superposer_carte(img_np, res.carte), use_container_width=True)
                    st.caption("Carte d'activation de la tête Terrain : les zones claires ont le plus pesé pour la première proposition.")

                healthy_px = max(total_leaf - lesion_px, 0)
                healthy_pct = max(0.0, 100.0 - sev_ratio) if total_leaf > 0 else 0.0
                st.markdown(textwrap.dedent(f"""
                <div style="margin-top:0.5rem;">
                <div style="display:flex; justify-content:space-between; font-size:0.82rem; font-weight:600; color:#334155;">
                <span>🟢 Tissus sains : {healthy_px:,} px ({healthy_pct:.2f}%)</span>
                <span>🔴 Lésions : {lesion_px:,} px ({sev_ratio:.2f}%)</span>
                </div>
                <div class="pixel-bar-wrap">
                <div class="pixel-bar-healthy" style="width:{min(healthy_pct, 100.0):.2f}%;"></div>
                </div>
                </div>
                """).strip(), unsafe_allow_html=True)

        # 4. JAUGE CLINIQUE + TOP-3 PROBABILITÉS
        g_col, p_col = st.columns([1.05, 1])
        with g_col:
            early_w = min(max(early_thresh, 1.0), 40.0)
            mod_w = max(mod_thresh - early_thresh, 2.0)
            crit_w = max(100.0 - early_w - mod_w, 5.0)
            pin_pos = min(max(sev_ratio, 0.5), 99.5)

            st.markdown(textwrap.dedent(f"""
            <div class="agri-card">
            <div class="card-header-title">📊 Échelle Clinique de Sévérité Foliaire</div>
            <div style="font-size:0.86rem; color:#475569;">
            Positionnement de la feuille analysée (<strong>{sev_ratio:.2f} %</strong>) selon vos seuils cliniques :
            </div>
            <div class="gauge-track">
            <div class="gauge-seg-early" style="width:{early_w:.1f}%;"></div>
            <div class="gauge-seg-mod" style="width:{mod_w:.1f}%;"></div>
            <div class="gauge-seg-crit" style="width:{crit_w:.1f}%;"></div>
            <div class="gauge-pin" style="left:{pin_pos:.2f}%;"></div>
            </div>
            <div class="gauge-labels">
            <span>0% (Sain)</span>
            <span>Précoce &lt; {early_thresh:.1f}%</span>
            <span>Modéré &lt; {mod_thresh:.1f}%</span>
            <span>Critique 100%</span>
            </div>
            </div>
            """).strip(), unsafe_allow_html=True)

        with p_col:
            prob_rows_html = []
            for rank, (cls_name, prob) in enumerate(top_preds):
                p_info = parse_class_name(cls_name)
                pct = prob * 100.0
                bar_cls = "prob-fill-primary" if rank == 0 else "prob-fill-alt"
                prob_rows_html.append(
                    f'<div class="prob-row">'
                    f'<div class="prob-head">'
                    f'<span>{rank + 1}. {html.escape(p_info["plant_fr"])} — {html.escape(p_info["disease_fr"])}</span>'
                    f'<span>{pct:.2f} %</span>'
                    f'</div>'
                    f'<div class="prob-track"><div class="{bar_cls}" style="width:{max(pct, 1.0):.2f}%;"></div></div>'
                    f'</div>'
                )
            st.markdown(textwrap.dedent(f"""
            <div class="agri-card">
            <div class="card-header-title">🧠 Top-3 des Prédictions (MobileNet Softmax)</div>
            {"".join(prob_rows_html)}
            </div>
            """).strip(), unsafe_allow_html=True)

        # 5. PLAN D'INTERVENTION AGRONOMIQUE
        st.markdown('<div class="card-header-title" style="margin-top:0.4rem;">💡 Plan d\'Intervention Agronomique Recommandé</div>', unsafe_allow_html=True)
        action_cols = st.columns(len(diag["actions"]))
        for idx, act in enumerate(diag["actions"]):
            with action_cols[idx]:
                st.markdown(textwrap.dedent(f"""
                <div class="action-card">
                <div class="action-num">Action {idx + 1}</div>
                <div class="action-body">{html.escape(act)}</div>
                </div>
                """).strip(), unsafe_allow_html=True)

        st.write("")

        # 6. CROISEMENT CLIMATIQUE & EXPORT RAPPORT
        exp_col1, exp_col2 = st.columns([2, 1])
        with exp_col1:
            with st.expander("🔍 Détails techniques du calcul & paramètres actifs"):
                preset = V.SENSIBILITES[cv_sensitivity]
                st.markdown(f"""
                - **Sévérité :** `({lesion_px:,} px lésés / {total_leaf:,} px de feuille) × 100 = {sev_ratio:.2f} %` (image réduite à 512 px)
                - **Seuils ({cv_sensitivity}) :** écart au tissu sain ≥ `{preset['k_a']}`, contraste local ≥ `{preset['k_loc']}`, jaunissement ≥ `{preset['k_b']}`
                - **Qualité :** netteté `{res.qualite.nettete:.0f}`, luminosité `{res.qualite.luminosite:.0f}` | **Score feuille :** `{res.score_feuille:.2f}`
                - **Contexte agro-climatique simulé :** `{temp_in} °C` | `{hum_in} %` d'humidité → **Risque {risk_lvl}**
                """)
        with exp_col2:
            report_txt = build_text_report(
                parsed, top_conf, top_preds, sev_ratio, total_leaf, lesion_px,
                diag, risk_lvl, temp_in, hum_in, cv_sensitivity, source_label, mode_cnn, res.lesions.nombre,
            )
            st.download_button(
                label="📥 Exporter le bilan (.txt)",
                data=report_txt.encode("utf-8"),
                file_name=f"AgriVision_Diagnostic_{parsed['plant_en'].replace(' ', '_')}.txt",
                mime="text/plain",
                use_container_width=True,
            )

        if st.session_state.pop("mesure_ok", False):
            st.success("Mesure enregistrée. Voir l'onglet « Suivi dans le temps ».")
        with st.form("form_suivi"):
            f1, f2 = st.columns([3, 1])
            plante = f1.text_input("Ajouter cette mesure au suivi d'une plante", placeholder="Ex. : Tomate rang 3, pied 12")
            f2.write("")
            if f2.form_submit_button("💾 Enregistrer la mesure", use_container_width=True):
                if plante.strip():
                    historique.ajouter(HISTORIQUE_PATH, plante, top_class, res.statut, sev_ratio, res.lesions.nombre, top_conf)
                    st.session_state["mesure_ok"] = True
                    st.rerun()
                else:
                    st.error("Donnez un nom à la plante.")
