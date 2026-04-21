"""
label_studio_export.py
----------------------
Génère des pré-annotations au format Label Studio JSON.
Inclut :
  - Transcription OCR brute (GOT-OCR)
  - Champs structurés médicaux (Moondream)
  - Bounding boxes de layout (source / titre / corps / tableau / figure)
  - Support multi-pages (une tâche par page, liées par doc_id)
"""

import json
import uuid
from pathlib import Path
from datetime import datetime
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from layout import LayoutMap


def make_task(
    image_path:   str,
    ocr_text:     str,
    structured:   dict,
    layout_map:   Optional["LayoutMap"] = None,
    image_url:    Optional[str] = None,
    doc_id:       Optional[str] = None,
    page_index:   int = 0,
    page_count:   int = 1,
    score:        float = 0.8,
) -> dict:
    """
    Construit une tâche Label Studio avec pré-annotations complètes.

    image_path  : chemin local de l'image source
    ocr_text    : texte brut extrait par GOT-OCR
    structured  : dict de champs structurés (Moondream)
    layout_map  : zones détectées (layout.py) — None si non disponible
    image_url   : URL accessible par Label Studio (sinon chemin local)
    doc_id      : identifiant du document parent (multi-pages)
    page_index  : numéro de page (0-based)
    page_count  : nombre total de pages du document
    score       : confiance globale de la prédiction automatique
    """
    source = image_url or f"file://{Path(image_path).resolve()}"
    results = []

    # ── Transcription OCR brute ───────────────────────────────────────────────
    results.append({
        "id": str(uuid.uuid4())[:8],
        "type": "textarea",
        "value": {"text": [ocr_text]},
        "from_name": "transcription",
        "to_name": "image",
    })

    # ── Champs structurés médicaux ────────────────────────────────────────────
    field_mapping = {
        "document_type": "document_type",
        "patient_info":  "patient_info",
        "date":          "document_date",
        "practitioner":  "practitioner",
        "diagnosis":     "diagnosis",
        "medications":   "medications",
        "key_values":    "key_values",
        "summary":       "summary",
    }
    for src_field, ls_field in field_mapping.items():
        value = structured.get(src_field)
        if value:
            results.append({
                "id": str(uuid.uuid4())[:8],
                "type": "textarea",
                "value": {"text": [value]},
                "from_name": ls_field,
                "to_name": "image",
            })

    # ── Bounding boxes de layout ──────────────────────────────────────────────
    if layout_map and layout_map.zones:
        for zone in layout_map.zones:
            results.append(zone.to_label_studio_result(
                from_name="bbox",
                to_name="image",
            ))

    task = {
        "id": str(uuid.uuid4()),
        "data": {
            "image":      source,
            "file_name":  Path(image_path).name,
            "doc_id":     doc_id or Path(image_path).stem,
            "page_index": page_index,
            "page_count": page_count,
            "processed_at": datetime.now().isoformat(),
        },
        "predictions": [
            {
                "model_version": "got-ocr2+moondream2+layout",
                "score": score,
                "result": results,
            }
        ],
        "meta": {
            "structured":   structured,
            "ocr_char_count": len(ocr_text),
            "layout_zones": layout_map.to_dict() if layout_map else None,
        },
    }

    return task


def export_tasks(tasks: list[dict], output_path: str) -> str:
    """Sauvegarde les tâches en JSON importable dans Label Studio."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)
    print(f"✅ {len(tasks)} tâches exportées → {output_path}")
    return str(output_path)


def push_to_label_studio(
    tasks:      list[dict],
    project_id: int,
    ls_url:     str = "http://localhost:8080",
    api_key:    str = "",
) -> dict:
    """Pousse les tâches via l'API Label Studio (on-premise)."""
    try:
        from label_studio_sdk import Client
    except ImportError:
        raise ImportError("pip install label-studio-sdk")

    ls      = Client(url=ls_url, api_key=api_key)
    project = ls.get_project(project_id)
    imported = project.import_tasks(tasks)
    print(f"✅ {len(tasks)} tâches importées dans le projet #{project_id}")
    return imported


# ─────────────────────────────────────────────────────────────────────────────
# Config Label Studio complète (texte + layout)
# ─────────────────────────────────────────────────────────────────────────────

FULL_LABEL_CONFIG_XML = """
<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>

  <!-- ── Layout : bounding boxes ── -->
  <Header value="Zones du document"/>
  <RectangleLabels name="bbox" toName="image">
    <Label value="source"    background="#FFA500" hint="En-tête source (hôpital, labo...)"/>
    <Label value="titre"     background="#00CC44" hint="Titre / type d'examen"/>
    <Label value="corps"     background="#0078FF" hint="Corps du texte principal"/>
    <Label value="tableau"   background="#CC00CC" hint="Tableau de résultats"/>
    <Label value="figure"    background="#00AAAA" hint="Image / graphique"/>
    <Label value="pied_page" background="#888888" hint="Pied de page"/>
  </RectangleLabels>

  <!-- ── OCR brut ── -->
  <Header value="Transcription OCR brute"/>
  <TextArea name="transcription" toName="image"
            placeholder="Texte extrait automatiquement..."
            rows="6" editable="true"/>

  <!-- ── Champs médicaux structurés ── -->
  <Header value="Type de document"/>
  <TextArea name="document_type" toName="image" rows="1" editable="true"/>

  <Header value="Informations patient"/>
  <TextArea name="patient_info" toName="image" rows="2" editable="true"/>

  <Header value="Date du document"/>
  <TextArea name="document_date" toName="image" rows="1" editable="true"/>

  <Header value="Praticien"/>
  <TextArea name="practitioner" toName="image" rows="2" editable="true"/>

  <Header value="Diagnostics"/>
  <TextArea name="diagnosis" toName="image" rows="3" editable="true"/>

  <Header value="Médicaments"/>
  <TextArea name="medications" toName="image" rows="3" editable="true"/>

  <Header value="Valeurs clés (biologie, constantes...)"/>
  <TextArea name="key_values" toName="image" rows="3" editable="true"/>

  <Header value="Résumé"/>
  <TextArea name="summary" toName="image" rows="2" editable="true"/>
</View>
"""


def print_label_config():
    print(FULL_LABEL_CONFIG_XML)
