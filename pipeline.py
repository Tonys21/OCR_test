"""
pipeline.py
-----------
Orchestrateur principal du pipeline OCR médical on-premise.

Flux complet :
  .doc  →  [doc2docx, externe]  →  .docx
  .docx →  docx_ingest          →  DocumentBundle (pages ordonnées)
  page  →  preprocess            →  image corrigée + métadonnées géom.
  image →  layout.analyze_layout →  LayoutMap (zones + bounding boxes)
  image →  GOT-OCR 2.0           →  texte brut
  image →  Moondream2             →  champs médicaux structurés
        →  label_studio_export    →  tâches Label Studio JSON

Usage :
  # Depuis un dossier de .docx
  python pipeline.py --mode docx-folder --input ./docs --output ./output

  # Depuis un dossier déjà dézippé avec sous-dossiers par document
  python pipeline.py --mode subfolders --input ./media_root --output ./output

  # Depuis un dossier media/ unique (1 document)
  python pipeline.py --mode media-folder --input ./word/media --output ./output --doc-id mon_doc

  # Depuis des images brutes (1 image = 1 page)
  python pipeline.py --mode images --input ./images --output ./output
"""

import argparse
import logging
import json
from pathlib import Path
from tqdm import tqdm

from preprocess import preprocess
from got_ocr import GOTOCRExtractor
from moondream import MoondreamStructurer
from layout import analyze_layout
from label_studio_export import make_task, export_tasks, push_to_label_studio
from docx_ingest import (
    DocumentBundle, PageImage,
    ingest_from_docx,
    ingest_from_media_folder,
    ingest_from_subfolder_structure,
    ingest_docx_folder,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s : %(message)s",
)
logger = logging.getLogger("pipeline")

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


# ─────────────────────────────────────────────────────────────────────────────
# Ingestion selon le mode
# ─────────────────────────────────────────────────────────────────────────────

def build_bundles(mode: str, input_path: str, output_dir: str, doc_id: str = None) -> list[DocumentBundle]:
    """Retourne une liste de DocumentBundle selon le mode d'entrée."""

    if mode == "docx-folder":
        return ingest_docx_folder(input_path, output_dir)

    elif mode == "docx":
        bundle = ingest_from_docx(input_path, output_dir)
        return [bundle] if bundle.page_count > 0 else []

    elif mode == "subfolders":
        return ingest_from_subfolder_structure(input_path, output_dir)

    elif mode == "media-folder":
        bundle = ingest_from_media_folder(
            media_folder=input_path,
            doc_id=doc_id,
            output_dir=output_dir,
        )
        return [bundle] if bundle.page_count > 0 else []

    elif mode == "images":
        # Mode image brutes : crée un bundle synthétique
        p = Path(input_path)
        files = sorted([
            f for f in (p.rglob("*") if p.is_dir() else [p])
            if f.suffix.lower() in SUPPORTED_EXTENSIONS
        ])
        if not files:
            logger.error(f"Aucune image trouvée : {input_path}")
            return []
        pages = [
            PageImage(page_index=i, image_path=str(f), original_name=f.name)
            for i, f in enumerate(files)
        ]
        bundle = DocumentBundle(
            doc_id=doc_id or "batch",
            source_path=input_path,
            pages=pages,
            metadata={"source_type": "raw_images"},
        )
        return [bundle]

    else:
        raise ValueError(f"Mode inconnu : {mode}")


# ─────────────────────────────────────────────────────────────────────────────
# Traitement d'une page
# ─────────────────────────────────────────────────────────────────────────────

def process_page(
    page:          PageImage,
    bundle:        DocumentBundle,
    ocr:           GOTOCRExtractor,
    structurer:    MoondreamStructurer,
    output_dir:    Path,
    binarize:      bool = True,
    debug_layout:  bool = False,
    device:        str  = "auto",
) -> dict:
    """
    Traite une page unique : prétraitement → layout → OCR → structuration.
    Retourne la tâche Label Studio.
    """
    logger.info(f"  Page {page.page_index + 1}/{bundle.page_count} : {page.original_name}")

    preprocessed_dir = output_dir / "preprocessed" / bundle.doc_id
    preprocessed_dir.mkdir(parents=True, exist_ok=True)
    preprocessed_path = preprocessed_dir / Path(page.image_path).name

    # ── 1. Prétraitement ──────────────────────────────────────────────────────
    preprocessed_img, pre_meta = preprocess(
        image_path=page.image_path,
        output_path=str(preprocessed_path),
        binarize=binarize,
    )
    logger.info(
        f"    Géométrie — perspective:{pre_meta.get('perspective_corrected', '?')} "
        f"horiz:{pre_meta.get('horizontalize_angle', 0):.1f}° "
        f"deskew:{pre_meta.get('deskew_angle', 0):.1f}°"
    )

    # ── 2. Layout ─────────────────────────────────────────────────────────────
    debug_path = None
    if debug_layout:
        debug_path = str(output_dir / "layout_debug" / bundle.doc_id / Path(page.image_path).name)

    layout_map = analyze_layout(
        preprocessed_img,
        page_index=page.page_index,
        debug_output_path=debug_path,
    )
    logger.info(
        f"    Layout : {layout_map.to_dict()['summary']}"
    )

    # ── 3. OCR GOT ────────────────────────────────────────────────────────────
    ocr_result = ocr.extract_structured(preprocessed_img)
    ocr_text   = ocr_result["raw"]
    logger.info(f"    OCR : {len(ocr_text)} caractères")

    # ── 4. Structuration Moondream ────────────────────────────────────────────
    structured = structurer.structure_medical_document(
        image=preprocessed_img,
        got_ocr_text=ocr_text,
    )
    filled = len([v for v in structured.values() if v])
    logger.info(f"    Structuration : {filled}/{len(structured)} champs")

    # ── 5. Tâche Label Studio ─────────────────────────────────────────────────
    task = make_task(
        image_path=page.image_path,
        ocr_text=ocr_text,
        structured=structured,
        layout_map=layout_map,
        doc_id=bundle.doc_id,
        page_index=page.page_index,
        page_count=bundle.page_count,
    )

    # Sauvegarde individuelle (debug)
    stem     = Path(page.image_path).stem
    task_path = output_dir / "tasks" / bundle.doc_id / f"{stem}_task.json"
    task_path.parent.mkdir(parents=True, exist_ok=True)
    with open(task_path, "w", encoding="utf-8") as f:
        json.dump(task, f, ensure_ascii=False, indent=2)

    return task


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrateur principal
# ─────────────────────────────────────────────────────────────────────────────

def run(
    mode:          str,
    input_path:    str,
    output_dir:    str,
    doc_id:        str  = None,
    model_cache:   str  = "./models",
    ls_url:        str  = "http://localhost:8080",
    ls_api_key:    str  = "",
    ls_project_id: int  = None,
    export_json:   bool = True,
    binarize:      bool = True,
    debug_layout:  bool = False,
    device:        str  = "auto",
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Ingestion ─────────────────────────────────────────────────────────────
    logger.info(f"Mode : {mode} | Source : {input_path}")
    bundles = build_bundles(mode, input_path, str(output_dir / "extracted"), doc_id)

    if not bundles:
        logger.error("Aucun document à traiter.")
        return

    total_pages = sum(b.page_count for b in bundles)
    logger.info(f"{len(bundles)} document(s), {total_pages} page(s) à traiter.")

    # ── Chargement des modèles (lazy, une seule fois) ─────────────────────────
    ocr       = GOTOCRExtractor(device=device, cache_dir=model_cache)
    structurer = MoondreamStructurer(device=device, cache_dir=model_cache)

    all_tasks = []
    errors    = []

    for bundle in bundles:
        logger.info(f"Document : {bundle.doc_id} ({bundle.page_count} pages)")

        for page in tqdm(bundle.pages, desc=f"  {bundle.doc_id}", leave=False):
            try:
                task = process_page(
                    page=page,
                    bundle=bundle,
                    ocr=ocr,
                    structurer=structurer,
                    output_dir=output_dir,
                    binarize=binarize,
                    debug_layout=debug_layout,
                    device=device,
                )
                all_tasks.append(task)

            except Exception as e:
                logger.error(f"  ❌ Erreur p.{page.page_index} ({page.original_name}) : {e}")
                errors.append({
                    "doc_id":     bundle.doc_id,
                    "page_index": page.page_index,
                    "file":       page.image_path,
                    "error":      str(e),
                })

    # ── Export ────────────────────────────────────────────────────────────────
    if all_tasks:
        if export_json:
            json_path = output_dir / "label_studio_tasks.json"
            export_tasks(all_tasks, str(json_path))

        if ls_project_id and ls_api_key:
            push_to_label_studio(all_tasks, ls_project_id, ls_url, ls_api_key)

    if errors:
        error_path = output_dir / "errors.json"
        with open(error_path, "w") as f:
            json.dump(errors, f, indent=2)
        logger.warning(f"{len(errors)} erreur(s) → {error_path}")

    logger.info(
        f"✅ Pipeline terminé — {len(all_tasks)} tâches générées, "
        f"{len(errors)} erreurs."
    )


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Pipeline OCR médical on-premise")
    parser.add_argument("--mode", required=True,
                        choices=["docx-folder", "docx", "subfolders", "media-folder", "images"],
                        help=(
                            "docx-folder : dossier de .docx | "
                            "docx : fichier .docx unique | "
                            "subfolders : sous-dossiers par document (images déjà extraites) | "
                            "media-folder : dossier word/media/ unique | "
                            "images : images brutes"
                        ))
    parser.add_argument("--input",        required=True,  help="Source (dossier ou fichier)")
    parser.add_argument("--output",       required=True,  help="Dossier de sortie")
    parser.add_argument("--doc-id",       default=None,   help="ID document (modes mono-doc)")
    parser.add_argument("--model-cache",  default="./models")
    parser.add_argument("--ls-url",       default="http://localhost:8080")
    parser.add_argument("--ls-key",       default="")
    parser.add_argument("--project-id",   type=int,       help="ID projet Label Studio")
    parser.add_argument("--export-json",  action="store_true")
    parser.add_argument("--no-binarize",  action="store_true")
    parser.add_argument("--debug-layout", action="store_true",
                        help="Sauvegarde les images annotées avec les zones détectées")
    parser.add_argument("--device",       default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    run(
        mode=args.mode,
        input_path=args.input,
        output_dir=args.output,
        doc_id=args.doc_id,
        model_cache=args.model_cache,
        ls_url=args.ls_url,
        ls_api_key=args.ls_key,
        ls_project_id=args.project_id,
        export_json=args.export_json or not args.project_id,
        binarize=not args.no_binarize,
        debug_layout=args.debug_layout,
        device=args.device,
    )


if __name__ == "__main__":
    main()
