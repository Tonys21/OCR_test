"""
docx_ingest.py
--------------
Ingestion de documents .doc / .docx pour le pipeline OCR.

Flux attendu (déjà géré en amont avec doc2docx) :
  .doc  →  doc2docx  →  .docx  →  dézippage  →  word/media/

Ce module prend en charge :
  1. Extraction des images depuis un .docx directement (sans pré-dézippage)
  2. Lecture d'un dossier déjà dézippé (word/media/ existant)
  3. Reconstruction de l'ordre des pages depuis le document XML
  4. Gestion multi-pages : regroupe les images par document source
  5. Filtrage des images non-pertinentes (logos, puces, icônes trop petites)

Structure de sortie :
  DocumentBundle
    ├── doc_id        : identifiant unique du document
    ├── source_path   : chemin du .docx ou dossier source
    ├── pages         : liste ordonnée de PageImage
    │     ├── page_index  : position dans le document
    │     ├── image_path  : chemin de l'image extraite
    │     ├── rel_id      : ID de relation XML (pour debug)
    │     └── original_name : nom original dans word/media/
    └── metadata      : infos extraites du document XML
"""

import zipfile
import shutil
import logging
import hashlib
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import xml.etree.ElementTree as ET

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Structures de données
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PageImage:
    page_index:    int
    image_path:    str
    rel_id:        Optional[str] = None
    original_name: Optional[str] = None
    width:         Optional[int] = None
    height:        Optional[int] = None


@dataclass
class DocumentBundle:
    doc_id:      str
    source_path: str
    pages:       list[PageImage] = field(default_factory=list)
    metadata:    dict            = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def __repr__(self):
        return f"DocumentBundle(doc_id={self.doc_id!r}, pages={self.page_count})"


# ─────────────────────────────────────────────────────────────────────────────
# Namespaces XML Word
# ─────────────────────────────────────────────────────────────────────────────

NS = {
    "w":   "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r":   "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wp":  "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a":   "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".gif", ".emf", ".wmf"}
MIN_IMAGE_SIZE   = (50, 50)    # Pixels minimum pour considérer une image comme page
MIN_IMAGE_AREA   = 10_000      # Pixels² minimum (filtre logos/puces)


# ─────────────────────────────────────────────────────────────────────────────
# Extraction des images depuis le .docx
# ─────────────────────────────────────────────────────────────────────────────

def _doc_id_from_path(path: str) -> str:
    """Génère un ID stable à partir du chemin (hash court)."""
    return hashlib.md5(str(Path(path).resolve()).encode()).hexdigest()[:8]


def _extract_docx_to_tmp(docx_path: str, tmp_dir: Path) -> Path:
    """Dézippage du .docx dans un répertoire temporaire."""
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    with zipfile.ZipFile(docx_path, "r") as z:
        z.extractall(tmp_dir)
    return tmp_dir


def _parse_image_order_from_document_xml(doc_xml_path: Path, rels_path: Path) -> list[str]:
    """
    Lit word/document.xml et word/_rels/document.xml.rels pour reconstituer
    l'ordre d'apparition des images dans le document.

    Retourne une liste ordonnée de rId (relationship IDs).
    """
    # Chargement des relations image
    rels: dict[str, str] = {}  # rId → target filename
    if rels_path.exists():
        try:
            tree = ET.parse(rels_path)
            for rel in tree.getroot():
                rel_type = rel.get("Type", "")
                if "image" in rel_type.lower():
                    r_id     = rel.get("Id", "")
                    target   = rel.get("Target", "")
                    filename = Path(target).name
                    rels[r_id] = filename
        except ET.ParseError as e:
            logger.warning(f"Erreur parsing relationships XML : {e}")

    if not rels:
        return []

    # Parcours du document principal pour l'ordre d'apparition
    ordered_rids = []
    if doc_xml_path.exists():
        try:
            tree = ET.parse(doc_xml_path)
            root = tree.getroot()

            # Cherche tous les éléments blip (références image) dans l'ordre du document
            for elem in root.iter():
                # Inline drawings
                tag_local = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
                if tag_local == "blip":
                    r_embed = elem.get(f"{{{NS['r']}}}embed")
                    if r_embed and r_embed in rels:
                        if r_embed not in ordered_rids:
                            ordered_rids.append(r_embed)
        except ET.ParseError as e:
            logger.warning(f"Erreur parsing document.xml : {e}")

    # Complète avec les rIds non trouvés dans le XML (ordre alphabétique des rId)
    for r_id in sorted(rels.keys()):
        if r_id not in ordered_rids:
            ordered_rids.append(r_id)

    return ordered_rids


def _is_valid_page_image(image_path: Path) -> tuple[bool, int, int]:
    """
    Vérifie qu'une image est suffisamment grande pour être une page de document
    (filtre logos, puces, icônes embarquées).

    Retourne (valide, largeur, hauteur).
    """
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            return False, 0, 0
        h, w = img.shape[:2]
        if w < MIN_IMAGE_SIZE[0] or h < MIN_IMAGE_SIZE[1]:
            return False, w, h
        if w * h < MIN_IMAGE_AREA:
            return False, w, h
        return True, w, h
    except Exception:
        return False, 0, 0


def _natural_sort_key(path: Path) -> list:
    """Tri naturel pour image1, image2, ..., image10 (pas image1, image10, image2)."""
    parts = re.split(r"(\d+)", path.stem)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


# ─────────────────────────────────────────────────────────────────────────────
# Modes d'ingestion
# ─────────────────────────────────────────────────────────────────────────────

def ingest_from_docx(
    docx_path: str,
    output_dir: str,
    min_width:  int = 200,
    min_height: int = 200,
) -> DocumentBundle:
    """
    Extrait les images d'un fichier .docx en respectant l'ordre du document.

    docx_path  : chemin vers le .docx
    output_dir : dossier où copier les images extraites (organisées par doc_id)
    """
    docx_path = Path(docx_path)
    doc_id    = _doc_id_from_path(str(docx_path))
    out_dir   = Path(output_dir) / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(output_dir) / f"_tmp_{doc_id}"
    bundle  = DocumentBundle(
        doc_id=doc_id,
        source_path=str(docx_path),
        metadata={"original_filename": docx_path.name},
    )

    try:
        _extract_docx_to_tmp(str(docx_path), tmp_dir)

        media_dir = tmp_dir / "word" / "media"
        if not media_dir.exists():
            logger.warning(f"Pas de dossier media dans {docx_path.name} — document sans images ?")
            return bundle

        doc_xml  = tmp_dir / "word" / "document.xml"
        rels_xml = tmp_dir / "word" / "_rels" / "document.xml.rels"
        ordered_rids = _parse_image_order_from_document_xml(doc_xml, rels_xml)

        # Construction du mapping rId → fichier image
        rels_map: dict[str, Path] = {}
        if rels_xml.exists():
            try:
                tree = ET.parse(rels_xml)
                for rel in tree.getroot():
                    if "image" in rel.get("Type", "").lower():
                        r_id   = rel.get("Id", "")
                        target = rel.get("Target", "")
                        img_path = tmp_dir / "word" / target.lstrip("/")
                        if not img_path.exists():
                            img_path = media_dir / Path(target).name
                        if img_path.exists():
                            rels_map[r_id] = img_path
            except ET.ParseError:
                pass

        # Ordre des fichiers image : d'abord via rIds, puis tri naturel du reste
        ordered_files: list[tuple[Optional[str], Path]] = []
        seen_files: set[str] = set()

        for r_id in ordered_rids:
            if r_id in rels_map:
                f = rels_map[r_id]
                if str(f) not in seen_files:
                    ordered_files.append((r_id, f))
                    seen_files.add(str(f))

        # Ajoute les fichiers non référencés dans les rIds (tri naturel)
        all_media = sorted(
            [f for f in media_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS],
            key=_natural_sort_key,
        )
        for f in all_media:
            if str(f) not in seen_files:
                ordered_files.append((None, f))
                seen_files.add(str(f))

        # Filtrage et copie
        page_idx = 0
        for r_id, src_file in ordered_files:
            if src_file.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            valid, w, h = _is_valid_page_image(src_file)
            if not valid or w < min_width or h < min_height:
                logger.debug(f"Image filtrée (trop petite) : {src_file.name} ({w}×{h})")
                continue

            dest = out_dir / f"page_{page_idx:04d}{src_file.suffix.lower()}"
            shutil.copy2(src_file, dest)

            bundle.pages.append(PageImage(
                page_index=page_idx,
                image_path=str(dest),
                rel_id=r_id,
                original_name=src_file.name,
                width=w,
                height=h,
            ))
            page_idx += 1

        bundle.metadata["page_count"] = page_idx
        logger.info(f"docx ingéré : {docx_path.name} → {page_idx} pages ({doc_id})")

    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)

    return bundle


def ingest_from_media_folder(
    media_folder: str,
    doc_id: str = None,
    output_dir: str = None,
    min_width:  int = 200,
    min_height: int = 200,
) -> DocumentBundle:
    """
    Ingère les images depuis un dossier word/media/ déjà dézippé.

    Utilise le tri naturel des noms de fichiers pour reconstituer l'ordre.
    Compatible avec la convention doc2docx + dézippage manuel.

    media_folder : chemin vers le dossier contenant les images
    doc_id       : identifiant du document (auto-généré si None)
    output_dir   : si fourni, copie les images dans un sous-dossier organisé
    """
    media_folder = Path(media_folder)
    doc_id = doc_id or _doc_id_from_path(str(media_folder))

    bundle = DocumentBundle(
        doc_id=doc_id,
        source_path=str(media_folder),
        metadata={"source_type": "media_folder"},
    )

    image_files = sorted(
        [f for f in media_folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS],
        key=_natural_sort_key,
    )

    if not image_files:
        logger.warning(f"Aucune image trouvée dans : {media_folder}")
        return bundle

    out_dir = None
    if output_dir:
        out_dir = Path(output_dir) / doc_id
        out_dir.mkdir(parents=True, exist_ok=True)

    page_idx = 0
    for src_file in image_files:
        valid, w, h = _is_valid_page_image(src_file)
        if not valid or w < min_width or h < min_height:
            logger.debug(f"Image filtrée : {src_file.name} ({w}×{h})")
            continue

        if out_dir:
            dest = out_dir / f"page_{page_idx:04d}{src_file.suffix.lower()}"
            shutil.copy2(src_file, dest)
            final_path = str(dest)
        else:
            final_path = str(src_file)

        bundle.pages.append(PageImage(
            page_index=page_idx,
            image_path=final_path,
            original_name=src_file.name,
            width=w,
            height=h,
        ))
        page_idx += 1

    bundle.metadata["page_count"] = page_idx
    logger.info(f"Dossier media ingéré : {media_folder.name} → {page_idx} pages ({doc_id})")
    return bundle


def ingest_from_subfolder_structure(
    root_folder: str,
    output_dir:  str,
    min_width:   int = 200,
    min_height:  int = 200,
) -> list[DocumentBundle]:
    """
    Ingère tous les documents depuis une structure en sous-dossiers.

    Structure attendue (images déjà groupées par document) :
      root_folder/
        ├── document_A/   ← 1 sous-dossier = 1 document
        │     ├── image1.png
        │     └── image2.png
        ├── document_B/
        │     └── image1.png
        └── ...

    Retourne une liste de DocumentBundle (un par sous-dossier).
    """
    root   = Path(root_folder)
    subdirs = sorted([d for d in root.iterdir() if d.is_dir()])

    if not subdirs:
        logger.warning(f"Aucun sous-dossier trouvé dans : {root_folder}")
        return []

    bundles = []
    for subdir in subdirs:
        doc_id = subdir.name
        bundle = ingest_from_media_folder(
            media_folder=str(subdir),
            doc_id=doc_id,
            output_dir=output_dir,
            min_width=min_width,
            min_height=min_height,
        )
        if bundle.page_count > 0:
            bundles.append(bundle)

    logger.info(f"Ingestion dossiers : {len(bundles)} documents, "
                f"{sum(b.page_count for b in bundles)} pages au total.")
    return bundles


def ingest_docx_folder(
    docx_folder: str,
    output_dir:  str,
    min_width:   int = 200,
    min_height:  int = 200,
) -> list[DocumentBundle]:
    """
    Ingère tous les .docx d'un dossier.

    docx_folder : dossier contenant les fichiers .docx
    output_dir  : dossier de sortie pour les images extraites
    """
    docx_folder = Path(docx_folder)
    docx_files  = sorted(docx_folder.glob("*.docx"))

    if not docx_files:
        logger.warning(f"Aucun .docx trouvé dans : {docx_folder}")
        return []

    bundles = []
    for docx_file in docx_files:
        bundle = ingest_from_docx(
            docx_path=str(docx_file),
            output_dir=output_dir,
            min_width=min_width,
            min_height=min_height,
        )
        if bundle.page_count > 0:
            bundles.append(bundle)

    logger.info(f"Ingestion .docx : {len(bundles)} documents traités.")
    return bundles
