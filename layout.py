"""
layout.py
---------
Cartographie structurelle d'un document médical.

Détecte et délimite les zones :
  - SOURCE     : en-tête émetteur (hôpital, labo, médecin)
  - TITRE      : titre du document / type d'examen
  - CORPS      : contenu principal (paragraphes, valeurs, conclusions)
  - TABLEAU    : zones tabulaires (résultats de biologie, constantes)
  - FIGURE     : images embarquées, graphiques
  - PIED_PAGE  : pied de page (signatures, dates, numéros)

Produit des bounding boxes au format Label Studio (pourcentages relatifs)
prêtes à être injectées dans les pré-annotations.

Approche : analyse par règles + heuristiques de position/taille,
sans modèle externe — 100% on-premise, CPU uniquement.
Pour le GPU 32 Go : possibilité de basculer sur LayoutLMv3 / DocLayNet
(cf. commentaires en bas de fichier).
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Structures de données
# ─────────────────────────────────────────────────────────────────────────────

class ZoneType(str, Enum):
    SOURCE    = "source"
    TITRE     = "titre"
    CORPS     = "corps"
    TABLEAU   = "tableau"
    FIGURE    = "figure"
    PIED_PAGE = "pied_page"
    INCONNU   = "inconnu"


@dataclass
class Zone:
    """
    Zone détectée dans le document.

    x, y, w, h  : coordonnées absolues en pixels
    x_pct, y_pct, w_pct, h_pct : coordonnées relatives [0-100] pour Label Studio
    """
    zone_type:  ZoneType
    x:          int
    y:          int
    w:          int
    h:          int
    x_pct:      float = 0.0
    y_pct:      float = 0.0
    w_pct:      float = 0.0
    h_pct:      float = 0.0
    confidence: float = 1.0
    text:       Optional[str] = None   # Texte OCR associé si disponible
    contour:    Optional[np.ndarray] = field(default=None, repr=False)

    def to_label_studio_result(self, from_name: str = "bbox", to_name: str = "image") -> dict:
        """Formate la zone pour l'API Label Studio (rectanglelabels)."""
        return {
            "type": "rectanglelabels",
            "value": {
                "x":      round(self.x_pct, 2),
                "y":      round(self.y_pct, 2),
                "width":  round(self.w_pct, 2),
                "height": round(self.h_pct, 2),
                "rotation": 0,
                "rectanglelabels": [self.zone_type.value],
            },
            "from_name": from_name,
            "to_name":   to_name,
            "score":     self.confidence,
        }

    def to_dict(self) -> dict:
        return {
            "type":       self.zone_type.value,
            "x":          self.x,
            "y":          self.y,
            "w":          self.w,
            "h":          self.h,
            "x_pct":      round(self.x_pct, 2),
            "y_pct":      round(self.y_pct, 2),
            "w_pct":      round(self.w_pct, 2),
            "h_pct":      round(self.h_pct, 2),
            "confidence": self.confidence,
            "text":       self.text,
        }


@dataclass
class LayoutMap:
    """Résultat complet de l'analyse de layout."""
    zones:        list[Zone]
    image_width:  int
    image_height: int
    page_index:   int = 0

    def get_zones_by_type(self, zone_type: ZoneType) -> list[Zone]:
        return [z for z in self.zones if z.zone_type == zone_type]

    def to_dict(self) -> dict:
        return {
            "image_width":  self.image_width,
            "image_height": self.image_height,
            "page_index":   self.page_index,
            "zones":        [z.to_dict() for z in self.zones],
            "summary": {
                t.value: len(self.get_zones_by_type(t))
                for t in ZoneType if t != ZoneType.INCONNU
            },
        }

    def to_label_studio_results(self) -> list[dict]:
        """Toutes les zones au format Label Studio rectanglelabels."""
        return [z.to_label_studio_result() for z in self.zones]


# ─────────────────────────────────────────────────────────────────────────────
# Détection de blocs de contenu
# ─────────────────────────────────────────────────────────────────────────────

def detect_content_blocks(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Détecte les blocs de contenu par morphologie (dilatation horizontale
    pour fusionner les mots en lignes, puis verticale pour fusionner
    les lignes en blocs).

    Retourne une liste de (x, y, w, h) triée de haut en bas.
    """
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Binarisation rapide
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h, w = binary.shape[:2]

    # Noyau horizontal : fusionne les mots en lignes
    kw = max(w // 30, 20)
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
    dilated_h = cv2.dilate(binary, kernel_h, iterations=1)

    # Noyau vertical : fusionne les lignes proches en blocs
    kh = max(h // 80, 5)
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kh))
    dilated = cv2.dilate(dilated_h, kernel_v, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    blocks = []
    min_area = (w * h) * 0.001  # Ignore les blocs < 0.1% de la page
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        blocks.append((bx, by, bw, bh))

    # Tri de haut en bas, puis gauche à droite
    blocks.sort(key=lambda b: (b[1], b[0]))
    return blocks


def detect_tables(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Détecte les zones tabulaires par recherche de grilles de lignes
    horizontales ET verticales se croisant.

    Retourne les bounding boxes des tableaux détectés.
    """
    gray = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h, w = binary.shape[:2]

    # Lignes horizontales
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 10, 1))
    horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kh)

    # Lignes verticales
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 10))
    vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kv)

    # Intersection : zones avec à la fois des lignes H et V = tableau
    grid = cv2.add(horiz, vert)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
    grid_dilated = cv2.dilate(grid, kernel, iterations=3)

    contours, _ = cv2.findContours(grid_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    tables = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (w * h) * 0.01:  # Tableau < 1% de la page = ignoré
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        # Un vrai tableau a un ratio largeur/hauteur raisonnable
        if bw > w * 0.2 and bh > h * 0.03:
            tables.append((bx, by, bw, bh))

    return tables


def detect_figures(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Détecte les zones figures/images embarquées.

    Heuristique : zones avec forte densité de pixels non-texte
    (gradients importants sans structure de lignes de texte).
    """
    gray   = img if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w   = gray.shape[:2]

    # Gradient Sobel : élevé dans les images, bas dans le texte
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobelx**2 + sobely**2).astype(np.uint8)

    # Seuillage pour isoler les zones à fort gradient
    _, thresh = cv2.threshold(magnitude, 30, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    figures = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        bx, by, bw, bh = cv2.boundingRect(cnt)
        # Une figure est grande et approximativement carrée/rectangulaire
        if area > (w * h) * 0.02 and bw > w * 0.1 and bh > h * 0.05:
            # Exclure les blocs trop étroits (probablement du texte en colonnes)
            aspect = bw / max(bh, 1)
            if 0.3 < aspect < 5.0:
                figures.append((bx, by, bw, bh))

    return figures


# ─────────────────────────────────────────────────────────────────────────────
# Classification des blocs par position
# ─────────────────────────────────────────────────────────────────────────────

def _pct(val: float, total: int) -> float:
    return round(100.0 * val / max(total, 1), 2)


def _make_zone(zone_type: ZoneType, bbox: tuple, img_w: int, img_h: int,
               confidence: float = 0.85) -> Zone:
    x, y, w, h = bbox
    return Zone(
        zone_type=zone_type,
        x=x, y=y, w=w, h=h,
        x_pct=_pct(x, img_w),
        y_pct=_pct(y, img_h),
        w_pct=_pct(w, img_w),
        h_pct=_pct(h, img_h),
        confidence=confidence,
    )


def classify_blocks_by_position(
    blocks:  list[tuple],
    tables:  list[tuple],
    figures: list[tuple],
    img_w:   int,
    img_h:   int,
) -> list[Zone]:
    """
    Classifie chaque bloc selon sa position sur la page.

    Heuristiques médicales :
      - SOURCE   : top 15% de la page, bloc large (logo hôpital/labo)
      - TITRE    : top 30%, bloc de largeur ≥ 40% (titre du document)
      - PIED_PAGE: bottom 10%
      - TABLEAU  : zones détectées comme grilles
      - FIGURE   : zones à fort gradient non-texte
      - CORPS    : tout le reste
    """
    zones: list[Zone] = []
    assigned_areas: set[int] = set()  # indices des blocs déjà classifiés

    # 1. Tableaux détectés
    for bbox in tables:
        zones.append(_make_zone(ZoneType.TABLEAU, bbox, img_w, img_h, confidence=0.80))

    # 2. Figures détectées
    for bbox in figures:
        # Évite les doublons avec les tableaux
        bx, by, bw, bh = bbox
        overlap = any(
            abs(bx - tx) < 50 and abs(by - ty) < 50
            for tx, ty, _, _ in tables
        )
        if not overlap:
            zones.append(_make_zone(ZoneType.FIGURE, bbox, img_w, img_h, confidence=0.75))

    # 3. Blocs textuels — classification positionnelle
    source_assigned = False
    titre_assigned  = False

    for i, (bx, by, bw, bh) in enumerate(blocks):
        y_ratio = by / img_h
        w_ratio = bw / img_w
        area    = bw * bh

        # Vérifie que ce bloc ne chevauche pas un tableau ou figure déjà assigné
        in_table = any(
            bx >= tx and by >= ty and (bx + bw) <= (tx + tw) and (by + bh) <= (ty + th)
            for tx, ty, tw, th in tables
        )
        if in_table:
            assigned_areas.add(i)
            continue

        # SOURCE : dans le tiers supérieur, bloc relativement large
        if not source_assigned and y_ratio < 0.15 and w_ratio > 0.30:
            zones.append(_make_zone(ZoneType.SOURCE, (bx, by, bw, bh), img_w, img_h, 0.80))
            source_assigned = True
            assigned_areas.add(i)
            continue

        # TITRE : top 30%, large, plus grand que les blocs source typiques
        if not titre_assigned and y_ratio < 0.30 and w_ratio >= 0.40 and area > img_w * img_h * 0.005:
            zones.append(_make_zone(ZoneType.TITRE, (bx, by, bw, bh), img_w, img_h, 0.82))
            titre_assigned = True
            assigned_areas.add(i)
            continue

        # PIED DE PAGE : bottom 10%
        if (by + bh) / img_h > 0.90:
            zones.append(_make_zone(ZoneType.PIED_PAGE, (bx, by, bw, bh), img_w, img_h, 0.78))
            assigned_areas.add(i)
            continue

        # CORPS : tout le reste
        zones.append(_make_zone(ZoneType.CORPS, (bx, by, bw, bh), img_w, img_h, 0.75))

    # Trier les zones de haut en bas
    zones.sort(key=lambda z: z.y)
    return zones


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation (debug)
# ─────────────────────────────────────────────────────────────────────────────

ZONE_COLORS = {
    ZoneType.SOURCE:    (255, 165,   0),   # Orange
    ZoneType.TITRE:     (0,   255,   0),   # Vert
    ZoneType.CORPS:     (0,   120, 255),   # Bleu
    ZoneType.TABLEAU:   (255,   0, 200),   # Magenta
    ZoneType.FIGURE:    (0,   200, 200),   # Cyan
    ZoneType.PIED_PAGE: (150, 150, 150),   # Gris
    ZoneType.INCONNU:   (200,   0,   0),   # Rouge
}


def draw_layout(img: np.ndarray, layout: LayoutMap, thickness: int = 2) -> np.ndarray:
    """Dessine les bounding boxes colorées sur une copie de l'image (debug)."""
    vis = img.copy()
    if len(vis.shape) == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    for zone in layout.zones:
        color = ZONE_COLORS.get(zone.zone_type, (200, 0, 0))
        cv2.rectangle(vis, (zone.x, zone.y),
                      (zone.x + zone.w, zone.y + zone.h), color, thickness)
        label = f"{zone.zone_type.value} ({zone.confidence:.0%})"
        cv2.putText(vis, label, (zone.x + 4, zone.y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return vis


# ─────────────────────────────────────────────────────────────────────────────
# Point d'entrée principal
# ─────────────────────────────────────────────────────────────────────────────

def analyze_layout(
    img: np.ndarray,
    page_index: int = 0,
    detect_tables_flag: bool = True,
    detect_figures_flag: bool = True,
    debug_output_path: str = None,
) -> LayoutMap:
    """
    Analyse complète du layout d'une image de document.

    img              : image prétraitée (sortie de preprocess.py)
    page_index       : numéro de page dans le document (multi-pages)
    debug_output_path: si fourni, sauvegarde l'image annotée pour inspection

    Retourne un LayoutMap avec toutes les zones et leurs bounding boxes.
    """
    h, w = img.shape[:2]

    # Détection des blocs, tableaux et figures
    blocks  = detect_content_blocks(img)
    tables  = detect_tables(img)  if detect_tables_flag  else []
    figures = detect_figures(img) if detect_figures_flag else []

    logger.info(
        f"Layout p.{page_index} : {len(blocks)} blocs, "
        f"{len(tables)} tableaux, {len(figures)} figures."
    )

    # Classification
    zones = classify_blocks_by_position(blocks, tables, figures, w, h)

    layout = LayoutMap(zones=zones, image_width=w, image_height=h, page_index=page_index)

    # Visualisation debug
    if debug_output_path:
        from pathlib import Path
        annotated = draw_layout(img, layout)
        Path(debug_output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(debug_output_path, annotated)
        logger.info(f"Layout debug sauvegardé : {debug_output_path}")

    return layout


# ─────────────────────────────────────────────────────────────────────────────
# Config Label Studio pour les rectanglelabels
# ─────────────────────────────────────────────────────────────────────────────

LAYOUT_LABEL_CONFIG_XML = """
<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>

  <RectangleLabels name="bbox" toName="image">
    <Label value="source"    background="#FFA500"/>
    <Label value="titre"     background="#00FF00"/>
    <Label value="corps"     background="#0078FF"/>
    <Label value="tableau"   background="#FF00C8"/>
    <Label value="figure"    background="#00C8C8"/>
    <Label value="pied_page" background="#969696"/>
  </RectangleLabels>
</View>
"""

# ─────────────────────────────────────────────────────────────────────────────
# NOTE — Upgrade GPU (futur)
# ─────────────────────────────────────────────────────────────────────────────
#
# Avec le GPU 32 Go, remplacer analyze_layout() par :
#
#   from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
#   model = "microsoft/layoutlmv3-base"   (ou layoutlmv3-large)
#
# ou utiliser DocLayNet (dataset médical/scientifique) fine-tuné sur
# un détecteur YOLO/DETR pour une détection de zones encore plus précise.
#
# L'interface LayoutMap / Zone reste identique — seul le moteur change.
# ─────────────────────────────────────────────────────────────────────────────
