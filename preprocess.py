"""
preprocess.py
-------------
Amélioration qualité image avant OCR.

Ordre des étapes :
  0. Transformations géométriques
       - Correction perspective  (doc photographié en biais)
       - Redressement homographique (courbure scan de livre)
       - Horizontalisation large  (scan tordu, grands angles)
  1. Suppression bordures parasites  ← APRÈS géométrie
  2. Deskew fin (résiduel ≤ 10°)
  3. Normalisation DPI (optionnelle)
  4. Débruitage
  5. Contraste CLAHE
  6. Binarisation Sauvola
"""

import cv2
import numpy as np
from pathlib import Path
from skimage.filters import threshold_sauvola
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Utilitaires
# ─────────────────────────────────────────────────────────────────────────────

def load_image(image_path: str) -> np.ndarray:
    """Charge une image en BGR (OpenCV)."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Impossible de charger : {image_path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Ordonne 4 points : haut-gauche, haut-droite, bas-droite, bas-gauche."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


# ─────────────────────────────────────────────────────────────────────────────
# ÉTAPE 0 — Transformations géométriques
# ─────────────────────────────────────────────────────────────────────────────

def correct_perspective(img: np.ndarray, margin: int = 10) -> tuple[np.ndarray, bool]:
    """
    Détecte le contour du document (quadrilatère) et applique une
    transformation homographique pour ramener les 4 coins sur un
    rectangle droit.

    Cas typique : photo smartphone prise de biais.
    Retourne (image_corrigée, correction_appliquée).
    """
    gray = to_grayscale(img)
    h, w = gray.shape[:2]

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 30, 100)
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img, False

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    doc_contour = None
    for cnt in contours[:5]:
        peri  = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.contourArea(cnt) > 0.20 * h * w:
            doc_contour = approx
            break

    if doc_contour is None:
        logger.debug("Perspective : pas de quadrilatère document, image inchangée.")
        return img, False

    pts  = doc_contour.reshape(4, 2).astype(np.float32)
    rect = _order_points(pts)
    tl, tr, br, bl = rect

    width  = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))

    dst = np.array([
        [margin,         margin],
        [width - margin, margin],
        [width - margin, height - margin],
        [margin,         height - margin],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(img, M, (width, height),
                                  flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
    logger.info("Perspective : correction homographique appliquée.")
    return warped, True


def correct_book_curvature(img: np.ndarray, segments: int = 10) -> np.ndarray:
    """
    Redresse la courbure des pages de livre scannées (bombement de reliure).

    Principe : mesure le décalage vertical du centre de masse du texte
    dans N bandes verticales, modélise la courbe par un polynôme de degré 2,
    puis applique une carte de déformation (remap) pour aplatir la page.

    segments : nombre de bandes pour l'estimation (plus = plus précis, plus lent).
    """
    gray = to_grayscale(img)
    h, w = gray.shape[:2]

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    band_w     = w // segments
    y_centers  = []
    x_positions = []

    for i in range(segments):
        x_start = i * band_w
        x_end   = min((i + 1) * band_w, w)
        band    = binary[:, x_start:x_end]
        proj    = band.sum(axis=1).astype(np.float32)
        if proj.sum() == 0:
            continue
        y_idx   = np.arange(h, dtype=np.float32)
        y_center = float(np.sum(y_idx * proj) / np.sum(proj))
        y_centers.append(y_center)
        x_positions.append((x_start + x_end) / 2.0)

    if len(y_centers) < 4:
        logger.debug("Courbure livre : pas assez de points, image inchangée.")
        return img

    x_arr  = np.array(x_positions)
    y_arr  = np.array(y_centers)
    coeffs = np.polyfit(x_arr, y_arr, 2)
    poly   = np.poly1d(coeffs)
    y_ref  = poly(w / 2)

    map_x  = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    map_y  = np.zeros((h, w), dtype=np.float32)
    for x in range(w):
        offset = float(y_ref - poly(x))
        map_y[:, x] = np.arange(h, dtype=np.float32) - offset

    remapped = cv2.remap(img, map_x, map_y,
                          interpolation=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)

    amplitude = float(np.max(np.abs(y_arr - poly(x_arr))))
    logger.info(f"Courbure livre : correction appliquée (amplitude max {amplitude:.1f}px).")
    return remapped


def horizontalize_text(img: np.ndarray, max_angle: float = 45.0) -> tuple[np.ndarray, float]:
    """
    Horizontalisation du texte pour les scans fortement tordus (grands angles).

    Méthode : balayage angulaire [-max_angle, +max_angle] par pas de 1°.
    On retient l'angle qui maximise la variance de la projection horizontale
    (lignes de texte bien séparées = variance maximale).

    Complémentaire de deskew() qui ne gère que [-10°, +10°] via Hough.
    """
    gray = to_grayscale(img)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    best_angle = 0.0
    best_score = -1.0
    h, w       = binary.shape[:2]
    center     = (w // 2, h // 2)

    for angle in np.arange(-max_angle, max_angle + 1, 1.0):
        M       = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(binary, M, (w, h),
                                  flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        score = float(np.var(rotated.sum(axis=1).astype(np.float64)))
        if score > best_score:
            best_score = score
            best_angle = angle

    if abs(best_angle) < 0.5:
        logger.debug(f"Horizontalisation : angle négligeable ({best_angle:.2f}°).")
        return img, best_angle

    M         = cv2.getRotationMatrix2D((img.shape[1] // 2, img.shape[0] // 2), best_angle, 1.0)
    corrected = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                                flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REPLICATE)
    logger.info(f"Horizontalisation : correction de {best_angle:.2f}°.")
    return corrected, best_angle


def apply_geometric_corrections(
    img: np.ndarray,
    correct_persp: bool = True,
    correct_curvature: bool = True,
    horizontalize: bool = True,
    max_horiz_angle: float = 45.0,
) -> tuple[np.ndarray, dict]:
    """
    Applique les trois corrections géométriques dans l'ordre optimal :
      1. Perspective   → corrige la prise de vue globale
      2. Courbure      → corrige les déformations locales de reliure
      3. Horizontalisation → corrige les rotations résiduelles larges
    """
    meta = {}

    if correct_persp:
        img, applied = correct_perspective(img)
        meta["perspective_corrected"] = applied

    if correct_curvature:
        img = correct_book_curvature(img)
        meta["curvature_corrected"] = True

    if horizontalize:
        img, angle = horizontalize_text(img, max_angle=max_horiz_angle)
        meta["horizontalize_angle"] = angle

    return img, meta


# ─────────────────────────────────────────────────────────────────────────────
# ÉTAPE 1 — Suppression des bordures parasites
# ─────────────────────────────────────────────────────────────────────────────

def remove_borders(img: np.ndarray, border_px: int = 10) -> np.ndarray:
    """
    Supprime une bordure fixe autour de l'image.
    Appelé APRÈS les transformations géométriques.
    """
    h, w = img.shape[:2]
    t = min(border_px, h // 10)
    l = min(border_px, w // 10)
    return img[t:h - t, l:w - l]


def auto_crop_content(img: np.ndarray, padding: int = 15) -> np.ndarray:
    """
    Crop automatique sur la zone de contenu (supprime les larges marges blanches).
    Complète remove_borders() pour les scans très margés.
    """
    gray = to_grayscale(img)
    _, binary = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
    coords = cv2.findNonZero(binary)
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    ih, iw = img.shape[:2]
    return img[max(0, y - padding):min(ih, y + h + padding),
               max(0, x - padding):min(iw, x + w + padding)]


# ─────────────────────────────────────────────────────────────────────────────
# ÉTAPES 2-6 — Traitements qualité image
# ─────────────────────────────────────────────────────────────────────────────

def deskew(img: np.ndarray, max_angle: float = 10.0) -> tuple[np.ndarray, float]:
    """Correction fine résiduelle [-10°, +10°] via transformée de Hough."""
    edges = cv2.Canny(img, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                             threshold=100,
                             minLineLength=img.shape[1] // 4,
                             maxLineGap=20)
    if lines is None:
        return img, 0.0

    angles = [
        np.degrees(np.arctan2(y2 - y1, x2 - x1))
        for x1, y1, x2, y2 in lines[:, 0]
        if x2 != x1 and abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) < max_angle
    ]
    if not angles:
        return img, 0.0

    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.5:
        return img, median_angle

    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), median_angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h),
                              flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    logger.info(f"Deskew fin : {median_angle:.2f}°")
    return rotated, median_angle


def denoise(img: np.ndarray, strength: int = 10) -> np.ndarray:
    return cv2.fastNlMeansDenoising(img, h=strength, templateWindowSize=7, searchWindowSize=21)


def enhance_contrast_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    return clahe.apply(img)


def binarize_sauvola(img: np.ndarray, window_size: int = 25, k: float = 0.2) -> np.ndarray:
    thresh = threshold_sauvola(img, window_size=window_size, k=k)
    return (img > thresh).astype(np.uint8) * 255


def normalize_dpi(img: np.ndarray, target_dpi: int = 300, source_dpi: int = None) -> np.ndarray:
    """
    Normalise la résolution.
    Sans source_dpi, applique un upscale ×2 si l'image semble sous 150 DPI
    (heuristique : hauteur < 1000px pour un A4).
    """
    h, w = img.shape[:2]
    if source_dpi and source_dpi != target_dpi:
        scale  = target_dpi / source_dpi
        new_w, new_h = int(w * scale), int(h * scale)
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        img    = cv2.resize(img, (new_w, new_h), interpolation=interp)
        logger.info(f"DPI normalisé : {source_dpi} → {target_dpi}")
    elif h < 1000 or w < 700:
        img = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        logger.info(f"DPI upscale heuristique ×2 ({w}×{h} → {w*2}×{h*2})")
    return img


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrateur principal
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(
    image_path: str,
    output_path: str = None,
    # Géométrie
    correct_perspective_flag: bool = True,
    correct_curvature_flag:   bool = True,
    horizontalize_flag:       bool = True,
    max_horiz_angle:          float = 45.0,
    # Bordures
    remove_border:   bool = True,
    border_px:       int  = 10,
    auto_crop:       bool = False,
    # DPI
    normalize_resolution: bool = False,
    source_dpi:           int  = None,
    target_dpi:           int  = 300,
    # Qualité
    denoise_strength: int   = 10,
    clahe_clip:       float = 2.0,
    # Binarisation
    binarize:       bool  = True,
    sauvola_window: int   = 25,
    sauvola_k:      float = 0.2,
) -> tuple[np.ndarray, dict]:
    """
    Pipeline complet de prétraitement image.

    Retourne (image_traitée, métadonnées).
    """
    meta = {"source": str(image_path)}
    img  = load_image(image_path)
    meta["original_size"] = img.shape[:2]

    # 0. Transformations géométriques (AVANT tout le reste)
    img, geo_meta = apply_geometric_corrections(
        img,
        correct_persp=correct_perspective_flag,
        correct_curvature=correct_curvature_flag,
        horizontalize=horizontalize_flag,
        max_horiz_angle=max_horiz_angle,
    )
    meta.update(geo_meta)

    # 1. Suppression bordures (APRÈS géométrie)
    gray = to_grayscale(img)
    if remove_border:
        gray = remove_borders(gray, border_px=border_px)
    if auto_crop:
        gray = auto_crop_content(gray)

    # 2. Deskew fin
    gray, deskew_angle = deskew(gray)
    meta["deskew_angle"] = deskew_angle

    # 3. Normalisation DPI
    if normalize_resolution:
        gray = normalize_dpi(gray, target_dpi=target_dpi, source_dpi=source_dpi)

    # 4. Débruitage
    denoised = denoise(gray, strength=denoise_strength)

    # 5. Contraste CLAHE
    contrasted = enhance_contrast_clahe(denoised, clip_limit=clahe_clip)

    # 6. Binarisation Sauvola
    result = binarize_sauvola(contrasted, window_size=sauvola_window, k=sauvola_k) \
             if binarize else contrasted

    meta["output_size"] = result.shape[:2]

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), result)
        meta["saved_to"] = str(output_path)

    return result, meta
