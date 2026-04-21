"""
got_ocr.py
----------
Extraction de texte via GOT-OCR 2.0 (on-premise, HuggingFace).
Optimisé pour documents médicaux : CR, ordonnances, bilans.
"""

import torch
import numpy as np
import cv2
import logging
from pathlib import Path
from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger(__name__)


class GOTOCRExtractor:
    """
    Wrapper GOT-OCR 2.0.
    Téléchargement modèle au premier appel, puis 100% local.
    """

    MODEL_ID = "stepfun-ai/GOT-OCR2_0"

    def __init__(self, device: str = "auto", cache_dir: str = "./models"):
        """
        device : "cpu", "cuda", "auto"
        cache_dir : dossier local pour stocker le modèle (on-premise)
        """
        self.cache_dir = cache_dir
        self.device = self._resolve_device(device)
        self.model = None
        self.tokenizer = None
        logger.info(f"GOT-OCR initialisé sur : {self.device}")

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def load(self):
        """Charge le modèle en mémoire (lazy loading)."""
        if self.model is not None:
            return

        logger.info(f"Chargement GOT-OCR 2.0 depuis {self.cache_dir} ...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.MODEL_ID,
            trust_remote_code=True,
            cache_dir=self.cache_dir,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.MODEL_ID,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            device_map=self.device,
            use_safetensors=True,
            pad_token_id=self.tokenizer.eos_token_id,
            cache_dir=self.cache_dir,
        )
        self.model = self.model.eval()
        logger.info("GOT-OCR 2.0 chargé.")

    def _numpy_to_pil(self, img: np.ndarray) -> Image.Image:
        """Convertit une image numpy (gris ou BGR) en PIL RGB."""
        if len(img.shape) == 2:
            # Grayscale → RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img_rgb)

    def extract(
        self,
        image: np.ndarray | str | Path,
        ocr_type: str = "ocr",
        fine_grained_type: str = None,
    ) -> str:
        """
        Extrait le texte d'une image.

        image       : np.ndarray (sorti du prétraitement) ou chemin fichier
        ocr_type    : "ocr" (texte brut) | "format" (préserve la mise en page)
        fine_grained_type : None | "color" | "ocr" | "format" (zones spécifiques)

        Retourne le texte extrait.
        """
        self.load()

        # Gestion des formats d'entrée
        if isinstance(image, (str, Path)):
            pil_image = Image.open(str(image)).convert("RGB")
        else:
            pil_image = self._numpy_to_pil(image)

        # Sauvegarde temporaire (GOT-OCR attend un chemin ou PIL selon version)
        tmp_path = "/tmp/_got_ocr_input.png"
        pil_image.save(tmp_path)

        with torch.no_grad():
            result = self.model.chat(
                self.tokenizer,
                tmp_path,
                ocr_type=ocr_type,
            )

        return result.strip()

    def extract_structured(self, image: np.ndarray | str | Path) -> dict:
        """
        Extraction enrichie : texte brut + version mise en page.
        Utile pour les CR médicaux avec tableaux / sections.
        """
        text_raw = self.extract(image, ocr_type="ocr")
        text_formatted = self.extract(image, ocr_type="format")

        return {
            "raw": text_raw,
            "formatted": text_formatted,
        }
