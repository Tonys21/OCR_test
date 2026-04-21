"""
moondream.py
------------
Structuration et qualification des zones via Moondream2.
Complète GOT-OCR en identifiant les champs médicaux clés.
"""

import torch
import numpy as np
import cv2
import logging
from pathlib import Path
from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger(__name__)


# Prompts spécialisés documents médicaux
MEDICAL_PROMPTS = {
    "document_type": "What type of medical document is this? (prescription, lab report, discharge summary, consultation note, imaging report, other)",
    "patient_info": "Extract all patient information visible: name, date of birth, patient ID, gender.",
    "date": "What is the date of this document?",
    "practitioner": "Who is the doctor or practitioner? Include name, specialty, and RPPS/ADELI number if visible.",
    "diagnosis": "List all diagnoses, ICD codes, or medical conditions mentioned.",
    "medications": "List all medications with dosage, frequency, and duration if present.",
    "key_values": "Extract all numerical values with their units (lab results, measurements, scores).",
    "summary": "Provide a one-sentence summary of the main medical content of this document.",
}


class MoondreamStructurer:
    """
    Wrapper Moondream2 pour structuration de documents médicaux.
    Complète GOT-OCR avec une couche de compréhension sémantique.
    """

    MODEL_ID = "vikhyatk/moondream2"
    REVISION = "2025-01-09"  # Épingle la révision pour reproductibilité

    def __init__(self, device: str = "auto", cache_dir: str = "./models"):
        self.cache_dir = cache_dir
        self.device = self._resolve_device(device)
        self.model = None
        self.tokenizer = None
        logger.info(f"Moondream2 initialisé sur : {self.device}")

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def load(self):
        """Lazy loading du modèle."""
        if self.model is not None:
            return

        logger.info("Chargement Moondream2 ...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.MODEL_ID,
            revision=self.REVISION,
            cache_dir=self.cache_dir,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.MODEL_ID,
            trust_remote_code=True,
            revision=self.REVISION,
            cache_dir=self.cache_dir,
        ).to(self.device)
        self.model.eval()
        logger.info("Moondream2 chargé.")

    def _numpy_to_pil(self, img: np.ndarray) -> Image.Image:
        if len(img.shape) == 2:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img_rgb)

    def _encode_image(self, image: np.ndarray | str | Path | Image.Image):
        """Encode l'image une seule fois pour des requêtes multiples."""
        if isinstance(image, (str, Path)):
            pil = Image.open(str(image)).convert("RGB")
        elif isinstance(image, np.ndarray):
            pil = self._numpy_to_pil(image)
        else:
            pil = image.convert("RGB")

        with torch.no_grad():
            enc = self.model.encode_image(pil)
        return enc

    def query(self, image_enc, prompt: str) -> str:
        """Pose une question sur une image déjà encodée."""
        with torch.no_grad():
            result = self.model.answer_question(image_enc, prompt, self.tokenizer)
        return result.strip()

    def structure_medical_document(
        self,
        image: np.ndarray | str | Path | Image.Image,
        prompts: dict = None,
        got_ocr_text: str = None,
    ) -> dict:
        """
        Analyse complète d'un document médical.

        image         : image prétraitée
        prompts       : dict de prompts custom (sinon MEDICAL_PROMPTS par défaut)
        got_ocr_text  : texte brut extrait par GOT-OCR (enrichit le contexte si fourni)

        Retourne un dict structuré prêt pour Label Studio.
        """
        self.load()

        active_prompts = prompts or MEDICAL_PROMPTS
        enc = self._encode_image(image)

        results = {}
        for field, prompt in active_prompts.items():
            # Si on a le texte OCR, on peut l'injecter dans le prompt
            if got_ocr_text:
                enriched_prompt = (
                    f"Given that the OCR extracted this text: '{got_ocr_text[:500]}...'\n{prompt}"
                )
            else:
                enriched_prompt = prompt

            try:
                results[field] = self.query(enc, enriched_prompt)
            except Exception as e:
                logger.warning(f"Erreur sur le champ '{field}': {e}")
                results[field] = None

        return results
