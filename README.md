# Pipeline OCR Médical — On-Premise

Pipeline de pré-annotation automatique pour Label Studio.
100% local, aucune donnée ne sort de l'infrastructure.

```
Image brute → Prétraitement → GOT-OCR 2.0 → Moondream2 → Label Studio
```

## Stack

| Étape | Outil | Params | Usage |
|-------|-------|--------|-------|
| Prétraitement | OpenCV + scikit-image | — | Deskew, CLAHE, Sauvola |
| OCR | GOT-OCR 2.0 | ~580M | Transcription fidèle |
| Structuration | Moondream2 | 1.8B | Champs médicaux |
| Annotation | Label Studio | — | Correction humaine |

---

## Installation

```bash
python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

Les modèles sont téléchargés automatiquement au premier lancement
dans `./models/`. Ensuite, tout tourne hors ligne.

---

## Utilisation

### Export JSON (import manuel dans Label Studio)

```bash
python pipeline.py \
  --input ./mes_documents \
  --output ./output \
  --export-json
```

Puis dans Label Studio : **Import → JSON → label_studio_tasks.json**

### Push direct vers Label Studio

```bash
python pipeline.py \
  --input ./mes_documents \
  --output ./output \
  --ls-url http://localhost:8080 \
  --ls-key <VOTRE_API_KEY> \
  --project-id 1
```

### Options

| Option | Défaut | Description |
|--------|--------|-------------|
| `--input` | — | Dossier ou image unique |
| `--output` | — | Dossier de sortie |
| `--model-cache` | `./models` | Stockage local des modèles |
| `--device` | `auto` | `auto` / `cpu` / `cuda` |
| `--no-binarize` | — | Désactive Sauvola (pour docs déjà propres) |
| `--export-json` | — | Force l'export JSON |

---

## Configuration Label Studio

Dans votre projet Label Studio, collez cette configuration XML :

```xml
<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <Header value="Transcription OCR brute"/>
  <TextArea name="transcription" toName="image" rows="6" editable="true"/>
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
  <Header value="Valeurs clés"/>
  <TextArea name="key_values" toName="image" rows="3" editable="true"/>
  <Header value="Résumé"/>
  <TextArea name="summary" toName="image" rows="2" editable="true"/>
</View>
```

---

## Structure des sorties

```
output/
├── preprocessed/          # Images après prétraitement
│   ├── doc1.png
│   └── doc2.png
├── doc1_task.json         # Tâche individuelle (debug)
├── doc2_task.json
├── label_studio_tasks.json  # Import groupé Label Studio
└── errors.json            # Erreurs éventuelles
```

---

## Notes GPU

En attendant votre GPU 32 Go, les deux modèles tournent sur CPU :
- GOT-OCR : ~15-30s / page sur CPU moderne
- Moondream2 : ~10-20s / page sur CPU moderne

Avec GPU (même modeste, 8 Go VRAM), passez en `--device cuda`
pour des temps < 2s / page.
