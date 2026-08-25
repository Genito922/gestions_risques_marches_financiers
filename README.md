# OCR Comparatif sur Rapports Annuels BRVM : Tesseract vs Deep Learning

## Contexte

Ce projet a débuté comme un outil d'extraction automatique de données depuis les rapports
annuels PDF de la BRVM (Bourse Régionale des Valeurs Mobilières), scannés et non structurés,
pour alimenter des analyses financières.

Ce dépôt étend ce travail initial en comparant deux approches d'OCR :

- **Tesseract** — moteur OCR heuristique/modulaire, léger et rapide, adapté aux documents propres.
- **EasyOCR** — moteur basé sur des réseaux de neurones profonds (CNN + LSTM/Transformer),
  généralement plus robuste sur les mises en page complexes (tableaux financiers, colonnes multiples).

L'objectif : quantifier concrètement les compromis entre les deux approches sur des documents
financiers réels, plutôt que de se fier à des benchmarks génériques.

## Méthodologie

1. Échantillon de N rapports annuels BRVM (voir `data/pdfs/`), choisis pour leur diversité de
   mise en page (texte dense, tableaux imbriqués, en-têtes/pieds de page).
2. Conversion PDF → image (200 DPI) via `pdf2image`.
3. Prétraitement standard pour Tesseract (niveaux de gris + seuillage adaptatif via OpenCV).
4. Extraction du texte par les deux moteurs sur chaque page.
5. Mesure : temps d'exécution, nombre de mots détectés, longueur du texte extrait.

## Résultats

*(À compléter après exécution — remplacez ce paragraphe par votre tableau réel)*

| Moteur     | Temps moyen / page | Mots détectés (moy.) | Observations |
|------------|--------------------|-----------------------|---------------|
| Tesseract  | X.X s              | XXX                   | ...           |
| EasyOCR    | X.X s              | XXX                   | ...           |

**Observations qualitatives** : sur quelles pages/tableaux un moteur surperforme-t-il l'autre ?
Ajoutez 2-3 captures d'écran comparatives dans `data/output/` pour illustrer.

## Conclusion

*(Votre synthèse honnête : dans quel contexte privilégier Tesseract — rapidité, faible ressource —
et dans quel contexte privilégier une approche Deep Learning — robustesse sur mises en page complexes.)*

## Structure du projet

```
├── data/
│   ├── pdfs/           # Rapports annuels BRVM (non versionnés si volumineux)
│   └── output/         # Textes extraits + comparison_results.csv
├── scripts/
│   └── ocr_compare.py  # Script principal de comparaison
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv br_venv
source br_venv/Scripts/activate  # Windows Git Bash
pip install -r requirements.txt
```

Nécessite également le binaire Tesseract (avec le pack de langue `fra`) et Poppler installés
et accessibles dans le PATH.

## Utilisation

```bash
python scripts/ocr_compare.py --pdf_dir data/pdfs --out_dir data/output
```

## Prochaines étapes

- Ajouter PaddleOCR comme troisième point de comparaison.
- Évaluer un taux d'erreur (CER/WER) sur un sous-échantillon annoté manuellement.
- Explorer un pipeline de structuration (extraction de tableaux financiers) au-delà du texte brut.
