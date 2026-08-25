"""
Comparaison Tesseract (OCR heuristique) vs EasyOCR (Deep Learning)
sur les rapports annuels PDF de la BRVM.

Usage:
    python scripts/ocr_compare.py --pdf_dir data/pdfs --out_dir data/output

Pour chaque PDF du dossier d'entrée:
  1. Convertit chaque page en image (pdf2image)
  2. Lance Tesseract sur l'image
  3. Lance EasyOCR sur la même image
  4. Mesure temps d'exécution, nombre de mots détectés, longueur du texte
  5. Sauvegarde le texte extrait de chaque moteur + un CSV récapitulatif
"""

import argparse
import time
from pathlib import Path

import cv2
import pandas as pd
import pytesseract
from pdf2image import convert_from_path
from tqdm import tqdm

# EasyOCR est importé plus bas pour permettre --engines tesseract seul
# sans nécessiter le téléchargement de son modèle si non utilisé.


def preprocess_image(pil_image):
    """Prétraitement simple: niveaux de gris + seuillage adaptatif.
    Améliore généralement les résultats de Tesseract sur des scans."""
    img = cv2.cvtColor(
        __import__("numpy").array(pil_image), cv2.COLOR_RGB2GRAY
    )
    img = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )
    return img


def run_tesseract(image, lang="fra"):
    start = time.time()
    text = pytesseract.image_to_string(image, lang=lang)
    elapsed = time.time() - start
    return text, elapsed


def run_easyocr(reader, image_path):
    start = time.time()
    result = reader.readtext(str(image_path), detail=0, paragraph=True)
    elapsed = time.time() - start
    return "\n".join(result), elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf_dir", default="data/pdfs")
    parser.add_argument("--out_dir", default="data/output")
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["tesseract", "easyocr"],
        choices=["tesseract", "easyocr"],
    )
    parser.add_argument("--lang_tesseract", default="fra")
    parser.add_argument("--lang_easyocr", default="fr")
    args = parser.parse_args()

    pdf_dir = Path(args.pdf_dir)
    out_dir = Path(args.out_dir)
    (out_dir / "texts").mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"Aucun PDF trouvé dans {pdf_dir}. Placez vos rapports BRVM ici.")
        return

    easyocr_reader = None
    if "easyocr" in args.engines:
        import easyocr

        print("Chargement du modèle EasyOCR (première fois: téléchargement)...")
        easyocr_reader = easyocr.Reader([args.lang_easyocr], gpu=False)

    rows = []

    for pdf_path in pdf_files:
        print(f"\n=== {pdf_path.name} ===")
        pages = convert_from_path(str(pdf_path), dpi=200)

        for page_num, page_img in enumerate(tqdm(pages, desc="pages"), start=1):
            base_name = f"{pdf_path.stem}_p{page_num}"

            if "tesseract" in args.engines:
                pre_img = preprocess_image(page_img)
                tess_text, tess_time = run_tesseract(pre_img, args.lang_tesseract)
                (out_dir / "texts" / f"{base_name}_tesseract.txt").write_text(
                    tess_text, encoding="utf-8"
                )
                rows.append(
                    {
                        "file": pdf_path.name,
                        "page": page_num,
                        "engine": "tesseract",
                        "time_sec": round(tess_time, 2),
                        "n_words": len(tess_text.split()),
                        "n_chars": len(tess_text),
                    }
                )

            if "easyocr" in args.engines:
                tmp_img_path = out_dir / f"_tmp_{base_name}.png"
                page_img.save(tmp_img_path)
                ez_text, ez_time = run_easyocr(easyocr_reader, tmp_img_path)
                tmp_img_path.unlink(missing_ok=True)
                (out_dir / "texts" / f"{base_name}_easyocr.txt").write_text(
                    ez_text, encoding="utf-8"
                )
                rows.append(
                    {
                        "file": pdf_path.name,
                        "page": page_num,
                        "engine": "easyocr",
                        "time_sec": round(ez_time, 2),
                        "n_words": len(ez_text.split()),
                        "n_chars": len(ez_text),
                    }
                )

    df = pd.DataFrame(rows)
    csv_path = out_dir / "comparison_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nRésultats sauvegardés dans {csv_path}")

    if not df.empty:
        summary = df.groupby("engine")[["time_sec", "n_words"]].mean().round(2)
        print("\nMoyennes par moteur:")
        print(summary)


if __name__ == "__main__":
    main()
