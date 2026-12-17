import json
import pickle
from pathlib import Path
import numpy as np
from rouge_score import rouge_scorer
from dataset_loader import load_bbc_dataset
from train import MODEL_PATH, split_dataset

BASE_DIR = Path(__file__).resolve().parent
EVAL_RESULTS_PATH = BASE_DIR / "evaluation_results.json"


def compute_single_rouge(reference: str, prediction: str) -> dict:
    """Menghitung skor ROUGE-1, ROUGE-2, dan ROUGE-L untuk satu pasang teks."""
    if not str(reference).strip() or not str(prediction).strip():
        return {"ROUGE-1": 0.0, "ROUGE-2": 0.0, "ROUGE-L": 0.0}
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(str(reference), str(prediction))
    return {
        "ROUGE-1": round(float(scores["rouge1"].fmeasure), 4),
        "ROUGE-2": round(float(scores["rouge2"].fmeasure), 4),
        "ROUGE-L": round(float(scores["rougeL"].fmeasure), 4),
    }


def _evaluate_split(model, test_df, num_sentences: int) -> tuple[dict, list[dict]]:
    """Menjalankan evaluasi ROUGE pada seluruh data uji serta rekap per kategori."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    metrics = {k: {"p": [], "r": [], "f": []} for k in ("rouge1", "rouge2", "rougeL")}
    per_cat = {}

    for _, row in test_df.iterrows():
        ref = str(row["Summary"]).strip()
        if not ref:
            continue
        pred, _ = model.summarize(str(row["Text"]), num_sentences=num_sentences)
        sc = scorer.score(ref, pred)
        cat = str(row["Category"])
        if cat not in per_cat:
            per_cat[cat] = {"rouge1": [], "rouge2": [], "rougeL": []}

        for key in ("rouge1", "rouge2", "rougeL"):
            metrics[key]["p"].append(sc[key].precision)
            metrics[key]["r"].append(sc[key].recall)
            metrics[key]["f"].append(sc[key].fmeasure)
            per_cat[cat][key].append(sc[key].fmeasure)

    overall = {}
    for key, label in (("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeL", "ROUGE-L")):
        overall[label] = {
            "Precision": round(float(np.mean(metrics[key]["p"])), 4),
            "Recall": round(float(np.mean(metrics[key]["r"])), 4),
            "F1-Score": round(float(np.mean(metrics[key]["f"])), 4),
        }

    category_rows = []
    for cat in sorted(per_cat.keys()):
        category_rows.append({
            "Kategori": cat,
            "Sampel Uji": int(len(per_cat[cat]["rouge1"])),
            "ROUGE-1 (F1)": round(float(np.mean(per_cat[cat]["rouge1"])), 4),
            "ROUGE-2 (F1)": round(float(np.mean(per_cat[cat]["rouge2"])), 4),
            "ROUGE-L (F1)": round(float(np.mean(per_cat[cat]["rougeL"])), 4),
        })

    return overall, category_rows


def run_evaluation(num_sentences: int = 3) -> dict:
    """
    Tahap Evaluasi Model:
    Menguji model terlatih ('model_tfidf.pkl') pada 20% data uji yang belum pernah dilihat.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model belum ditemukan di {MODEL_PATH}. Jalankan 'python train.py' terlebih dahulu."
        )

    print("=" * 60)
    print("[TAHAP EVALUASI] Memuat model terlatih & data uji (20% split)...")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    df = load_bbc_dataset(use_cache=True)
    _, test_df = split_dataset(df)

    print(f"                 Menguji pada {len(test_df)} artikel uji (k={num_sentences} kalimat)...")
    overall_main, cat_rows = _evaluate_split(model, test_df, num_sentences=num_sentences)

    print("                 Mengukur perbandingan pada k=5 kalimat...")
    overall_k5, _ = _evaluate_split(model, test_df, num_sentences=5)

    results = {
        "test_samples": int(len(test_df)),
        "num_sentences": int(num_sentences),
        "overall": overall_main,
        "overall_k5": overall_k5,
        "per_category": cat_rows,
    }
    EVAL_RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n=== HASIL EVALUASI ROUGE ({len(test_df)} Sampel Uji, k={num_sentences}) ===")
    for label, vals in overall_main.items():
        print(
            f"{label:<8} -> Precision: {vals['Precision']:.4f} | "
            f"Recall: {vals['Recall']:.4f} | F1-Score: {vals['F1-Score']:.4f}"
        )
    print(f"\nHasil evaluasi disimpan ke '{EVAL_RESULTS_PATH.name}'.")
    print("=" * 60)
    return results


if __name__ == "__main__":
    run_evaluation(num_sentences=3)
