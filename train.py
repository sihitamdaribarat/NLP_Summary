import json
import pickle
import time
from pathlib import Path
from sklearn.model_selection import train_test_split
from dataset_loader import load_bbc_dataset, summarize_dataset_stats
from summarizer import ExtractiveSummarizer

BASE_DIR = Path(__file__).resolve().parent
CACHE_PATH = BASE_DIR / "dataset_cache.csv"
MODEL_PATH = BASE_DIR / "model_tfidf.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def split_dataset(df, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """Membagi dataset menjadi 80% data latih dan 20% data uji secara stratified per kategori."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["Category"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def train_pipeline(use_cache: bool = False) -> dict:
    """
    Menjalankan seluruh tahapan pembuatan model TF-IDF:
      Tahap 1: Memuat dataset & menyimpan cache CSV
      Tahap 2: Pembagian data latih (80%) & data uji (20%)
      Tahap 3: Preprocessing & pelatihan bobot TF-IDF pada data latih
      Tahap 4: Menyimpan model (.pkl) & metadata proses training (.json)
    """
    start = time.time()

    print("=" * 60)
    print("[TAHAP 1/4] Memuat Dataset BBC News Summary...")
    df = load_bbc_dataset(use_cache=use_cache)
    if not CACHE_PATH.exists() or not use_cache:
        df.to_csv(CACHE_PATH, index=False, encoding="utf-8")
        print(f"            Cache disimpan ke '{CACHE_PATH.name}' ({len(df)} baris).")

    print("\n[TAHAP 2/4] Membagi Data Latih & Data Uji (Stratified 80% / 20%)...")
    train_df, test_df = split_dataset(df)
    print(f"            Data Latih: {len(train_df)} artikel | Data Uji: {len(test_df)} artikel")

    print("\n[TAHAP 3/4] Preprocessing & Training Model TF-IDF pada Data Latih...")
    model = ExtractiveSummarizer(language="english")
    model.fit_corpus(train_df["Text"].tolist())

    print("\n[TAHAP 4/4] Menyimpan Model & Metadata Training...")
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    stats_df = summarize_dataset_stats(df)
    duration = round(time.time() - start, 2)
    metadata = {
        "total_articles": int(len(df)),
        "train_articles": int(len(train_df)),
        "test_articles": int(len(test_df)),
        "split_ratio": "80% Train / 20% Test (Stratified)",
        "random_state": RANDOM_STATE,
        "vocab_size": int(len(model.vectorizer.vocabulary_)),
        "stopword_count": int(len(model.stop_words)),
        "training_duration_sec": duration,
        "category_stats": stats_df.to_dict(orient="records"),
        "top_high_idf": model.get_idf_table(top_n=15, highest=True),
        "top_low_idf": model.get_idf_table(top_n=15, highest=False),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"            Model disimpan ke '{MODEL_PATH.name}'")
    print(f"            Metadata disimpan ke '{METADATA_PATH.name}'")
    print(f"\n[SELESAI] Training tuntas dalam {duration:.2f} detik.")
    print("=" * 60)
    return metadata


if __name__ == "__main__":
    train_pipeline(use_cache=False)
