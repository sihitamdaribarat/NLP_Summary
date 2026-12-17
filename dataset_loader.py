from pathlib import Path
import pandas as pd

# Path relatif terhadap lokasi file proyek agar portabel di komputer mana pun
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
CACHE_PATH = BASE_DIR / "dataset_cache.csv"


def _read_txt(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1").strip()


def _resolve_dataset_dirs(base_dir: Path) -> tuple[Path, Path]:
    """Mencari folder 'News Articles' dan 'Summaries' pada direktori dataset."""
    candidates = [
        (base_dir / "News Articles", base_dir / "Summaries"),
        (base_dir / "BBC News Summary" / "News Articles", base_dir / "BBC News Summary" / "Summaries"),
    ]
    for news_dir, summaries_dir in candidates:
        if news_dir.exists() and summaries_dir.exists():
            return news_dir, summaries_dir
    raise FileNotFoundError(
        f"Folder 'News Articles' dan 'Summaries' tidak ditemukan di: {base_dir}"
    )


def load_bbc_dataset(
    base_dir: Path = DATASET_DIR,
    use_cache: bool = False,
    cache_path: Path = CACHE_PATH,
) -> pd.DataFrame:
    """
    Tahap 1: Memuat dataset BBC News Summary (artikel asli + ringkasan referensi).
    Jika use_cache=True dan dataset_cache.csv sudah ada, muat dari CSV agar cepat.
    """
    if use_cache and cache_path.exists():
        df = pd.read_csv(cache_path)
        df["Text"] = df["Text"].fillna("").astype(str)
        df["Summary"] = df["Summary"].fillna("").astype(str)
        print(f"[INFO] Memuat {len(df)} artikel dari cache: {cache_path.name}")
        return df

    news_dir, summaries_dir = _resolve_dataset_dirs(base_dir)

    rows = []
    for txt_file in sorted(news_dir.rglob("*.txt")):
        category = txt_file.parent.name
        sum_file = summaries_dir / category / txt_file.name
        text = _read_txt(txt_file)
        summary = _read_txt(sum_file) if sum_file.exists() else ""

        if text:
            rows.append({
                "Category": category,
                "Filename": txt_file.name,
                "Text": text,
                "Summary": summary,
            })

    df = pd.DataFrame(rows)
    print(
        f"[INFO] Berhasil memuat {len(df)} artikel .txt dari "
        f"{df['Category'].nunique()} kategori ({', '.join(sorted(df['Category'].unique()))})."
    )
    return df


def summarize_dataset_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung statistik ringkas dataset per kategori untuk tahap eksplorasi data."""
    stats_rows = []
    for category, group in df.groupby("Category"):
        avg_words_text = group["Text"].apply(lambda x: len(str(x).split())).mean()
        avg_words_sum = group["Summary"].apply(lambda x: len(str(x).split())).mean()
        stats_rows.append({
            "Kategori": category,
            "Jumlah Artikel": int(len(group)),
            "Rata-rata Kata Artikel": round(float(avg_words_text), 1),
            "Rata-rata Kata Ringkasan": round(float(avg_words_sum), 1),
        })
    return pd.DataFrame(stats_rows).sort_values("Kategori").reset_index(drop=True)
