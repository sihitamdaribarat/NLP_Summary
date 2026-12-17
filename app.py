import json
import pickle
import re
from pathlib import Path
import gradio as gr
import pandas as pd

from dataset_loader import load_bbc_dataset, summarize_dataset_stats
from evaluate import EVAL_RESULTS_PATH, compute_single_rouge, run_evaluation
from summarizer import ExtractiveSummarizer
from train import METADATA_PATH, MODEL_PATH, split_dataset, train_pipeline

BASE_DIR = Path(__file__).resolve().parent


def ensure_artifacts():
    """Memastikan dataset cache, model terlatih, metadata, dan hasil evaluasi tersedia."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        print("[INIT] Model/metadata belum ditemukan, menjalankan train_pipeline()...")
        train_pipeline(use_cache=False)

    df = load_bbc_dataset(use_cache=True)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    with open(MODEL_PATH, "rb") as f:
        model_en = pickle.load(f)

    if EVAL_RESULTS_PATH.exists():
        eval_results = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        eval_results = run_evaluation(num_sentences=3)

    return df, metadata, model_en, eval_results


print("Memuat dataset, model TF-IDF, dan hasil evaluasi...")
df_dataset, model_metadata, summarizer_en, eval_data = ensure_artifacts()
_, df_test_split = split_dataset(df_dataset)


def _format_training_summary(meta: dict) -> str:
    return (
        f"### Ringkasan Fase Training Model TF-IDF\n"
        f"- **Skema Pembagian Data**: `{meta['split_ratio']}` (`random_state={meta['random_state']}`)\n"
        f"- **Jumlah Data Latih (Train)**: `{meta['train_articles']}` artikel\n"
        f"- **Jumlah Data Uji (Test)**: `{meta['test_articles']}` artikel\n"
        f"- **Ukuran Kosakata (Vocabulary)**: `{meta['vocab_size']:,}` kata unik\n"
        f"- **Jumlah Stopwords**: `{meta['stopword_count']}` kata\n"
        f"- **Durasi Training**: `{meta['training_duration_sec']} detik`"
    )


def _format_eval_tables(eval_res: dict) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    overall_rows = []
    for k_label, block_key in (("k = 3 kalimat (Default)", "overall"), ("k = 5 kalimat (Pembanding)", "overall_k5")):
        block = eval_res.get(block_key, {})
        for metric_name, vals in block.items():
            overall_rows.append({
                "Konfigurasi": k_label,
                "Metrik": metric_name,
                "Precision": vals["Precision"],
                "Recall": vals["Recall"],
                "F1-Score": vals["F1-Score"],
            })

    summary_md = (
        f"### Hasil Pengujian pada `{eval_res['test_samples']}` Artikel Uji (Unseen 20% Split)\n"
        f"- **ROUGE-1** mengukur kecocokan kata tunggal (*unigram*) antara ringkasan sistem dan ringkasan referensi.\n"
        f"- **ROUGE-2** mengukur kecocokan pasangan kata berurutan (*bigram*).\n"
        f"- **ROUGE-L** mengukur kesamaan struktur urutan kata terpanjang (*Longest Common Subsequence*)."
    )
    return summary_md, pd.DataFrame(overall_rows), pd.DataFrame(eval_res.get("per_category", []))


# --- Callback Tab 1: Eksplorasi Dataset ---
def show_dataset_example(category: str):
    subset = df_dataset if category == "semua" else df_dataset[df_dataset["Category"] == category]
    row = subset.sample(n=1).iloc[0]
    info = f"Kategori: {row['Category']} | File: {row['Filename']} | Kata Artikel: {len(str(row['Text']).split())} | Kata Ringkasan: {len(str(row['Summary']).split())}"
    return info, str(row["Text"]), str(row["Summary"])


# --- Callback Tab 2: Preprocessing & Re-train ---
def preview_preprocessing(sample_text: str):
    if not sample_text or not sample_text.strip():
        return "", "", "0 token", ""
    model = summarizer_en
    cleaned = model._clean_whitespace(sample_text)
    case_folded = cleaned.lower()
    raw_tokens = re.findall(r"[a-zA-Z]{2,}", case_folded)
    clean_tokens = model.preprocess_tokens(sample_text)
    removed = [t for t in raw_tokens if t not in set(clean_tokens)]
    info = (
        f"Token awal: {len(raw_tokens)} | Dihapus (stopwords): {len(removed)} | "
        f"Token bersih tersisa: {len(clean_tokens)}"
    )
    return (
        case_folded,
        " | ".join(raw_tokens),
        info,
        " | ".join(clean_tokens),
    )


def retrain_model_ui():
    global model_metadata, summarizer_en
    new_meta = train_pipeline(use_cache=True)
    with open(MODEL_PATH, "rb") as f:
        summarizer_en = pickle.load(f)
    model_metadata = new_meta
    return (
        _format_training_summary(new_meta),
        pd.DataFrame(new_meta["top_high_idf"]),
        pd.DataFrame(new_meta["top_low_idf"]),
        "Training ulang selesai! Model `model_tfidf.pkl` telah diperbarui.",
    )


# --- Callback Tab 3: Evaluasi ROUGE ---
def rerun_evaluation_ui():
    global eval_data
    eval_data = run_evaluation(num_sentences=3)
    md, df_overall, df_cat = _format_eval_tables(eval_data)
    return md, df_overall, df_cat, f"Evaluasi selesai pada {eval_data['test_samples']} sampel uji!"


# --- Callback Tab 4: Demo Summarizer Tahap demi Tahap ---
def get_random_test_sample(category: str):
    subset = df_test_split if category == "semua" else df_test_split[df_test_split["Category"] == category]
    if subset.empty:
        subset = df_dataset
    sample = subset.sample(n=1).iloc[0]
    ref_header = f"[{sample['Category'].upper()} - {sample['Filename']}] (Dari 20% Data Uji)\n\n{sample['Summary']}"
    return str(sample["Text"]), ref_header, str(sample["Summary"])


def run_step_by_step_summarization(text: str, num_sentences: int, raw_ref_summary: str):
    if not text or not text.strip():
        empty_df = pd.DataFrame()
        return (
            "Mohon masukkan teks artikel terlebih dahulu atau klik 'Ambil Sampel Uji'.",
            "Belum ada statistik.",
            empty_df,
            empty_df,
            "Belum ada proses ranking.",
        )

    summary, details = summarizer_en.summarize(text, num_sentences=int(num_sentences))
    df_details = pd.DataFrame(details)

    # Tahap 4.1: Tabel Segmentasi & Preprocessing
    df_seg = df_details[["Urutan Asli", "Kalimat", "Token Bersih (Sample)"]].copy()

    # Tahap 4.2: Tabel Scoring & Ranking
    df_score = df_details[
        ["Urutan Asli", "Peringkat", "Skor Cosine TF-IDF", "Kata Kunci TF-IDF", "Terpilih", "Kalimat"]
    ].sort_values(by="Peringkat").reset_index(drop=True)

    # Tahap 4.3: Penjelasan Ranking & Re-ordering
    selected_by_rank = df_score[df_score["Terpilih"] == "Ya"]
    rank_order_str = " → ".join(f"Kalimat #{int(r['Urutan Asli'])} (skor {r['Skor Cosine TF-IDF']:.4f})" for _, r in selected_by_rank.iterrows())
    selected_reordered = df_details[df_details["Terpilih"] == "Ya"]
    orig_order_str = " → ".join(f"Kalimat #{int(r['Urutan Asli'])}" for _, r in selected_reordered.iterrows())

    reorder_md = (
        f"1. **Ranking Top-{len(selected_by_rank)} (berdasarkan skor tertinggi)**: {rank_order_str}\n"
        f"2. **Re-ordering (dikembalikan ke urutan asli teks agar koheren)**: {orig_order_str}"
    )

    # Statistik ringkasan & skor ROUGE artikel ini (jika ada referensi)
    orig_words = len(str(text).split())
    sum_words = len(str(summary).split())
    compression = round((1 - (sum_words / max(orig_words, 1))) * 100, 1)

    metrics_lines = [
        f"- **Jumlah Kalimat**: `{len(df_details)}` kalimat asli → `{len(selected_reordered)}` kalimat ringkasan",
        f"- **Jumlah Kata**: `{orig_words}` kata asli → `{sum_words}` kata ringkasan (kompresi `{compression}%`)",
    ]
    if raw_ref_summary and raw_ref_summary.strip():
        rouge_item = compute_single_rouge(raw_ref_summary, summary)
        metrics_lines.append(
            f"- **Skor ROUGE Sampel Ini vs Referensi**: "
            f"`ROUGE-1 = {rouge_item['ROUGE-1']:.4f}` | "
            f"`ROUGE-2 = {rouge_item['ROUGE-2']:.4f}` | "
            f"`ROUGE-L = {rouge_item['ROUGE-L']:.4f}`"
        )

    return summary, "\n".join(metrics_lines), df_seg, df_score, reorder_md


# Data awal untuk ditampilkan saat app dibuka
init_dataset_stats = pd.DataFrame(model_metadata["category_stats"])
init_train_md = _format_training_summary(model_metadata)
init_high_idf = pd.DataFrame(model_metadata["top_high_idf"])
init_low_idf = pd.DataFrame(model_metadata["top_low_idf"])
init_eval_md, init_eval_overall, init_eval_cat = _format_eval_tables(eval_data)
categories_choice = ["semua"] + sorted(df_dataset["Category"].unique().tolist())

CUSTOM_CSS = """
.pipeline-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
    border: 1px solid #3b82f6;
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 12px;
    color: #f8fafc !important;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.22);
}
.pipeline-banner h2 {
    margin: 0 0 8px 0 !important;
    color: #ffffff !important;
    font-size: 1.45rem !important;
    font-weight: 700 !important;
}
.pipeline-banner p {
    margin: 6px 0 !important;
    color: #e2e8f0 !important;
    line-height: 1.55 !important;
}
.pipeline-banner strong {
    color: #93c5fd !important;
}
.pipeline-banner .step-flow {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-top: 8px;
}
.pipeline-banner .step-pill {
    display: inline-block;
    background: rgba(255, 255, 255, 0.14);
    color: #ffffff !important;
    border: 1px solid rgba(191, 219, 254, 0.4);
    border-radius: 999px;
    padding: 3px 11px;
    font-size: 0.85rem;
    font-weight: 600;
}
.pipeline-banner .step-arrow {
    color: #93c5fd !important;
    font-weight: 700;
}
.tab-nav {
    flex-wrap: wrap !important;
    gap: 6px !important;
}
"""

with gr.Blocks(title="Extractive Text Summarization - Tugas Kecerdasan Buatan") as demo:
    gr.Markdown(
        """
        <div class="pipeline-banner">
        <h2>Extractive Text Summarization — Tugas Kecerdasan Buatan</h2>
        <p><strong>Metode:</strong> TF-IDF (Term Frequency – Inverse Document Frequency) + Cosine Similarity</p>
        <div class="step-flow">
            <strong>Alur Model:</strong>
            <span class="step-pill">1. Dataset BBC News</span>
            <span class="step-arrow">→</span>
            <span class="step-pill">2. Preprocessing &amp; Split 80/20</span>
            <span class="step-arrow">→</span>
            <span class="step-pill">3. Training TF-IDF</span>
            <span class="step-arrow">→</span>
            <span class="step-pill">4. Evaluasi ROUGE</span>
            <span class="step-arrow">→</span>
            <span class="step-pill">5. Demo Inferensi</span>
        </div>
        </div>
        """
    )

    with gr.Tabs():
        # ==================== TAB 1: DATASET ====================
        with gr.Tab("1. Dataset & Eksplorasi"):
            gr.Markdown(
                f"""
                ### Eksplorasi Dataset BBC News Summary
                Dataset berisi **{model_metadata['total_articles']}** artikel berita berbahasa Inggris beserta ringkasan referensinya
                dari **5 kategori** (`business`, `entertainment`, `politics`, `sport`, `tech`).
                """
            )
            gr.Dataframe(
                value=init_dataset_stats,
                label="Distribusi Artikel & Rata-rata Panjang Kata per Kategori",
                interactive=False,
            )
            with gr.Row():
                ds_cat_dropdown = gr.Dropdown(
                    choices=categories_choice,
                    value="semua",
                    label="Filter Kategori",
                )
                btn_ds_sample = gr.Button("🔍 Tampilkan Contoh Artikel dari Dataset", variant="secondary")
            ds_info = gr.Textbox(label="Info Dokumen", interactive=False)
            with gr.Row():
                ds_text = gr.Textbox(label="Artikel Asli (Folder News Articles)", lines=10, interactive=False)
                ds_sum = gr.Textbox(label="Ringkasan Referensi (Folder Summaries)", lines=10, interactive=False)

            btn_ds_sample.click(
                fn=show_dataset_example,
                inputs=[ds_cat_dropdown],
                outputs=[ds_info, ds_text, ds_sum],
            )

        # ==================== TAB 2: PREPROCESSING & TRAINING ====================
        with gr.Tab("2. Preprocessing & Training"):
            train_summary_md = gr.Markdown(init_train_md)
            with gr.Row():
                btn_retrain = gr.Button("🔄 Jalankan Ulang Training Model (80% Data Latih)", variant="primary")
                retrain_status = gr.Textbox(label="Status Training", value="Model siap digunakan (model_tfidf.pkl).", interactive=False)

            with gr.Row():
                high_idf_table = gr.Dataframe(
                    value=init_high_idf,
                    label="Top 15 Kata Bobot IDF Tertinggi (Spesifik / Jarang Muncul)",
                    interactive=False,
                )
                low_idf_table = gr.Dataframe(
                    value=init_low_idf,
                    label="Top 15 Kata Bobot IDF Terendah (Sering Muncul di Banyak Artikel)",
                    interactive=False,
                )

            gr.Markdown("### Uji Coba Tahap Preprocessing Teks (Bahasa Inggris)")
            prep_input = gr.Textbox(
                label="Masukkan Kalimat/Teks Uji (Bahasa Inggris)",
                value="Quarterly profits at US media giant TimeWarner jumped 76% to $1.13bn for the three months to December.",
                lines=3,
            )
            btn_prep = gr.Button("🧪 Lihat Hasil Preprocessing", variant="secondary")
            with gr.Row():
                prep_lower = gr.Textbox(label="1. Cleaning & Case Folding (Lowercase)", lines=2, interactive=False)
                prep_raw_tok = gr.Textbox(label="2. Tokenisasi (Alfabet ≥ 2 huruf)", lines=2, interactive=False)
            prep_info = gr.Textbox(label="Statistik Penghapusan Stopwords", interactive=False)
            prep_clean_tok = gr.Textbox(label="3. Token Bersih Setelah Stopword Removal", lines=2, interactive=False)

            btn_prep.click(
                fn=preview_preprocessing,
                inputs=[prep_input],
                outputs=[prep_lower, prep_raw_tok, prep_info, prep_clean_tok],
            )
            btn_retrain.click(
                fn=retrain_model_ui,
                inputs=[],
                outputs=[train_summary_md, high_idf_table, low_idf_table, retrain_status],
            )

        # ==================== TAB 3: EVALUASI ROUGE ====================
        with gr.Tab("3. Evaluasi ROUGE"):
            eval_md_box = gr.Markdown(init_eval_md)
            with gr.Row():
                btn_eval = gr.Button("📊 Jalankan Ulang Evaluasi pada 445 Data Uji", variant="primary")
                eval_status = gr.Textbox(
                    label="Status Evaluasi",
                    value=f"Menampilkan hasil evaluasi tersimpan ({eval_data['test_samples']} sampel uji).",
                    interactive=False,
                )
            eval_overall_table = gr.Dataframe(
                value=init_eval_overall,
                label="Skor ROUGE Keseluruhan (Precision, Recall, F1-Score)",
                interactive=False,
            )
            eval_cat_table = gr.Dataframe(
                value=init_eval_cat,
                label="Rincian Skor ROUGE F1-Score per Kategori (k = 3 kalimat)",
                interactive=False,
            )

            btn_eval.click(
                fn=rerun_evaluation_ui,
                inputs=[],
                outputs=[eval_md_box, eval_overall_table, eval_cat_table, eval_status],
            )

        # ==================== TAB 4: DEMO INFERENSI ====================
        with gr.Tab("4. Demo Summarizer"):
            gr.Markdown(
                """
                Masukkan teks artikel atau ambil sampel dari **20% Data Uji**, lalu klik **Ringkas Teks**
                untuk melihat seluruh tahapan *Sentence Segmentation → Preprocessing → TF-IDF Cosine Scoring → Ranking → Re-ordering*.
                """
            )
            with gr.Row():
                with gr.Column(scale=1):
                    demo_cat = gr.Dropdown(
                        choices=categories_choice,
                        value="semua",
                        label="Kategori Sampel Uji",
                    )
                    input_text = gr.Textbox(
                        label="Teks Artikel Asli",
                        placeholder="Klik 'Ambil Sampel Uji Acak' atau tempel teks berita di sini...",
                        lines=11,
                    )
                    num_sentences_slider = gr.Slider(
                        minimum=1, maximum=10, value=3, step=1,
                        label="Jumlah Kalimat Ringkasan (Top-N)",
                    )
                    with gr.Row():
                        btn_sample = gr.Button("🎲 Ambil Sampel Uji Acak", variant="secondary")
                        btn_summarize = gr.Button("✨ Ringkas Teks (Tahap demi Tahap)", variant="primary")

                    ref_summary_box = gr.Textbox(
                        label="Ringkasan Referensi (Ground Truth)",
                        lines=5,
                        interactive=False,
                    )
                    hidden_raw_ref = gr.State(value="")

                with gr.Column(scale=1):
                    output_summary = gr.Textbox(
                        label="Hasil Ringkasan Akhir (Sudah Di-re-order)",
                        lines=7,
                        interactive=False,
                    )
                    output_metrics = gr.Markdown(label="Statistik Ringkasan & ROUGE")
                    reorder_explanation = gr.Markdown(label="Penjelasan Ranking & Re-ordering")

            with gr.Tabs():
                with gr.Tab("Tahap 4.1: Sentence Segmentation & Preprocessing"):
                    seg_table = gr.Dataframe(
                        label="Hasil Pemecahan Kalimat & Token Bersih Setelah Stopword Removal",
                        wrap=True,
                        interactive=False,
                    )
                with gr.Tab("Tahap 4.2 & 4.3: TF-IDF Scoring, Kata Kunci & Ranking"):
                    score_table = gr.Dataframe(
                        label="Peringkat Kalimat Berdasarkan Skor Cosine Similarity TF-IDF",
                        wrap=True,
                        interactive=False,
                    )

            btn_sample.click(
                fn=get_random_test_sample,
                inputs=[demo_cat],
                outputs=[input_text, ref_summary_box, hidden_raw_ref],
            )
            input_text.input(
                fn=lambda: ("", ""),
                inputs=[],
                outputs=[ref_summary_box, hidden_raw_ref],
            )
            btn_summarize.click(
                fn=run_step_by_step_summarization,
                inputs=[input_text, num_sentences_slider, hidden_raw_ref],
                outputs=[output_summary, output_metrics, seg_table, score_table, reorder_explanation],
            )

if __name__ == "__main__":
    print("Menyalakan server web Gradio...")
    demo.launch(theme=gr.themes.Soft(), css=CUSTOM_CSS)
