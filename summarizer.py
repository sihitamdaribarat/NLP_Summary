import contextlib
import io
import re
import nltk
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _load_stopwords(language: str = "english") -> list[str]:
    """Memuat stopwords bahasa Inggris dari NLTK atau fallback bawaan Scikit-Learn."""
    try:
        from nltk.corpus import stopwords
        try:
            nltk.data.find("corpora/stopwords")
        except LookupError:
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    nltk.download("stopwords", quiet=True)
            except Exception:
                pass
        return sorted(set(stopwords.words(language)))
    except Exception:
        return sorted(ENGLISH_STOP_WORDS)


def _ensure_punkt() -> bool:
    """Memastikan tokenizer kalimat NLTK siap tanpa memaksa download saat offline."""
    for res in ("tokenizers/punkt_tab", "tokenizers/punkt"):
        try:
            nltk.data.find(res)
            return True
        except LookupError:
            continue
    for pkg in ("punkt_tab", "punkt"):
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                ok = nltk.download(pkg, quiet=True)
            if ok:
                return True
        except Exception:
            continue
    return False


class ExtractiveSummarizer:
    """
    Model Extractive Text Summarization berbasis TF-IDF + Cosine Similarity.
    Pipeline tahap demi tahap:
      1. Sentence Segmentation (pemisahan paragraf & kalimat)
      2. Text Preprocessing (case folding, tokenisasi alfabet, stopword removal)
      3. Pembobotan TF-IDF (berbasis IDF dari korpus training)
      4. Sentence Scoring (Cosine Similarity tiap kalimat terhadap vektor dokumen)
      5. Ranking & Selection (mengambil Top-N kalimat dengan skor tertinggi)
      6. Re-ordering (mengembalikan urutan kalimat sesuai posisi asli artikel)
    """

    TOKEN_PATTERN = r"(?u)\b[a-zA-Z]{2,}\b"

    def __init__(self, language: str = "english"):
        self.language = language
        self.stop_words = _load_stopwords(language)
        self.vectorizer = TfidfVectorizer(
            stop_words=self.stop_words,
            lowercase=True,
            token_pattern=self.TOKEN_PATTERN,
        )
        self.is_fitted = False
        self._punkt_ready = _ensure_punkt()

    def _clean_whitespace(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def preprocess_tokens(self, text: str) -> list[str]:
        """Tahap Preprocessing: lowercase, tokenisasi alfabet min 2 huruf, & hapus stopwords."""
        stop_set = set(self.stop_words)
        tokens = re.findall(r"[a-zA-Z]{2,}", str(text).lower())
        return [tok for tok in tokens if tok not in stop_set]

    def fit_corpus(self, corpus_texts: list[str]) -> None:
        """Fase Training: menghitung bobot IDF seluruh kosakata pada korpus latih."""
        cleaned_corpus = [
            self._clean_whitespace(str(text))
            for text in corpus_texts
            if str(text).strip()
        ]
        if not cleaned_corpus:
            raise ValueError("Korpus training kosong, tidak bisa melatih TF-IDF.")

        self.vectorizer.fit(cleaned_corpus)
        self.is_fitted = True
        print(
            f"[INFO] TF-IDF berhasil dilatih pada {len(cleaned_corpus)} artikel "
            f"dengan {len(self.vectorizer.vocabulary_)} kosakata."
        )

    def get_idf_table(self, top_n: int = 15, highest: bool = True) -> list[dict]:
        """Mengambil daftar kata dengan bobot IDF tertinggi/terendah dari model terlatih."""
        if not self.is_fitted:
            return []
        feature_names = self.vectorizer.get_feature_names_out()
        idfs = self.vectorizer.idf_
        order = np.argsort(idfs)[::-1] if highest else np.argsort(idfs)
        return [
            {"Kata": str(feature_names[idx]), "Bobot IDF": round(float(idfs[idx]), 4)}
            for idx in order[:top_n]
        ]

    def segment_sentences(self, text: str) -> list[str]:
        """
        Tahap 1: Sentence Segmentation.
        Memecah per paragraf terlebih dahulu agar judul/headline tanpa titik
        tidak menyatu dengan kalimat isi pertama.
        """
        sentences = []
        paragraphs = [p.strip() for p in re.split(r"\n+", str(text).strip()) if p.strip()]
        for para in paragraphs:
            normalized = self._clean_whitespace(para)
            if self._punkt_ready:
                try:
                    para_sents = nltk.sent_tokenize(normalized)
                except Exception:
                    para_sents = re.split(r"(?<=[.!?])\s+", normalized)
            else:
                para_sents = re.split(r"(?<=[.!?])\s+", normalized)
            for s in para_sents:
                s_clean = s.strip()
                if s_clean:
                    sentences.append(s_clean)
        return sentences

    def _transform_with_fallback(self, sentences: list[str], full_text: str):
        """Menghitung matriks TF-IDF kalimat dan vektor dokumen."""
        if not self.is_fitted:
            vec = TfidfVectorizer(
                stop_words=self.stop_words,
                lowercase=True,
                token_pattern=self.TOKEN_PATTERN,
            )
            sent_matrix = vec.fit_transform(sentences)
            doc_vector = vec.transform([self._clean_whitespace(full_text)])
            return vec, sent_matrix, doc_vector

        sent_matrix = self.vectorizer.transform(sentences)
        if sent_matrix.sum() == 0:
            # Fallback jika teks input seluruhnya di luar kosakata training (misal bahasa lain)
            local_vec = TfidfVectorizer(
                stop_words=self.stop_words,
                lowercase=True,
                token_pattern=self.TOKEN_PATTERN,
            )
            sent_matrix = local_vec.fit_transform(sentences)
            doc_vector = local_vec.transform([self._clean_whitespace(full_text)])
            return local_vec, sent_matrix, doc_vector

        doc_vector = self.vectorizer.transform([self._clean_whitespace(full_text)])
        return self.vectorizer, sent_matrix, doc_vector

    def score_sentences(
        self,
        sentences: list[str],
        full_text: str | None = None,
        return_keywords: bool = False,
    ):
        """
        Tahap 3: Pembobotan TF-IDF & Sentence Scoring.
        Mengukur kemiripan kosinus (Cosine Similarity) antara vektor TF-IDF
        masing-masing kalimat terhadap vektor TF-IDF keseluruhan dokumen.
        """
        if not sentences:
            return ([], []) if return_keywords else []

        doc_text = full_text if full_text is not None else " ".join(sentences)
        vec, sent_matrix, doc_vector = self._transform_with_fallback(sentences, doc_text)
        scores = cosine_similarity(sent_matrix, doc_vector).flatten().tolist()

        if not return_keywords:
            return [float(s) for s in scores]

        feature_names = vec.get_feature_names_out()
        top_keywords_per_sent = []
        for idx in range(len(sentences)):
            row = sent_matrix[idx].toarray().flatten()
            nz_indices = np.where(row > 0)[0]
            if len(nz_indices) == 0:
                top_keywords_per_sent.append("-")
                continue
            sorted_nz = nz_indices[np.argsort(row[nz_indices])[::-1][:4]]
            kw_str = ", ".join(f"{feature_names[i]} ({row[i]:.2f})" for i in sorted_nz)
            top_keywords_per_sent.append(kw_str)

        return [float(s) for s in scores], top_keywords_per_sent

    def summarize(self, text: str, num_sentences: int = 3):
        """
        Menjalankan seluruh tahap inferensi summarizer dan mengembalikan
        ringkasan akhir beserta tabel rincian proses tiap kalimat.
        """
        if not text or not str(text).strip():
            return "", []

        # 1. Sentence Segmentation
        sentences = self.segment_sentences(text)
        total_sentences = len(sentences)
        if total_sentences == 0:
            return "", []

        target_n = max(1, min(int(num_sentences), total_sentences))

        # 2 & 3. Preprocessing, TF-IDF, & Sentence Scoring
        scores, keywords = self.score_sentences(
            sentences, full_text=text, return_keywords=True
        )

        # Gabungkan indeks asli, kalimat, token bersih, kata kunci TF-IDF, & skor
        indexed_sentences = []
        for i, sent in enumerate(sentences):
            clean_tokens = self.preprocess_tokens(sent)
            indexed_sentences.append({
                "index": i,
                "sentence": sent,
                "tokens": clean_tokens,
                "keywords": keywords[i],
                "score": scores[i],
            })

        # 4a. Ranking dari skor tertinggi ke terendah
        ranked = sorted(indexed_sentences, key=lambda x: x["score"], reverse=True)
        rank_map = {item["index"]: rank_idx + 1 for rank_idx, item in enumerate(ranked)}
        selected_top_n = ranked[:target_n]
        selected_indices = {item["index"] for item in selected_top_n}

        # 4b. Re-ordering berdasarkan urutan asli di artikel
        reordered = sorted(selected_top_n, key=lambda x: x["index"])
        summary_text = " ".join(item["sentence"] for item in reordered)

        details = []
        for item in indexed_sentences:
            token_preview = ", ".join(item["tokens"][:8])
            if len(item["tokens"]) > 8:
                token_preview += ", ..."
            details.append({
                "Urutan Asli": item["index"] + 1,
                "Peringkat": rank_map[item["index"]],
                "Kalimat": item["sentence"],
                "Token Bersih (Sample)": token_preview or "-",
                "Kata Kunci TF-IDF": item["keywords"],
                "Skor Cosine TF-IDF": round(item["score"], 4),
                "Terpilih": "Ya" if item["index"] in selected_indices else "Tidak",
            })

        return summary_text, details
