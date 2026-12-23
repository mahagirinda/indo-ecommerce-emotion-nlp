"""Modul layanan model NLP (Singleton) untuk deteksi emosi & nada ulasan e-commerce Indonesia.

Pretrained Model Hugging Face:
- Nama Model : w11wo/indonesian-roberta-base-prdect-id
- Tautan     : https://huggingface.co/w11wo/indonesian-roberta-base-prdect-id
- Deskripsi  : Indonesian RoBERTa Base (124M parameter, Apache-2.0) yang di-fine-tune pada
               dataset PRDECT-ID (ulasan produk e-commerce Tokopedia berbahasa Indonesia).
- Label Asli : Happy, Love, Anger, Sadness, Fear -> dipetakan ke label emosi bahasa Indonesia.

Feature Extraction & Document Similarity (Sinkron dengan Materi Kuliah NLP):
- Word Embedding (RoBERTa/BERT) : Klasifikasi kategori emosi & probabilitas.
- Corpus TF-IDF (Tokopedia 2019): Pembobotan kata kunci pemicu berbasis korpus 40.607 ulasan
                                  (setelah Tokenisasi -> Case Folding -> Filtering -> Stemming).
- Cosine Similarity             : Mencari Top-3 ulasan paling mirip di dataset Tokopedia.
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocessing import (
    INDONESIAN_STOPWORDS,
    clean_text,
    count_words,
    get_preprocessing_steps,
    is_empty_text,
    stem_word,
    tokenize_for_keywords,
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
TOKOPEDIA_DATASET_PATH = BASE_DIR / "tokopedia-product-reviews-2019.csv"
TFIDF_CACHE_PATH = BASE_DIR / ".cache" / "tokopedia_tfidf_index.joblib"
TFIDF_CACHE_VERSION = 2

# Metadata Pretrained Model Hugging Face
MODEL_NAME = "w11wo/indonesian-roberta-base-prdect-id"
MODEL_URL = "https://huggingface.co/w11wo/indonesian-roberta-base-prdect-id"
MODEL_DESCRIPTION = (
    "Indonesian RoBERTa Base fine-tuned pada PRDECT-ID (ulasan produk e-commerce Tokopedia)"
)

# Pemetaan label native PRDECT-ID ke label bahasa Indonesia yang mudah dipahami
LABEL_MAPPING: dict[str, str] = {
    "happy": "Positif (Senang)",
    "love": "Sangat Positif (Suka)",
    "anger": "Marah",
    "sadness": "Kesal / Kecewa",
    "fear": "Khawatir / Ragu",
}

ALL_DISPLAY_LABELS: list[str] = [
    "Positif (Senang)",
    "Sangat Positif (Suka)",
    "Marah",
    "Kesal / Kecewa",
    "Khawatir / Ragu",
    "Netral",
]

# Jika probabilitas kelas tertinggi < ambang ini, nada ulasan dianggap ambigu / Netral
NEUTRAL_CONFIDENCE_THRESHOLD = 45.0
MAX_TOKEN_LENGTH = 512
DEFAULT_BATCH_SIZE = 16


def _map_label(raw_label: str) -> str:
    """Memetakan label asli dari model Hugging Face ke label bahasa Indonesia."""
    return LABEL_MAPPING.get(raw_label.strip().lower(), raw_label)


class TokopediaCorpusIndex:
    """Indeks TF-IDF + Cosine Similarity berbasis dataset tokopedia-product-reviews-2019.csv."""

    def __init__(self, dataset_path: Path = TOKOPEDIA_DATASET_PATH, cache_path: Path = TFIDF_CACHE_PATH) -> None:
        self.dataset_path = dataset_path
        self.cache_path = cache_path
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self.records: list[dict[str, Any]] = []
        self.is_ready: bool = False

    def load_or_build(self) -> None:
        """Memuat indeks TF-IDF dari cache disk atau membangunnya dari dataset Tokopedia."""
        if self.is_ready:
            return
        if not self.dataset_path.exists():
            logger.warning("Dataset Tokopedia tidak ditemukan di %s; Corpus TF-IDF dinonaktifkan.", self.dataset_path)
            return

        stat = self.dataset_path.stat()
        fingerprint = {
            "version": TFIDF_CACHE_VERSION,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

        # Coba muat dari cache disk agar startup berikutnya instan (< 0.3 detik)
        if self.cache_path.exists():
            try:
                cached = joblib.load(self.cache_path)
                if cached.get("fingerprint") == fingerprint:
                    self.vectorizer = cached["vectorizer"]
                    self.tfidf_matrix = cached["tfidf_matrix"]
                    self.records = cached["records"]
                    self.is_ready = True
                    logger.info(
                        "Indeks Corpus TF-IDF Tokopedia dimuat dari cache (%d dokumen unik).",
                        len(self.records),
                    )
                    return
            except Exception as exc:  # noqa: BLE001
                logger.warning("Cache TF-IDF tidak valid (%s), membangun ulang...", exc)

        logger.info("Membangun indeks Corpus TF-IDF + Stemming dari %s...", self.dataset_path.name)
        df = pd.read_csv(self.dataset_path)
        if "text" not in df.columns:
            logger.warning("Kolom 'text' tidak ditemukan di %s.", self.dataset_path.name)
            return

        # 1. Bersihkan teks & deduplikasi ulasan identik agar hasil Cosine Similarity bervariasi
        seen_cleaned: set[str] = set()
        raw_token_lists: list[list[str]] = []
        records: list[dict[str, Any]] = []
        doc_freq: Counter[str] = Counter()

        for row in df.itertuples(index=False):
            raw_text = getattr(row, "text", "")
            cleaned = clean_text(raw_text)
            if not cleaned:
                continue
            low_key = cleaned.lower()
            if low_key in seen_cleaned:
                continue

            tokens = tokenize_for_keywords(cleaned, apply_stemming=False)
            if not tokens:
                continue

            seen_cleaned.add(low_key)
            raw_token_lists.append(tokens)
            doc_freq.update(set(tokens))

            rating_val = getattr(row, "rating", None)
            records.append(
                {
                    "text": cleaned,
                    "rating": int(rating_val) if pd.notna(rating_val) else None,
                    "category": str(getattr(row, "category", "") or ""),
                    "product_name": str(getattr(row, "product_name", "") or ""),
                }
            )

        if not records:
            logger.warning("Tidak ada dokumen valid untuk membangun Corpus TF-IDF.")
            return

        # 2. Stem kata unik yang muncul di minimal 2 dokumen (cepat & konsisten dengan min_df=2)
        frequent_words = [w for w, df_cnt in doc_freq.items() if df_cnt >= 2]
        logger.info(
            "Menjalankan PySastrawi stemming pada %d kata unik korpus (dari %d dokumen unik)...",
            len(frequent_words),
            len(records),
        )
        stem_map: dict[str, str] = {w: stem_word(w) for w in frequent_words}

        stemmed_docs: list[str] = [
            " ".join(stem_map.get(tok, tok) for tok in tok_list)
            for tok_list in raw_token_lists
        ]

        # 3. Fit TfidfVectorizer pada seluruh korpus Tokopedia
        vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[a-z]{2,}\b",
            ngram_range=(1, 2),
            min_df=2,
            max_features=30000,
            sublinear_tf=True,
        )
        tfidf_matrix = vectorizer.fit_transform(stemmed_docs)

        self.vectorizer = vectorizer
        self.tfidf_matrix = tfidf_matrix
        self.records = records
        self.is_ready = True

        # 4. Simpan ke cache disk
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "fingerprint": fingerprint,
                    "vectorizer": self.vectorizer,
                    "tfidf_matrix": self.tfidf_matrix,
                    "records": self.records,
                },
                self.cache_path,
                compress=3,
            )
            logger.info("Indeks Corpus TF-IDF tersimpan ke cache: %s", self.cache_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Gagal menyimpan cache TF-IDF: %s", exc)

    def extract_keywords_with_scores(self, stemmed_doc: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Menghitung bobot TF-IDF kata kunci pemicu terhadap korpus Tokopedia."""
        if not self.is_ready or self.vectorizer is None or not stemmed_doc.strip():
            return []

        query_vec = self.vectorizer.transform([stemmed_doc])
        if query_vec.nnz == 0:
            return []

        feature_names = self.vectorizer.get_feature_names_out()
        sorted_positions = np.argsort(query_vec.data)[::-1]
        selected: list[dict[str, Any]] = []
        seen_unigrams: set[str] = set()

        for pos in sorted_positions:
            score = float(query_vec.data[pos])
            if score <= 0:
                continue
            term = str(feature_names[query_vec.indices[pos]])
            parts = term.split()
            if len(parts) == 1 and term in seen_unigrams:
                continue
            selected.append({"term": term, "tfidf_score": round(score, 4)})
            seen_unigrams.update(parts)
            if len(selected) >= top_k:
                break

        return selected

    def find_similar_reviews(
        self, stemmed_doc: str, query_tokens: list[str], top_k: int = 3
    ) -> list[dict[str, Any]]:
        """Mencari ulasan paling mirip di dataset Tokopedia menggunakan Cosine Similarity."""
        if not self.is_ready or self.vectorizer is None or self.tfidf_matrix is None:
            return []
        if not stemmed_doc.strip():
            return []

        query_vec = self.vectorizer.transform([stemmed_doc])
        if query_vec.nnz == 0:
            return []

        sims = cosine_similarity(query_vec, self.tfidf_matrix).ravel()
        if sims.size == 0:
            return []

        k = min(top_k, sims.size)
        top_indices = np.argpartition(sims, -k)[-k:]
        top_indices = top_indices[np.argsort(sims[top_indices])[::-1]]

        query_token_set = set(query_tokens)
        results: list[dict[str, Any]] = []

        for idx in top_indices:
            score = float(sims[idx])
            if score <= 0.01:
                continue
            rec = self.records[int(idx)]
            rec_stems = set(tokenize_for_keywords(rec["text"], apply_stemming=True))
            matched = sorted(query_token_set.intersection(rec_stems))[:6]
            results.append(
                {
                    "similarity_score": round(score, 4),
                    "similarity_percent": round(score * 100.0, 2),
                    "text": rec["text"],
                    "rating": rec["rating"],
                    "category": rec["category"],
                    "product_name": rec["product_name"],
                    "matched_terms": matched,
                }
            )

        return results


class EmotionModelService:
    """Layanan singleton yang memuat pretrained model Hugging Face & Corpus TF-IDF SEKALI saat startup."""

    _instance: EmotionModelService | None = None

    def __new__(cls) -> EmotionModelService:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self.model_name: str = MODEL_NAME
        self.model_url: str = MODEL_URL
        self.model_description: str = MODEL_DESCRIPTION
        self.tokenizer: AutoTokenizer | None = None
        self.model: AutoModelForSequenceClassification | None = None
        self.device: torch.device = self._resolve_device()
        self.id2label: dict[int, str] = {}
        self.corpus_index: TokopediaCorpusIndex = TokopediaCorpusIndex()
        self._is_loaded: bool = False
        self._initialized = True

    @staticmethod
    def _resolve_device() -> torch.device:
        """Menentukan device komputasi (default CPU yang stabil lintas platform, atau via MODEL_DEVICE)."""
        requested = os.getenv("MODEL_DEVICE", "cpu").strip().lower()
        if requested == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if requested == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    def load_model(self) -> None:
        """Memuat tokenizer, pretrained model Hugging Face (prioritas cache lokal offline), dan indeks Corpus TF-IDF."""
        if not self._is_loaded:
            logger.info("Memuat pretrained model Hugging Face: %s (device=%s)...", self.model_name, self.device)
            try:
                # Prioritaskan cache lokal agar startup instan & aman 100% offline saat demo
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name, local_files_only=True
                )
                logger.info("Model dimuat langsung dari cache lokal (mode offline aman).")
            except OSError:
                logger.info("Cache lokal belum tersedia; mengunduh model dari Hugging Face Hub...")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()

            raw_id2label = getattr(self.model.config, "id2label", {}) or {}
            self.id2label = {int(idx): _map_label(str(lbl)) for idx, lbl in raw_id2label.items()}
            self._is_loaded = True
            logger.info("Model berhasil dimuat. Label aktif: %s", list(self.id2label.values()))

        if not self.corpus_index.is_ready:
            self.corpus_index.load_or_build()

    def _ensure_loaded(self) -> None:
        if not self._is_loaded or (TOKOPEDIA_DATASET_PATH.exists() and not self.corpus_index.is_ready):
            self.load_model()

    def _infer_probabilities(self, texts: list[str], batch_size: int = DEFAULT_BATCH_SIZE) -> list[dict[str, float]]:
        """Menjalankan inferensi batch dan mengembalikan rincian probabilitas (0-100%) per teks."""
        self._ensure_loaded()
        assert self.tokenizer is not None and self.model is not None

        all_results: list[dict[str, float]] = []

        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=MAX_TOKEN_LENGTH,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.inference_mode():
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

            for prob_row in probs:
                score_map: dict[str, float] = {}
                for idx, p in enumerate(prob_row):
                    label = self.id2label.get(idx, f"Label_{idx}")
                    score_map[label] = round(float(p) * 100.0, 2)

                sorted_scores = dict(
                    sorted(score_map.items(), key=lambda item: item[1], reverse=True)
                )
                all_results.append(sorted_scores)

        return all_results

    @staticmethod
    def _determine_label_and_confidence(all_scores: dict[str, float]) -> tuple[str, float]:
        """Menentukan label utama dan skor kepercayaan (dengan fallback Netral bila skor terlalu rendah)."""
        top_label, top_score = next(iter(all_scores.items()))
        if top_score < NEUTRAL_CONFIDENCE_THRESHOLD:
            return "Netral", top_score
        return top_label, top_score

    @staticmethod
    def _extract_keywords_single_fallback(stemmed_text: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Fallback ekstraksi kata kunci TF-IDF dokumen tunggal bila korpus tidak tersedia / OOV."""
        tokens = stemmed_text.split()
        if not tokens:
            return []

        try:
            vectorizer = TfidfVectorizer(
                lowercase=True,
                token_pattern=r"(?u)\b[a-z]{2,}\b",
                ngram_range=(1, 2),
                max_features=30,
            )
            tfidf_matrix = vectorizer.fit_transform([stemmed_text])
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf_matrix.toarray()[0]

            ranked_indices = np.argsort(scores)[::-1]
            selected: list[dict[str, Any]] = []
            seen_unigrams: set[str] = set()

            for idx in ranked_indices:
                if scores[idx] <= 0:
                    continue
                term = str(feature_names[idx])
                parts = term.split()
                if len(parts) == 1 and term in seen_unigrams:
                    continue
                selected.append({"term": term, "tfidf_score": round(float(scores[idx]), 4)})
                seen_unigrams.update(parts)
                if len(selected) >= top_k:
                    break

            if selected:
                return selected
        except ValueError:
            pass

        counts = Counter(tokens)
        total = max(1, len(tokens))
        return [
            {"term": word, "tfidf_score": round(cnt / total, 4)}
            for word, cnt in counts.most_common(top_k)
        ]

    @staticmethod
    def _extract_keywords_batch(
        cleaned_texts: list[str], top_k: int = 5
    ) -> tuple[list[list[str]], list[dict[str, Any]]]:
        """Mengekstrak kata kunci per ulasan menggunakan TF-IDF korpus + ringkasan kata kunci global."""
        if not cleaned_texts:
            return [], []

        per_doc_keywords: list[list[str]] = [[] for _ in cleaned_texts]
        global_counter: Counter[str] = Counter()

        stemmed_texts: list[str] = []
        for text in cleaned_texts:
            stemmed_tokens = tokenize_for_keywords(text, apply_stemming=True)
            global_counter.update(stemmed_tokens)
            stemmed_texts.append(" ".join(stemmed_tokens))

        try:
            vectorizer = TfidfVectorizer(
                lowercase=True,
                token_pattern=r"(?u)\b[a-z]{2,}\b",
                stop_words=list(INDONESIAN_STOPWORDS),
                ngram_range=(1, 2),
                max_features=2000,
                sublinear_tf=True,
            )
            tfidf_matrix = vectorizer.fit_transform(stemmed_texts)
            feature_names = vectorizer.get_feature_names_out()

            for row_idx in range(tfidf_matrix.shape[0]):
                row = tfidf_matrix.getrow(row_idx)
                if row.nnz == 0:
                    fallback = EmotionModelService._extract_keywords_single_fallback(
                        stemmed_texts[row_idx], top_k=top_k
                    )
                    per_doc_keywords[row_idx] = [item["term"] for item in fallback]
                    continue

                sorted_positions = np.argsort(row.data)[::-1]
                selected: list[str] = []
                for pos in sorted_positions:
                    term = str(feature_names[row.indices[pos]])
                    selected.append(term)
                    if len(selected) >= top_k:
                        break
                per_doc_keywords[row_idx] = selected
        except ValueError:
            per_doc_keywords = [
                [
                    item["term"]
                    for item in EmotionModelService._extract_keywords_single_fallback(t, top_k=top_k)
                ]
                for t in stemmed_texts
            ]

        top_global_keywords = [
            {"keyword": kw, "count": cnt} for kw, cnt in global_counter.most_common(12)
        ]
        return per_doc_keywords, top_global_keywords

    def predict_single(self, text: str) -> dict[str, Any]:
        """Memprediksi emosi/nada untuk 1 teks ulasan beserta tahapan preprocessing, TF-IDF korpus, dan Cosine Similarity."""
        steps = get_preprocessing_steps(text)
        cleaned = steps["cleaned_text"]
        if is_empty_text(cleaned):
            raise ValueError("Teks ulasan tidak boleh kosong setelah proses pembersihan.")

        all_scores = self._infer_probabilities([cleaned], batch_size=1)[0]
        predicted_label, confidence_score = self._determine_label_and_confidence(all_scores)
        word_count = count_words(cleaned)

        # Ekstraksi kata kunci dengan Corpus TF-IDF Tokopedia (fallback ke dokumen tunggal bila OOV)
        stemmed_text = steps["stemmed_text"]
        corpus_kw_details = self.corpus_index.extract_keywords_with_scores(stemmed_text, top_k=5)
        if corpus_kw_details:
            keyword_details = corpus_kw_details
            tfidf_source = "korpus_tokopedia"
        else:
            keyword_details = self._extract_keywords_single_fallback(stemmed_text, top_k=5)
            tfidf_source = "dokumen_tunggal"

        keywords = [item["term"] for item in keyword_details]

        # Document Similarity (Cosine Similarity terhadap korpus Tokopedia)
        similar_reviews = self.corpus_index.find_similar_reviews(
            stemmed_doc=stemmed_text,
            query_tokens=steps["stemming"],
            top_k=3,
        )

        return {
            "predicted_label": predicted_label,
            "confidence_score": confidence_score,
            "all_scores": all_scores,
            "cleaned_text": cleaned,
            "keywords": keywords,
            "keyword_details": keyword_details,
            "tfidf_source": tfidf_source,
            "corpus_document_count": len(self.corpus_index.records),
            "word_count": word_count,
            "preprocessing_steps": {
                "tokenization": steps["tokenization"],
                "case_folding": steps["case_folding"],
                "slang_normalization": steps["slang_normalization"],
                "filtering": steps["filtering"],
                "stemming": steps["stemming"],
            },
            "similar_reviews": similar_reviews,
            "model_name": self.model_name,
            "model_url": self.model_url,
        }

    def predict_batch(self, texts: list[str]) -> dict[str, Any]:
        """Memprediksi banyak ulasan sekaligus dan menghitung ringkasan distribusi statistik."""
        total_rows = len(texts)
        valid_entries: list[tuple[int, str, str]] = []
        skipped_empty = 0

        for idx, raw_text in enumerate(texts, start=1):
            cleaned = clean_text(raw_text)
            if is_empty_text(cleaned):
                skipped_empty += 1
                continue
            valid_entries.append((idx, str(raw_text), cleaned))

        if not valid_entries:
            raise ValueError("Tidak ada ulasan valid yang dapat dianalisis (seluruh baris kosong).")

        cleaned_list = [entry[2] for entry in valid_entries]
        probs_list = self._infer_probabilities(cleaned_list, batch_size=DEFAULT_BATCH_SIZE)
        keywords_per_doc, top_global_keywords = self._extract_keywords_batch(cleaned_list, top_k=5)

        results: list[dict[str, Any]] = []
        label_counts: Counter[str] = Counter()
        confidence_sum = 0.0

        for (row_num, original_text, cleaned_text), all_scores, doc_keywords in zip(
            valid_entries, probs_list, keywords_per_doc
        ):
            predicted_label, confidence_score = self._determine_label_and_confidence(all_scores)
            label_counts[predicted_label] += 1
            confidence_sum += confidence_score

            results.append(
                {
                    "row_number": row_num,
                    "original_text": original_text,
                    "cleaned_text": cleaned_text,
                    "predicted_label": predicted_label,
                    "confidence_score": confidence_score,
                    "all_scores": all_scores,
                    "keywords": doc_keywords,
                    "word_count": count_words(cleaned_text),
                }
            )

        processed_count = len(results)
        average_confidence = round(confidence_sum / processed_count, 2)

        distribution: dict[str, dict[str, Any]] = {}
        ordered_labels = list(ALL_DISPLAY_LABELS)
        for lbl in label_counts:
            if lbl not in ordered_labels:
                ordered_labels.append(lbl)

        for lbl in ordered_labels:
            cnt = label_counts.get(lbl, 0)
            pct = round((cnt / processed_count) * 100.0, 2) if processed_count else 0.0
            distribution[lbl] = {"count": cnt, "percentage": pct}

        dominant_label = label_counts.most_common(1)[0][0]

        return {
            "total_rows": total_rows,
            "processed_reviews": processed_count,
            "skipped_empty": skipped_empty,
            "average_confidence": average_confidence,
            "dominant_label": dominant_label,
            "distribution": distribution,
            "top_keywords": top_global_keywords,
            "results": results,
            "model_name": self.model_name,
            "model_url": self.model_url,
        }


# Instance singleton global
model_service = EmotionModelService()


def predict_single(text: str) -> dict[str, Any]:
    """Fungsi tingkat modul untuk memprediksi 1 ulasan."""
    return model_service.predict_single(text)


def predict_batch(texts: list[str]) -> dict[str, Any]:
    """Fungsi tingkat modul untuk memprediksi kumpulan ulasan (CSV/batch)."""
    return model_service.predict_batch(texts)
