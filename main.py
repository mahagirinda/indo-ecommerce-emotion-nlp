"""Server REST API FastAPI untuk Pengecekan Emosi & Nada Ulasan Produk E-Commerce Indonesia."""

from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from model_service import (
    ALL_DISPLAY_LABELS,
    MODEL_DESCRIPTION,
    MODEL_NAME,
    MODEL_URL,
    model_service,
)
from preprocessing import is_empty_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TOKOPEDIA_DATASET_PATH = BASE_DIR / "tokopedia-product-reviews-2019.csv"

# Prioritas nama kolom ulasan untuk deteksi otomatis CSV
PREFERRED_TEXT_COLUMNS: list[str] = [
    "text",
    "ulasan",
    "review",
    "reviews",
    "review_text",
    "customer_review",
    "customer review",
    "komentar",
    "komentar_ulasan",
    "comment",
    "comments",
    "content",
    "isi",
    "isi_ulasan",
    "pesan",
    "feedback",
]

EXCLUDED_FALLBACK_KEYWORDS: tuple[str, ...] = (
    "url",
    "link",
    "href",
    "id",
    "sku",
    "kode",
    "code",
    "date",
    "tanggal",
    "time",
    "rating",
    "score",
    "skor",
    "harga",
    "price",
    "sold",
    "terjual",
)


class PredictTextRequest(BaseModel):
    text: str = Field(..., description="Teks ulasan produk berbahasa Indonesia.")


class TokopediaSampleRequest(BaseModel):
    max_rows: int = Field(default=50, ge=5, le=500, description="Jumlah sampel ulasan yang diambil.")
    balanced: bool = Field(
        default=True,
        description="Jika True, ambil komposisi sampel berimbang lintas rating 1-5.",
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Memuat pretrained model Hugging Face SEKALI SAJA saat server FastAPI menyala."""
    model_service.load_model()
    yield


app = FastAPI(
    title="API Pengecekan Emosi & Nada Ulasan Produk E-Commerce",
    description=(
        "REST API berbasis NLP menggunakan pretrained model Hugging Face "
        f"({MODEL_NAME}) untuk mendeteksi emosi dan nada ulasan produk berbahasa Indonesia."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Dukungan CORS agar Web UI / client dari origin mana pun dapat mengakses API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Membaca bytes CSV dengan fallback encoding (UTF-8-SIG, UTF-8, Latin-1)."""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text_stream = io.StringIO(raw_bytes.decode(encoding))
            df = pd.read_csv(text_stream)
            return df
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise HTTPException(
        status_code=400,
        detail=f"File CSV tidak dapat dibaca atau formatnya rusak: {last_error}",
    )


def _detect_review_column(df: pd.DataFrame, requested_column: Optional[str]) -> str:
    """Mendeteksi kolom teks ulasan secara otomatis atau memvalidasi nama kolom yang diminta."""
    columns = [str(col) for col in df.columns]
    clean_map = {str(col).strip().lower(): str(col) for col in df.columns}

    if requested_column and requested_column.strip():
        req_clean = requested_column.strip()
        if req_clean in columns:
            return req_clean
        if req_clean.lower() in clean_map:
            return clean_map[req_clean.lower()]
        raise HTTPException(
            status_code=400,
            detail=(
                f"Kolom '{req_clean}' tidak ditemukan pada file CSV. "
                f"Kolom yang tersedia: {', '.join(columns)}"
            ),
        )

    # 1. Cocokkan berdasarkan daftar nama kolom ulasan prioritas
    for candidate in PREFERRED_TEXT_COLUMNS:
        if candidate in clean_map:
            return clean_map[candidate]

    # 2. Cocokkan sebagian nama kolom (misal 'review_content', 'teks_ulasan')
    for col in columns:
        low = col.strip().lower()
        if any(bad in low for bad in EXCLUDED_FALLBACK_KEYWORDS):
            continue
        if any(key in low for key in ("ulasan", "review", "komentar", "comment", "text", "teks")):
            return col

    # 3. Fallback: pilih kolom bertipe objek/string non-URL dengan rata-rata panjang teks terbesar
    best_col: Optional[str] = None
    best_avg_len = 0.0
    sample_df = df.head(200)

    for col in columns:
        low = col.strip().lower()
        if low.startswith("unnamed:") or any(bad in low for bad in EXCLUDED_FALLBACK_KEYWORDS):
            continue
        series = sample_df[col]
        if not (pd.api.types.is_string_dtype(series) or series.dtype == object):
            continue
        non_null = series.dropna().astype(str).str.strip()
        non_null = non_null[non_null != ""]
        if non_null.empty:
            continue
        # Abaikan kolom yang mayoritas isinya URL
        url_ratio = non_null.str.contains(r"^https?://", case=False, regex=True).mean()
        if url_ratio > 0.5:
            continue
        avg_len = float(non_null.str.len().mean())
        if avg_len > best_avg_len:
            best_avg_len = avg_len
            best_col = col

    if best_col is not None:
        return best_col

    raise HTTPException(
        status_code=400,
        detail=(
            "Kolom teks ulasan tidak dapat dideteksi secara otomatis. "
            f"Silakan tentukan parameter 'column_name' dari kolom tersedia: {', '.join(columns)}"
        ),
    )


def _slice_dataframe(
    df: pd.DataFrame, max_rows: Optional[int], sample_mode: str
) -> pd.DataFrame:
    """Membatasi jumlah baris CSV bila max_rows diatur (mendukung mode 'first' dan 'random')."""
    if max_rows is None or max_rows <= 0 or len(df) <= max_rows:
        return df

    mode = (sample_mode or "first").strip().lower()
    if mode == "random":
        return df.sample(n=max_rows, random_state=42)
    return df.head(max_rows)


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """Menyajikan halaman Web UI utama."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Halaman Web UI (static/index.html) tidak ditemukan.")
    return FileResponse(str(index_path))


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon() -> FileResponse:
    """Menyajikan logo Politeknik Negeri Bali sebagai favicon browser."""
    logo_path = STATIC_DIR / "logo-pnb.png"
    if not logo_path.exists():
        raise HTTPException(status_code=404, detail="Favicon tidak ditemukan.")
    return FileResponse(str(logo_path), media_type="image/png")


@app.get("/health")
async def health_check() -> dict[str, Any]:
    """Memeriksa status server, model Hugging Face, dan ketersediaan dataset lokal."""
    return {
        "status": "ok",
        "model_loaded": model_service.is_loaded,
        "model_name": MODEL_NAME,
        "model_url": MODEL_URL,
        "model_description": MODEL_DESCRIPTION,
        "device": str(model_service.device),
        "labels": ALL_DISPLAY_LABELS,
        "tokopedia_dataset_available": TOKOPEDIA_DATASET_PATH.exists(),
        "tokopedia_dataset_file": TOKOPEDIA_DATASET_PATH.name if TOKOPEDIA_DATASET_PATH.exists() else None,
        "tfidf_corpus_ready": model_service.corpus_index.is_ready,
        "tfidf_corpus_documents": len(model_service.corpus_index.records),
    }


@app.post("/predict-text")
async def predict_text_endpoint(payload: PredictTextRequest) -> dict[str, Any]:
    """Menganalisis emosi & nada dari 1 teks ulasan produk."""
    if not payload.text or not payload.text.strip():
        raise HTTPException(status_code=400, detail="Teks ulasan tidak boleh kosong.")

    if is_empty_text(payload.text):
        raise HTTPException(
            status_code=400,
            detail=(
                "Teks ulasan tidak mengandung kata yang valid setelah pembersihan "
                "(hanya berisi URL, emoji, atau tanda baca)."
            ),
        )

    try:
        return model_service.predict_single(payload.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Gagal memproses /predict-text")
        raise HTTPException(status_code=500, detail=f"Terjadi kesalahan saat prediksi: {exc}") from exc


@app.post("/predict-csv")
async def predict_csv_endpoint(
    file: UploadFile = File(..., description="File CSV berisi daftar ulasan produk."),
    column_name: Optional[str] = Form(default=None),
    column_name_query: Optional[str] = Query(default=None, alias="column_name"),
    max_rows: Optional[int] = Form(default=None),
    sample_mode: str = Form(default="first"),
) -> dict[str, Any]:
    """Menganalisis emosi & nada banyak ulasan produk dari file unggahan .csv."""
    filename = file.filename or ""
    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Format file tidak didukung. Harap unggah file berekstensi .csv.",
        )

    raw_bytes = await file.read()
    if not raw_bytes or not raw_bytes.strip():
        raise HTTPException(status_code=400, detail="File CSV kosong (0 byte).")

    df = _read_csv_bytes(raw_bytes)
    if df.empty or len(df.columns) == 0:
        raise HTTPException(
            status_code=400,
            detail="File CSV tidak memiliki baris data ulasan.",
        )

    effective_column_arg = column_name or column_name_query
    detected_column = _detect_review_column(df, effective_column_arg)

    if max_rows is not None and max_rows <= 0:
        raise HTTPException(
            status_code=400,
            detail="Parameter max_rows harus bernilai bilangan bulat positif.",
        )

    total_rows_in_file = int(len(df))
    sliced_df = _slice_dataframe(df, max_rows=max_rows, sample_mode=sample_mode)
    texts = [
        "" if pd.isna(val) else str(val)
        for val in sliced_df[detected_column].tolist()
    ]

    try:
        batch_result = model_service.predict_batch(texts)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Gagal memproses /predict-csv")
        raise HTTPException(status_code=500, detail=f"Terjadi kesalahan saat prediksi batch: {exc}") from exc

    return {
        "filename": filename,
        "detected_column": detected_column,
        "available_columns": [str(c) for c in df.columns],
        "total_rows_in_file": total_rows_in_file,
        "sampled_rows": int(len(sliced_df)),
        "sample_mode": sample_mode if (max_rows and total_rows_in_file > max_rows) else "all",
        **batch_result,
    }


@app.post("/predict-tokopedia-sample")
async def predict_tokopedia_sample(payload: TokopediaSampleRequest = TokopediaSampleRequest()) -> dict[str, Any]:
    """Mengambil sampel langsung dari dataset lokal tokopedia-product-reviews-2019.csv untuk uji cepat."""
    if not TOKOPEDIA_DATASET_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                "Dataset lokal 'tokopedia-product-reviews-2019.csv' tidak ditemukan di direktori proyek."
            ),
        )

    try:
        df = pd.read_csv(TOKOPEDIA_DATASET_PATH)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail=f"Gagal membaca dataset Tokopedia: {exc}",
        ) from exc

    total_rows_in_file = int(len(df))
    detected_column = _detect_review_column(df, "text")

    if payload.balanced and "rating" in df.columns:
        per_rating = max(1, payload.max_rows // 5)
        parts: list[pd.DataFrame] = []
        for rating_val in (1, 2, 3, 4, 5):
            subset = df[df["rating"] == rating_val]
            if not subset.empty:
                take = min(per_rating, len(subset))
                parts.append(subset.sample(n=take, random_state=42))
        sampled_df = pd.concat(parts, ignore_index=True) if parts else df.sample(n=min(payload.max_rows, len(df)), random_state=42)
        if len(sampled_df) < payload.max_rows:
            extra_needed = min(payload.max_rows - len(sampled_df), len(df) - len(sampled_df))
            if extra_needed > 0:
                extra = df.sample(n=extra_needed, random_state=99)
                sampled_df = pd.concat([sampled_df, extra], ignore_index=True)
        sampled_df = sampled_df.head(payload.max_rows)
        sample_mode = "balanced_rating_1_to_5"
    else:
        sampled_df = df.sample(n=min(payload.max_rows, len(df)), random_state=42)
        sample_mode = "random"

    texts = [
        "" if pd.isna(val) else str(val)
        for val in sampled_df[detected_column].tolist()
    ]

    batch_result = model_service.predict_batch(texts)

    # Perkaya tiap baris dengan rating & kategori produk asli jika tersedia
    if "rating" in sampled_df.columns and "category" in sampled_df.columns:
        meta_rows = sampled_df[["rating", "category", "product_name"]].to_dict(orient="records")
        for item in batch_result["results"]:
            idx = item["row_number"] - 1
            if 0 <= idx < len(meta_rows):
                item["rating"] = int(meta_rows[idx]["rating"]) if pd.notna(meta_rows[idx]["rating"]) else None
                item["category"] = str(meta_rows[idx]["category"])
                item["product_name"] = str(meta_rows[idx]["product_name"])

    return {
        "filename": TOKOPEDIA_DATASET_PATH.name,
        "detected_column": detected_column,
        "available_columns": [str(c) for c in df.columns],
        "total_rows_in_file": total_rows_in_file,
        "sampled_rows": int(len(sampled_df)),
        "sample_mode": sample_mode,
        **batch_result,
    }
