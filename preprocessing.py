"""Modul pembersihan dan prapemrosesan teks ulasan e-commerce berbahasa Indonesia.

Tahapan preprocessing diselaraskan dengan pipeline NLP standar:
1. Pembersihan noise awal (dekode entitas HTML, hapus URL, emoji berlebihan, spasi)
2. Tokenisasi (memecah teks menjadi token kata & tanda baca)
3. Case Folding + Punctuation & Noise Removal (huruf kecil, hapus tanda baca/noise)
4. Filtering / Stopword Removal (menghapus kata umum informasi rendah)
5. Stemming Bahasa Indonesia menggunakan PySastrawi (mengubah kata ke bentuk dasar)
"""

from __future__ import annotations

import html
import math
import re
from functools import lru_cache
from typing import Any

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Kamus normalisasi kata slang / singkatan umum ulasan e-commerce Indonesia
SLANG_WORDS: dict[str, str] = {
    "bbrp": "beberapa",
    "bgs": "bagus",
    "bgt": "banget",
    "bgtt": "banget",
    "bkn": "bukan",
    "blm": "belum",
    "brg": "barang",
    "brng": "barang",
    "bs": "bisa",
    "bsa": "bisa",
    "bwt": "untuk",
    "cepet": "cepat",
    "cm": "cuma",
    "cma": "cuma",
    "cman": "cuma",
    "cpt": "cepat",
    "cuman": "cuma",
    "deskrpsi": "deskripsi",
    "dg": "dengan",
    "dgn": "dengan",
    "diskripsi": "deskripsi",
    "dlm": "dalam",
    "dpt": "dapat",
    "dr": "dari",
    "dri": "dari",
    "dtg": "datang",
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "gpp": "tidak apa",
    "gx": "tidak",
    "hrs": "harus",
    "jd": "jadi",
    "jg": "juga",
    "jga": "juga",
    "jlk": "jelek",
    "kalo": "kalau",
    "karna": "karena",
    "kl": "kalau",
    "klo": "kalau",
    "klu": "kalau",
    "kmrn": "kemarin",
    "knp": "kenapa",
    "krg": "kurang",
    "krn": "karena",
    "kyk": "seperti",
    "lg": "lagi",
    "lgi": "lagi",
    "mantul": "mantap",
    "msh": "masih",
    "ngga": "tidak",
    "nggak": "tidak",
    "ok": "oke",
    "ori": "orisinil",
    "pake": "pakai",
    "paking": "packing",
    "pd": "pada",
    "pdhl": "padahal",
    "pic": "gambar",
    "pict": "gambar",
    "pke": "pakai",
    "recomended": "rekomendasi",
    "recommended": "rekomendasi",
    "rekomen": "rekomendasi",
    "responya": "respon",
    "sampe": "sampai",
    "sdh": "sudah",
    "skrg": "sekarang",
    "sm": "sama",
    "sma": "sama",
    "smoga": "semoga",
    "spt": "seperti",
    "sy": "saya",
    "sya": "saya",
    "tak": "tidak",
    "tdk": "tidak",
    "tmpt": "tempat",
    "tp": "tapi",
    "tpi": "tapi",
    "trs": "terus",
    "udah": "sudah",
    "udh": "sudah",
    "ukrn": "ukuran",
    "utk": "untuk",
    "yg": "yang",
}

# Daftar stopword bahasa Indonesia (formal + informal e-commerce).
# Sengaja mempertahankan kata negasi/penentu nada seperti "tidak", "bukan",
# "kurang", "jangan", "belum" agar frasa pemicu (misal "tidak sesuai", "kurang rapi")
# tetap terekstrak sebagai kata kunci yang bermakna.
INDONESIAN_STOPWORDS: frozenset[str] = frozenset(
    {
        "ada",
        "adalah",
        "agar",
        "aja",
        "akan",
        "aku",
        "anda",
        "apa",
        "apakah",
        "atas",
        "atau",
        "ataupun",
        "bagaimana",
        "bagi",
        "bahkan",
        "bahwa",
        "banyak",
        "barusan",
        "bawah",
        "beberapa",
        "begini",
        "begitu",
        "bgt",
        "banget",
        "bila",
        "bisa",
        "bos",
        "bro",
        "bs",
        "buat",
        "cm",
        "cuma",
        "cuman",
        "dah",
        "dalam",
        "dan",
        "dapat",
        "dari",
        "deh",
        "dengan",
        "dgn",
        "di",
        "dia",
        "dlm",
        "dong",
        "dr",
        "dri",
        "dpt",
        "gan",
        "gini",
        "gitu",
        "gt",
        "hal",
        "hanya",
        "harus",
        "hrs",
        "ia",
        "ini",
        "itu",
        "iya",
        "jadi",
        "jd",
        "jg",
        "jga",
        "juga",
        "kak",
        "kakak",
        "kalo",
        "kalau",
        "kami",
        "kamu",
        "kan",
        "karena",
        "karna",
        "kasih",
        "kayak",
        "ke",
        "kemarin",
        "kenapa",
        "ketika",
        "kita",
        "kl",
        "klo",
        "klu",
        "ko",
        "kok",
        "krn",
        "kyk",
        "lagi",
        "lah",
        "lain",
        "lainnya",
        "lebih",
        "lg",
        "lgi",
        "lo",
        "loh",
        "lu",
        "makasih",
        "maka",
        "mas",
        "masih",
        "mau",
        "mbak",
        "memang",
        "menjadi",
        "mereka",
        "min",
        "msh",
        "nah",
        "namun",
        "nih",
        "nya",
        "oleh",
        "om",
        "pada",
        "padahal",
        "pak",
        "paling",
        "para",
        "pas",
        "pd",
        "per",
        "pernah",
        "punya",
        "pun",
        "saat",
        "saja",
        "sama",
        "sambil",
        "sampai",
        "sampe",
        "sana",
        "sangat",
        "saya",
        "sdh",
        "sebagai",
        "sebuah",
        "secara",
        "sedang",
        "sehingga",
        "sekali",
        "sekarang",
        "selalu",
        "selama",
        "semua",
        "semuanya",
        "sendiri",
        "seperti",
        "serta",
        "setelah",
        "setiap",
        "si",
        "sih",
        "sini",
        "sis",
        "situ",
        "sm",
        "sma",
        "spt",
        "sudah",
        "sy",
        "sya",
        "tadi",
        "tapi",
        "telah",
        "tentang",
        "terima",
        "tersebut",
        "tetap",
        "tetapi",
        "thank",
        "thanks",
        "thankyou",
        "thx",
        "tiap",
        "tp",
        "tpi",
        "tq",
        "trs",
        "terus",
        "tuh",
        "udah",
        "udh",
        "untuk",
        "utk",
        "waktu",
        "ya",
        "yah",
        "yaitu",
        "yakni",
        "yang",
        "yg",
    }
)

# Pola regex terkompilasi untuk performa cepat
_URL_PATTERN = re.compile(
    r"(?:https?://\S+|www\.\S+|ftp://\S+)",
    flags=re.IGNORECASE,
)
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # Emoticon wajah
    "\U0001F300-\U0001F5FF"  # Simbol & piktograf
    "\U0001F680-\U0001F6FF"  # Transportasi & peta
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"  # Simbol & piktograf tambahan
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\U00002702-\U000027B0"
    "\U00002600-\U000026FF"
    "\U00002300-\U000023FF"
    "\U0000FE0F"             # Variation selector
    "\U0000200D"             # Zero-width joiner
    "]+",
    flags=re.UNICODE,
)
_CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_REPEATED_PUNCT_PATTERN = re.compile(r"([!?.,;:-])\1{2,}")
_REPEATED_CHAR_PATTERN = re.compile(r"([A-Za-z])\1{3,}")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_WORD_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
_TOKEN_WITH_PUNCT_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[^\w\s]")
_KEYWORD_TOKEN_PATTERN = re.compile(r"[a-z]{2,}")

# Singleton stemmer Bahasa Indonesia (PySastrawi - Nazief-Adriani)
_STEMMER = None


def _get_stemmer():
    global _STEMMER
    if _STEMMER is None:
        _STEMMER = StemmerFactory().create_stemmer()
    return _STEMMER


@lru_cache(maxsize=65536)
def stem_word(word: str) -> str:
    """Mengubah satu kata bahasa Indonesia ke bentuk dasar menggunakan PySastrawi (dengan cache)."""
    if not word or len(word) <= 3:
        return word
    stemmed = _get_stemmer().stem(word)
    return stemmed if stemmed else word


def stem_tokens(tokens: list[str]) -> list[str]:
    """Menerapkan stemming bahasa Indonesia pada daftar token."""
    return [stem_word(tok) for tok in tokens if tok]


def clean_text(text: Any) -> str:
    """Membersihkan teks ulasan dari HTML entities, URL, emoji berlebihan, dan spasi berlebih.

    Teks bersih ini tetap mempertahankan struktur kalimat alami agar optimal untuk model
    Transformer (RoBERTa/BERT).
    """
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""

    raw = str(text)
    if not raw.strip():
        return ""

    # 1. Dekode entitas HTML (contoh: &#34; -> ", &#40; -> (, &amp; -> &)
    cleaned = html.unescape(raw)

    # 2. Hapus tag HTML sederhana dan URL
    cleaned = _HTML_TAG_PATTERN.sub(" ", cleaned)
    cleaned = _URL_PATTERN.sub(" ", cleaned)

    # 3. Hapus emoji berlebihan & karakter kontrol non-cetak
    cleaned = _EMOJI_PATTERN.sub(" ", cleaned)
    cleaned = _CONTROL_CHAR_PATTERN.sub(" ", cleaned)

    # 4. Normalisasi tanda baca dan huruf berulang ekstrem
    cleaned = _REPEATED_PUNCT_PATTERN.sub(r"\1", cleaned)
    cleaned = _REPEATED_CHAR_PATTERN.sub(r"\1\1", cleaned)

    # 5. Normalisasi spasi berlebih
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()

    return cleaned


def is_empty_text(text: Any) -> bool:
    """Memeriksa apakah teks kosong atau tidak memiliki karakter alfanumerik setelah dibersihkan."""
    cleaned = clean_text(text)
    if not cleaned:
        return True
    return not bool(re.search(r"[A-Za-z0-9]", cleaned))


def count_words(text: str) -> int:
    """Menghitung jumlah kata pada teks yang sudah dibersihkan."""
    if not text:
        return 0
    return len(_WORD_PATTERN.findall(text))


def normalize_slang(tokens: list[str]) -> list[str]:
    """Menormalisasi singkatan & kata slang e-commerce Indonesia ke bentuk baku."""
    normalized: list[str] = []
    for tok in tokens:
        mapped = SLANG_WORDS.get(tok, tok)
        if " " in mapped:
            normalized.extend(mapped.split())
        else:
            normalized.append(mapped)
    return normalized


def tokenize_for_keywords(text: str, apply_stemming: bool = False) -> list[str]:
    """Menghasilkan token bersih berbahasa Indonesia (normalisasi slang + stopword + opsional stemming)."""
    if not text:
        return []
    tokens = _KEYWORD_TOKEN_PATTERN.findall(text.lower())
    normalized = normalize_slang(tokens)
    filtered = [tok for tok in normalized if tok not in INDONESIAN_STOPWORDS]
    if apply_stemming:
        return stem_tokens(filtered)
    return filtered


def get_preprocessing_steps(text: Any) -> dict[str, Any]:
    """Menjalankan dan mengembalikan rincian lengkap 5 tahap preprocessing NLP:

    1. Tokenisasi (memecah teks bersih menjadi token kata dan tanda baca)
    2. Case Folding & Punctuation/Noise Removal (huruf kecil, tanpa tanda baca & angka noise)
    3. Normalisasi Slang (mengubah singkatan/kata gaul e-commerce ke kata baku)
    4. Filtering / Stopword Removal (membuang kata umum bahasa Indonesia)
    5. Stemming (mengubah kata ke bentuk dasar dengan PySastrawi)
    """
    cleaned = clean_text(text)
    if not cleaned:
        return {
            "cleaned_text": "",
            "tokenization": [],
            "case_folding": [],
            "slang_normalization": [],
            "filtering": [],
            "stemming": [],
            "stemmed_text": "",
        }

    # Tahap 1: Tokenisasi
    tokenization = _TOKEN_WITH_PUNCT_PATTERN.findall(cleaned)

    # Tahap 2: Case Folding + Punctuation & Noise Removal
    case_folding = _KEYWORD_TOKEN_PATTERN.findall(cleaned.lower())

    # Tahap 3: Normalisasi Slang / Singkatan E-Commerce
    slang_normalization = normalize_slang(case_folding)

    # Tahap 4: Filtering (Stopword Removal)
    filtering = [tok for tok in slang_normalization if tok not in INDONESIAN_STOPWORDS]

    # Tahap 5: Stemming (PySastrawi)
    stemming = stem_tokens(filtering)

    return {
        "cleaned_text": cleaned,
        "tokenization": tokenization,
        "case_folding": case_folding,
        "slang_normalization": slang_normalization,
        "filtering": filtering,
        "stemming": stemming,
        "stemmed_text": " ".join(stemming),
    }


def preprocess_for_tfidf(text: str) -> str:
    """Menghasilkan string token yang sudah melalui case folding, filtering, dan stemming."""
    tokens = tokenize_for_keywords(clean_text(text), apply_stemming=True)
    return " ".join(tokens)
