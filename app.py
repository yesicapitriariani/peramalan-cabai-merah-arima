from __future__ import annotations

import base64
import io
import warnings
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, pacf

# ==============================================================================
# KONFIGURASI HALAMAN & KONSTANTA
# ==============================================================================
st.set_page_config(
    page_title="Peramalan Penjualan Cabai Merah — ARIMA",
    page_icon="🌶️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_XLSX_PATH = BASE_DIR / "data" / "harga_cabai_merah_jatim.xlsx"
SAMPLE_CSV_PATH = BASE_DIR / "data" / "harga_cabai_merah_jatim.csv"

FREQ_MAP: dict[str, dict[str, str]] = {
    "Harian": {"code": "D", "label": "Hari", "rolling_label": "MA 7 Hari", "rolling_win": "7"},
    "Mingguan": {"code": "W-MON", "label": "Minggu", "rolling_label": "MA 4 Minggu", "rolling_win": "4"},
    "Bulanan": {"code": "MS", "label": "Bulan", "rolling_label": "MA 3 Bulan", "rolling_win": "3"},
    "Tahunan": {"code": "YS", "label": "Tahun", "rolling_label": "MA 2 Tahun", "rolling_win": "2"},
}

CRIMSON_DARK = "#7F0000"
CRIMSON_MAIN = "#B71C1C"
RED_PRIMARY = "#D32F2F"
RED_ACCENT = "#EF4444"
ROSE_SOFT = "#FEE2E2"
SLATE_DARK = "#1E293B"
SLATE_MUTED = "#64748B"


# ==============================================================================
# GAYA VISUAL CSS (MERAH MODERN, AKTIF & INTERAKTIF)
# ==============================================================================
def inject_custom_css() -> None:
    """Menyuntikkan CSS kustom bertema merah modern ke aplikasi Streamlit."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color-scheme: light;
        }

        /* Latar belakang utama lembut bernuansa merah + pastikan teks selalu kontras gelap */
        .stApp {
            background: linear-gradient(180deg, #FFF9F9 0%, #FFF4F4 100%);
            color: #2B0B0E;
        }
        .stApp p, .stApp span, .stApp label, .stApp li,
        .stApp [data-testid="stMarkdownContainer"],
        .stApp [data-testid="stWidgetLabel"] p {
            color: #2B0B0E;
        }
        .stApp [data-testid="stCaptionContainer"] p {
            color: #6B3A3E !important;
        }

        /* Sidebar styling dengan kontras teks tegas */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #FFF2F2 0%, #FFE8E8 100%);
            border-right: 1px solid rgba(183, 28, 28, 0.14);
            color: #2B0B0E;
        }
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
            color: #2B0B0E !important;
        }
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #6B3A3E !important;
        }
        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3 {
            color: #7F0000 !important;
            font-weight: 700;
        }
        section[data-testid="stSidebar"] [data-baseweb="select"] > div,
        section[data-testid="stSidebar"] input {
            background-color: #FFFFFF !important;
            color: #2B0B0E !important;
            border-color: rgba(183, 28, 28, 0.25) !important;
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            background-color: #FFFFFF !important;
            color: #2B0B0E !important;
            border: 1.5px dashed #D32F2F !important;
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
            color: #2B0B0E !important;
        }

        /* Header Banner Gradasi Merah */
        .hero-banner {
            background: linear-gradient(135deg, #6E0D0D 0%, #B71C1C 48%, #E53935 100%);
            border-radius: 20px;
            padding: 1.85rem 2.2rem;
            color: #FFFFFF !important;
            margin-bottom: 1.4rem;
            box-shadow: 0 14px 32px rgba(183, 28, 28, 0.24);
            border: 1px solid rgba(255, 255, 255, 0.18);
            position: relative;
            overflow: hidden;
        }
        .hero-banner * {
            color: #FFFFFF !important;
        }
        .hero-banner::after {
            content: "";
            position: absolute;
            top: -45px;
            right: -45px;
            width: 220px;
            height: 220px;
            background: radial-gradient(circle, rgba(255,255,255,0.16) 0%, rgba(255,255,255,0) 70%);
            border-radius: 50%;
            pointer-events: none;
        }
        .hero-kicker {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            backdrop-filter: blur(6px);
            padding: 0.28rem 0.8rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 0.65rem;
            border: 1px solid rgba(255, 255, 255, 0.25);
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 0.45rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            opacity: 0.92;
            margin: 0 0 1rem 0;
            max-width: 820px;
            line-height: 1.5;
        }
        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
        }
        .hero-pill {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.24);
            border-radius: 10px;
            padding: 0.35rem 0.78rem;
            font-size: 0.82rem;
            font-weight: 600;
            color: #FFF5F5;
        }

        /* Kartu KPI interaktif dengan efek hover */
        .kpi-card {
            background: #FFFFFF;
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            border: 1px solid rgba(211, 47, 47, 0.14);
            border-top: 4px solid #D32F2F;
            box-shadow: 0 6px 18px rgba(127, 0, 0, 0.06);
            transition: transform 0.24s cubic-bezier(0.4, 0, 0.2, 1),
                        box-shadow 0.24s cubic-bezier(0.4, 0, 0.2, 1),
                        border-color 0.24s ease;
            height: 100%;
        }
        .kpi-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 14px 28px rgba(211, 47, 47, 0.16);
            border-color: rgba(211, 47, 47, 0.42);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #7F3D42;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 800;
            color: #2B0B0E;
            font-family: 'JetBrains Mono', 'Plus Jakarta Sans', monospace;
            line-height: 1.2;
            margin-bottom: 0.35rem;
        }
        .kpi-sub {
            font-size: 0.8rem;
            font-weight: 500;
            color: #6B4A4D;
        }
        .kpi-badge-up {
            color: #B71C1C;
            background: #FEE2E2;
            padding: 0.12rem 0.48rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.75rem;
        }
        .kpi-badge-down {
            color: #065F46;
            background: #D1FAE5;
            padding: 0.12rem 0.48rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.75rem;
        }
        .kpi-badge-neutral {
            color: #475569;
            background: #F1F5F9;
            padding: 0.12rem 0.48rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.75rem;
        }

        /* Tab styling tegas & modern */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: #FFFFFF;
            padding: 6px 8px;
            border-radius: 14px;
            border: 1px solid rgba(211, 47, 47, 0.16);
            box-shadow: 0 4px 12px rgba(127, 0, 0, 0.04);
            overflow-x: auto;
            flex-wrap: nowrap;
        }
        .stTabs [data-baseweb="tab"] {
            height: 44px;
            border-radius: 10px;
            padding: 0 16px;
            font-weight: 700;
            font-size: 0.9rem;
            color: #6B2D32;
            background-color: transparent;
            border: none;
            white-space: nowrap;
            flex-shrink: 0;
            transition: all 0.2s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            background-color: #FFF0F0;
            color: #B71C1C;
        }
        .stTabs [aria-selected="true"],
        .stTabs [aria-selected="true"] * {
            background: linear-gradient(135deg, #B71C1C 0%, #E53935 100%) !important;
            color: #FFFFFF !important;
            box-shadow: 0 6px 14px rgba(211, 47, 47, 0.28);
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }

        /* Tombol aksi utama & download */
        .stButton > button,
        .stDownloadButton > button {
            background: linear-gradient(135deg, #B71C1C 0%, #E53935 100%) !important;
            color: #FFFFFF !important;
            border: none;
            border-radius: 12px;
            font-weight: 700;
            padding: 0.58rem 1.2rem;
            box-shadow: 0 6px 16px rgba(211, 47, 47, 0.24);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .stButton > button *,
        .stDownloadButton > button * {
            color: #FFFFFF !important;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 22px rgba(211, 47, 47, 0.34);
            color: #FFFFFF !important;
        }

        /* Section box / callout */
        .section-card {
            background: #FFFFFF;
            border-radius: 16px;
            padding: 1.2rem 1.35rem;
            border: 1px solid rgba(211, 47, 47, 0.14);
            box-shadow: 0 4px 16px rgba(127, 0, 0, 0.04);
            margin-bottom: 1rem;
        }
        .section-title {
            font-size: 1.05rem;
            font-weight: 800;
            color: #7F0000;
            margin-bottom: 0.5rem;
        }

        /* Status pill untuk ADF */
        .status-stasioner {
            display: inline-block;
            background: #D1FAE5;
            color: #065F46;
            border: 1px solid #6EE7B7;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.8rem;
        }
        .status-nonstasioner {
            display: inline-block;
            background: #FEE2E2;
            color: #991B1B;
            border: 1px solid #FCA5A5;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# UTILITAS FORMAT ANGKA & UI
# ==============================================================================
def format_id_number(value: float | int, decimals: int = 0) -> str:
    """Memformat angka ke format Indonesia (titik sebagai pemisah ribuan)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    badge_text: str | None = None,
    badge_type: str = "neutral",
) -> str:
    """Mengembalikan HTML kartu KPI dengan efek hover."""
    badge_html = ""
    if badge_text:
        badge_cls = {
            "up": "kpi-badge-up",
            "down": "kpi-badge-down",
            "neutral": "kpi-badge-neutral",
        }.get(badge_type, "kpi-badge-neutral")
        badge_html = f'<span class="{badge_cls}">{badge_text}</span> '

    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{badge_html}{subtitle}</div>
    </div>
    """


# ==============================================================================
# PEMUATAN & PRA-PEMROSESAN DATA
# ==============================================================================
EMBEDDED_SAMPLE_CSV_B64 = (
    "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"
)


def _decode_embedded_sample_df() -> pd.DataFrame:
    """Mendekode dataset contoh bawaan yang tertanam di dalam app.py."""
    csv_bytes = zlib.decompress(base64.b64decode(EMBEDDED_SAMPLE_CSV_B64))
    return pd.read_csv(io.BytesIO(csv_bytes))


@st.cache_data(show_spinner=False)
def load_sample_excel_bytes() -> bytes | None:
    """Membaca file Excel contoh bawaan sebagai bytes untuk tombol unduh."""
    if SAMPLE_XLSX_PATH.exists():
        return SAMPLE_XLSX_PATH.read_bytes()
    df = _decode_embedded_sample_df()
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Data_Harian", index=False)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def get_excel_sheet_names(file_bytes: bytes) -> list[str]:
    """Mengambil daftar nama sheet pada file Excel."""
    with pd.ExcelFile(io.BytesIO(file_bytes), engine="openpyxl") as xl:
        return list(xl.sheet_names)


@st.cache_data(show_spinner=False)
def read_uploaded_file(file_bytes: bytes, file_name: str, sheet_name: str | None = None) -> pd.DataFrame:
    """Membaca file CSV atau Excel menjadi DataFrame dengan penanganan encoding/delimiter."""
    ext = Path(file_name).suffix.lower()
    if ext == ".csv":
        last_err: Exception | None = None
        for enc in ("utf-8-sig", "utf-8", "latin1", "cp1252"):
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), encoding=enc, sep=None, engine="python")
                if not df.empty:
                    return df
            except Exception as err:
                last_err = err
        raise ValueError(f"File CSV gagal dibaca. Pastikan pemisah kolom valid ({last_err}).")

    if ext in (".xlsx", ".xls"):
        try:
            target_sheet = sheet_name if sheet_name else 0
            return pd.read_excel(io.BytesIO(file_bytes), sheet_name=target_sheet, engine="openpyxl")
        except Exception as err:
            raise ValueError(f"File Excel gagal dibaca: {err}")

    raise ValueError("Format file tidak didukung. Harap unggah file `.csv` atau `.xlsx`.")


def load_builtin_sample() -> tuple[pd.DataFrame, str]:
    """Memuat dataset contoh bawaan (Harga Cabai Merah Jawa Timur 2024–2026)."""
    if SAMPLE_XLSX_PATH.exists():
        df = pd.read_excel(SAMPLE_XLSX_PATH, sheet_name="Data_Harian", engine="openpyxl")
        return df, "Dataset Bawaan: Harga Cabai Merah Harian Jawa Timur (2024–2026)"
    if SAMPLE_CSV_PATH.exists():
        df = pd.read_csv(SAMPLE_CSV_PATH)
        return df, "Dataset Bawaan: Harga Cabai Merah Harian Jawa Timur (2024–2026)"
    df = _decode_embedded_sample_df()
    return df, "Dataset Bawaan: Harga Cabai Merah Harian Jawa Timur (2024–2026)"


def guess_default_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Menebak kolom waktu dan kolom target secara otomatis."""
    cols = list(df.columns)
    time_keywords = ("tanggal", "tgl", "date", "waktu", "time", "periode", "bulan", "tahun")
    target_keywords = ("harga", "penjualan", "sales", "demand", "permintaan", "target", "jumlah", "volume", "nilai")

    time_col = cols[0]
    for c in cols:
        if any(k in str(c).lower() for k in time_keywords):
            time_col = c
            break

    candidate_targets = [c for c in cols if c != time_col]
    target_col = candidate_targets[0] if candidate_targets else cols[0]

    # Prioritaskan kolom numerik yang cocok dengan kata kunci bisnis
    numeric_cols = [c for c in candidate_targets if pd.api.types.is_numeric_dtype(df[c])]
    for c in numeric_cols:
        if any(k in str(c).lower() for k in target_keywords):
            return time_col, c
    for c in candidate_targets:
        if any(k in str(c).lower() for k in target_keywords):
            return time_col, c
    if numeric_cols:
        return time_col, numeric_cols[0]
    return time_col, target_col


def clean_numeric_series(series: pd.Series) -> pd.Series:
    """Membersihkan teks angka (mis. 'Rp 55.250' atau koma) menjadi float numerik."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = (
        series.astype(str)
        .str.replace("Rp", "", case=False, regex=False)
        .str.replace("IDR", "", case=False, regex=False)
        .str.strip()
    )
    # Tangani format ribuan Indonesia jika ada titik ribuan tanpa koma atau koma desimal
    has_dot_thousands = cleaned.str.contains(r"^\d{1,3}(\.\d{3})+$", regex=True, na=False).mean() > 0.5
    if has_dot_thousands:
        cleaned = cleaned.str.replace(".", "", regex=False)
    cleaned = cleaned.str.replace(",", "", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def prepare_time_series(
    raw_df: pd.DataFrame,
    time_col: str,
    target_col: str,
    freq_label: str,
    missing_strategy: str,
) -> tuple[pd.Series, pd.DataFrame, dict[str, Any]]:
    """
    Membersihkan, memvalidasi, dan menyusun deret waktu teratur untuk ARIMA.
    Mengembalikan (series_bersih, df_tampilan, info_pembersihan).
    """
    if time_col == target_col:
        raise ValueError("Kolom Waktu dan Kolom Target tidak boleh sama. Pilih dua kolom yang berbeda.")

    df = raw_df.copy()
    total_raw_rows = len(df)

    # Parse tanggal dengan penanganan format Indonesia/umum
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed_dates = pd.to_datetime(df[time_col], errors="coerce")
        if parsed_dates.notna().sum() < max(5, int(0.5 * total_raw_rows)):
            parsed_dayfirst = pd.to_datetime(df[time_col], errors="coerce", dayfirst=True)
            if parsed_dayfirst.notna().sum() > parsed_dates.notna().sum():
                parsed_dates = parsed_dayfirst

    invalid_date_count = int(parsed_dates.isna().sum())
    valid_date_count = int(parsed_dates.notna().sum())

    if valid_date_count == 0 or valid_date_count < 10:
        raise ValueError(
            f"Kolom waktu '{time_col}' tidak memiliki format tanggal yang valid "
            f"(hanya {valid_date_count} dari {total_raw_rows} baris yang terbaca sebagai tanggal). "
            "Gunakan format seperti YYYY-MM-DD (misal 2024-01-01) atau tanggal Excel standar."
        )

    df["_parsed_date"] = parsed_dates
    df["_parsed_target"] = clean_numeric_series(df[target_col])

    # Buang baris yang tanggalnya tidak valid (mis. baris ringkasan di akhir sheet)
    df = df.dropna(subset=["_parsed_date"]).copy()
    df = df.sort_values("_parsed_date")

    missing_target_raw = int(df["_parsed_target"].isna().sum())
    if df["_parsed_target"].notna().sum() < 10:
        raise ValueError(
            f"Kolom target '{target_col}' harus berisi angka valid. "
            f"Saat ini hanya ditemukan {int(df['_parsed_target'].notna().sum())} nilai numerik."
        )

    # Agregasi jika ada tanggal duplikat
    dup_count = int(df.duplicated(subset=["_parsed_date"]).sum())
    status_series = None
    if "Status" in df.columns:
        status_map = df.groupby("_parsed_date")["Status"].last()
    else:
        status_map = None

    ts_raw = df.groupby("_parsed_date")["_parsed_target"].mean()

    freq_code = FREQ_MAP[freq_label]["code"]

    # Sesuaikan ke grid frekuensi teratur
    if freq_label == "Harian":
        full_idx = pd.date_range(start=ts_raw.index.min(), end=ts_raw.index.max(), freq=freq_code)
        ts_regular = ts_raw.reindex(full_idx)
    else:
        ts_regular = ts_raw.resample(freq_code).mean()

    gap_count = int(ts_regular.isna().sum()) - missing_target_raw
    gap_count = max(0, gap_count)
    total_missing = int(ts_regular.isna().sum())

    # Tangani missing values
    if total_missing > 0:
        if missing_strategy == "Interpolasi Linear (Disarankan)":
            ts_clean = ts_regular.interpolate(method="linear").bfill().ffill()
        elif missing_strategy == "Forward Fill (Nilai Sebelumnya)":
            ts_clean = ts_regular.ffill().bfill()
        else:
            ts_clean = ts_regular.dropna()
    else:
        ts_clean = ts_regular.copy()

    ts_clean.name = target_col
    ts_clean.index.name = "Tanggal"

    if len(ts_clean) < 15:
        raise ValueError(
            f"Jumlah data valid terlalu sedikit ({len(ts_clean)} periode). "
            "ARIMA memerlukan minimal 15 periode observasi agar dapat memodelkan pola dengan baik."
        )

    if ts_clean.nunique() <= 1:
        raise ValueError(
            f"Nilai kolom target '{target_col}' bersifat konstan (semua bernilai sama: {ts_clean.iloc[0]}). "
            "Model ARIMA memerlukan variasi data historis."
        )

    # Susun DataFrame rapi untuk Eksplorasi
    display_df = pd.DataFrame({
        "Tanggal": ts_clean.index,
        target_col: ts_clean.values,
    })
    if status_map is not None and freq_label == "Harian":
        mapped_status = status_map.reindex(ts_clean.index).fillna("Diisi Otomatis")
        display_df["Status"] = mapped_status.values
    elif total_missing > 0:
        was_missing = ts_regular.reindex(ts_clean.index).isna().values
        display_df["Status"] = np.where(was_missing, "Diisi Otomatis", "Asli")

    info = {
        "total_raw_rows": total_raw_rows,
        "invalid_date_count": invalid_date_count,
        "missing_target_raw": missing_target_raw,
        "gap_count": gap_count,
        "total_missing_handled": total_missing,
        "duplicate_dates": dup_count,
        "final_obs": len(ts_clean),
        "freq_code": freq_code,
        "start_date": ts_clean.index.min(),
        "end_date": ts_clean.index.max(),
    }
    return ts_clean, display_df, info


# ==============================================================================
# ANALISIS STATISTIK & MODELING ARIMA
# ==============================================================================
@st.cache_data(show_spinner=False)
def run_adf_suite(values: tuple[float, ...]) -> list[dict[str, Any]]:
    """Menjalankan uji Augmented Dickey-Fuller untuk d = 0, 1, 2."""
    series = pd.Series(values)
    results: list[dict[str, Any]] = []
    labels = {
        0: "d = 0 (Data Asli)",
        1: "d = 1 (Differencing Orde 1)",
        2: "d = 2 (Differencing Orde 2)",
    }

    for d in (0, 1, 2):
        diff_s = series.copy()
        for _ in range(d):
            diff_s = diff_s.diff()
        diff_s = diff_s.dropna()

        if len(diff_s) < 8 or diff_s.nunique() <= 1:
            results.append(
                {
                    "d": d,
                    "label": labels[d],
                    "adf_stat": np.nan,
                    "p_value": np.nan,
                    "lags": 0,
                    "n_obs": len(diff_s),
                    "crit_1": np.nan,
                    "crit_5": np.nan,
                    "crit_10": np.nan,
                    "stationary": False,
                    "note": "Data tidak cukup atau konstan setelah differencing.",
                }
            )
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_res = adfuller(diff_s, autolag="AIC")

        stat, p_val, used_lag, n_obs, crit_vals = adf_res[0], adf_res[1], adf_res[2], adf_res[3], adf_res[4]
        is_stat = bool(p_val <= 0.05)
        results.append(
            {
                "d": d,
                "label": labels[d],
                "adf_stat": float(stat),
                "p_value": float(p_val),
                "lags": int(used_lag),
                "n_obs": int(n_obs),
                "crit_1": float(crit_vals["1%"]),
                "crit_5": float(crit_vals["5%"]),
                "crit_10": float(crit_vals["10%"]),
                "stationary": is_stat,
                "note": (
                    "Stasioner (tolak H₀, p-value ≤ 0,05)"
                    if is_stat
                    else "Tidak stasioner (gagal tolak H₀, p-value > 0,05)"
                ),
            }
        )
    return results


@st.cache_data(show_spinner=False)
def compute_acf_pacf(values: tuple[float, ...], d: int, max_lags: int = 30) -> dict[str, Any]:
    """Menghitung nilai ACF, PACF, dan batas kepercayaan 95%."""
    s = pd.Series(values)
    for _ in range(d):
        s = s.diff()
    s = s.dropna()

    n = len(s)
    nlags = min(max_lags, max(2, n // 2 - 2))
    if n < 10 or s.nunique() <= 1:
        raise ValueError("Data setelah differencing terlalu pendek atau konstan untuk menghitung ACF/PACF.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        acf_vals = acf(s, nlags=nlags, fft=False)
        pacf_lags = min(nlags, max(2, n // 2 - 2))
        pacf_vals = pacf(s, nlags=pacf_lags, method="ywm")

    conf_bound = 1.96 / np.sqrt(n)
    return {
        "acf": acf_vals,
        "pacf": pacf_vals,
        "nlags": nlags,
        "conf": float(conf_bound),
        "n": n,
    }


@st.cache_data(show_spinner=False)
def auto_arima_search(
    train_values: tuple[float, ...],
    max_p: int,
    max_d: int,
    max_q: int,
) -> tuple[tuple[int, int, int], pd.DataFrame]:
    """Mencari kombinasi (p, d, q) terbaik berdasarkan AIC terendah pada data latih."""
    y = pd.Series(train_values)
    candidates: list[dict[str, Any]] = []

    for d in range(0, max_d + 1):
        for p in range(0, max_p + 1):
            for q in range(0, max_q + 1):
                if p == 0 and d == 0 and q == 0:
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model = ARIMA(y, order=(p, d, q))
                        fitted = model.fit()
                    aic_val = float(fitted.aic)
                    bic_val = float(fitted.bic)
                    if np.isfinite(aic_val):
                        candidates.append(
                            {
                                "Order (p, d, q)": f"({p}, {d}, {q})",
                                "p": p,
                                "d": d,
                                "q": q,
                                "AIC": round(aic_val, 3),
                                "BIC": round(bic_val, 3),
                            }
                        )
                except Exception:
                    continue

    if not candidates:
        raise RuntimeError(
            "Auto-ARIMA tidak menemukan model yang berhasil konvergen pada rentang parameter yang dipilih. "
            "Coba ubah rentang (p, d, q) atau periksa kestabilan data."
        )

    cand_df = pd.DataFrame(candidates).sort_values("AIC", ascending=True).reset_index(drop=True)
    best_row = cand_df.iloc[0]
    best_order = (int(best_row["p"]), int(best_row["d"]), int(best_row["q"]))
    return best_order, cand_df


def fit_arima_safely(series: pd.Series, order: tuple[int, int, int]):
    """Melatih model ARIMA dengan penanganan error konvergensi yang jelas."""
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = ARIMA(series, order=order)
            fitted = model.fit()
        conv_warnings = [
            str(w.message)
            for w in caught
            if "converge" in str(w.message).lower() or "maximum likelihood" in str(w.message).lower()
        ]
        return fitted, conv_warnings
    except np.linalg.LinAlgError as err:
        raise RuntimeError(
            f"Model ARIMA{order} mengalami error matriks singular (LinAlgError): {err}. "
            "Coba kurangi orde p, d, atau q, atau aktifkan Auto-ARIMA."
        )
    except ValueError as err:
        raise RuntimeError(
            f"Parameter ARIMA{order} tidak valid untuk data ini: {err}. "
            "Pastikan jumlah observasi cukup dan data tidak konstan."
        )
    except Exception as err:
        raise RuntimeError(
            f"Model ARIMA{order} gagal dilatih atau tidak konvergen: {err}. "
            "Disarankan menurunkan nilai p/q atau menggunakan mode Auto-ARIMA."
        )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Menghitung metrik evaluasi MAE, RMSE, dan MAPE secara aman."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    non_zero_mask = y_true != 0
    if np.any(non_zero_mask):
        mape = float(np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100.0)
    else:
        mape = np.nan

    return {"mae": mae, "rmse": rmse, "mape": mape}


@st.cache_data(show_spinner=False)
def compute_full_forecast(
    values: tuple[float, ...],
    start_iso: str,
    end_iso: str,
    freq_code: str,
    order: tuple[int, int, int],
    n_periods: int,
) -> tuple[pd.DataFrame, list[str], dict[str, object]]:
    """Melatih ARIMA pada seluruh data historis dan menghasilkan dataframe ramalan N langkah serta metadata model."""
    idx = pd.date_range(start=pd.Timestamp(start_iso), end=pd.Timestamp(end_iso), freq=freq_code)
    if len(idx) != len(values):
        idx = pd.date_range(start=pd.Timestamp(start_iso), periods=len(values), freq=freq_code)
    full_series = pd.Series(values, index=idx)

    full_fit, full_warnings = fit_arima_safely(full_series, order)
    future_fc = full_fit.get_forecast(steps=n_periods)
    fc_mean = future_fc.predicted_mean.values
    fc_ci = future_fc.conf_int(alpha=0.05).values

    future_dates = pd.date_range(
        start=full_series.index[-1],
        periods=n_periods + 1,
        freq=freq_code,
    )[1:]

    last_actual = float(full_series.iloc[-1])
    fc_changes = [
        ((float(val) - last_actual) / last_actual * 100.0) if last_actual != 0 else 0.0
        for val in fc_mean
    ]

    forecast_df = pd.DataFrame(
        {
            "Tanggal": future_dates,
            "Prediksi": np.round(fc_mean, 2),
            "Batas Bawah (95%)": np.round(fc_ci[:, 0], 2),
            "Batas Atas (95%)": np.round(fc_ci[:, 1], 2),
            "Perubahan vs Terakhir (%)": np.round(fc_changes, 2),
        }
    )

    params_df = pd.DataFrame(
        {
            "Parameter": list(full_fit.param_names),
            "Nilai Estimasi": [round(float(v), 6) for v in full_fit.params],
            "Std. Error": [round(float(v), 6) if np.isfinite(v) else np.nan for v in full_fit.bse],
            "p-value": [round(float(v), 6) if np.isfinite(v) else np.nan for v in full_fit.pvalues],
        }
    )
    full_meta: dict[str, object] = {
        "aic": float(full_fit.aic),
        "bic": float(full_fit.bic),
        "ar1": float(full_fit.arparams[0]) if len(full_fit.arparams) > 0 else 0.0,
        "ma1": float(full_fit.maparams[0]) if len(full_fit.maparams) > 0 else 0.0,
        "params_df": params_df,
        "summary_text": full_fit.summary().as_text(),
    }
    return forecast_df, full_warnings, full_meta


@st.cache_data(show_spinner=False)
def compute_evaluation(
    train_values: tuple[float, ...],
    train_dates_iso: tuple[str, ...],
    test_values: tuple[float, ...],
    test_dates_iso: tuple[str, ...],
    order: tuple[int, int, int],
) -> dict[str, object]:
    """Melatih model pada data latih, mengevaluasi pada data uji, dan mengembalikan hasil terstruktur."""
    train_s = pd.Series(train_values, index=pd.to_datetime(list(train_dates_iso)))
    test_s = pd.Series(test_values, index=pd.to_datetime(list(test_dates_iso)))

    train_fit, train_warnings = fit_arima_safely(train_s, order)
    fc_test = train_fit.get_forecast(steps=len(test_s))
    pred_mean = pd.Series(fc_test.predicted_mean.values, index=test_s.index)
    pred_ci = pd.DataFrame(
        fc_test.conf_int(alpha=0.05).values,
        index=test_s.index,
        columns=["lower", "upper"],
    )
    metrics = compute_metrics(test_s.values, pred_mean.values)
    params_df = pd.DataFrame(
        {
            "Parameter": list(train_fit.param_names),
            "Nilai Estimasi": [round(float(v), 6) for v in train_fit.params],
            "Std. Error": [round(float(v), 6) if np.isfinite(v) else np.nan for v in train_fit.bse],
            "p-value": [round(float(v), 6) if np.isfinite(v) else np.nan for v in train_fit.pvalues],
        }
    )
    return {
        "train_warnings": train_warnings,
        "pred_mean": pred_mean,
        "pred_ci": pred_ci,
        "metrics": metrics,
        "aic": float(train_fit.aic),
        "bic": float(train_fit.bic),
        "ar1": float(train_fit.arparams[0]) if len(train_fit.arparams) > 0 else 0.0,
        "ma1": float(train_fit.maparams[0]) if len(train_fit.maparams) > 0 else 0.0,
        "params_df": params_df,
        "summary_text": train_fit.summary().as_text(),
    }


@st.cache_data(show_spinner=False)
def compute_decomposition(
    values: tuple[float, ...],
    dates_iso: tuple[str, ...],
    model_type: str,
    period: int,
) -> dict[str, object]:
    """Menghitung dekomposisi deret waktu (Aktual, Tren, Musiman, Residual) secara aman."""
    series = pd.Series(values, index=pd.to_datetime(list(dates_iso)))
    if len(series) < max(4, 2 * period):
        raise ValueError(
            f"Jumlah observasi ({len(series)}) belum mencukupi untuk periode musiman {period} "
            f"(minimal dibutuhkan {2 * period} observasi)."
        )
    if model_type == "multiplicative" and (series <= 0).any():
        raise ValueError(
            "Model dekomposisi Multiplicative tidak dapat digunakan karena terdapat nilai <= 0 pada data. "
            "Silakan pilih model Additive."
        )
    res = seasonal_decompose(series, model=model_type, period=period, extrapolate_trend="freq")
    return {
        "index": series.index,
        "observed": res.observed,
        "trend": res.trend,
        "seasonal": res.seasonal,
        "resid": res.resid,
    }


# ==============================================================================
# PEMBUAT GRAFIK PLOTLY INTERAKTIF
# ==============================================================================
def apply_modern_red_layout(fig: go.Figure, title: str, yaxis_title: str, xaxis_title: str = "Tanggal") -> go.Figure:
    """Menerapkan tata letak Plotly yang konsisten dengan tema merah modern."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=CRIMSON_DARK, family="Plus Jakarta Sans")),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        template="plotly_white",
        hovermode="x unified",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#2B0B0E"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.85)",
        ),
        margin=dict(l=18, r=18, t=58, b=24),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F7E6E6", linecolor="#E5CACA")
    fig.update_yaxes(showgrid=True, gridcolor="#F7E6E6", linecolor="#E5CACA", separatethousands=True)
    return fig


def add_time_range_selector(fig: go.Figure) -> go.Figure:
    """Menambahkan tombol rentang cepat (1B, 3B, 6B, 1T, Semua) dan rangeslider pada sumbu X."""
    fig.update_xaxes(
        rangeslider_visible=True,
        rangeselector=dict(
            bgcolor="#FFF0F0",
            activecolor=RED_PRIMARY,
            font=dict(color="#2B0B0E"),
            buttons=[
                dict(count=1, label="1B", step="month", stepmode="backward"),
                dict(count=3, label="3B", step="month", stepmode="backward"),
                dict(count=6, label="6B", step="month", stepmode="backward"),
                dict(count=1, label="1T", step="year", stepmode="backward"),
                dict(step="all", label="Semua"),
            ],
        ),
    )
    return fig


def build_exploration_chart(
    display_df: pd.DataFrame,
    target_col: str,
    show_ma: bool,
    ma_window: int,
    ma_label: str,
    forecast_df: pd.DataFrame | None = None,
    order: tuple[int, int, int] | None = None,
) -> go.Figure:
    """Membuat grafik deret waktu interaktif (plus opsi overlay proyeksi ke depan) untuk Tab Eksplorasi Data."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=display_df["Tanggal"],
            y=display_df[target_col],
            mode="lines",
            name=target_col,
            line=dict(color=RED_PRIMARY, width=2.4),
            fill="tozeroy",
            fillcolor="rgba(211, 47, 47, 0.08)",
            hovertemplate="%{x|%d %b %Y}<br>" + f"{target_col}: " + "%{y:,.0f}<extra></extra>",
        )
    )

    if show_ma and len(display_df) >= ma_window:
        ma_series = display_df[target_col].rolling(window=ma_window).mean()
        fig.add_trace(
            go.Scatter(
                x=display_df["Tanggal"],
                y=ma_series,
                mode="lines",
                name=f"Tren ({ma_label})",
                line=dict(color=CRIMSON_DARK, width=2.2, dash="dash"),
                hovertemplate="%{x|%d %b %Y}<br>" + f"{ma_label}: " + "%{y:,.0f}<extra></extra>",
            )
        )

    if "Status" in display_df.columns:
        interp_df = display_df[display_df["Status"].astype(str).str.lower().str.contains("interpol|otomatis", na=False)]
        if not interp_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=interp_df["Tanggal"],
                    y=interp_df[target_col],
                    mode="markers",
                    name="Titik Interpolasi",
                    marker=dict(color="#F59E0B", size=6, line=dict(color="#78350F", width=1)),
                    hovertemplate="%{x|%d %b %Y}<br>Interpolasi: %{y:,.0f}<extra></extra>",
                )
            )

    if forecast_df is not None and not forecast_df.empty:
        last_x = display_df["Tanggal"].iloc[-1]
        last_y = float(display_df[target_col].iloc[-1])
        fc_x = [last_x] + list(forecast_df["Tanggal"])
        fc_y = [last_y] + list(forecast_df["Prediksi"])
        ci_x = list(forecast_df["Tanggal"]) + list(forecast_df["Tanggal"][::-1])
        ci_y = list(forecast_df["Batas Atas (95%)"]) + list(forecast_df["Batas Bawah (95%)"][::-1])

        fig.add_trace(
            go.Scatter(
                x=ci_x,
                y=ci_y,
                fill="toself",
                fillcolor="rgba(229, 57, 53, 0.16)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Confidence Interval 95%",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc_x,
                y=fc_y,
                mode="lines+markers",
                name=f"Peramalan ARIMA{order}" if order else "Peramalan ke Depan",
                line=dict(color="#DC2626", width=2.8, dash="dot"),
                marker=dict(size=6, color="#FFFFFF", line=dict(color="#DC2626", width=2)),
            )
        )
        fig.add_vline(x=last_x, line_width=1.3, line_dash="dash", line_color=CRIMSON_MAIN)

    title_suffix = f" & Proyeksi {len(forecast_df)} Langkah ke Depan" if forecast_df is not None and not forecast_df.empty else ""
    fig = apply_modern_red_layout(fig, f"Grafik Deret Waktu Historis{title_suffix} — {target_col}", target_col)
    fig = add_time_range_selector(fig)
    fig.update_layout(height=470)
    return fig


def build_acf_pacf_figure(values: np.ndarray, conf_bound: float, title: str, bar_color: str) -> go.Figure:
    """Membuat grafik batang ACF atau PACF lengkap dengan batas signifikansi 95%."""
    lags = np.arange(len(values))
    fig = go.Figure()

    fig.add_hrect(
        y0=-conf_bound,
        y1=conf_bound,
        fillcolor="rgba(211, 47, 47, 0.10)",
        line_width=0,
        annotation_text="Batas Kepercayaan 95%",
        annotation_position="top right",
        annotation_font=dict(size=11, color=CRIMSON_MAIN),
    )
    fig.add_hline(y=conf_bound, line_dash="dash", line_color=RED_ACCENT, line_width=1.2)
    fig.add_hline(y=-conf_bound, line_dash="dash", line_color=RED_ACCENT, line_width=1.2)
    fig.add_hline(y=0, line_color="#94A3B8", line_width=1)

    fig.add_trace(
        go.Bar(
            x=lags,
            y=values,
            width=0.38,
            marker_color=[SLATE_DARK if i == 0 else bar_color for i in lags],
            name=title,
            hovertemplate="Lag %{x}<br>Nilai: %{y:.4f}<extra></extra>",
        )
    )

    fig = apply_modern_red_layout(fig, title, "Korelasi", xaxis_title="Lag")
    fig.update_layout(height=360, showlegend=False)
    fig.update_yaxes(range=[-1.08, 1.08], separatethousands=False)
    return fig


def build_evaluation_chart(
    train_s: pd.Series,
    test_s: pd.Series,
    pred_mean: pd.Series,
    pred_ci: pd.DataFrame,
    target_col: str,
    order: tuple[int, int, int],
) -> go.Figure:
    """Membuat grafik perbandingan Data Latih, Data Uji Aktual, dan Prediksi Model."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=train_s.index,
            y=train_s.values,
            mode="lines",
            name="Data Latih (Train)",
            line=dict(color="#64748B", width=2),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=test_s.index,
            y=test_s.values,
            mode="lines+markers",
            name="Data Uji Aktual (Test)",
            line=dict(color=SLATE_DARK, width=2.6),
            marker=dict(size=4),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=list(pred_mean.index) + list(pred_mean.index[::-1]),
            y=list(pred_ci.iloc[:, 1].values) + list(pred_ci.iloc[:, 0].values[::-1]),
            fill="toself",
            fillcolor="rgba(211, 47, 47, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="Confidence Interval 95%",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=pred_mean.index,
            y=pred_mean.values,
            mode="lines+markers",
            name=f"Prediksi ARIMA{order}",
            line=dict(color=RED_PRIMARY, width=2.8, dash="dot"),
            marker=dict(size=5, color=RED_PRIMARY),
        )
    )

    # Garis vertikal pemisah Train vs Test
    split_x = test_s.index[0]
    fig.add_vline(x=split_x, line_width=1.5, line_dash="dash", line_color=CRIMSON_MAIN)

    fig = apply_modern_red_layout(fig, f"Evaluasi Model ARIMA{order} pada Data Uji", target_col)
    fig.update_layout(height=460)
    return fig


def build_forecast_chart(
    history_s: pd.Series,
    forecast_df: pd.DataFrame,
    target_col: str,
    order: tuple[int, int, int],
    history_window: int | None,
    unit_label: str = "Hari",
) -> go.Figure:
    """Membuat grafik gabungan data historis, ramalan N langkah ke depan, dan Confidence Interval 95%."""
    hist_plot = history_s.iloc[-history_window:] if history_window and len(history_s) > history_window else history_s

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=hist_plot.index,
            y=hist_plot.values,
            mode="lines",
            name="Data Historis",
            line=dict(color=SLATE_DARK, width=2.4),
        )
    )

    # Sambungkan titik terakhir historis ke titik ramalan pertama agar garis menyatu rapi
    last_hist_x = hist_plot.index[-1]
    last_hist_y = float(hist_plot.iloc[-1])

    fc_x = [last_hist_x] + list(forecast_df["Tanggal"])
    fc_y = [last_hist_y] + list(forecast_df["Prediksi"])

    ci_x = list(forecast_df["Tanggal"]) + list(forecast_df["Tanggal"][::-1])
    ci_y = list(forecast_df["Batas Atas (95%)"]) + list(forecast_df["Batas Bawah (95%)"][::-1])

    fig.add_trace(
        go.Scatter(
            x=ci_x,
            y=ci_y,
            fill="toself",
            fillcolor="rgba(229, 57, 53, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="Confidence Interval 95%",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fc_x,
            y=fc_y,
            mode="lines+markers",
            name=f"Ramalan ARIMA{order}",
            line=dict(color=RED_PRIMARY, width=3),
            marker=dict(size=7, color="#FFFFFF", line=dict(color=RED_PRIMARY, width=2.2)),
        )
    )

    fig.add_vline(x=last_hist_x, line_width=1.4, line_dash="dash", line_color=CRIMSON_MAIN)

    fig = apply_modern_red_layout(
        fig,
        f"Hasil Peramalan {len(forecast_df)} {unit_label} ke Depan — ARIMA{order}",
        target_col,
    )
    fig = add_time_range_selector(fig)
    fig.update_layout(height=480)
    return fig


def build_forecast_detail_chart(
    forecast_df: pd.DataFrame,
    last_actual: float,
    target_col: str,
    order: tuple[int, int, int],
    unit_label: str = "Hari",
) -> go.Figure:
    """Membuat grafik fokus khusus periode ramalan N langkah ke depan lengkap dengan label angka."""
    dates = pd.to_datetime(forecast_df["Tanggal"])
    date_labels = dates.dt.strftime("%d %b %Y")
    preds = forecast_df["Prediksi"].values
    lowers = forecast_df["Batas Bawah (95%)"].values
    uppers = forecast_df["Batas Atas (95%)"].values

    fig = go.Figure()

    # Pita Confidence Interval 95%
    fig.add_trace(
        go.Scatter(
            x=list(date_labels) + list(date_labels[::-1]),
            y=list(uppers) + list(lowers[::-1]),
            fill="toself",
            fillcolor="rgba(229, 57, 53, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="Confidence Interval 95%",
        )
    )

    # Batas Atas & Bawah tipis agar bisa dibaca saat hover
    fig.add_trace(
        go.Scatter(
            x=date_labels,
            y=uppers,
            mode="lines",
            name="Batas Atas (95%)",
            line=dict(color="#FCA5A5", width=1.4, dash="dot"),
            hovertemplate="%{x}<br>Batas Atas: %{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=date_labels,
            y=lowers,
            mode="lines",
            name="Batas Bawah (95%)",
            line=dict(color="#FCA5A5", width=1.4, dash="dot"),
            hovertemplate="%{x}<br>Batas Bawah: %{y:,.0f}<extra></extra>",
        )
    )

    # Garis acuan nilai aktual terakhir
    fig.add_hline(
        y=last_actual,
        line_dash="dash",
        line_color=SLATE_MUTED,
        line_width=1.5,
        annotation_text=f"Aktual Terakhir: {format_id_number(last_actual)}",
        annotation_position="bottom right",
        annotation_font=dict(size=11, color=SLATE_DARK),
    )

    # Garis utama prediksi (tampilkan label angka langsung jika <= 15 titik)
    show_labels = len(forecast_df) <= 15
    fig.add_trace(
        go.Scatter(
            x=date_labels,
            y=preds,
            mode="lines+markers+text" if show_labels else "lines+markers",
            name=f"Prediksi ARIMA{order}",
            text=[format_id_number(v, 0) for v in preds] if show_labels else None,
            textposition="top center",
            textfont=dict(size=11, color=CRIMSON_DARK, family="JetBrains Mono, monospace"),
            line=dict(color=RED_PRIMARY, width=3.2),
            marker=dict(size=9, color="#FFFFFF", line=dict(color=RED_PRIMARY, width=2.6)),
            hovertemplate="%{x}<br>Prediksi: <b>%{y:,.0f}</b><extra></extra>",
        )
    )

    fig = apply_modern_red_layout(
        fig,
        f"Grafik Detail Proyeksi {len(forecast_df)} {unit_label} ke Depan — ARIMA{order}",
        target_col,
        xaxis_title=f"Tanggal ({unit_label} Ramalan)",
    )
    fig.update_layout(height=420)
    return fig


def build_decomposition_chart(
    decomp: dict[str, object],
    target_col: str,
    model_label: str,
    period: int,
) -> go.Figure:
    """Membuat grafik 4 panel interaktif untuk hasil dekomposisi deret waktu."""
    dates = decomp["index"]
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            f"1. Data Aktual ({target_col})",
            "2. Komponen Tren (Trend)",
            f"3. Komponen Musiman (Seasonal, periode = {period})",
            "4. Komponen Residual / Acak (Noise)",
        ),
    )

    panels = [
        (1, decomp["observed"], "Aktual", RED_PRIMARY),
        (2, decomp["trend"], "Tren", CRIMSON_DARK),
        (3, decomp["seasonal"], "Musiman", "#EF4444"),
        (4, decomp["resid"], "Residual", "#6D4C41"),
    ]
    for row_idx, values, name, color in panels:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=values,
                mode="lines",
                name=name,
                line=dict(color=color, width=2.1),
                hovertemplate="%{x|%d %b %Y}<br>" + f"{name}: " + "%{y:,.2f}<extra></extra>",
            ),
            row=row_idx,
            col=1,
        )

    fig.update_layout(
        title=dict(
            text=f"Dekomposisi Deret Waktu ({model_label}) — {target_col}",
            font=dict(size=16, color=CRIMSON_DARK, family="Plus Jakarta Sans"),
        ),
        template="plotly_white",
        height=760,
        showlegend=False,
        hovermode="x unified",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#2B0B0E"),
        margin=dict(l=22, r=22, t=72, b=24),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F7E6E6", linecolor="#E5CACA")
    fig.update_yaxes(showgrid=True, gridcolor="#F7E6E6", linecolor="#E5CACA", separatethousands=True)
    return fig


def build_combined_export_df(
    display_df: pd.DataFrame,
    target_col: str,
    forecast_df: pd.DataFrame | None,
    order: tuple[int, int, int],
) -> pd.DataFrame:
    """Menggabungkan data historis bersih dan proyeksi peramalan ke dalam satu DataFrame rapi."""
    hist_df = display_df.copy()
    hist_df["Tanggal"] = pd.to_datetime(hist_df["Tanggal"]).dt.strftime("%Y-%m-%d")
    if "Status" not in hist_df.columns:
        hist_df["Status"] = "Asli"
    hist_part = hist_df[["Tanggal", target_col, "Status"]].copy()
    hist_part["Batas Bawah (95%)"] = np.nan
    hist_part["Batas Atas (95%)"] = np.nan

    if forecast_df is None or forecast_df.empty:
        return hist_part

    fc_part = pd.DataFrame(
        {
            "Tanggal": pd.to_datetime(forecast_df["Tanggal"]).dt.strftime("%Y-%m-%d"),
            target_col: forecast_df["Prediksi"].values,
            "Status": [f"Prediksi ARIMA{order}"] * len(forecast_df),
            "Batas Bawah (95%)": forecast_df["Batas Bawah (95%)"].values,
            "Batas Atas (95%)": forecast_df["Batas Atas (95%)"].values,
        }
    )
    return pd.concat([hist_part, fc_part], ignore_index=True)


def format_forecast_display_df(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """Memformat angka tabel peramalan agar mudah dibaca dalam format Indonesia."""
    display_fc = forecast_df.copy()
    display_fc["Tanggal"] = pd.to_datetime(display_fc["Tanggal"]).dt.strftime("%Y-%m-%d")
    display_fc["Prediksi"] = display_fc["Prediksi"].apply(lambda x: format_id_number(x, 0))
    display_fc["Batas Bawah (95%)"] = display_fc["Batas Bawah (95%)"].apply(lambda x: format_id_number(x, 0))
    display_fc["Batas Atas (95%)"] = display_fc["Batas Atas (95%)"].apply(lambda x: format_id_number(x, 0))
    display_fc["Perubahan vs Terakhir (%)"] = display_fc["Perubahan vs Terakhir (%)"].apply(
        lambda x: f"{'+' if x > 0 else ''}{x:.2f}%"
    )
    return display_fc


def build_download_excel_bytes(
    dataset_label: str,
    freq_label: str,
    unit_label: str,
    target_col: str,
    periode_str: str,
    n_obs: int,
    train_ratio: int,
    order: tuple[int, int, int],
    full_meta: dict[str, object] | None,
    eval_res: dict[str, object] | None,
    test_s: pd.Series,
    forecast_df: pd.DataFrame | None,
    display_df: pd.DataFrame,
) -> bytes:
    """Menyusun file Excel (.xlsx) multi-sheet siap unduh untuk laporan ARIMA(1, 1, 1)."""
    metrics = eval_res["metrics"] if eval_res else {"mae": np.nan, "rmse": np.nan, "mape": np.nan}
    summary_rows = [
        ("Dataset", dataset_label),
        ("Model Terkunci", f"ARIMA{order}"),
        ("Frekuensi Data", freq_label),
        ("Kolom Target", target_col),
        ("Periode Historis", periode_str),
        ("Jumlah Observasi", n_obs),
        ("Rasio Split Latih : Uji", f"{train_ratio}% : {100 - train_ratio}%"),
        ("MAE (Data Uji)", round(float(metrics["mae"]), 2) if np.isfinite(metrics["mae"]) else "-"),
        ("RMSE (Data Uji)", round(float(metrics["rmse"]), 2) if np.isfinite(metrics["rmse"]) else "-"),
        ("MAPE (Data Uji %)", round(float(metrics["mape"]), 2) if np.isfinite(metrics["mape"]) else "-"),
        ("AIC (Model Penuh)", round(float(full_meta["aic"]), 2) if full_meta else "-"),
        ("BIC (Model Penuh)", round(float(full_meta["bic"]), 2) if full_meta else "-"),
        ("Koefisien AR(1) / phi_1", round(float(full_meta["ar1"]), 6) if full_meta else "-"),
        ("Koefisien MA(1) / theta_1", round(float(full_meta["ma1"]), 6) if full_meta else "-"),
    ]
    ringkasan_df = pd.DataFrame(summary_rows, columns=["Keterangan", "Nilai"])

    fc_sheet_df = pd.DataFrame()
    if forecast_df is not None and not forecast_df.empty:
        fc_sheet_df = forecast_df.copy()
        fc_sheet_df["Tanggal"] = pd.to_datetime(fc_sheet_df["Tanggal"]).dt.strftime("%Y-%m-%d")

    eval_sheet_df = pd.DataFrame()
    if eval_res is not None:
        pred_mean = eval_res["pred_mean"]
        pred_ci = eval_res["pred_ci"]
        actual_vals = test_s.values
        pred_vals = pred_mean.values
        residual_vals = actual_vals - pred_vals
        ape_vals = np.where(actual_vals != 0, np.abs(residual_vals / actual_vals) * 100.0, np.nan)
        eval_sheet_df = pd.DataFrame(
            {
                "Tanggal": test_s.index.strftime("%Y-%m-%d"),
                f"Aktual Uji ({target_col})": np.round(actual_vals, 2),
                f"Prediksi ARIMA{order}": np.round(pred_vals, 2),
                "Batas Bawah (95%)": np.round(pred_ci["lower"].values, 2),
                "Batas Atas (95%)": np.round(pred_ci["upper"].values, 2),
                "Residual": np.round(residual_vals, 2),
                "APE (%)": np.round(ape_vals, 2),
            }
        )

    hist_sheet_df = display_df.copy()
    hist_sheet_df["Tanggal"] = pd.to_datetime(hist_sheet_df["Tanggal"]).dt.strftime("%Y-%m-%d")

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        ringkasan_df.to_excel(writer, sheet_name="Ringkasan_Model", index=False)
        if not fc_sheet_df.empty:
            fc_sheet_df.to_excel(writer, sheet_name=f"Ramalan_{unit_label}", index=False)
        if not eval_sheet_df.empty:
            eval_sheet_df.to_excel(writer, sheet_name="Evaluasi_Uji", index=False)
        hist_sheet_df.to_excel(writer, sheet_name="Data_Historis", index=False)

        for ws in writer.book.worksheets:
            for col in ws.columns:
                max_len = max((len(str(cell.value)) for cell in col if cell.value is not None), default=10)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 38)
    buf.seek(0)
    return buf.getvalue()


# ==============================================================================
# APLIKASI UTAMA
# ==============================================================================
def main() -> None:
    inject_custom_css()

    # --------------------------------------------------------------------------
    # SIDEBAR KONTROL
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🧭 Navigasi")
        nav_page = st.radio(
            "Navigasi",
            options=[
                "Beranda",
                "Data",
                "Eksplorasi",
                "Dekomposisi",
                "Evaluasi",
                "Peramalan",
                "Unduh",
            ],
            index=0,
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("## ⚙️ Panel Kontrol ARIMA")
        st.caption("Unggah data bisnis Anda atau gunakan dataset cabai merah bawaan.")

        data_source = st.radio(
            "Sumber Dataset",
            options=["Dataset Contoh Bawaan", "Upload File (.csv / .xlsx)"],
            index=0,
        )

        raw_df: pd.DataFrame | None = None
        dataset_label = ""

        if data_source == "Dataset Contoh Bawaan":
            try:
                raw_df, dataset_label = load_builtin_sample()
                st.success("Dataset contoh cabai merah (2024–2026) aktif.")
                sample_bytes = load_sample_excel_bytes()
                if sample_bytes:
                    st.download_button(
                        label="📥 Unduh Contoh Excel (.xlsx)",
                        data=sample_bytes,
                        file_name="harga_cabai_merah_jatim.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
            except Exception as err:
                st.error(str(err))
                st.stop()
        else:
            uploaded_file = st.file_uploader(
                "Pilih file CSV atau Excel",
                type=["csv", "xlsx"],
                help="Format yang didukung: .csv dan .xlsx",
            )
            if uploaded_file is None:
                st.info("Silakan unggah file `.csv` atau `.xlsx` pada kotak di atas untuk memulai.")
                st.stop()

            file_bytes = uploaded_file.getvalue()
            ext = Path(uploaded_file.name).suffix.lower()
            selected_sheet: str | None = None

            if ext in (".xlsx", ".xls"):
                try:
                    sheets = get_excel_sheet_names(file_bytes)
                    if len(sheets) > 1:
                        selected_sheet = st.selectbox("Pilih Sheet Excel", options=sheets, index=0)
                    else:
                        selected_sheet = sheets[0]
                except Exception as err:
                    st.error(f"Gagal membaca struktur sheet Excel: {err}")
                    st.stop()

            try:
                raw_df = read_uploaded_file(file_bytes, uploaded_file.name, selected_sheet)
                dataset_label = f"File: {uploaded_file.name}" + (f" ({selected_sheet})" if selected_sheet else "")
            except Exception as err:
                st.error(str(err))
                st.stop()

        if raw_df is None or raw_df.empty:
            st.error("Dataset kosong atau tidak memiliki baris data.")
            st.stop()

        if len(raw_df.columns) < 2:
            st.error("Dataset harus memiliki minimal 2 kolom (Kolom Waktu dan Kolom Target).")
            st.stop()

        st.markdown("---")
        st.markdown("### 🗂️ Pemetaan Kolom & Data")

        default_time_col, default_target_col = guess_default_columns(raw_df)
        col_list = list(raw_df.columns)

        time_col = st.selectbox(
            "Kolom Waktu (Tanggal/Periode)",
            options=col_list,
            index=col_list.index(default_time_col),
        )

        target_options = [c for c in col_list if c != time_col]
        target_idx = target_options.index(default_target_col) if default_target_col in target_options else 0
        target_col = st.selectbox(
            "Kolom Target (Nilai yang Diramal)",
            options=target_options,
            index=target_idx,
        )

        freq_label = st.selectbox(
            "Frekuensi Data",
            options=list(FREQ_MAP.keys()),
            index=0,
            help="Sesuaikan dengan interval waktu data Anda (bawaan: Harian).",
        )

        missing_strategy = st.selectbox(
            "Penanganan Nilai Kosong (Missing Values)",
            options=[
                "Interpolasi Linear (Disarankan)",
                "Forward Fill (Nilai Sebelumnya)",
                "Hapus Baris Kosong",
            ],
            index=0,
        )

        st.markdown("---")
        st.markdown("### 🧠 Konfigurasi Model ARIMA")
        st.info("🔒 **Model Dikunci: ARIMA(1, 1, 1)** — Parameter `p=1`, `d=1`, `q=1` ditetapkan tetap dan tidak dapat diubah.")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.number_input("p (AR)", min_value=1, max_value=1, value=1, step=1, disabled=True)
        with c2:
            st.number_input("d (Diff)", min_value=1, max_value=1, value=1, step=1, disabled=True)
        with c3:
            st.number_input("q (MA)", min_value=1, max_value=1, value=1, step=1, disabled=True)
        selected_order = (1, 1, 1)

        st.markdown("---")
        st.markdown("### 📐 Evaluasi & Horizon Ramalan")

        train_ratio = st.slider(
            "Rasio Data Latih (Train-Test Split)",
            min_value=60,
            max_value=95,
            value=80,
            step=5,
            format="%d%%",
            help="Persentase data historis yang digunakan untuk melatih model sebelum diuji.",
        )

        n_periods = int(
            st.number_input(
                f"Jumlah {FREQ_MAP[freq_label]['label']} Peramalan ke Depan",
                min_value=1,
                max_value=90,
                value=7,
                step=1,
                help="Contoh: 7 untuk meramal 7 hari ke depan.",
            )
        )

    # --------------------------------------------------------------------------
    # PRA-PEMROSESAN & VALIDASI DATA
    # --------------------------------------------------------------------------
    try:
        ts_clean, display_df, prep_info = prepare_time_series(
            raw_df=raw_df,
            time_col=time_col,
            target_col=target_col,
            freq_label=freq_label,
            missing_strategy=missing_strategy,
        )
    except Exception as err:
        st.error(f"❌ **Terjadi Masalah pada Data:** {err}")
        st.stop()

    # Validasi jumlah split train/test
    n_total = len(ts_clean)
    split_idx = int(np.floor(n_total * (train_ratio / 100.0)))
    if split_idx < 10 or (n_total - split_idx) < 2:
        st.error(
            f"❌ **Rasio Train-Test Split tidak valid untuk {n_total} observasi.** "
            f"Data latih saat ini {split_idx} dan data uji {n_total - split_idx}. "
            "Minimal diperlukan 10 data latih dan 2 data uji. Sesuaikan rasio split di sidebar."
        )
        st.stop()

    train_s = ts_clean.iloc[:split_idx]
    test_s = ts_clean.iloc[split_idx:]

    # Model ARIMA dikunci secara permanen ke (1, 1, 1)
    selected_order = (1, 1, 1)
    unit_label = FREQ_MAP[freq_label]["label"]

    # Hitung peramalan masa depan & evaluasi model sekali agar dapat dipakai lintas halaman Navigasi
    forecast_df: pd.DataFrame | None = None
    full_warnings: list[str] = []
    full_meta: dict[str, object] | None = None
    forecast_err: str | None = None
    try:
        forecast_df, full_warnings, full_meta = compute_full_forecast(
            values=tuple(float(x) for x in ts_clean.values),
            start_iso=ts_clean.index[0].isoformat(),
            end_iso=ts_clean.index[-1].isoformat(),
            freq_code=prep_info["freq_code"],
            order=selected_order,
            n_periods=n_periods,
        )
    except Exception as err:
        forecast_err = str(err)

    eval_res: dict[str, object] | None = None
    eval_err: str | None = None
    try:
        eval_res = compute_evaluation(
            train_values=tuple(float(x) for x in train_s.values),
            train_dates_iso=tuple(ts.isoformat() for ts in train_s.index),
            test_values=tuple(float(x) for x in test_s.values),
            test_dates_iso=tuple(ts.isoformat() for ts in test_s.index),
            order=selected_order,
        )
    except Exception as err:
        eval_err = str(err)

    # --------------------------------------------------------------------------
    # HEADER BANNER GRADASI MERAH
    # --------------------------------------------------------------------------
    periode_str = (
        f"{prep_info['start_date'].strftime('%d %b %Y')} — {prep_info['end_date'].strftime('%d %b %Y')}"
    )
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-kicker">Business Time Series Forecasting • ARIMA(1, 1, 1) Analytics</div>
            <h1 class="hero-title">🌶️ Peramalan Penjualan &amp; Harga Cabai Merah</h1>
            <p class="hero-subtitle">
                Dasbor interaktif model tetap <b>ARIMA(1, 1, 1)</b> untuk eksplorasi deret waktu, dekomposisi,
                uji stasioneritas (ADF), identifikasi lag (ACF/PACF), evaluasi akurasi, hingga peramalan {n_periods} {unit_label.lower()} ke depan.
            </p>
            <div class="hero-pills">
                <span class="hero-pill">📍 Halaman: {nav_page}</span>
                <span class="hero-pill">📂 {dataset_label}</span>
                <span class="hero-pill">📅 {periode_str} ({prep_info['final_obs']} Observasi)</span>
                <span class="hero-pill">⏱️ Frekuensi: {freq_label}</span>
                <span class="hero-pill">🔒 Model: ARIMA{selected_order}</span>
                <span class="hero-pill">🔮 Horizon: {n_periods} {unit_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Notifikasi pembersihan data jika ada penyesuaian
    notes: list[str] = []
    if prep_info["invalid_date_count"] > 0:
        notes.append(f"{prep_info['invalid_date_count']} baris dengan format tanggal tidak valid dilewati")
    if prep_info["duplicate_dates"] > 0:
        notes.append(f"{prep_info['duplicate_dates']} tanggal duplikat dirata-ratakan")
    if prep_info["total_missing_handled"] > 0:
        notes.append(
            f"{prep_info['total_missing_handled']} nilai kosong/celah tanggal ditangani dengan metode **{missing_strategy}**"
        )
    if notes:
        st.info("ℹ️ **Catatan Pra-pemrosesan Data:** " + "; ".join(notes) + ".")

    mean_val = float(ts_clean.mean())
    min_val = float(ts_clean.min())
    max_val = float(ts_clean.max())
    last_val = float(ts_clean.iloc[-1])
    prev_val = float(ts_clean.iloc[-2]) if len(ts_clean) > 1 else last_val
    pct_change = ((last_val - prev_val) / prev_val * 100.0) if prev_val != 0 else 0.0
    min_date = ts_clean.idxmin().strftime("%d %b %Y")
    max_date = ts_clean.idxmax().strftime("%d %b %Y")
    last_date = ts_clean.index[-1].strftime("%d %b %Y")

    # ==========================================================================
    # HALAMAN 1: BERANDA
    # ==========================================================================
    if nav_page == "Beranda":
        st.markdown('<div class="section-title">🏠 Ringkasan Eksekutif Peramalan ARIMA(1, 1, 1)</div>', unsafe_allow_html=True)

        mape_val = eval_res["metrics"]["mape"] if eval_res else np.nan
        rmse_val = eval_res["metrics"]["rmse"] if eval_res else np.nan
        mape_str = f"{mape_val:.2f}%" if np.isfinite(mape_val) else "N/A"
        mape_badge = (
            ("Sangat Akurat", "down")
            if np.isfinite(mape_val) and mape_val < 10
            else (("Akurat", "neutral") if np.isfinite(mape_val) and mape_val < 20 else ("Perlu Cek", "up"))
        )

        next_pred = float(forecast_df["Prediksi"].iloc[0]) if (forecast_df is not None and not forecast_df.empty) else np.nan
        next_date_str = pd.Timestamp(forecast_df["Tanggal"].iloc[0]).strftime("%d %b %Y") if (forecast_df is not None and not forecast_df.empty) else "-"
        d1_pct = float(forecast_df["Perubahan vs Terakhir (%)"].iloc[0]) if (forecast_df is not None and not forecast_df.empty) else 0.0

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.markdown(
                render_kpi_card(
                    "Total Data Historis",
                    format_id_number(len(ts_clean)),
                    f"{periode_str} ({freq_label})",
                ),
                unsafe_allow_html=True,
            )
        with b2:
            st.markdown(
                render_kpi_card(
                    f"Rata-rata {target_col}",
                    format_id_number(mean_val),
                    f"Aktual terakhir ({last_date}): {format_id_number(last_val)}",
                ),
                unsafe_allow_html=True,
            )
        with b3:
            st.markdown(
                render_kpi_card(
                    f"Akurasi Uji (Split {train_ratio}:{100 - train_ratio})",
                    mape_str,
                    f"RMSE: {format_id_number(rmse_val, 2) if np.isfinite(rmse_val) else '-'}",
                    badge_text=mape_badge[0] if np.isfinite(mape_val) else None,
                    badge_type=mape_badge[1],
                ),
                unsafe_allow_html=True,
            )
        with b4:
            st.markdown(
                render_kpi_card(
                    f"Prediksi {unit_label} ke-1",
                    format_id_number(next_pred) if np.isfinite(next_pred) else "-",
                    f"Tanggal {next_date_str}",
                    badge_text=f"{'+' if d1_pct > 0 else ''}{d1_pct:.2f}%" if np.isfinite(next_pred) else None,
                    badge_type="up" if d1_pct > 0 else ("down" if d1_pct < 0 else "neutral"),
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">🧭 Alur Kerja Metode ARIMA(1, 1, 1)</div>', unsafe_allow_html=True)
        w1, w2, w3, w4 = st.columns(4)
        steps_info = [
            ("1. Data & Eksplorasi", "Pembersihan tanggal, penanganan missing value, serta statistik deskriptif deret waktu."),
            ("2. Stasioneritas & Dekomposisi", "Differencing d = 1, uji ADF, analisis ACF/PACF, serta pemisahan Tren & Musiman."),
            ("3. Model Tetap ARIMA(1,1,1)", "Orde p=1 (AR), d=1 (Differencing), q=1 (MA) dikunci dan diuji pada data uji."),
            ("4. Ramalan & Ekspor", f"Proyeksi {n_periods} {unit_label.lower()} ke depan dengan interval kepercayaan 95% dan ekspor CSV/Excel."),
        ]
        for col, (title_step, desc_step) in zip([w1, w2, w3, w4], steps_info):
            with col:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">{title_step}</div>
                        <div class="kpi-sub" style="margin-top:0.4rem; line-height:1.45;">{desc_step}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if full_meta is not None:
            st.markdown("<br>", unsafe_allow_html=True)
            st.info(
                f"📐 **Persamaan Aktif ARIMA(1, 1, 1) (Data Penuh):** "
                f"`Ŷ_t = Y_(t-1) + ({full_meta['ar1']:.6f}) × (Y_(t-1) - Y_(t-2)) + ({full_meta['ma1']:.6f}) × ε_(t-1)` "
                f"| AIC: **{full_meta['aic']:,.2f}** • BIC: **{full_meta['bic']:,.2f}**"
            )

        if forecast_df is not None and not forecast_df.empty:
            c_chart, c_tbl = st.columns([1.45, 1])
            with c_chart:
                fig_home = build_forecast_chart(
                    history_s=ts_clean,
                    forecast_df=forecast_df,
                    target_col=target_col,
                    order=selected_order,
                    history_window=60 if len(ts_clean) > 60 else None,
                    unit_label=unit_label,
                )
                fig_home.update_layout(height=410)
                st.plotly_chart(fig_home, use_container_width=True)
            with c_tbl:
                st.markdown(f'<div class="section-title">🔮 Ringkasan Ramalan {n_periods} {unit_label}</div>', unsafe_allow_html=True)
                st.dataframe(format_forecast_display_df(forecast_df), use_container_width=True, hide_index=True, height=350)
        elif forecast_err:
            st.warning(f"⚠️ Ringkasan peramalan belum dapat dibuat: {forecast_err}")

    # ==========================================================================
    # HALAMAN 2: DATA
    # ==========================================================================
    elif nav_page == "Data":
        st.markdown('<div class="section-title">🗂️ Manajemen & Pratinjau Dataset</div>', unsafe_allow_html=True)

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.markdown(render_kpi_card("Baris Mentah Awal", format_id_number(prep_info["total_raw_rows"]), f"Sumber: {dataset_label}"), unsafe_allow_html=True)
        with d2:
            st.markdown(render_kpi_card("Observasi Bersih", format_id_number(prep_info["final_obs"]), f"Kolom: {time_col} → {target_col}"), unsafe_allow_html=True)
        with d3:
            st.markdown(
                render_kpi_card(
                    "Tanggal Duplikat / Invalid",
                    f"{prep_info['duplicate_dates']} / {prep_info['invalid_date_count']}",
                    "Duplikat dirata-ratakan otomatis",
                ),
                unsafe_allow_html=True,
            )
        with d4:
            st.markdown(
                render_kpi_card(
                    "Missing / Celah Ditangani",
                    format_id_number(prep_info["total_missing_handled"]),
                    f"Metode: {missing_strategy}",
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        has_fc = forecast_df is not None and not forecast_df.empty
        preview_options = (
            [f"Terbaru + Ramalan {n_periods} {unit_label}", "10 Data Terbaru", "10 Data Awal", "Semua Data + Ramalan"]
            if has_fc
            else ["10 Data Terbaru", "10 Data Awal", "Semua Data"]
        )
        preview_mode = st.radio(
            "Pilih Tampilan Baris Data",
            options=preview_options,
            horizontal=True,
        )

        df_hist_view = display_df.copy()
        df_hist_view["Tanggal"] = pd.to_datetime(df_hist_view["Tanggal"]).dt.strftime("%Y-%m-%d")
        if "Status" not in df_hist_view.columns:
            df_hist_view["Status"] = "Asli"

        df_combined = build_combined_export_df(display_df, target_col, forecast_df, selected_order)
        if preview_mode.startswith("Terbaru + Ramalan") and has_fc:
            hist_only = df_combined[df_combined["Status"] != f"Prediksi ARIMA{selected_order}"]
            fc_only = df_combined[df_combined["Status"] == f"Prediksi ARIMA{selected_order}"]
            st.dataframe(pd.concat([hist_only.tail(10), fc_only], ignore_index=True), use_container_width=True, hide_index=True, height=430)
        elif preview_mode == "10 Data Terbaru":
            st.dataframe(df_hist_view.tail(10).iloc[::-1], use_container_width=True, hide_index=True, height=390)
        elif preview_mode == "10 Data Awal":
            st.dataframe(df_hist_view.head(10), use_container_width=True, hide_index=True, height=390)
        elif preview_mode == "Semua Data + Ramalan":
            st.dataframe(df_combined, use_container_width=True, hide_index=True, height=460)
        else:
            st.dataframe(df_hist_view, use_container_width=True, hide_index=True, height=460)

        with st.expander("🧾 Informasi Struktur Kolom Dataset Mentah", expanded=False):
            schema_df = pd.DataFrame(
                {
                    "Nama Kolom": raw_df.columns.astype(str),
                    "Tipe Data": [str(dt) for dt in raw_df.dtypes],
                    "Data Terisi": [int(raw_df[c].notna().sum()) for c in raw_df.columns],
                    "Data Kosong": [int(raw_df[c].isna().sum()) for c in raw_df.columns],
                }
            )
            st.dataframe(schema_df, use_container_width=True, hide_index=True)

    # ==========================================================================
    # HALAMAN 3: EKSPLORASI
    # ==========================================================================
    elif nav_page == "Eksplorasi":
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                render_kpi_card(
                    "Total Observasi",
                    format_id_number(len(ts_clean)),
                    f"Frekuensi {freq_label} ({prep_info['start_date'].strftime('%Y')}–{prep_info['end_date'].strftime('%Y')})",
                ),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                render_kpi_card(
                    f"Rata-rata {target_col}",
                    format_id_number(mean_val),
                    f"Std. Deviasi: {format_id_number(float(ts_clean.std()))}",
                ),
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                render_kpi_card(
                    "Rentang Min — Maks",
                    f"{format_id_number(min_val)} — {format_id_number(max_val)}",
                    f"Min: {min_date} | Maks: {max_date}",
                ),
                unsafe_allow_html=True,
            )
        with k4:
            badge_dir = "up" if pct_change > 0 else ("down" if pct_change < 0 else "neutral")
            sign = "+" if pct_change > 0 else ""
            st.markdown(
                render_kpi_card(
                    "Nilai Terakhir",
                    format_id_number(last_val),
                    f"Per {last_date}",
                    badge_text=f"{sign}{pct_change:.2f}%",
                    badge_type=badge_dir,
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2.2, 1, 1.1])
        with ctrl_col1:
            st.markdown('<div class="section-title">📈 Visualisasi Deret Waktu &amp; Proyeksi</div>', unsafe_allow_html=True)
        with ctrl_col2:
            show_ma = st.checkbox(f"Tampilkan {FREQ_MAP[freq_label]['rolling_label']}", value=True)
        with ctrl_col3:
            show_fc_overlay = st.checkbox(f"Tampilkan Ramalan {n_periods} {unit_label}", value=True)

        fig_explore = build_exploration_chart(
            display_df=display_df,
            target_col=target_col,
            show_ma=show_ma,
            ma_window=int(FREQ_MAP[freq_label]["rolling_win"]),
            ma_label=FREQ_MAP[freq_label]["rolling_label"],
            forecast_df=forecast_df if show_fc_overlay else None,
            order=selected_order,
        )
        st.plotly_chart(fig_explore, use_container_width=True)

        st.markdown('<div class="section-title">📊 Statistik Deskriptif (Historis vs Proyeksi)</div>', unsafe_allow_html=True)
        desc = ts_clean.describe()
        hist_col_vals = [
            format_id_number(desc["count"], 0),
            format_id_number(desc["mean"], 2),
            format_id_number(desc["std"], 2),
            format_id_number(desc["min"], 2),
            format_id_number(desc["25%"], 2),
            format_id_number(desc["50%"], 2),
            format_id_number(desc["75%"], 2),
            format_id_number(desc["max"], 2),
            f"{float(ts_clean.skew()):.3f}",
        ]
        stats_dict: dict[str, list[str]] = {
            "Metrik": [
                "Jumlah Data (Count)",
                "Rata-rata (Mean)",
                "Simpangan Baku (Std)",
                "Minimum",
                "Kuartil 1 (25%)",
                "Median (50%)",
                "Kuartil 3 (75%)",
                "Maksimum",
                "Skewness (Kemencengan)",
            ],
            f"Historis ({len(ts_clean)} {unit_label})": hist_col_vals,
        }
        if forecast_df is not None and not forecast_df.empty:
            fc_series = pd.Series(forecast_df["Prediksi"].values)
            fc_desc = fc_series.describe()
            fc_skew = f"{float(fc_series.skew()):.3f}" if len(fc_series) >= 3 else "-"
            stats_dict[f"Proyeksi ({n_periods} {unit_label})"] = [
                format_id_number(fc_desc["count"], 0),
                format_id_number(fc_desc["mean"], 2),
                format_id_number(fc_desc["std"], 2) if np.isfinite(fc_desc["std"]) else "0,00",
                format_id_number(fc_desc["min"], 2),
                format_id_number(fc_desc["25%"], 2),
                format_id_number(fc_desc["50%"], 2),
                format_id_number(fc_desc["75%"], 2),
                format_id_number(fc_desc["max"], 2),
                fc_skew,
            ]
        st.dataframe(pd.DataFrame(stats_dict), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown(
            '<div class="section-title">🧪 Uji Stasioneritas Augmented Dickey-Fuller (ADF Test) &amp; Identifikasi Lag</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Deret waktu stasioner apabila p-value ≤ 0,05. Model aplikasi dikunci pada **ARIMA(1, 1, 1)** (`d = 1`)."
        )

        adf_results = run_adf_suite(tuple(float(x) for x in ts_clean.values))
        adf_cols = st.columns(3)
        recommended_d = None
        for idx, res in enumerate(adf_results):
            if res["stationary"] and recommended_d is None:
                recommended_d = res["d"]
            with adf_cols[idx]:
                status_badge = (
                    '<span class="status-stasioner">✓ Stasioner</span>'
                    if res["stationary"]
                    else '<span class="status-nonstasioner">✕ Tidak Stasioner</span>'
                )
                p_str = f"{res['p_value']:.5f}" if np.isfinite(res["p_value"]) else "-"
                stat_str = f"{res['adf_stat']:.4f}" if np.isfinite(res["adf_stat"]) else "-"
                c5_str = f"{res['crit_5']:.4f}" if np.isfinite(res["crit_5"]) else "-"
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">{res['label']}</div>
                        <div class="kpi-value">p = {p_str}</div>
                        <div style="margin-bottom:0.45rem;">{status_badge}</div>
                        <div class="kpi-sub">
                            ADF Stat: <b>{stat_str}</b> | Nilai Kritis 5%: <b>{c5_str}</b><br>
                            Lag Terpakai: {res['lags']} | Observasi: {res['n_obs']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<br>", unsafe_allow_html=True)
        if recommended_d is not None:
            st.success(
                f"💡 **Hasil Uji ADF:** Data mencapai stasioneritas pada tingkat differencing **`d = {recommended_d}`** "
                f"(selaras dengan model terkunci **ARIMA(1, 1, 1)**)."
            )

        adf_table = pd.DataFrame(
            [
                {
                    "Tingkat Differencing": r["label"],
                    "ADF Statistic": round(r["adf_stat"], 4) if np.isfinite(r["adf_stat"]) else None,
                    "p-value": round(r["p_value"], 6) if np.isfinite(r["p_value"]) else None,
                    "Kritis 1%": round(r["crit_1"], 4) if np.isfinite(r["crit_1"]) else None,
                    "Kritis 5%": round(r["crit_5"], 4) if np.isfinite(r["crit_5"]) else None,
                    "Kritis 10%": round(r["crit_10"], 4) if np.isfinite(r["crit_10"]) else None,
                    "Interpretasi": r["note"],
                }
                for r in adf_results
            ]
        )
        st.dataframe(adf_table, use_container_width=True, hide_index=True)

        st.markdown('<div class="section-title">📉 Grafik ACF dan PACF</div>', unsafe_allow_html=True)
        diag_d_default = recommended_d if recommended_d is not None else 1
        diag_d = st.radio(
            "Pilih Tingkat Differencing (d) untuk Plot ACF & PACF",
            options=[0, 1, 2],
            index=diag_d_default,
            horizontal=True,
        )
        try:
            corr_res = compute_acf_pacf(tuple(float(x) for x in ts_clean.values), d=int(diag_d), max_lags=30)
            c_acf, c_pacf = st.columns(2)
            with c_acf:
                st.plotly_chart(
                    build_acf_pacf_figure(corr_res["acf"], corr_res["conf"], f"Autocorrelation Function (ACF) — d = {diag_d}", RED_PRIMARY),
                    use_container_width=True,
                )
            with c_pacf:
                st.plotly_chart(
                    build_acf_pacf_figure(corr_res["pacf"], corr_res["conf"], f"Partial Autocorrelation Function (PACF) — d = {diag_d}", CRIMSON_DARK),
                    use_container_width=True,
                )
            st.info(
                "📖 **Panduan Membaca Grafik:** Batang yang melewati batas garis putus-putus merah menunjukkan lag signifikan (95%). "
                "**PACF** membantu melihat orde AR (`p=1`), dan **ACF** membantu melihat orde MA (`q=1`)."
            )
        except Exception as err:
            st.warning(f"Grafik ACF/PACF tidak dapat dibuat: {err}")

    # ==========================================================================
    # HALAMAN 4: DEKOMPOSISI
    # ==========================================================================
    elif nav_page == "Dekomposisi":
        st.markdown('<div class="section-title">🧩 Dekomposisi Deret Waktu (Tren, Musiman &amp; Residual)</div>', unsafe_allow_html=True)
        st.caption(
            "Dekomposisi memisahkan data historis menjadi 3 komponen pembentuk utama: **Tren** (arah jangka panjang), "
            "**Musiman** (pola berulang periodik), dan **Residual** (fluktuasi acak)."
        )

        default_period_map = {"Harian": 7, "Mingguan": 4, "Bulanan": 12, "Tahunan": 2}
        max_allowed_period = max(2, len(ts_clean) // 2)
        default_period = min(default_period_map.get(freq_label, 7), max_allowed_period)

        dec_col1, dec_col2 = st.columns(2)
        with dec_col1:
            decomp_model_label = st.radio(
                "Model Dekomposisi",
                options=["Additive (Penjumlahan: Y = T + S + R)", "Multiplicative (Perkalian: Y = T × S × R)"],
                index=0,
                horizontal=False,
            )
            decomp_model_key = "additive" if decomp_model_label.startswith("Additive") else "multiplicative"
        with dec_col2:
            decomp_period = int(
                st.number_input(
                    f"Periode Musiman ({unit_label})",
                    min_value=2,
                    max_value=max(2, min(365, max_allowed_period)),
                    value=default_period,
                    step=1,
                    help="Contoh: 7 untuk pola mingguan pada data harian, 12 untuk pola tahunan pada data bulanan.",
                )
            )

        try:
            decomp = compute_decomposition(
                values=tuple(float(x) for x in ts_clean.values),
                dates_iso=tuple(ts.isoformat() for ts in ts_clean.index),
                model_type=decomp_model_key,
                period=decomp_period,
            )
            trend_s = decomp["trend"].dropna()
            seasonal_s = decomp["seasonal"].dropna()
            resid_s = decomp["resid"].dropna()

            dc1, dc2, dc3 = st.columns(3)
            with dc1:
                st.markdown(
                    render_kpi_card(
                        "Rentang Komponen Tren",
                        f"{format_id_number(float(trend_s.min()))} — {format_id_number(float(trend_s.max()))}",
                        f"Rata-rata tren: {format_id_number(float(trend_s.mean()))}",
                    ),
                    unsafe_allow_html=True,
                )
            with dc2:
                st.markdown(
                    render_kpi_card(
                        f"Rentang Musiman (p = {decomp_period})",
                        f"{format_id_number(float(seasonal_s.min()), 2)} — {format_id_number(float(seasonal_s.max()), 2)}",
                        "Amplitudo efek periodik",
                    ),
                    unsafe_allow_html=True,
                )
            with dc3:
                st.markdown(
                    render_kpi_card(
                        "Std. Deviasi Residual",
                        format_id_number(float(resid_s.std()), 2),
                        f"Rata-rata residual: {format_id_number(float(resid_s.mean()), 2)}",
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)
            fig_decomp = build_decomposition_chart(
                decomp=decomp,
                target_col=target_col,
                model_label="Additive" if decomp_model_key == "additive" else "Multiplicative",
                period=decomp_period,
            )
            st.plotly_chart(fig_decomp, use_container_width=True)
        except Exception as err:
            st.warning(f"⚠️ Dekomposisi tidak dapat dihitung: {err}")

    # ==========================================================================
    # HALAMAN 5: EVALUASI
    # ==========================================================================
    elif nav_page == "Evaluasi":
        st.markdown(
            f'<div class="section-title">🎯 Evaluasi Kinerja Model ARIMA{selected_order} (Split {train_ratio}% : {100 - train_ratio}%)</div>',
            unsafe_allow_html=True,
        )

        if eval_err or eval_res is None:
            st.error(f"❌ **Gagal Melakukan Evaluasi Model:** {eval_err}")
            st.stop()

        if eval_res["train_warnings"]:
            st.warning("⚠️ Model memberikan peringatan konvergensi ringan saat pelatihan pada data latih.")

        metrics = eval_res["metrics"]
        pred_mean = eval_res["pred_mean"]
        pred_ci = eval_res["pred_ci"]

        m1, m2, m3, m4 = st.columns(4)
        mape_str = f"{metrics['mape']:.2f}%" if np.isfinite(metrics["mape"]) else "N/A"
        mape_quality = (
            ("Sangat Akurat (<10%)", "down")
            if np.isfinite(metrics["mape"]) and metrics["mape"] < 10
            else (("Akurat (10–20%)", "neutral") if np.isfinite(metrics["mape"]) and metrics["mape"] < 20 else ("Perlu Penyesuaian (>20%)", "up"))
        )

        with m1:
            st.markdown(
                render_kpi_card(
                    "MAPE (Rata-rata % Error)",
                    mape_str,
                    f"Pada {len(test_s)} data uji",
                    badge_text=mape_quality[0] if np.isfinite(metrics["mape"]) else None,
                    badge_type=mape_quality[1],
                ),
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                render_kpi_card(
                    "RMSE (Root Mean Squared Error)",
                    format_id_number(metrics["rmse"], 2),
                    "Sensitif terhadap lonjakan error besar",
                ),
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                render_kpi_card(
                    "MAE (Mean Absolute Error)",
                    format_id_number(metrics["mae"], 2),
                    "Rata-rata selisih absolut prediksi",
                ),
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                render_kpi_card(
                    "AIC / BIC Model Latih",
                    f"{eval_res['aic']:.1f}",
                    f"BIC: {eval_res['bic']:.1f} | Orde: {selected_order}",
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        fig_eval = build_evaluation_chart(
            train_s=train_s,
            test_s=test_s,
            pred_mean=pred_mean,
            pred_ci=pred_ci,
            target_col=target_col,
            order=selected_order,
        )
        st.plotly_chart(fig_eval, use_container_width=True)

        st.markdown('<div class="section-title">🧮 Parameter Estimasi Model Latih ARIMA(1, 1, 1)</div>', unsafe_allow_html=True)
        st.dataframe(eval_res["params_df"], use_container_width=True, hide_index=True)

        with st.expander("📄 Ringkasan Statistik Lengkap Model (ARIMA Summary)", expanded=False):
            st.code(eval_res["summary_text"], language="text")

    # ==========================================================================
    # HALAMAN 6: PERAMALAN
    # ==========================================================================
    elif nav_page == "Peramalan":
        st.markdown(
            f'<div class="section-title">🚀 Peramalan {n_periods} {unit_label} ke Depan — ARIMA{selected_order}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Model **ARIMA(1, 1, 1)** dilatih ulang menggunakan seluruh data historis (Latih + Uji) agar proyeksi masa depan menangkap pola paling mutakhir."
        )

        if forecast_err or forecast_df is None:
            st.error(f"❌ **Gagal Menghasilkan Peramalan Masa Depan:** {forecast_err}")
            st.stop()

        if full_warnings:
            st.warning("⚠️ Terjadi peringatan konvergensi ringan saat melatih model akhir ARIMA(1, 1, 1).")

        future_dates = pd.DatetimeIndex(forecast_df["Tanggal"])
        last_actual = float(ts_clean.iloc[-1])

        next_pred = float(forecast_df["Prediksi"].iloc[0])
        avg_pred = float(forecast_df["Prediksi"].mean())
        min_pred = float(forecast_df["Prediksi"].min())
        max_pred = float(forecast_df["Prediksi"].max())
        end_pred = float(forecast_df["Prediksi"].iloc[-1])
        horizon_diff_pct = ((end_pred - last_actual) / last_actual * 100.0) if last_actual != 0 else 0.0

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            d1_pct = float(forecast_df["Perubahan vs Terakhir (%)"].iloc[0])
            st.markdown(
                render_kpi_card(
                    f"Prediksi {unit_label} Berikutnya",
                    format_id_number(next_pred),
                    future_dates[0].strftime("%d %b %Y"),
                    badge_text=f"{'+' if d1_pct > 0 else ''}{d1_pct:.2f}%",
                    badge_type="up" if d1_pct > 0 else ("down" if d1_pct < 0 else "neutral"),
                ),
                unsafe_allow_html=True,
            )
        with f2:
            st.markdown(
                render_kpi_card(
                    f"Rata-rata Ramalan ({n_periods} {unit_label})",
                    format_id_number(avg_pred),
                    f"Aktual terakhir: {format_id_number(last_actual)}",
                ),
                unsafe_allow_html=True,
            )
        with f3:
            st.markdown(
                render_kpi_card(
                    "Rentang Proyeksi",
                    f"{format_id_number(min_pred)} — {format_id_number(max_pred)}",
                    f"Min — Maks selama {n_periods} {unit_label.lower()} ramalan",
                ),
                unsafe_allow_html=True,
            )
        with f4:
            st.markdown(
                render_kpi_card(
                    f"Proyeksi Akhir ({unit_label} ke-{n_periods})",
                    format_id_number(end_pred),
                    future_dates[-1].strftime("%d %b %Y"),
                    badge_text=f"{'+' if horizon_diff_pct > 0 else ''}{horizon_diff_pct:.2f}%",
                    badge_type="up" if horizon_diff_pct > 0 else ("down" if horizon_diff_pct < 0 else "neutral"),
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        window_options = {
            f"14 {unit_label} Terakhir": 14,
            f"30 {unit_label} Terakhir": 30,
            f"60 {unit_label} Terakhir": 60,
            f"120 {unit_label} Terakhir": 120,
            f"180 {unit_label} Terakhir": 180,
            "Semua Data Historis": None,
        }
        chosen_win_label = st.selectbox(
            "Rentang Data Historis (Masa Lalu) yang Ditampilkan pada Grafik",
            options=list(window_options.keys()),
            index=2 if len(ts_clean) > 60 else 5,
        )

        fig_forecast = build_forecast_chart(
            history_s=ts_clean,
            forecast_df=forecast_df,
            target_col=target_col,
            order=selected_order,
            history_window=window_options[chosen_win_label],
            unit_label=unit_label,
        )
        st.plotly_chart(fig_forecast, use_container_width=True)

        tbl_col, dl_col = st.columns([3, 1])
        with tbl_col:
            st.markdown('<div class="section-title">📅 Tabel Rincian Hasil Peramalan</div>', unsafe_allow_html=True)
        with dl_col:
            export_df = forecast_df.copy()
            export_df["Tanggal"] = pd.to_datetime(export_df["Tanggal"]).dt.strftime("%Y-%m-%d")
            csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="⬇️ Download Hasil CSV",
                data=csv_bytes,
                file_name=f"hasil_peramalan_arima111_{n_periods}_{unit_label.lower()}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
        st.dataframe(format_forecast_display_df(forecast_df), use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-title">📈 Grafik Detail Ramalan {n_periods} {unit_label} ke Depan</div>',
            unsafe_allow_html=True,
        )
        fig_detail = build_forecast_detail_chart(
            forecast_df=forecast_df,
            last_actual=last_actual,
            target_col=target_col,
            order=selected_order,
            unit_label=unit_label,
        )
        st.plotly_chart(fig_detail, use_container_width=True)

        if full_meta is not None:
            with st.expander("🧮 Detail Parameter & Ringkasan Model Penuh ARIMA(1, 1, 1)", expanded=False):
                st.dataframe(full_meta["params_df"], use_container_width=True, hide_index=True)
                st.code(full_meta["summary_text"], language="text")

    # ==========================================================================
    # HALAMAN 7: UNDUH
    # ==========================================================================
    elif nav_page == "Unduh":
        st.markdown('<div class="section-title">⬇️ Pusat Unduhan Laporan &amp; Data ARIMA(1, 1, 1)</div>', unsafe_allow_html=True)
        st.caption(
            "Unduh hasil peramalan, gabungan data historis bersih + proyeksi, maupun laporan Excel multi-sheet untuk bahan presentasi atau laporan."
        )

        if forecast_err or forecast_df is None:
            st.error(f"❌ **Hasil Peramalan Belum Tersedia untuk Diunduh:** {forecast_err}")
            st.stop()

        export_fc_df = forecast_df.copy()
        export_fc_df["Tanggal"] = pd.to_datetime(export_fc_df["Tanggal"]).dt.strftime("%Y-%m-%d")
        csv_fc_bytes = export_fc_df.to_csv(index=False).encode("utf-8-sig")

        combined_export_df = build_combined_export_df(display_df, target_col, forecast_df, selected_order)
        csv_comb_bytes = combined_export_df.to_csv(index=False).encode("utf-8-sig")

        excel_bytes = build_download_excel_bytes(
            dataset_label=dataset_label,
            freq_label=freq_label,
            unit_label=unit_label,
            target_col=target_col,
            periode_str=periode_str,
            n_obs=len(ts_clean),
            train_ratio=train_ratio,
            order=selected_order,
            full_meta=full_meta,
            eval_res=eval_res,
            test_s=test_s,
            forecast_df=forecast_df,
            display_df=display_df,
        )

        u1, u2, u3 = st.columns(3)
        with u1:
            st.markdown(
                render_kpi_card(
                    "1. CSV Hasil Peramalan",
                    f"{len(export_fc_df)} Baris",
                    "Berisi Tanggal, Prediksi, Batas Bawah/Atas 95%, % Perubahan",
                ),
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            st.download_button(
                label=f"⬇️ Download CSV Ramalan ({n_periods} {unit_label})",
                data=csv_fc_bytes,
                file_name=f"hasil_peramalan_arima111_{n_periods}_{unit_label.lower()}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with u2:
            st.markdown(
                render_kpi_card(
                    "2. CSV Gabungan Lengkap",
                    f"{len(combined_export_df)} Baris",
                    "Data historis bersih disambung dengan proyeksi masa depan",
                ),
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            st.download_button(
                label="⬇️ Download CSV Gabungan",
                data=csv_comb_bytes,
                file_name=f"data_gabungan_arima111_{n_periods}_{unit_label.lower()}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with u3:
            st.markdown(
                render_kpi_card(
                    "3. Laporan Excel (.xlsx)",
                    "4 Sheet Lengkap",
                    "Ringkasan Model, Ramalan, Evaluasi Uji, & Data Historis",
                ),
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            st.download_button(
                label="⬇️ Download Laporan Excel (.xlsx)",
                data=excel_bytes,
                file_name=f"laporan_lengkap_arima111_{n_periods}_{unit_label.lower()}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">👁️ Pratinjau Hasil Peramalan yang Siap Diunduh</div>', unsafe_allow_html=True)
        st.dataframe(format_forecast_display_df(forecast_df), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
