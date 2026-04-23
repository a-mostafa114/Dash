#in His Name
#ya Zahra

import pandas as pd
import numpy as np
import networkx as nx
from dash import Dash, html, dcc, Output, Input, State, dash_table, no_update
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import base64
from pathlib import Path
from difflib import SequenceMatcher
import os
import re
import uuid
import threading
from datetime import datetime
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

# --- Load datasets ---
try:
    # All types datasets
    df_nvidia_all_types = pd.read_csv("/home/almo6220/Codal/dashboard_outputs/df_nvidia_all_types.csv")
    df_mineru_all_types = pd.read_csv("/home/almo6220/Codal/dashboard_outputs/df_mineru_all_types.csv")
    vdf_all_types = pd.read_csv("/home/almo6220/Codal/dashboard_outputs/df_amazon_all_types.csv")
    df_half_all_types = pd.read_csv("/home/almo6220/Codal/dashboard_outputs/df_deepseek_all_types.csv")
    df_qwen_all_types = pd.read_csv("/home/almo6220/Codal/dashboard_outputs/df_qwen_all_types.csv")
    df_nano_all_types = pd.read_csv("/home/almo6220/Codal/dashboard_outputs/df_nano_all_types.csv")
    
    # Number and special character excluded datasets
    df_nvidia_num_char_excluded = pd.read_csv("/home/almo6220/Codal/dashboard_outputs/df_nvidia_number_char_excluded.csv")
    df_mineru_num_char_excluded = pd.read_csv("/home/almo6220/Codal/dashboard_outputs/df_mineru_number_char_excluded.csv")
    vdf_num_char_excluded = pd.read_csv("/home/almo6220/Codal/dashboard_outputs/df_amazon_number_char_excluded.csv")
    df_half_num_char_excluded = pd.read_csv("/home/almo6220/Codal/dashboard_outputs/df_deepseek_number_char_excluded.csv")
    df_qwen_num_char_excluded = pd.read_csv("/home/almo6220/Codal/dashboard_outputs/df_qwen_number_char_excluded.csv")
    df_nano_num_char_excluded = pd.read_csv("/home/almo6220/Codal/dashboard_outputs/df_nano_number_char_excluded.csv")

    
    # Remove rows containing the unwanted phrase
    unwanted_phrase = "exactly as written in this old Swedish Fraktur document. Keep tables, numbers, and names perfect"

    df_qwen_num_char_excluded = df_qwen_num_char_excluded[
        ~df_qwen_num_char_excluded['line'].astype(str).str.contains(unwanted_phrase, na=False)
    ].reset_index(drop=True)

    df_nano_num_char_excluded = df_nano_num_char_excluded[
        ~df_nano_num_char_excluded['line'].astype(str).str.contains(unwanted_phrase, na=False)
    ].reset_index(drop=True)
    
    # Load legacy ground truth for old evaluation logic (kept for compatibility)
    gt = pd.read_csv("Ground Truth - Sheet1.csv")
    gt = gt.fillna(0)
    gt['non_hustru_lines'] = gt['lines'] + gt['prinsessan']
    gt['total_lines'] = gt['hustru lines'] + gt['non_hustru_lines']

    # Load real line-level ground truth for Tab 4 evaluation
    real_gt = pd.read_csv("RealGT.csv")
    real_gt.columns = [str(col).strip().lower() for col in real_gt.columns]
    required_realgt_cols = {"page", "column", "row", "true_line"}
    missing_realgt_cols = required_realgt_cols - set(real_gt.columns)
    if missing_realgt_cols:
        raise RuntimeError(
            "RealGT.csv is missing required columns: "
            + ", ".join(sorted(missing_realgt_cols))
        )

    real_gt["page"] = pd.to_numeric(real_gt["page"], errors="coerce").astype("Int64")
    real_gt["column"] = pd.to_numeric(real_gt["column"], errors="coerce").astype("Int64")
    real_gt["row"] = pd.to_numeric(real_gt["row"], errors="coerce")
    real_gt["true_line"] = real_gt["true_line"].fillna("").astype(str)
    real_gt = real_gt.dropna(subset=["page", "column"]).copy()
    print("✓ Ground truth loaded (legacy + RealGT)")

except FileNotFoundError as e:
    raise RuntimeError("CSV files not found") from e

app = Dash(__name__, suppress_callback_exceptions=True)

IMAGE_DIR = Path("1912_images")

# Dataset mappings (6 datasets now)
sets = ['nvidia', 'mineru', 'amazon', 'dpsk_half', 'qwen', 'nano']

dataframes_all_types = {
    'nvidia': df_nvidia_all_types,
    'mineru': df_mineru_all_types,
    'amazon': vdf_all_types,
    'dpsk_half': df_half_all_types,
    'qwen': df_qwen_all_types,
    'nano': df_nano_all_types
}

dataframes_num_char_excluded = {
    'nvidia': df_nvidia_num_char_excluded,
    'mineru': df_mineru_num_char_excluded,
    'amazon': vdf_num_char_excluded,
    'dpsk_half': df_half_num_char_excluded,
    'qwen': df_qwen_num_char_excluded,
    'nano': df_nano_num_char_excluded
}

suffixes = {
    'nvidia': 'nvidia',
    'mineru': 'mineru',
    'amazon': 'vdf',
    'dpsk_half': 'half',
    'qwen': 'qwen',
    'nano': 'nano'
}

colors = {
    'nvidia': '#16a085',
    'mineru': '#d35400',
    'amazon': '#3498db',
    'dpsk_half': '#2ecc71',
    'qwen': '#e67e22',
    'nano': '#9b59b6',
    'consensus': '#2c3e50',
}

# === TAB 5 ASYNC JOB STATE ===
tab5_jobs = {}
tab5_jobs_lock = threading.Lock()

# === TAB 7 CACHE/OUTPUT STATE ===
TAB7_OUTPUT_DIR = Path("fp_outputs")
TAB7_MAX_WORKERS = 90
tab7_cache = {}
tab7_cache_lock = threading.Lock()

# === TAB 8 CHARACTER REFINEMENT STATE ===
TAB8_OUTPUT_DIR = Path("tab8_outputs")
TAB8_OCR_ORDER = ["amazon", "nvidia", "mineru", "dpsk_half", "qwen", "nano"]
TAB8_CHAR_CONFUSION_GROUPS = [
    {"i", "l", "1", "|", "!"},  # common skinny-character confusions
    {"o", "0", "O"},
    {"c", "e"},
    {"m", "n", "r"},  # weak proxy for rn <-> m ambiguity
]
tab8_cache = {}
tab8_cache_lock = threading.Lock()
tab8_global_weight_cache = {}
tab8_global_weight_lock = threading.Lock()
tab8_line_index_cache = {}
tab8_line_index_lock = threading.Lock()


def safe_int(value):
    """Convert numeric-like values (including float columns) to int."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def safe_ratio(numerator, denominator):
    return (numerator / denominator) if denominator else 0.0


TAB5_ENTRY_FILTER_LABELS = {
    "all": "All entries (no filter)",
    "person": "Person entries (firm_dummy=0, estate_dummy=0)",
    "firm": "Firm entries (firm_dummy=1)",
    "starbhus": "Starbhus entries (estate_dummy=1)",
}

TAB5_EVALUATION_MODE_LABELS = {
    "consensus": "Consensus lines vs Amazon",
    "ocr_direct": "Direct OCR lines vs Amazon",
}

TAB5_DIRECT_OCR_OPTIONS = ["nvidia", "mineru", "dpsk_half", "qwen", "nano"]
TAB5_CONSENSUS_LEAGUE_KEY = "consensus"
TAB5_CONSENSUS_LEAGUE_LABEL = "Consensus (dynamic)"

TAB5_OCR_DISPLAY_NAMES = {
    "nvidia": "NVIDIA",
    "mineru": "MinerU",
    "amazon": "Amazon",
    "dpsk_half": "DeepSeek Half",
    "qwen": "Qwen",
    "nano": "Nano",
    TAB5_CONSENSUS_LEAGUE_KEY: TAB5_CONSENSUS_LEAGUE_LABEL,
}

TAB5_AMAZON_OCR_KEY = "amazon"

TAB5_DISCREPANCY_DIR = Path("tab5_discrepancies")


def normalize_tab5_entry_filter(entry_filter):
    mode = str(entry_filter or "all").strip().lower()
    return mode if mode in TAB5_ENTRY_FILTER_LABELS else "all"


def get_tab5_entry_filter_label(entry_filter):
    return TAB5_ENTRY_FILTER_LABELS[normalize_tab5_entry_filter(entry_filter)]


def normalize_tab5_evaluation_mode(evaluation_mode):
    mode = str(evaluation_mode or "consensus").strip().lower()
    return mode if mode in TAB5_EVALUATION_MODE_LABELS else "consensus"


def normalize_tab5_direct_ocrs(selected_ocrs):
    if selected_ocrs is None:
        selected_ocrs = TAB5_DIRECT_OCR_OPTIONS
    elif isinstance(selected_ocrs, str):
        selected_ocrs = [selected_ocrs]

    normalized = {
        str(ocr_name).strip().lower()
        for ocr_name in (selected_ocrs or [])
    }
    ordered = [ocr_name for ocr_name in TAB5_DIRECT_OCR_OPTIONS if ocr_name in normalized]
    return ordered or TAB5_DIRECT_OCR_OPTIONS.copy()


def get_tab5_ocr_display_name(ocr_name):
    key = str(ocr_name or "").strip().lower()
    return TAB5_OCR_DISPLAY_NAMES.get(key, key.upper() if key else "Unknown OCR")


def get_dummy_series(df):
    """Return numeric firm/estate dummy columns (missing columns default to 0)."""
    firm_series = (
        pd.to_numeric(df["firm_dummy"], errors="coerce").fillna(0)
        if "firm_dummy" in df.columns
        else pd.Series(0, index=df.index, dtype=float)
    )
    estate_series = (
        pd.to_numeric(df["estate_dummy"], errors="coerce").fillna(0)
        if "estate_dummy" in df.columns
        else pd.Series(0, index=df.index, dtype=float)
    )
    return firm_series, estate_series


def filter_tab5_entries(df, entry_filter="all"):
    """Filter rows for Tab 5 based on firm/estate dummy mode."""
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame()

    mode = normalize_tab5_entry_filter(entry_filter)
    if mode == "all":
        return df.copy()

    firm_series, estate_series = get_dummy_series(df)
    if mode == "person":
        mask = firm_series.eq(0) & estate_series.eq(0)
    elif mode == "firm":
        mask = firm_series.eq(1)
    else:  # starbhus
        mask = estate_series.eq(1)
    return df[mask].copy()


def get_tab5_page_ids(df):
    if df is None or df.empty or "page" not in df.columns:
        return set()
    page_series = pd.to_numeric(df["page"], errors="coerce").dropna()
    return {int(page_num) for page_num in page_series.tolist()}


def get_tab5_filtered_pages(entry_filter="all"):
    """Collect page ids that contain at least one row after entry filtering."""
    page_ids = set()
    for df in dataframes_num_char_excluded.values():
        filtered_df = filter_tab5_entries(df, entry_filter)
        page_ids.update(get_tab5_page_ids(filtered_df))
    return sorted(page_ids)


def get_tab5_ocr_vs_amazon_page_map(selected_ocrs, entry_filter="all"):
    """
    Build comparable pages per selected OCR.
    Pages are included only when both selected OCR and Amazon contain that page.
    """
    selected_ocrs = normalize_tab5_direct_ocrs(selected_ocrs)
    amazon_df = filter_tab5_entries(
        dataframes_num_char_excluded.get(TAB5_AMAZON_OCR_KEY, pd.DataFrame()),
        entry_filter,
    )
    amazon_pages = get_tab5_page_ids(amazon_df)

    page_map = {}
    stats = {}
    for ocr_name in selected_ocrs:
        ocr_df = filter_tab5_entries(
            dataframes_num_char_excluded.get(ocr_name, pd.DataFrame()),
            entry_filter,
        )
        ocr_pages = get_tab5_page_ids(ocr_df)
        comparable_pages = sorted(ocr_pages & amazon_pages)
        page_map[ocr_name] = comparable_pages
        stats[ocr_name] = {
            "pages_with_ocr": int(len(ocr_pages)),
            "pages_with_amazon": int(len(amazon_pages)),
            "comparable_pages": int(len(comparable_pages)),
            "excluded_missing_ocr_pages": int(len(amazon_pages - ocr_pages)),
        }

    return page_map, stats, sorted(amazon_pages)


def get_tab5_bug_summary(entry_filter="all"):
    """
    Find rows with firm_dummy=1 and estate_dummy=1 in the selected subset.
    These rows are treated as data bugs and reported in Tab 5 results.
    """
    by_ocr = {}
    total_bug_rows = 0

    for ocr_name, df in dataframes_num_char_excluded.items():
        filtered_df = filter_tab5_entries(df, entry_filter)
        if filtered_df.empty:
            continue
        firm_series, estate_series = get_dummy_series(filtered_df)
        bug_count = int((firm_series.eq(1) & estate_series.eq(1)).sum())
        if bug_count > 0:
            by_ocr[ocr_name] = bug_count
            total_bug_rows += bug_count

    return {
        "total_bug_rows": total_bug_rows,
        "by_ocr": by_ocr,
    }


def safe_filename_token(value):
    token = str(value).strip().lower()
    token = re.sub(r"[^a-z0-9]+", "-", token)
    token = re.sub(r"-+", "-", token).strip("-")
    return token or "na"


def split_discrepancy_samples(sample_text):
    if sample_text is None:
        return []
    sample_text = str(sample_text).strip()
    if not sample_text:
        return []
    parts = [part.strip() for part in sample_text.split("|")]
    return [part for part in parts if part and part.lower() not in {"nan", "none"}]


def categorize_discrepancy_sample(text):
    normalized = (
        ""
        if text is None or (isinstance(text, float) and np.isnan(text))
        else re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text).lower().strip())).strip()
    )
    tokens = normalized.split()
    token_set = set(tokens)
    short_token_count = sum(1 for token in tokens if len(token) <= 2)
    has_digits = bool(re.search(r"\d", normalized))
    has_hustru = "hustru" in token_set
    has_relation_token = bool({"hustru", "ankefru", "froken"} & token_set)
    occupation_tokens = {
        "handl", "grossh", "ing", "dir", "kamrer", "kassor", "advokat",
        "kapten", "lojtn", "disp", "larare", "fabrikor", "tjm", "fil",
    }
    has_occupation_token = bool(occupation_tokens & token_set)

    if has_digits:
        return "numeric_or_symbol_content"
    if len(tokens) <= 2:
        return "short_fragment_or_truncation"
    if has_hustru and has_occupation_token:
        return "spouse_marker_plus_occupation"
    if has_relation_token:
        return "relation_title_variant"
    if short_token_count >= 3:
        return "abbreviation_or_initial_heavy"
    if has_occupation_token:
        return "occupation_phrase_variation"
    return "name_or_lexical_variation"


def build_discrepancy_detail_df(summary_df, params):
    detail_records = []

    for _, row in summary_df.iterrows():
        base = {
            "page": int(row["page"]),
            "column": int(row["column"]),
            "entry_filter": params.get("entry_filter"),
            "selection_mode": params.get("consensus_mode"),
            "selection_rule": row.get("selection_rule"),
            "dynamic_threshold": row.get("dynamic_threshold"),
            "matching_mode": params.get("matching_mode"),
            "fuzzy_threshold": params.get("fuzzy_threshold"),
            "tp": int(row.get("tp", 0)),
            "fp": int(row.get("fp", 0)),
            "fn": int(row.get("fn", 0)),
            "precision": float(row.get("precision", 0.0)),
            "recall": float(row.get("recall", 0.0)),
            "f1": float(row.get("f1", 0.0)),
            "error_total": int(row.get("error_total", 0)),
            "error_balance": row.get("error_balance"),
            "available_ocrs": int(row.get("available_ocrs", 0)),
            "absent_ocrs": row.get("absent_ocrs", ""),
            "corrupted_ocrs": row.get("corrupted_ocrs", ""),
            "threshold_reasoning": row.get("threshold_reasoning", ""),
        }

        fp_samples = split_discrepancy_samples(row.get("extra_prediction_sample", ""))
        for sample_rank, sample_text in enumerate(fp_samples, start=1):
            detail_records.append({
                **base,
                "discrepancy_type": "FP",
                "sample_rank": sample_rank,
                "sample_text": sample_text,
                "sample_text_norm": (
                    ""
                    if sample_text is None or (isinstance(sample_text, float) and np.isnan(sample_text))
                    else re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(sample_text).lower().strip())).strip()
                ),
                "sample_category": categorize_discrepancy_sample(sample_text),
            })

        fn_samples = split_discrepancy_samples(row.get("missing_from_prediction_sample", ""))
        for sample_rank, sample_text in enumerate(fn_samples, start=1):
            detail_records.append({
                **base,
                "discrepancy_type": "FN",
                "sample_rank": sample_rank,
                "sample_text": sample_text,
                "sample_text_norm": (
                    ""
                    if sample_text is None or (isinstance(sample_text, float) and np.isnan(sample_text))
                    else re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(sample_text).lower().strip())).strip()
                ),
                "sample_category": categorize_discrepancy_sample(sample_text),
            })

    if not detail_records:
        return pd.DataFrame(columns=[
            "page", "column", "entry_filter", "selection_mode", "selection_rule",
            "dynamic_threshold", "matching_mode", "fuzzy_threshold",
            "tp", "fp", "fn", "precision", "recall", "f1", "error_total",
            "error_balance", "available_ocrs", "absent_ocrs", "corrupted_ocrs",
            "threshold_reasoning", "discrepancy_type", "sample_rank",
            "sample_text", "sample_text_norm", "sample_category",
        ])

    return pd.DataFrame(detail_records)


def save_tab5_discrepancies(comparison_df, params):
    """Save discrepancy summary + detailed sampled rows to server as CSV."""
    TAB5_DISCREPANCY_DIR.mkdir(parents=True, exist_ok=True)

    if comparison_df.empty:
        summary_df = pd.DataFrame(columns=[
            "page", "column", "amazon_lines", "predicted_lines",
            "tp", "fp", "fn", "precision", "recall", "f1",
            "selection_mode", "selection_rule", "dynamic_threshold",
            "available_ocrs", "absent_ocrs", "corrupted_ocrs",
            "threshold_reasoning", "matching_mode", "fuzzy_threshold",
            "extra_prediction_sample", "missing_from_prediction_sample",
            "error_total", "error_balance",
        ])
    else:
        summary_df = comparison_df[
            (comparison_df["fp"] > 0) | (comparison_df["fn"] > 0)
        ].copy()
        summary_df["error_total"] = summary_df["fp"] + summary_df["fn"]
        summary_df["error_balance"] = np.where(
            summary_df["fn"] > summary_df["fp"],
            "fn_dominant",
            np.where(summary_df["fp"] > summary_df["fn"], "fp_dominant", "balanced"),
        )
        summary_df = summary_df.sort_values(
            by=["error_total", "fn", "fp", "page", "column"],
            ascending=[False, False, False, True, True],
        )

    selection_mode = safe_filename_token(params.get("consensus_mode", "fixed5"))
    distance_threshold = safe_filename_token(params.get("distance_threshold", "na"))
    position_method = safe_filename_token(params.get("position_method", "median"))
    matching_mode = safe_filename_token(params.get("matching_mode", "exact"))
    entry_filter = safe_filename_token(params.get("entry_filter", "all"))
    fuzzy_threshold = float(params.get("fuzzy_threshold", 0.90) or 0.90)

    fuzzy_token = f"-fz{int(round(fuzzy_threshold * 100)):02d}" if matching_mode == "fuzzy" else ""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_stem = (
        f"tab5-disc-{entry_filter}-sel-{selection_mode}-dist-{distance_threshold}"
        f"-pos-{position_method}-match-{matching_mode}{fuzzy_token}-{timestamp}"
    )
    summary_path = TAB5_DISCREPANCY_DIR / f"{file_stem}-summary.csv"
    detail_path = TAB5_DISCREPANCY_DIR / f"{file_stem}-detail.csv"

    detail_df = build_discrepancy_detail_df(summary_df, params)

    summary_df.to_csv(summary_path, index=False)
    detail_df.to_csv(detail_path, index=False)
    return {
        "summary_path": str(summary_path),
        "detail_path": str(detail_path),
        "summary_rows": int(len(summary_df)),
        "detail_rows": int(len(detail_df)),
    }


def match_pred_gt_lines(pred_lines, gt_lines, matching_mode="exact", fuzzy_threshold=0.90):
    """Match predicted lines to ground-truth lines and return TP/FP/FN + samples."""
    matching_mode = str(matching_mode or "exact").strip().lower()
    threshold = float(fuzzy_threshold if fuzzy_threshold is not None else 0.90)
    threshold = max(0.0, min(1.0, threshold))

    if matching_mode == "fuzzy":
        pred_counter = Counter(pred_lines)
        gt_counter = Counter(gt_lines)

        # Resolve exact-equal strings first to avoid unnecessary fuzzy scoring.
        exact_overlap = pred_counter & gt_counter
        tp = sum(exact_overlap.values())
        pred_counter -= exact_overlap
        gt_counter -= exact_overlap

        gt_pool = [
            {"text": text, "remaining": count, "length": len(text)}
            for text, count in gt_counter.items()
            if count > 0
        ]
        ratio_cache = {}
        unmatched_pred_samples = []

        for pred_text, pred_count in pred_counter.items():
            pred_len = len(pred_text)
            for _ in range(pred_count):
                best_idx = None
                best_score = 0.0

                for idx, gt_item in enumerate(gt_pool):
                    if gt_item["remaining"] <= 0:
                        continue

                    gt_len = gt_item["length"]
                    max_len_ratio = (
                        (2.0 * min(pred_len, gt_len) / (pred_len + gt_len))
                        if (pred_len + gt_len) > 0
                        else 1.0
                    )
                    if max_len_ratio < threshold or max_len_ratio <= best_score:
                        continue

                    cache_key = (pred_text, gt_item["text"])
                    if cache_key in ratio_cache:
                        score = ratio_cache[cache_key]
                    else:
                        matcher = SequenceMatcher(None, pred_text, gt_item["text"])
                        quick_score = matcher.quick_ratio()
                        score = matcher.ratio() if quick_score >= threshold else quick_score
                        ratio_cache[cache_key] = score

                    if score > best_score:
                        best_score = score
                        best_idx = idx
                        if best_score == 1.0:
                            break

                if best_idx is not None and best_score >= threshold:
                    tp += 1
                    gt_pool[best_idx]["remaining"] -= 1
                elif len(unmatched_pred_samples) < 5:
                    unmatched_pred_samples.append(pred_text)

        fp = len(pred_lines) - tp
        fn = len(gt_lines) - tp
        missed_gt = []
        for gt_item in gt_pool:
            for _ in range(gt_item["remaining"]):
                missed_gt.append(gt_item["text"])
                if len(missed_gt) >= 5:
                    break
            if len(missed_gt) >= 5:
                break
        return tp, fp, fn, unmatched_pred_samples, missed_gt

    pred_counter = Counter(pred_lines)
    gt_counter = Counter(gt_lines)
    tp = sum((pred_counter & gt_counter).values())
    fp = sum((pred_counter - gt_counter).values())
    fn = sum((gt_counter - pred_counter).values())
    extra_pred = list((pred_counter - gt_counter).elements())[:5]
    missed_gt = list((gt_counter - pred_counter).elements())[:5]
    return tp, fp, fn, extra_pred, missed_gt


def normalize_tab5_compare_text(text):
    """Normalize line text for cross-OCR/Amazon comparison."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    normalized = str(text).lower().strip()
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def build_tab5_column_records_from_dataframe(page_df, text_key="line", column_key="column", source_label=""):
    by_column = {}
    if page_df is None or page_df.empty:
        return by_column

    for _, row in page_df.iterrows():
        col = safe_int(row.get(column_key))
        raw_text = row.get(text_key)
        text_norm = normalize_tab5_compare_text(raw_text)
        if col is None or not text_norm:
            continue

        if raw_text is None or (isinstance(raw_text, float) and np.isnan(raw_text)):
            text_raw = ""
        else:
            text_raw = str(raw_text).strip()

        by_column.setdefault(col, []).append({
            "text_raw": text_raw,
            "text_norm": text_norm,
            "source_label": source_label,
            "consensus": None,
            "ocrs": "",
        })

    return by_column


def build_tab5_column_records_from_consensus_lines(lines):
    by_column = {}
    for line in lines:
        col = safe_int(line.get("col"))
        raw_text = line.get("text")
        text_norm = normalize_tab5_compare_text(raw_text)
        if col is None or not text_norm:
            continue

        if raw_text is None or (isinstance(raw_text, float) and np.isnan(raw_text)):
            text_raw = ""
        else:
            text_raw = str(raw_text).strip()

        by_column.setdefault(col, []).append({
            "text_raw": text_raw,
            "text_norm": text_norm,
            "source_label": TAB5_CONSENSUS_LEAGUE_LABEL,
            "consensus": safe_int(line.get("consensus")),
            "ocrs": str(line.get("ocrs", "")),
        })

    return by_column


def tab5_similarity_ratio(text_a, text_b, ratio_cache=None):
    if ratio_cache is not None:
        cache_key = (text_a, text_b)
        if cache_key in ratio_cache:
            return ratio_cache[cache_key]

    score = SequenceMatcher(None, text_a, text_b).ratio()

    if ratio_cache is not None:
        ratio_cache[(text_a, text_b)] = score

    return score


def match_fp_records_against_amazon(pred_records, gt_records, matching_mode="exact", fuzzy_threshold=0.90):
    matching_mode = str(matching_mode or "exact").strip().lower()
    threshold = float(fuzzy_threshold if fuzzy_threshold is not None else 0.90)
    threshold = max(0.0, min(1.0, threshold))

    gt_used = [False] * len(gt_records)
    ratio_cache = {}
    tp = 0
    fp_details = []

    for pred_idx, pred in enumerate(pred_records, start=1):
        pred_norm = pred.get("text_norm", "")

        best_match_idx = None
        best_match_score = 0.0

        for gt_idx, gt in enumerate(gt_records):
            if gt_used[gt_idx]:
                continue

            gt_norm = gt.get("text_norm", "")
            if matching_mode == "exact":
                score = 1.0 if pred_norm == gt_norm else 0.0
            else:
                score = tab5_similarity_ratio(pred_norm, gt_norm, ratio_cache)

            if score > best_match_score:
                best_match_score = score
                best_match_idx = gt_idx
                if score == 1.0 and matching_mode == "exact":
                    break

        if matching_mode == "exact":
            is_match = best_match_idx is not None and best_match_score == 1.0
        else:
            is_match = best_match_idx is not None and best_match_score >= threshold

        if is_match:
            gt_used[best_match_idx] = True
            tp += 1
            continue

        nearest_idx = None
        nearest_score = 0.0
        for gt_idx, gt in enumerate(gt_records):
            score = tab5_similarity_ratio(pred_norm, gt.get("text_norm", ""), ratio_cache)
            if score > nearest_score:
                nearest_score = score
                nearest_idx = gt_idx
                if score == 1.0:
                    break

        nearest_text = ""
        nearest_norm = ""
        if nearest_idx is not None:
            nearest_text = gt_records[nearest_idx].get("text_raw", "")
            nearest_norm = gt_records[nearest_idx].get("text_norm", "")

        fp_details.append({
            "prediction_rank": pred_idx,
            "prediction_text": pred.get("text_raw", ""),
            "prediction_text_norm": pred_norm,
            "prediction_source": pred.get("source_label", ""),
            "prediction_consensus": pred.get("consensus"),
            "prediction_ocrs": pred.get("ocrs", ""),
            "nearest_amazon_line": nearest_text,
            "nearest_amazon_norm": nearest_norm,
            "nearest_similarity": float(nearest_score),
            "fuzzy_threshold": threshold if matching_mode == "fuzzy" else None,
            "threshold_gap": (float(nearest_score) - threshold) if matching_mode == "fuzzy" else None,
            "within_threshold": (
                "yes" if nearest_score >= threshold else "no"
            ) if matching_mode == "fuzzy" else (
                "yes" if nearest_score == 1.0 else "no"
            ),
        })

    fp = len(pred_records) - tp
    fn = len(gt_records) - tp
    return tp, fp, fn, fp_details


def get_tab5_page_image_component(page_num):
    try:
        image_filename = f"{int(page_num):03d}.jpg"
        image_path = IMAGE_DIR / image_filename

        if image_path.exists():
            with open(image_path, "rb") as image_file:
                encoded_image = base64.b64encode(image_file.read()).decode()

            return html.Div([
                html.H3(f"Page {int(page_num)} Image", style={"color": "#34495e", "marginBottom": "15px"}),
                html.Img(
                    src=f"data:image/jpeg;base64,{encoded_image}",
                    style={"maxWidth": "100%", "height": "auto", "borderRadius": "8px",
                           "boxShadow": "0 4px 12px rgba(0,0,0,0.15)"}
                )
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "textAlign": "center",
                      "marginBottom": "30px"})

        return html.Div(
            f"Image not found: {image_filename}",
            style={"color": "#e74c3c", "padding": "20px", "textAlign": "center"}
        )
    except Exception as img_error:
        return html.Div(
            f"Error loading image: {str(img_error)}",
            style={"color": "#e74c3c", "padding": "20px", "textAlign": "center"}
        )


def analyze_tab5_false_positives_for_page(
    page_num,
    distance_threshold,
    position_method,
    consensus_mode,
    matching_mode,
    fuzzy_threshold,
    entry_filter,
    evaluation_mode,
    direct_ocr_name,
):
    page_num = safe_int(page_num)
    if page_num is None:
        empty_columns = [
            "page", "column", "prediction_rank", "prediction_text", "prediction_source",
            "prediction_consensus", "prediction_ocrs", "nearest_amazon_line", "nearest_similarity",
            "fuzzy_threshold", "threshold_gap", "within_threshold", "predicted_lines_in_column",
            "amazon_lines_in_column", "tp_in_column", "fp_in_column", "fn_in_column",
        ]
        return {"error": "No valid page selected."}, pd.DataFrame(columns=empty_columns)

    entry_filter = normalize_tab5_entry_filter(entry_filter)
    evaluation_mode = normalize_tab5_evaluation_mode(evaluation_mode)
    matching_mode = str(matching_mode or "exact").strip().lower()
    if matching_mode not in {"exact", "fuzzy"}:
        matching_mode = "exact"

    fuzzy_threshold = float(fuzzy_threshold if fuzzy_threshold is not None else 0.90)
    fuzzy_threshold = max(0.0, min(1.0, fuzzy_threshold))

    position_method = str(position_method or "median").strip().lower()
    if position_method not in {"median", "mean"}:
        position_method = "median"

    consensus_mode = str(consensus_mode or "dynamic").strip().lower()
    if consensus_mode not in {"dynamic", "fixed5"}:
        consensus_mode = "dynamic"

    page_data = build_page_data_for_worker(page_num, entry_filter)
    amazon_page = page_data.get(TAB5_AMAZON_OCR_KEY, pd.DataFrame())
    gt_by_column = build_tab5_column_records_from_dataframe(
        amazon_page,
        text_key="line",
        column_key="column",
        source_label="Amazon",
    )

    pred_by_column = {}
    selected_ocr = None
    selection_rule = ""
    dynamic_threshold = None
    available_ocrs = None
    absent_ocrs = ""
    corrupted_ocrs = ""
    threshold_reasoning = ""

    if evaluation_mode == "ocr_direct":
        ocr_key = str(direct_ocr_name or "").strip().lower()
        if ocr_key not in TAB5_DIRECT_OCR_OPTIONS:
            ocr_key = TAB5_DIRECT_OCR_OPTIONS[0]
        selected_ocr = ocr_key

        pred_page = page_data.get(ocr_key, pd.DataFrame())
        pred_by_column = build_tab5_column_records_from_dataframe(
            pred_page,
            text_key="line",
            column_key="column",
            source_label=get_tab5_ocr_display_name(ocr_key),
        )
        selection_rule = "direct OCR lines (no merge)"
        threshold_reasoning = "Direct OCR-to-Amazon page analysis"
    else:
        threshold = safe_float(distance_threshold, default=5.0)
        G = build_graph_closest_partner(page_data, threshold)
        merged_lines = merge_lines(G, position_method)

        ocrs_present, absent_ocr_set = detect_absent_ocrs(G)
        corrupted_ocr_set, _ocr_stats = detect_corrupted_ocrs(merged_lines)
        dynamic_threshold, available_ocrs, threshold_reasoning = calculate_dynamic_threshold(
            ocrs_present,
            corrupted_ocr_set,
        )
        absent_ocrs = ", ".join(sorted(absent_ocr_set)) if absent_ocr_set else "None"
        corrupted_ocrs = ", ".join(sorted(corrupted_ocr_set)) if corrupted_ocr_set else "None"

        if consensus_mode == "dynamic":
            selected_lines = [line for line in merged_lines if line.get("consensus", 0) > dynamic_threshold]
            selection_rule = f"consensus > {dynamic_threshold:.2f}"
        else:
            selected_lines = [line for line in merged_lines if line.get("consensus") == 5]
            selection_rule = "consensus == 5"

        pred_by_column = build_tab5_column_records_from_consensus_lines(selected_lines)

    total_predicted_lines = int(sum(len(lines) for lines in pred_by_column.values()))
    total_amazon_lines = int(sum(len(lines) for lines in gt_by_column.values()))

    columns = sorted(set(pred_by_column.keys()) | set(gt_by_column.keys()))
    fp_rows = []
    tp_total = 0
    fp_total = 0
    fn_total = 0

    for column in columns:
        pred_records = pred_by_column.get(column, [])
        gt_records = gt_by_column.get(column, [])

        tp_col, fp_col, fn_col, fp_details = match_fp_records_against_amazon(
            pred_records,
            gt_records,
            matching_mode=matching_mode,
            fuzzy_threshold=fuzzy_threshold,
        )

        tp_total += int(tp_col)
        fp_total += int(fp_col)
        fn_total += int(fn_col)

        for detail in fp_details:
            fp_rows.append({
                "page": int(page_num),
                "column": int(column),
                "prediction_rank": int(detail.get("prediction_rank", 0)),
                "prediction_text": detail.get("prediction_text", ""),
                "prediction_source": detail.get("prediction_source", ""),
                "prediction_consensus": detail.get("prediction_consensus"),
                "prediction_ocrs": detail.get("prediction_ocrs", ""),
                "nearest_amazon_line": detail.get("nearest_amazon_line", ""),
                "nearest_similarity": round(float(detail.get("nearest_similarity", 0.0)), 4),
                "fuzzy_threshold": round(float(detail.get("fuzzy_threshold")), 4)
                if detail.get("fuzzy_threshold") is not None else None,
                "threshold_gap": round(float(detail.get("threshold_gap")), 4)
                if detail.get("threshold_gap") is not None else None,
                "within_threshold": detail.get("within_threshold", "no"),
                "predicted_lines_in_column": int(len(pred_records)),
                "amazon_lines_in_column": int(len(gt_records)),
                "tp_in_column": int(tp_col),
                "fp_in_column": int(fp_col),
                "fn_in_column": int(fn_col),
            })

    precision = safe_ratio(tp_total, tp_total + fp_total)
    recall = safe_ratio(tp_total, tp_total + fn_total)
    f1 = safe_ratio(2 * precision * recall, precision + recall)

    summary = {
        "page": int(page_num),
        "evaluation_mode": evaluation_mode,
        "selected_ocr": selected_ocr,
        "entry_filter": entry_filter,
        "selection_mode": consensus_mode,
        "selection_rule": selection_rule,
        "distance_threshold": safe_float(distance_threshold, default=5.0),
        "position_method": position_method,
        "matching_mode": matching_mode,
        "fuzzy_threshold": float(fuzzy_threshold),
        "total_predicted_lines": total_predicted_lines,
        "total_amazon_lines": total_amazon_lines,
        "tp": int(tp_total),
        "fp": int(fp_total),
        "fn": int(fn_total),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "dynamic_threshold": dynamic_threshold,
        "available_ocrs": available_ocrs,
        "absent_ocrs": absent_ocrs,
        "corrupted_ocrs": corrupted_ocrs,
        "threshold_reasoning": threshold_reasoning,
    }

    fp_df = pd.DataFrame(fp_rows)
    if fp_df.empty:
        fp_df = pd.DataFrame(columns=[
            "page", "column", "prediction_rank", "prediction_text", "prediction_source",
            "prediction_consensus", "prediction_ocrs", "nearest_amazon_line", "nearest_similarity",
            "fuzzy_threshold", "threshold_gap", "within_threshold", "predicted_lines_in_column",
            "amazon_lines_in_column", "tp_in_column", "fp_in_column", "fn_in_column",
        ])

    return summary, fp_df


def tab7_pick_longest_text(values):
    best_text = ""
    for value in values:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            continue
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none"}:
            continue
        if len(text) > len(best_text):
            best_text = text
    return best_text


def tab7_resolve_source_type(from_amazon, from_consensus_fp, from_mineru_fp):
    if from_amazon and from_consensus_fp and from_mineru_fp:
        return "amazon+consensus_fp+mineru_fp"
    if from_amazon and from_consensus_fp:
        return "amazon+consensus_fp"
    if from_amazon and from_mineru_fp:
        return "amazon+mineru_fp"
    if from_consensus_fp and from_mineru_fp:
        return "fp_intersection"
    if from_consensus_fp:
        return "fp_consensus_only"
    if from_mineru_fp:
        return "fp_mineru_only"
    return "amazon"


def tab7_collect_fp_rows_for_page(
    page_num,
    method_key,
    distance_threshold,
    position_method,
    selection_mode,
    matching_mode,
    fuzzy_threshold,
    entry_filter,
):
    method_key = str(method_key or "").strip().lower()
    page_value = safe_int(page_num)
    if page_value is None:
        return {"page": -1, "method": method_key, "rows": [], "error": "Invalid page number."}

    if method_key == "consensus":
        evaluation_mode = "consensus"
        direct_ocr_name = "mineru"  # Ignored in consensus mode
        source_label = "Consensus"
    else:
        evaluation_mode = "ocr_direct"
        direct_ocr_name = "mineru"
        source_label = "MinerU"

    try:
        summary, fp_df = analyze_tab5_false_positives_for_page(
            page_num=page_value,
            distance_threshold=distance_threshold,
            position_method=position_method,
            consensus_mode=selection_mode,
            matching_mode=matching_mode,
            fuzzy_threshold=fuzzy_threshold,
            entry_filter=entry_filter,
            evaluation_mode=evaluation_mode,
            direct_ocr_name=direct_ocr_name,
        )
    except Exception as exc:
        return {"page": int(page_value), "method": method_key, "rows": [], "error": str(exc)}

    if "error" in summary:
        return {
            "page": int(page_value),
            "method": method_key,
            "rows": [],
            "error": summary.get("error", "Unknown error"),
        }

    rows = []
    if fp_df is not None and not fp_df.empty:
        for _, row in fp_df.iterrows():
            row_page = safe_int(row.get("page"))
            row_column = safe_int(row.get("column"))
            raw_text = row.get("prediction_text", "")

            if raw_text is None or (isinstance(raw_text, float) and np.isnan(raw_text)):
                raw_text = ""
            raw_text = str(raw_text).strip()
            norm_text = normalize_tab5_compare_text(raw_text)

            if row_page is None:
                row_page = page_value
            if row_page is None or row_column is None or not norm_text:
                continue

            rows.append({
                "page": int(row_page),
                "column": int(row_column),
                "text_raw": raw_text,
                "text_norm": norm_text,
                "source_method": method_key,
                "source_label": source_label,
                "prediction_consensus": row.get("prediction_consensus"),
                "prediction_ocrs": row.get("prediction_ocrs", ""),
                "nearest_amazon_line": row.get("nearest_amazon_line", ""),
                "nearest_similarity": safe_float(row.get("nearest_similarity"), default=0.0),
            })

    return {"page": int(page_value), "method": method_key, "rows": rows, "error": None}


def tab7_extract_method_records_parallel(
    pages,
    method_key,
    distance_threshold,
    position_method,
    selection_mode,
    matching_mode,
    fuzzy_threshold,
    entry_filter,
):
    normalized_pages = []
    for page_num in pages:
        page_value = safe_int(page_num)
        if page_value is not None:
            normalized_pages.append(int(page_value))
    normalized_pages = sorted(set(normalized_pages))

    rows = []
    errors = []
    if not normalized_pages:
        return rows, errors, 0

    total_tasks = len(normalized_pages)
    cpu_workers = os.cpu_count() or 1
    max_workers = min(TAB7_MAX_WORKERS, cpu_workers, total_tasks)

    if max_workers <= 1:
        for page_num in normalized_pages:
            worker_result = tab7_collect_fp_rows_for_page(
                page_num,
                method_key,
                distance_threshold,
                position_method,
                selection_mode,
                matching_mode,
                fuzzy_threshold,
                entry_filter,
            )
            error_text = worker_result.get("error")
            if error_text:
                errors.append({"page": int(worker_result.get("page", page_num)), "error": str(error_text)})
                continue
            rows.extend(worker_result.get("rows", []))
        return rows, errors, max_workers

    executor = ProcessPoolExecutor(max_workers=max_workers)
    future_to_page = {}
    try:
        for page_num in normalized_pages:
            future = executor.submit(
                tab7_collect_fp_rows_for_page,
                page_num,
                method_key,
                distance_threshold,
                position_method,
                selection_mode,
                matching_mode,
                fuzzy_threshold,
                entry_filter,
            )
            future_to_page[future] = int(page_num)

        for future in as_completed(future_to_page):
            page_num = future_to_page[future]
            try:
                worker_result = future.result()
            except Exception as exc:
                errors.append({"page": int(page_num), "error": str(exc)})
                continue

            error_text = worker_result.get("error")
            if error_text:
                errors.append({"page": int(worker_result.get("page", page_num)), "error": str(error_text)})
                continue
            rows.extend(worker_result.get("rows", []))
    finally:
        executor.shutdown(wait=False, cancel_futures=False)

    return rows, errors, max_workers


def extract_tab7_fp_records_for_method(
    pages,
    method_key,
    distance_threshold,
    position_method,
    selection_mode,
    matching_mode,
    fuzzy_threshold,
    entry_filter,
):
    method_key = str(method_key or "").strip().lower()
    if method_key not in {"consensus", "mineru"}:
        method_key = "consensus"

    rows, errors, max_workers = tab7_extract_method_records_parallel(
        pages=pages,
        method_key=method_key,
        distance_threshold=distance_threshold,
        position_method=position_method,
        selection_mode=selection_mode,
        matching_mode=matching_mode,
        fuzzy_threshold=fuzzy_threshold,
        entry_filter=entry_filter,
    )

    columns = [
        "page",
        "column",
        "text_raw",
        "text_norm",
        "source_method",
        "source_label",
        "prediction_consensus",
        "prediction_ocrs",
        "nearest_amazon_line",
        "nearest_similarity",
    ]
    if not rows:
        return pd.DataFrame(columns=columns), errors, max_workers

    fp_records = pd.DataFrame(rows)
    fp_records = fp_records.sort_values(
        by=["page", "column", "nearest_similarity", "text_raw"],
        ascending=[True, True, False, True],
    )
    fp_records = fp_records.drop_duplicates(
        subset=["page", "column", "text_norm"],
        keep="first",
    ).reset_index(drop=True)
    return fp_records[columns], errors, max_workers


def match_tab7_fp_sets(mineru_fp_df, consensus_fp_df, similarity_threshold=0.90):
    threshold = max(0.0, min(1.0, float(similarity_threshold if similarity_threshold is not None else 0.90)))

    match_columns = [
        "page",
        "column",
        "line_text",
        "line_norm",
        "mineru_text",
        "consensus_text",
        "similarity",
        "category",
    ]

    mineru_df = (
        mineru_fp_df.copy().reset_index(drop=True)
        if mineru_fp_df is not None and not mineru_fp_df.empty
        else pd.DataFrame(columns=["page", "column", "text_raw", "text_norm"])
    )
    consensus_df = (
        consensus_fp_df.copy().reset_index(drop=True)
        if consensus_fp_df is not None and not consensus_fp_df.empty
        else pd.DataFrame(columns=["page", "column", "text_raw", "text_norm"])
    )

    if mineru_df.empty or consensus_df.empty:
        intersection_df = pd.DataFrame(columns=match_columns)
        return intersection_df, mineru_df, consensus_df

    ratio_cache = {}
    candidates = []

    consensus_groups = {}
    for ci, cons_row in consensus_df.iterrows():
        key = (safe_int(cons_row.get("page")), safe_int(cons_row.get("column")))
        if key[0] is None or key[1] is None:
            continue
        consensus_groups.setdefault(key, []).append((ci, cons_row))

    for mi, mineru_row in mineru_df.iterrows():
        key = (safe_int(mineru_row.get("page")), safe_int(mineru_row.get("column")))
        if key[0] is None or key[1] is None:
            continue
        mineru_norm = str(mineru_row.get("text_norm", "")).strip()
        if not mineru_norm:
            continue
        for ci, cons_row in consensus_groups.get(key, []):
            cons_norm = str(cons_row.get("text_norm", "")).strip()
            if not cons_norm:
                continue
            score = tab5_similarity_ratio(mineru_norm, cons_norm, ratio_cache)
            if score >= threshold:
                candidates.append((float(score), mi, ci))

    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))

    used_mineru = set()
    used_consensus = set()
    intersection_rows = []

    for score, mi, ci in candidates:
        if mi in used_mineru or ci in used_consensus:
            continue

        used_mineru.add(mi)
        used_consensus.add(ci)

        mineru_row = mineru_df.iloc[mi]
        consensus_row = consensus_df.iloc[ci]

        mineru_text = str(mineru_row.get("text_raw", "")).strip()
        consensus_text = str(consensus_row.get("text_raw", "")).strip()
        line_text = mineru_text if len(mineru_text) >= len(consensus_text) else consensus_text
        line_norm = normalize_tab5_compare_text(line_text)
        if not line_norm:
            line_norm = str(mineru_row.get("text_norm", "")).strip() or str(consensus_row.get("text_norm", "")).strip()

        intersection_rows.append({
            "page": int(safe_int(mineru_row.get("page")) or safe_int(consensus_row.get("page"))),
            "column": int(safe_int(mineru_row.get("column")) or safe_int(consensus_row.get("column"))),
            "line_text": line_text,
            "line_norm": line_norm,
            "mineru_text": mineru_text,
            "consensus_text": consensus_text,
            "similarity": round(float(score), 4),
            "category": "fp_intersection",
        })

    intersection_df = pd.DataFrame(intersection_rows, columns=match_columns)
    mineru_only_df = mineru_df.loc[~mineru_df.index.isin(used_mineru)].reset_index(drop=True)
    consensus_only_df = consensus_df.loc[~consensus_df.index.isin(used_consensus)].reset_index(drop=True)

    return intersection_df, mineru_only_df, consensus_only_df


def build_tab7_union_datasets(
    entry_filter,
    selection_mode,
    distance_threshold,
    position_method,
    matching_mode,
    fuzzy_threshold,
    fp_equality_threshold,
):
    entry_filter = normalize_tab5_entry_filter(entry_filter)
    selection_mode = str(selection_mode or "dynamic").strip().lower()
    if selection_mode not in {"dynamic", "fixed5"}:
        selection_mode = "dynamic"

    position_method = str(position_method or "median").strip().lower()
    if position_method not in {"median", "mean"}:
        position_method = "median"

    matching_mode = str(matching_mode or "fuzzy").strip().lower()
    if matching_mode not in {"exact", "fuzzy"}:
        matching_mode = "fuzzy"

    distance_threshold = safe_float(distance_threshold, default=5.0)
    fuzzy_threshold = max(0.0, min(1.0, float(fuzzy_threshold if fuzzy_threshold is not None else 0.90)))
    fp_equality_threshold = max(
        0.0,
        min(1.0, float(fp_equality_threshold if fp_equality_threshold is not None else 0.90)),
    )

    cache_key = (
        entry_filter,
        selection_mode,
        round(distance_threshold, 4),
        position_method,
        matching_mode,
        round(fuzzy_threshold, 4),
        round(fp_equality_threshold, 4),
    )
    with tab7_cache_lock:
        cached = tab7_cache.get(cache_key)
    if cached is not None:
        result = dict(cached)
        result["cache_status"] = "hit"
        return result

    amazon_source_df = filter_tab5_entries(
        dataframes_num_char_excluded.get(TAB5_AMAZON_OCR_KEY, pd.DataFrame()),
        entry_filter,
    )
    amazon_pages = sorted(get_tab5_page_ids(amazon_source_df))

    amazon_rows = []
    for _, row in amazon_source_df.iterrows():
        page_value = safe_int(row.get("page"))
        column_value = safe_int(row.get("column"))
        raw_text = row.get("line")
        if raw_text is None or (isinstance(raw_text, float) and np.isnan(raw_text)):
            continue
        raw_text = str(raw_text).strip()
        norm_text = normalize_tab5_compare_text(raw_text)
        if page_value is None or column_value is None or not norm_text:
            continue
        amazon_rows.append({
            "page": int(page_value),
            "column": int(column_value),
            "line_text": raw_text,
            "line_norm": norm_text,
        })

    amazon_columns = ["page", "column", "line_text", "line_norm"]
    amazon_records_df = pd.DataFrame(amazon_rows, columns=amazon_columns)
    if not amazon_records_df.empty:
        amazon_records_df = amazon_records_df.sort_values(
            by=["page", "column", "line_text"],
            ascending=[True, True, True],
        )
        amazon_records_df = amazon_records_df.drop_duplicates(
            subset=["page", "column", "line_norm"],
            keep="first",
        ).reset_index(drop=True)

    consensus_fp_df, consensus_errors, consensus_workers = extract_tab7_fp_records_for_method(
        pages=amazon_pages,
        method_key="consensus",
        distance_threshold=distance_threshold,
        position_method=position_method,
        selection_mode=selection_mode,
        matching_mode=matching_mode,
        fuzzy_threshold=fuzzy_threshold,
        entry_filter=entry_filter,
    )
    mineru_fp_df, mineru_errors, mineru_workers = extract_tab7_fp_records_for_method(
        pages=amazon_pages,
        method_key="mineru",
        distance_threshold=distance_threshold,
        position_method=position_method,
        selection_mode=selection_mode,
        matching_mode=matching_mode,
        fuzzy_threshold=fuzzy_threshold,
        entry_filter=entry_filter,
    )

    intersection_df, mineru_only_df, consensus_only_df = match_tab7_fp_sets(
        mineru_fp_df,
        consensus_fp_df,
        similarity_threshold=fp_equality_threshold,
    )

    breakdown_columns = ["category", "page", "column", "line_text", "mineru_text", "consensus_text", "similarity"]
    breakdown_frames = []

    if not intersection_df.empty:
        breakdown_frames.append(intersection_df[[
            "category",
            "page",
            "column",
            "line_text",
            "mineru_text",
            "consensus_text",
            "similarity",
        ]].copy())

    if not mineru_only_df.empty:
        mineru_breakdown = pd.DataFrame({
            "category": "fp_mineru_only",
            "page": mineru_only_df["page"],
            "column": mineru_only_df["column"],
            "line_text": mineru_only_df["text_raw"],
            "mineru_text": mineru_only_df["text_raw"],
            "consensus_text": "",
            "similarity": np.nan,
        })
        breakdown_frames.append(mineru_breakdown)

    if not consensus_only_df.empty:
        consensus_breakdown = pd.DataFrame({
            "category": "fp_consensus_only",
            "page": consensus_only_df["page"],
            "column": consensus_only_df["column"],
            "line_text": consensus_only_df["text_raw"],
            "mineru_text": "",
            "consensus_text": consensus_only_df["text_raw"],
            "similarity": np.nan,
        })
        breakdown_frames.append(consensus_breakdown)

    if breakdown_frames:
        fp_breakdown_df = pd.concat(breakdown_frames, ignore_index=True)
        fp_breakdown_df = fp_breakdown_df[breakdown_columns]
        fp_breakdown_df = fp_breakdown_df.sort_values(
            by=["page", "column", "category", "line_text"],
            ascending=[True, True, True, True],
        ).reset_index(drop=True)
    else:
        fp_breakdown_df = pd.DataFrame(columns=breakdown_columns)

    fp_union_rows = []
    for _, row in intersection_df.iterrows():
        fp_union_rows.append({
            "page": int(row.get("page")),
            "column": int(row.get("column")),
            "line_text": row.get("line_text", ""),
            "line_norm": row.get("line_norm", ""),
            "from_consensus_fp": 1,
            "from_mineru_fp": 1,
            "fp_overlap_similarity": safe_float(row.get("similarity"), default=0.0),
            "consensus_text": row.get("consensus_text", ""),
            "mineru_text": row.get("mineru_text", ""),
        })

    for _, row in mineru_only_df.iterrows():
        fp_union_rows.append({
            "page": int(row.get("page")),
            "column": int(row.get("column")),
            "line_text": row.get("text_raw", ""),
            "line_norm": row.get("text_norm", ""),
            "from_consensus_fp": 0,
            "from_mineru_fp": 1,
            "fp_overlap_similarity": np.nan,
            "consensus_text": "",
            "mineru_text": row.get("text_raw", ""),
        })

    for _, row in consensus_only_df.iterrows():
        fp_union_rows.append({
            "page": int(row.get("page")),
            "column": int(row.get("column")),
            "line_text": row.get("text_raw", ""),
            "line_norm": row.get("text_norm", ""),
            "from_consensus_fp": 1,
            "from_mineru_fp": 0,
            "fp_overlap_similarity": np.nan,
            "consensus_text": row.get("text_raw", ""),
            "mineru_text": "",
        })

    fp_union_columns = [
        "page",
        "column",
        "line_text",
        "line_norm",
        "from_consensus_fp",
        "from_mineru_fp",
        "fp_overlap_similarity",
        "consensus_text",
        "mineru_text",
    ]
    fp_union_df = pd.DataFrame(fp_union_rows, columns=fp_union_columns)
    if not fp_union_df.empty:
        fp_union_df = fp_union_df.groupby(["page", "column", "line_norm"], as_index=False).agg({
            "line_text": tab7_pick_longest_text,
            "from_consensus_fp": "max",
            "from_mineru_fp": "max",
            "fp_overlap_similarity": "max",
            "consensus_text": tab7_pick_longest_text,
            "mineru_text": tab7_pick_longest_text,
        })
        fp_union_df = fp_union_df.sort_values(
            by=["page", "column", "line_text"],
            ascending=[True, True, True],
        ).reset_index(drop=True)

    amazon_enriched_df = amazon_records_df.copy()
    if amazon_enriched_df.empty:
        amazon_enriched_df = pd.DataFrame(columns=[
            "page",
            "column",
            "line_text",
            "line_norm",
            "from_amazon",
            "from_consensus_fp",
            "from_mineru_fp",
            "fp_overlap_similarity",
            "consensus_text",
            "mineru_text",
            "source_type",
        ])
    else:
        amazon_enriched_df["from_amazon"] = 1
        amazon_enriched_df["from_consensus_fp"] = 0
        amazon_enriched_df["from_mineru_fp"] = 0
        amazon_enriched_df["fp_overlap_similarity"] = np.nan
        amazon_enriched_df["consensus_text"] = ""
        amazon_enriched_df["mineru_text"] = ""
        amazon_enriched_df["source_type"] = "amazon"

    if fp_union_df.empty:
        fp_enriched_df = pd.DataFrame(columns=amazon_enriched_df.columns.tolist())
    else:
        fp_enriched_df = fp_union_df.copy()
        fp_enriched_df["from_amazon"] = 0
        fp_enriched_df["source_type"] = fp_enriched_df.apply(
            lambda row: tab7_resolve_source_type(
                0,
                int(row.get("from_consensus_fp", 0)),
                int(row.get("from_mineru_fp", 0)),
            ),
            axis=1,
        )
        fp_enriched_df = fp_enriched_df[amazon_enriched_df.columns.tolist()]

    combined_df = pd.concat([amazon_enriched_df, fp_enriched_df], ignore_index=True)
    if combined_df.empty:
        enriched_df = pd.DataFrame(columns=amazon_enriched_df.columns.tolist())
    else:
        enriched_df = combined_df.groupby(["page", "column", "line_norm"], as_index=False).agg({
            "line_text": tab7_pick_longest_text,
            "from_amazon": "max",
            "from_consensus_fp": "max",
            "from_mineru_fp": "max",
            "fp_overlap_similarity": "max",
            "consensus_text": tab7_pick_longest_text,
            "mineru_text": tab7_pick_longest_text,
            "source_type": "first",
        })

        enriched_df["from_amazon"] = enriched_df["from_amazon"].astype(int)
        enriched_df["from_consensus_fp"] = enriched_df["from_consensus_fp"].astype(int)
        enriched_df["from_mineru_fp"] = enriched_df["from_mineru_fp"].astype(int)
        enriched_df["source_type"] = enriched_df.apply(
            lambda row: tab7_resolve_source_type(
                int(row.get("from_amazon", 0)),
                int(row.get("from_consensus_fp", 0)),
                int(row.get("from_mineru_fp", 0)),
            ),
            axis=1,
        )
        enriched_df = enriched_df.sort_values(
            by=["page", "column", "source_type", "line_text"],
            ascending=[True, True, True, True],
        ).reset_index(drop=True)

    intersection_count = int(len(intersection_df))
    mineru_only_count = int(len(mineru_only_df))
    consensus_only_count = int(len(consensus_only_df))
    fp_union_count = int(len(fp_union_df))

    summary = {
        "entry_filter": entry_filter,
        "selection_mode": selection_mode,
        "distance_threshold": float(distance_threshold),
        "position_method": position_method,
        "matching_mode": matching_mode,
        "fuzzy_threshold": float(fuzzy_threshold),
        "fp_equality_threshold": float(fp_equality_threshold),
        "pages_considered": int(len(amazon_pages)),
        "amazon_unique_lines": int(len(amazon_records_df)),
        "mineru_fp_total": int(len(mineru_fp_df)),
        "consensus_fp_total": int(len(consensus_fp_df)),
        "intersection_count": intersection_count,
        "mineru_only_count": mineru_only_count,
        "consensus_only_count": consensus_only_count,
        "fp_union_count": fp_union_count,
        "enriched_total_lines": int(len(enriched_df)),
        "added_lines_vs_amazon": int(max(len(enriched_df) - len(amazon_records_df), 0)),
        "intersection_pct_of_union": round(100.0 * safe_ratio(intersection_count, fp_union_count), 2),
        "mineru_only_pct_of_union": round(100.0 * safe_ratio(mineru_only_count, fp_union_count), 2),
        "consensus_only_pct_of_union": round(100.0 * safe_ratio(consensus_only_count, fp_union_count), 2),
        "consensus_error_pages": int(len(consensus_errors)),
        "mineru_error_pages": int(len(mineru_errors)),
        "consensus_workers": int(consensus_workers),
        "mineru_workers": int(mineru_workers),
        "max_workers_target": int(TAB7_MAX_WORKERS),
    }

    TAB7_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    distance_tag = str(int(round(distance_threshold)))
    fuzzy_tag = f"{int(round(fuzzy_threshold * 100)):02d}"
    equality_tag = f"{int(round(fp_equality_threshold * 100)):02d}"
    base_name = (
        f"tab7_enriched_text_only_{entry_filter}_{selection_mode}_dist{distance_tag}_"
        f"{position_method}_{matching_mode}_fp{fuzzy_tag}_eq{equality_tag}_{stamp}"
    )
    enriched_path = TAB7_OUTPUT_DIR / f"{base_name}_dataset.csv"
    fp_breakdown_path = TAB7_OUTPUT_DIR / f"{base_name}_fp_breakdown.csv"

    enriched_df.to_csv(enriched_path, index=False)
    fp_breakdown_df.to_csv(fp_breakdown_path, index=False)

    result_payload = {
        "summary": summary,
        "fp_breakdown_df": fp_breakdown_df,
        "enriched_df": enriched_df,
        "enriched_path": str(enriched_path),
        "fp_breakdown_path": str(fp_breakdown_path),
        "consensus_errors": consensus_errors,
        "mineru_errors": mineru_errors,
    }
    with tab7_cache_lock:
        tab7_cache[cache_key] = result_payload

    result = dict(result_payload)
    result["cache_status"] = "miss"
    return result


def tab8_group_lines_by_page_column(df, text_key="line"):
    grouped = {}
    if df is None or df.empty:
        return grouped

    for _, row in df.iterrows():
        page_value = safe_int(row.get("page"))
        column_value = safe_int(row.get("column"))
        text_norm = normalize_tab5_compare_text(row.get(text_key))
        if page_value is None or column_value is None or not text_norm:
            continue
        grouped.setdefault((int(page_value), int(column_value)), []).append(text_norm)

    return grouped


def tab8_compute_global_ocr_weights(entry_filter, matching_mode="fuzzy", fuzzy_threshold=0.90):
    entry_filter = normalize_tab5_entry_filter(entry_filter)
    matching_mode = str(matching_mode or "fuzzy").strip().lower()
    if matching_mode not in {"exact", "fuzzy"}:
        matching_mode = "fuzzy"
    fuzzy_threshold = max(0.0, min(1.0, float(fuzzy_threshold if fuzzy_threshold is not None else 0.90)))

    cache_key = (entry_filter, matching_mode, round(fuzzy_threshold, 4))
    with tab8_global_weight_lock:
        cached = tab8_global_weight_cache.get(cache_key)
    if cached is not None:
        return {
            "weights": dict(cached["weights"]),
            "metrics_df": cached["metrics_df"].copy(),
            "cache_status": "hit",
        }

    amazon_df = filter_tab5_entries(
        dataframes_num_char_excluded.get(TAB5_AMAZON_OCR_KEY, pd.DataFrame()),
        entry_filter,
    )
    amazon_groups = tab8_group_lines_by_page_column(amazon_df, text_key="line")
    amazon_total_lines = int(sum(len(v) for v in amazon_groups.values()))

    metrics_rows = []
    weights = {}

    for ocr_name in TAB8_OCR_ORDER:
        if ocr_name == TAB5_AMAZON_OCR_KEY:
            precision = recall = f1 = 1.0 if amazon_total_lines > 0 else 0.0
            global_weight = 1.0
            tp = amazon_total_lines
            fp = 0
            fn = 0
            comparable_columns = int(len(amazon_groups))
        else:
            ocr_df = filter_tab5_entries(
                dataframes_num_char_excluded.get(ocr_name, pd.DataFrame()),
                entry_filter,
            )
            ocr_groups = tab8_group_lines_by_page_column(ocr_df, text_key="line")

            all_keys = set(amazon_groups.keys()) | set(ocr_groups.keys())
            tp = fp = fn = 0
            for key in all_keys:
                pred_lines = ocr_groups.get(key, [])
                gt_lines = amazon_groups.get(key, [])
                tp_col, fp_col, fn_col, _, _ = match_pred_gt_lines(
                    pred_lines,
                    gt_lines,
                    matching_mode=matching_mode,
                    fuzzy_threshold=fuzzy_threshold,
                )
                tp += int(tp_col)
                fp += int(fp_col)
                fn += int(fn_col)

            precision = safe_ratio(tp, tp + fp)
            recall = safe_ratio(tp, tp + fn)
            f1 = safe_ratio(2 * precision * recall, precision + recall)
            comparable_columns = int(len(all_keys))
            # Blend precision and F1 as requested; keep a floor so OCRs still contribute.
            global_weight = max(0.05, float((precision + f1) / 2.0))

        weights[ocr_name] = float(global_weight)
        metrics_rows.append({
            "ocr_name": ocr_name,
            "ocr_label": get_tab5_ocr_display_name(ocr_name),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "global_weight": float(global_weight),
            "comparable_columns": int(comparable_columns),
        })

    metrics_df = pd.DataFrame(metrics_rows)
    if not metrics_df.empty:
        metrics_df = metrics_df.sort_values(
            by=["global_weight", "f1", "precision"],
            ascending=[False, False, False],
        ).reset_index(drop=True)

    payload = {
        "weights": weights,
        "metrics_df": metrics_df,
    }
    with tab8_global_weight_lock:
        tab8_global_weight_cache[cache_key] = payload

    return {
        "weights": dict(weights),
        "metrics_df": metrics_df.copy(),
        "cache_status": "miss",
    }


def tab8_build_ocr_line_index(entry_filter):
    entry_filter = normalize_tab5_entry_filter(entry_filter)
    with tab8_line_index_lock:
        cached = tab8_line_index_cache.get(entry_filter)
    if cached is not None:
        return cached

    line_index = {}
    for ocr_name in TAB8_OCR_ORDER:
        source_df = filter_tab5_entries(
            dataframes_num_char_excluded.get(ocr_name, pd.DataFrame()),
            entry_filter,
        )
        grouped = {}
        if source_df is None or source_df.empty:
            line_index[ocr_name] = grouped
            continue

        for _, row in source_df.iterrows():
            page_value = safe_int(row.get("page"))
            column_value = safe_int(row.get("column"))
            text_raw = row.get("line")
            text_norm = normalize_tab5_compare_text(text_raw)
            if page_value is None or column_value is None or not text_norm:
                continue

            if text_raw is None or (isinstance(text_raw, float) and np.isnan(text_raw)):
                raw = ""
            else:
                raw = str(text_raw).strip()

            row_value = safe_float(row.get("row"), default=np.nan)
            grouped.setdefault((int(page_value), int(column_value)), []).append({
                "text_raw": raw,
                "text_norm": text_norm,
                "row": float(row_value) if not np.isnan(row_value) else np.nan,
            })

        for key, records in grouped.items():
            records.sort(
                key=lambda rec: (
                    rec.get("row", np.nan) if not np.isnan(rec.get("row", np.nan)) else float("inf"),
                    rec.get("text_norm", ""),
                )
            )
            grouped[key] = records

        line_index[ocr_name] = grouped

    with tab8_line_index_lock:
        tab8_line_index_cache[entry_filter] = line_index
    return line_index


def tab8_estimate_anchor_row(enriched_row, line_index):
    page_value = safe_int(enriched_row.get("page"))
    column_value = safe_int(enriched_row.get("column"))
    if page_value is None or column_value is None:
        return None

    key = (int(page_value), int(column_value))
    seed_texts = [
        str(enriched_row.get("line_text", "")).strip(),
        str(enriched_row.get("mineru_text", "")).strip(),
        str(enriched_row.get("consensus_text", "")).strip(),
    ]
    seed_texts = [text for text in seed_texts if text]

    weighted_rows = []
    ratio_cache = {}

    def add_best_row(seed_norm, pool, min_similarity=0.65, boost=1.0):
        if not seed_norm or not pool:
            return
        best_record = None
        best_score = -1.0
        for record in pool:
            row_value = record.get("row", np.nan)
            if np.isnan(row_value):
                continue
            score = tab5_similarity_ratio(seed_norm, record.get("text_norm", ""), ratio_cache)
            if score > best_score:
                best_score = score
                best_record = record
                if score == 1.0:
                    break
        if best_record is None or best_score < min_similarity:
            return
        weighted_rows.append((float(best_record.get("row")), float(best_score) * float(boost)))

    # Prioritize Amazon row anchor when this union line already exists in Amazon.
    from_amazon = int(safe_int(enriched_row.get("from_amazon")) or 0)
    if from_amazon:
        target_norm = normalize_tab5_compare_text(enriched_row.get("line_text", ""))
        add_best_row(target_norm, line_index.get("amazon", {}).get(key, []), min_similarity=0.50, boost=1.5)

    for seed_text in seed_texts:
        seed_norm = normalize_tab5_compare_text(seed_text)
        if not seed_norm:
            continue
        for ocr_name in TAB8_OCR_ORDER:
            add_best_row(seed_norm, line_index.get(ocr_name, {}).get(key, []), min_similarity=0.65, boost=1.0)

    if not weighted_rows:
        return None

    total_weight = sum(weight for _, weight in weighted_rows)
    if total_weight <= 0:
        return None
    return sum(row * weight for row, weight in weighted_rows) / total_weight


def tab8_pick_best_candidate(ocr_name, pool, target_norm, anchor_row, min_similarity=0.0, row_decay=6.0):
    if not pool:
        return None

    row_decay = max(0.5, float(row_decay))
    best = None
    ratio_cache = {}

    for record in pool:
        cand_norm = record.get("text_norm", "")
        similarity = tab5_similarity_ratio(target_norm, cand_norm, ratio_cache) if target_norm and cand_norm else 0.0

        row_value = record.get("row", np.nan)
        has_row = not np.isnan(row_value)
        if anchor_row is None or not has_row:
            row_distance = None
            row_score = 1.0
        else:
            row_distance = abs(float(row_value) - float(anchor_row))
            row_score = 1.0 / (1.0 + (row_distance / row_decay))

        provisional_score = (0.82 * similarity) + (0.18 * row_score)

        candidate = {
            "ocr_name": ocr_name,
            "text_raw": record.get("text_raw", ""),
            "text_norm": cand_norm,
            "row": float(row_value) if has_row else np.nan,
            "similarity": float(similarity),
            "row_distance": None if row_distance is None else float(row_distance),
            "row_score": float(row_score),
            "provisional_score": float(provisional_score),
            "global_weight": 0.0,
            "consensus_support": 0.0,
            "local_weight": 0.0,
            "final_weight": 0.0,
        }

        if best is None:
            best = candidate
            continue

        if candidate["provisional_score"] > best["provisional_score"]:
            best = candidate
            continue
        if candidate["provisional_score"] == best["provisional_score"]:
            # Stable tie-breakers: higher similarity, then longer text.
            if candidate["similarity"] > best["similarity"]:
                best = candidate
            elif (
                candidate["similarity"] == best["similarity"]
                and len(candidate["text_raw"]) > len(best["text_raw"])
            ):
                best = candidate

    if best is None:
        return None

    if best["similarity"] < float(min_similarity):
        # Keep candidate but allow low-confidence fallback later.
        best["provisional_score"] *= 0.85

    return best


def tab8_finalize_candidate_weights(candidates, global_weights, support_threshold=0.88):
    if not candidates:
        return []

    ratio_cache = {}
    support_threshold = max(0.0, min(1.0, float(support_threshold)))
    for candidate in candidates:
        candidate["global_weight"] = float(global_weights.get(candidate["ocr_name"], 0.10))

    for candidate in candidates:
        candidate_norm = candidate.get("text_norm", "")
        if not candidate_norm:
            candidate["consensus_support"] = 0.0
            candidate["local_weight"] = 0.0
            candidate["final_weight"] = 0.0
            continue

        support_sum = 0.0
        denom = 0.0
        for other in candidates:
            if other is candidate:
                continue
            other_norm = other.get("text_norm", "")
            if not other_norm:
                continue
            other_weight = float(other.get("global_weight", 0.0))
            denom += other_weight
            score = tab5_similarity_ratio(candidate_norm, other_norm, ratio_cache)
            if score >= support_threshold:
                support_sum += other_weight * score

        consensus_support = safe_ratio(support_sum, denom) if denom > 0 else 0.0
        local_weight = (
            0.60 * float(candidate.get("similarity", 0.0))
            + 0.20 * float(candidate.get("row_score", 0.0))
            + 0.20 * float(consensus_support)
        )
        final_weight = float(candidate.get("global_weight", 0.0)) * local_weight

        candidate["consensus_support"] = float(consensus_support)
        candidate["local_weight"] = float(local_weight)
        candidate["final_weight"] = float(final_weight)

    return sorted(
        candidates,
        key=lambda item: (
            item.get("final_weight", 0.0),
            item.get("local_weight", 0.0),
            item.get("similarity", 0.0),
        ),
        reverse=True,
    )


def tab8_global_align_pair(text_a, text_b, match_score=2, mismatch_score=-1, gap_score=-1):
    text_a = str(text_a or "")
    text_b = str(text_b or "")

    n = len(text_a)
    m = len(text_b)

    if n == 0:
        return ("-" * m, text_b)
    if m == 0:
        return (text_a, "-" * n)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    backtrack = [[0] * (m + 1) for _ in range(n + 1)]  # 0 diag, 1 up, 2 left

    for i in range(1, n + 1):
        dp[i][0] = i * gap_score
        backtrack[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j * gap_score
        backtrack[0][j] = 2

    for i in range(1, n + 1):
        char_a = text_a[i - 1]
        for j in range(1, m + 1):
            char_b = text_b[j - 1]
            diag = dp[i - 1][j - 1] + (match_score if char_a == char_b else mismatch_score)
            up = dp[i - 1][j] + gap_score
            left = dp[i][j - 1] + gap_score

            best = diag
            direction = 0
            if up > best:
                best = up
                direction = 1
            if left > best:
                best = left
                direction = 2

            dp[i][j] = best
            backtrack[i][j] = direction

    aligned_a = []
    aligned_b = []
    i, j = n, m

    while i > 0 or j > 0:
        if i > 0 and j > 0 and backtrack[i][j] == 0:
            aligned_a.append(text_a[i - 1])
            aligned_b.append(text_b[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or backtrack[i][j] == 1):
            aligned_a.append(text_a[i - 1])
            aligned_b.append("-")
            i -= 1
        else:
            aligned_a.append("-")
            aligned_b.append(text_b[j - 1])
            j -= 1

    return "".join(reversed(aligned_a)), "".join(reversed(aligned_b))


def tab8_align_candidates_to_pivot(candidates):
    if not candidates:
        return [], {}, ""

    pivot_candidate = max(
        candidates,
        key=lambda item: (item.get("final_weight", 0.0), item.get("similarity", 0.0), len(item.get("text_raw", ""))),
    )
    pivot_text = str(pivot_candidate.get("text_raw", "") or "")
    if not pivot_text:
        non_empty = [item for item in candidates if item.get("text_raw", "")]
        if non_empty:
            pivot_text = max(non_empty, key=lambda item: len(item.get("text_raw", ""))).get("text_raw", "")

    pivot_text = str(pivot_text or "")
    pivot_len = len(pivot_text)
    boundary_max_insertions = [0] * (pivot_len + 1)
    candidate_maps = {}

    for candidate in candidates:
        ocr_name = candidate.get("ocr_name")
        cand_text = str(candidate.get("text_raw", "") or "")
        aligned_pivot, aligned_candidate = tab8_global_align_pair(pivot_text, cand_text)

        insertion_counts = [0] * (pivot_len + 1)
        char_map = {}
        pivot_idx = 0
        boundary = 0

        for p_char, c_char in zip(aligned_pivot, aligned_candidate):
            if p_char == "-":
                if c_char != "-":
                    ins_rank = insertion_counts[boundary]
                    char_map[("i", boundary, ins_rank)] = c_char
                    insertion_counts[boundary] += 1
            else:
                char_map[("p", pivot_idx)] = c_char if c_char else "-"
                pivot_idx += 1
                boundary = pivot_idx

        for boundary_idx, count in enumerate(insertion_counts):
            if count > boundary_max_insertions[boundary_idx]:
                boundary_max_insertions[boundary_idx] = count

        candidate_maps[ocr_name] = char_map

    columns = []
    for boundary in range(pivot_len + 1):
        for ins_rank in range(boundary_max_insertions[boundary]):
            columns.append(("i", boundary, ins_rank))
        if boundary < pivot_len:
            columns.append(("p", boundary))

    return columns, candidate_maps, pivot_text


def tab8_get_confusion_group(char_value):
    for idx, group in enumerate(TAB8_CHAR_CONFUSION_GROUPS):
        if char_value in group:
            return idx
    return None


def tab8_pick_char_by_weight(vote_items, source_chars):
    if not vote_items:
        return ""

    top_weight = vote_items[0][1]
    top_chars = [char for char, weight in vote_items if abs(weight - top_weight) <= 1e-9]
    if len(top_chars) == 1:
        return top_chars[0]

    amazon_char = source_chars.get("amazon")
    if amazon_char in top_chars and amazon_char != "-":
        return amazon_char

    # If all tied chars are in one confusion group, prefer the one supported by more OCRs.
    group_ids = {tab8_get_confusion_group(char) for char in top_chars}
    if len(group_ids) == 1:
        support_counts = Counter(
            char for char in source_chars.values()
            if char in top_chars
        )
        vote_lookup = dict(vote_items)
        best_char = top_chars[0]
        best_key = (
            support_counts.get(best_char, 0),
            vote_lookup.get(best_char, 0.0),
            1 if best_char.isalpha() else 0,
        )
        for char in top_chars[1:]:
            key = (
                support_counts.get(char, 0),
                vote_lookup.get(char, 0.0),
                1 if char.isalpha() else 0,
            )
            if key > best_key:
                best_char = char
                best_key = key
        return best_char

    return top_chars[0]


def tab8_weighted_character_vote(candidates, columns, candidate_maps):
    if not candidates:
        return "", [], 0.0

    refined_chars = []
    char_details = []

    for col_idx, col_key in enumerate(columns):
        votes = {}
        source_chars = {}
        non_gap_weight = 0.0
        total_weight = 0.0

        for candidate in candidates:
            ocr_name = candidate.get("ocr_name")
            candidate_weight = float(candidate.get("final_weight", 0.0))
            if candidate_weight <= 0:
                continue

            char_value = candidate_maps.get(ocr_name, {}).get(col_key, "-")
            source_chars[ocr_name] = char_value
            total_weight += candidate_weight

            if char_value != "-":
                non_gap_weight += candidate_weight
                votes[char_value] = votes.get(char_value, 0.0) + candidate_weight

        if not votes:
            continue

        vote_items = sorted(votes.items(), key=lambda item: item[1], reverse=True)
        chosen_char = tab8_pick_char_by_weight(vote_items, source_chars)
        chosen_weight = float(votes.get(chosen_char, 0.0))
        char_confidence = safe_ratio(chosen_weight, non_gap_weight)

        refined_chars.append(chosen_char)
        top_alt_char = vote_items[1][0] if len(vote_items) > 1 else ""
        top_alt_weight = float(vote_items[1][1]) if len(vote_items) > 1 else 0.0

        vote_debug = " | ".join(
            f"{char}:{weight:.3f}" for char, weight in vote_items[:4]
        )
        char_details.append({
            "alignment_col": int(col_idx),
            "alignment_key": str(col_key),
            "column_type": "insertion" if col_key[0] == "i" else "pivot",
            "chosen_char": chosen_char,
            "char_confidence": float(char_confidence),
            "chosen_char_weight": chosen_weight,
            "non_gap_weight": float(non_gap_weight),
            "total_weight": float(total_weight),
            "top_alt_char": top_alt_char,
            "top_alt_weight": top_alt_weight,
            "amazon_char": source_chars.get("amazon", "-"),
            "vote_debug": vote_debug,
        })

    refined_text = "".join(refined_chars).strip()
    if char_details:
        line_confidence = float(np.mean([row["char_confidence"] for row in char_details]))
    else:
        line_confidence = 0.0

    return refined_text, char_details, line_confidence


def tab8_refine_enriched_line(
    enriched_row,
    line_index,
    global_weights,
    min_similarity=0.70,
    row_decay=6.0,
    support_threshold=0.88,
    low_conf_threshold=0.62,
):
    page_value = safe_int(enriched_row.get("page"))
    column_value = safe_int(enriched_row.get("column"))
    if page_value is None or column_value is None:
        return None, [], []

    page_value = int(page_value)
    column_value = int(column_value)
    source_type = str(enriched_row.get("source_type", "")).strip()
    line_text = str(enriched_row.get("line_text", "")).strip()
    line_norm = normalize_tab5_compare_text(line_text)

    anchor_row = tab8_estimate_anchor_row(enriched_row, line_index)
    key = (page_value, column_value)

    candidates = []
    for ocr_name in TAB8_OCR_ORDER:
        pool = line_index.get(ocr_name, {}).get(key, [])
        candidate = tab8_pick_best_candidate(
            ocr_name=ocr_name,
            pool=pool,
            target_norm=line_norm,
            anchor_row=anchor_row,
            min_similarity=min_similarity,
            row_decay=row_decay,
        )
        if candidate is not None:
            candidates.append(candidate)

    candidates = tab8_finalize_candidate_weights(
        candidates,
        global_weights=global_weights,
        support_threshold=support_threshold,
    )

    if not candidates:
        fallback_text = line_text
        line_result = {
            "page": page_value,
            "column": column_value,
            "source_type": source_type,
            "line_text": line_text,
            "line_norm": line_norm,
            "refined_text": "",
            "final_text": fallback_text,
            "final_norm": normalize_tab5_compare_text(fallback_text),
            "line_confidence": 0.0,
            "char_count": int(len(fallback_text)),
            "candidate_count": 0,
            "anchor_row": anchor_row,
            "is_low_confidence": 1,
            "final_strategy": "no_candidates_fallback_original",
            "from_amazon": int(safe_int(enriched_row.get("from_amazon")) or 0),
            "from_consensus_fp": int(safe_int(enriched_row.get("from_consensus_fp")) or 0),
            "from_mineru_fp": int(safe_int(enriched_row.get("from_mineru_fp")) or 0),
            "fp_overlap_similarity": safe_float(enriched_row.get("fp_overlap_similarity"), default=np.nan),
            "best_candidate_ocr": "",
            "best_candidate_text": "",
            "best_candidate_weight": 0.0,
            "best_candidate_similarity": 0.0,
            "best_candidate_global_weight": 0.0,
            "best_candidate_local_weight": 0.0,
            "amazon_candidate_text": "",
        }
        return line_result, [], []

    columns, candidate_maps, _pivot_text = tab8_align_candidates_to_pivot(candidates)
    refined_text, char_details, line_confidence = tab8_weighted_character_vote(
        candidates,
        columns,
        candidate_maps,
    )

    best_candidate = candidates[0]
    amazon_candidate = next((cand for cand in candidates if cand.get("ocr_name") == "amazon"), None)

    from_amazon = int(safe_int(enriched_row.get("from_amazon")) or 0)
    low_conf_threshold = max(0.0, min(1.0, float(low_conf_threshold)))
    is_low_confidence = int((line_confidence < low_conf_threshold) or (not refined_text))

    if is_low_confidence:
        if from_amazon and amazon_candidate and amazon_candidate.get("text_raw"):
            final_text = str(amazon_candidate.get("text_raw", "")).strip()
            final_strategy = "fallback_amazon_low_conf"
        else:
            final_text = str(best_candidate.get("text_raw", "")).strip() or line_text
            final_strategy = "fallback_best_ocr_low_conf"
    else:
        final_text = refined_text
        final_strategy = "weighted_char_vote"

    final_norm = normalize_tab5_compare_text(final_text)
    line_result = {
        "page": page_value,
        "column": column_value,
        "source_type": source_type,
        "line_text": line_text,
        "line_norm": line_norm,
        "refined_text": refined_text,
        "final_text": final_text,
        "final_norm": final_norm,
        "line_confidence": float(line_confidence),
        "char_count": int(len(final_text)),
        "candidate_count": int(len(candidates)),
        "anchor_row": None if anchor_row is None else float(anchor_row),
        "is_low_confidence": int(is_low_confidence),
        "final_strategy": final_strategy,
        "from_amazon": from_amazon,
        "from_consensus_fp": int(safe_int(enriched_row.get("from_consensus_fp")) or 0),
        "from_mineru_fp": int(safe_int(enriched_row.get("from_mineru_fp")) or 0),
        "fp_overlap_similarity": safe_float(enriched_row.get("fp_overlap_similarity"), default=np.nan),
        "best_candidate_ocr": str(best_candidate.get("ocr_name", "")),
        "best_candidate_text": str(best_candidate.get("text_raw", "")),
        "best_candidate_weight": float(best_candidate.get("final_weight", 0.0)),
        "best_candidate_similarity": float(best_candidate.get("similarity", 0.0)),
        "best_candidate_global_weight": float(best_candidate.get("global_weight", 0.0)),
        "best_candidate_local_weight": float(best_candidate.get("local_weight", 0.0)),
        "amazon_candidate_text": str(amazon_candidate.get("text_raw", "")) if amazon_candidate else "",
    }

    candidate_rows = []
    for rank, candidate in enumerate(candidates, start=1):
        candidate_rows.append({
            "page": page_value,
            "column": column_value,
            "source_type": source_type,
            "line_text": line_text,
            "ocr_name": candidate.get("ocr_name", ""),
            "ocr_label": get_tab5_ocr_display_name(candidate.get("ocr_name", "")),
            "candidate_rank": int(rank),
            "candidate_text": candidate.get("text_raw", ""),
            "candidate_norm": candidate.get("text_norm", ""),
            "candidate_row": candidate.get("row", np.nan),
            "similarity": float(candidate.get("similarity", 0.0)),
            "row_distance": candidate.get("row_distance"),
            "row_score": float(candidate.get("row_score", 0.0)),
            "consensus_support": float(candidate.get("consensus_support", 0.0)),
            "global_weight": float(candidate.get("global_weight", 0.0)),
            "local_weight": float(candidate.get("local_weight", 0.0)),
            "final_weight": float(candidate.get("final_weight", 0.0)),
            "is_best_candidate": int(rank == 1),
            "is_low_confidence_line": int(is_low_confidence),
        })

    char_rows = []
    for detail in char_details:
        char_rows.append({
            "page": page_value,
            "column": column_value,
            "line_text": line_text,
            "refined_text": refined_text,
            "final_text": final_text,
            "line_confidence": float(line_confidence),
            "is_low_confidence_line": int(is_low_confidence),
            "final_strategy": final_strategy,
            **detail,
        })

    return line_result, candidate_rows, char_rows


def build_tab8_character_refinement_dataset(
    entry_filter,
    selection_mode,
    distance_threshold,
    position_method,
    matching_mode,
    fuzzy_threshold,
    fp_equality_threshold,
    min_similarity=0.70,
    row_decay=6.0,
    support_threshold=0.88,
    low_conf_threshold=0.62,
    max_lines=0,
):
    entry_filter = normalize_tab5_entry_filter(entry_filter)
    selection_mode = str(selection_mode or "dynamic").strip().lower()
    if selection_mode not in {"dynamic", "fixed5"}:
        selection_mode = "dynamic"

    position_method = str(position_method or "median").strip().lower()
    if position_method not in {"median", "mean"}:
        position_method = "median"

    matching_mode = str(matching_mode or "fuzzy").strip().lower()
    if matching_mode not in {"exact", "fuzzy"}:
        matching_mode = "fuzzy"

    distance_threshold = safe_float(distance_threshold, default=5.0)
    fuzzy_threshold = max(0.0, min(1.0, float(fuzzy_threshold if fuzzy_threshold is not None else 0.90)))
    fp_equality_threshold = max(0.0, min(1.0, float(fp_equality_threshold if fp_equality_threshold is not None else 0.90)))
    min_similarity = max(0.0, min(1.0, float(min_similarity if min_similarity is not None else 0.70)))
    support_threshold = max(0.0, min(1.0, float(support_threshold if support_threshold is not None else 0.88)))
    low_conf_threshold = max(0.0, min(1.0, float(low_conf_threshold if low_conf_threshold is not None else 0.62)))
    row_decay = max(0.5, float(row_decay if row_decay is not None else 6.0))
    max_lines = int(safe_int(max_lines) or 0)

    cache_key = (
        entry_filter,
        selection_mode,
        round(distance_threshold, 4),
        position_method,
        matching_mode,
        round(fuzzy_threshold, 4),
        round(fp_equality_threshold, 4),
        round(min_similarity, 4),
        round(row_decay, 4),
        round(support_threshold, 4),
        round(low_conf_threshold, 4),
        max_lines,
    )
    with tab8_cache_lock:
        cached = tab8_cache.get(cache_key)
    if cached is not None:
        result = dict(cached)
        result["cache_status"] = "hit"
        return result

    tab7_result = build_tab7_union_datasets(
        entry_filter=entry_filter,
        selection_mode=selection_mode,
        distance_threshold=distance_threshold,
        position_method=position_method,
        matching_mode=matching_mode,
        fuzzy_threshold=fuzzy_threshold,
        fp_equality_threshold=fp_equality_threshold,
    )
    enriched_df = tab7_result.get("enriched_df", pd.DataFrame()).copy()
    if enriched_df.empty:
        empty_result = {
            "summary": {
                "entry_filter": entry_filter,
                "selection_mode": selection_mode,
                "distance_threshold": float(distance_threshold),
                "position_method": position_method,
                "matching_mode": matching_mode,
                "fuzzy_threshold": float(fuzzy_threshold),
                "fp_equality_threshold": float(fp_equality_threshold),
                "min_similarity": float(min_similarity),
                "row_decay": float(row_decay),
                "support_threshold": float(support_threshold),
                "low_conf_threshold": float(low_conf_threshold),
                "max_lines": int(max_lines),
                "input_enriched_lines": 0,
                "processed_lines": 0,
                "low_confidence_lines": 0,
                "low_confidence_pct": 0.0,
                "avg_line_confidence": 0.0,
                "fallback_amazon_count": 0,
                "fallback_best_ocr_count": 0,
            },
            "refined_df": pd.DataFrame(),
            "candidate_df": pd.DataFrame(),
            "char_df": pd.DataFrame(),
            "global_metrics_df": pd.DataFrame(),
            "refined_path": "",
            "candidate_path": "",
            "char_path": "",
            "global_metrics_path": "",
            "tab7_source_path": tab7_result.get("enriched_path", ""),
            "cache_status": "miss",
        }
        with tab8_cache_lock:
            tab8_cache[cache_key] = dict(empty_result)
        return empty_result

    enriched_df = enriched_df.sort_values(
        by=["page", "column", "line_text"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    input_count = int(len(enriched_df))

    if max_lines > 0:
        enriched_df = enriched_df.head(max_lines).copy()

    global_weight_payload = tab8_compute_global_ocr_weights(
        entry_filter=entry_filter,
        matching_mode=matching_mode,
        fuzzy_threshold=fuzzy_threshold,
    )
    global_weights = global_weight_payload.get("weights", {})
    global_metrics_df = global_weight_payload.get("metrics_df", pd.DataFrame()).copy()

    line_index = tab8_build_ocr_line_index(entry_filter)

    refined_rows = []
    candidate_rows = []
    char_rows = []

    for _, enriched_row in enriched_df.iterrows():
        line_result, line_candidates, line_chars = tab8_refine_enriched_line(
            enriched_row=enriched_row,
            line_index=line_index,
            global_weights=global_weights,
            min_similarity=min_similarity,
            row_decay=row_decay,
            support_threshold=support_threshold,
            low_conf_threshold=low_conf_threshold,
        )
        if line_result is None:
            continue
        refined_rows.append(line_result)
        candidate_rows.extend(line_candidates)
        char_rows.extend(line_chars)

    refined_df = pd.DataFrame(refined_rows)
    candidate_df = pd.DataFrame(candidate_rows)
    char_df = pd.DataFrame(char_rows)

    if not refined_df.empty:
        refined_df = refined_df.sort_values(
            by=["page", "column", "line_text"],
            ascending=[True, True, True],
        ).reset_index(drop=True)
    if not candidate_df.empty:
        candidate_df = candidate_df.sort_values(
            by=["page", "column", "line_text", "candidate_rank"],
            ascending=[True, True, True, True],
        ).reset_index(drop=True)
    if not char_df.empty:
        char_df = char_df.sort_values(
            by=["page", "column", "line_text", "alignment_col"],
            ascending=[True, True, True, True],
        ).reset_index(drop=True)

    processed_lines = int(len(refined_df))
    low_confidence_lines = int(refined_df["is_low_confidence"].sum()) if not refined_df.empty else 0
    avg_line_confidence = float(refined_df["line_confidence"].mean()) if not refined_df.empty else 0.0
    fallback_amazon_count = int((refined_df["final_strategy"] == "fallback_amazon_low_conf").sum()) if not refined_df.empty else 0
    fallback_best_ocr_count = int((refined_df["final_strategy"] == "fallback_best_ocr_low_conf").sum()) if not refined_df.empty else 0

    summary = {
        "entry_filter": entry_filter,
        "selection_mode": selection_mode,
        "distance_threshold": float(distance_threshold),
        "position_method": position_method,
        "matching_mode": matching_mode,
        "fuzzy_threshold": float(fuzzy_threshold),
        "fp_equality_threshold": float(fp_equality_threshold),
        "min_similarity": float(min_similarity),
        "row_decay": float(row_decay),
        "support_threshold": float(support_threshold),
        "low_conf_threshold": float(low_conf_threshold),
        "max_lines": int(max_lines),
        "input_enriched_lines": int(input_count),
        "processed_lines": int(processed_lines),
        "low_confidence_lines": int(low_confidence_lines),
        "low_confidence_pct": round(100.0 * safe_ratio(low_confidence_lines, processed_lines), 2),
        "avg_line_confidence": float(avg_line_confidence),
        "fallback_amazon_count": int(fallback_amazon_count),
        "fallback_best_ocr_count": int(fallback_best_ocr_count),
        "tab7_lines_used": int(len(enriched_df)),
    }

    TAB8_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    distance_tag = str(int(round(distance_threshold)))
    fuzzy_tag = f"{int(round(fuzzy_threshold * 100)):02d}"
    eq_tag = f"{int(round(fp_equality_threshold * 100)):02d}"
    conf_tag = f"{int(round(low_conf_threshold * 100)):02d}"
    base_name = (
        f"tab8_char_refine_{entry_filter}_{selection_mode}_dist{distance_tag}_{position_method}_"
        f"{matching_mode}_fp{fuzzy_tag}_eq{eq_tag}_lc{conf_tag}_{stamp}"
    )

    refined_path = TAB8_OUTPUT_DIR / f"{base_name}_refined.csv"
    candidate_path = TAB8_OUTPUT_DIR / f"{base_name}_candidates.csv"
    char_path = TAB8_OUTPUT_DIR / f"{base_name}_char_confidence.csv"
    global_metrics_path = TAB8_OUTPUT_DIR / f"{base_name}_global_weights.csv"

    refined_df.to_csv(refined_path, index=False)
    candidate_df.to_csv(candidate_path, index=False)
    char_df.to_csv(char_path, index=False)
    global_metrics_df.to_csv(global_metrics_path, index=False)

    result_payload = {
        "summary": summary,
        "refined_df": refined_df,
        "candidate_df": candidate_df,
        "char_df": char_df,
        "global_metrics_df": global_metrics_df,
        "refined_path": str(refined_path),
        "candidate_path": str(candidate_path),
        "char_path": str(char_path),
        "global_metrics_path": str(global_metrics_path),
        "tab7_source_path": tab7_result.get("enriched_path", ""),
    }
    with tab8_cache_lock:
        tab8_cache[cache_key] = result_payload

    result = dict(result_payload)
    result["cache_status"] = "miss"
    return result


def evaluate_consensus_vs_amazon_for_page(
    page_num,
    page_data,
    threshold,
    position_method,
    consensus_target,
    consensus_mode,
    matching_mode,
    fuzzy_threshold,
):
    """
    Worker function:
    - reconstruct consensus lines for one page
    - select lines by fixed consensus=5 OR dynamic threshold
    - compare selected lines against Amazon lines per column

    Note:
    Uses Approach B (Closest Partner, single-stage graph build)
    to reduce over-merging before evaluation.
    """
    G = build_graph_closest_partner(page_data, threshold)
    merged_lines = merge_lines(G, position_method)
    amazon_page = page_data.get('amazon', pd.DataFrame())

    # Dynamic threshold (same logic as Tab 4)
    ocrs_present, absent_ocrs = detect_absent_ocrs(G)
    corrupted_ocrs, _ocr_stats = detect_corrupted_ocrs(merged_lines)
    dynamic_threshold, available_ocrs, reasoning = calculate_dynamic_threshold(ocrs_present, corrupted_ocrs)
    absent_str = ", ".join(sorted(absent_ocrs)) if absent_ocrs else "None"
    corrupted_str = ", ".join(sorted(corrupted_ocrs)) if corrupted_ocrs else "None"

    if consensus_mode == "dynamic":
        selected_lines = [line for line in merged_lines if line.get("consensus", 0) > dynamic_threshold]
        selection_rule = f"consensus > {dynamic_threshold:.2f}"
    else:
        selected_lines = [line for line in merged_lines if line.get("consensus") == consensus_target]
        selection_rule = f"consensus == {consensus_target}"

    pred_by_column = {}
    for line in selected_lines:
        col = safe_int(line.get('col'))
        norm_text = (
            ""
            if line.get('text') is None or (isinstance(line.get('text'), float) and np.isnan(line.get('text')))
            else re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(line.get('text')).lower().strip())).strip()
        )
        if col is None or not norm_text:
            continue
        pred_by_column.setdefault(col, []).append(norm_text)

    gt_by_column = {}
    if not amazon_page.empty:
        for _, row in amazon_page.iterrows():
            col = safe_int(row.get('column'))
            norm_text = (
                ""
                if row.get('line') is None or (isinstance(row.get('line'), float) and np.isnan(row.get('line')))
                else re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(row.get('line')).lower().strip())).strip()
            )
            if col is None or not norm_text:
                continue
            gt_by_column.setdefault(col, []).append(norm_text)

    columns = sorted(set(pred_by_column.keys()) | set(gt_by_column.keys()))
    if not columns:
        return []

    page_records = []
    for column in columns:
        pred_lines = pred_by_column.get(column, [])
        gt_lines = gt_by_column.get(column, [])
        tp, fp, fn, extra_pred_samples, missed_gt_samples = match_pred_gt_lines(
            pred_lines, gt_lines, matching_mode, fuzzy_threshold
        )
        pred_total = len(pred_lines)
        gt_total = len(gt_lines)

        precision = safe_ratio(tp, tp + fp)
        recall = safe_ratio(tp, tp + fn)
        f1 = safe_ratio(2 * precision * recall, precision + recall)

        page_records.append({
            "page": int(page_num),
            "column": int(column),
            "amazon_lines": int(gt_total),
            "predicted_lines": int(pred_total),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "selection_mode": consensus_mode,
            "selection_rule": selection_rule,
            "dynamic_threshold": float(dynamic_threshold),
            "available_ocrs": int(available_ocrs),
            "absent_ocrs": absent_str,
            "corrupted_ocrs": corrupted_str,
            "threshold_reasoning": reasoning,
            "matching_mode": matching_mode,
            "fuzzy_threshold": float(fuzzy_threshold) if matching_mode == "fuzzy" else None,
            "extra_prediction_sample": " | ".join(extra_pred_samples),
            "missing_from_prediction_sample": " | ".join(missed_gt_samples),
        })

    return page_records


def evaluate_direct_ocr_vs_amazon_for_page(
    page_num,
    page_data,
    ocr_name,
    matching_mode,
    fuzzy_threshold,
):
    """Compare one OCR dataset directly to Amazon lines for one page."""
    ocr_key = str(ocr_name or "").strip().lower()
    pred_page = page_data.get(ocr_key, pd.DataFrame())
    amazon_page = page_data.get(TAB5_AMAZON_OCR_KEY, pd.DataFrame())

    if pred_page.empty or amazon_page.empty:
        return []

    pred_by_column = {}
    for _, row in pred_page.iterrows():
        col = safe_int(row.get("column"))
        norm_text = (
            ""
            if row.get("line") is None or (isinstance(row.get("line"), float) and np.isnan(row.get("line")))
            else re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(row.get("line")).lower().strip())).strip()
        )
        if col is None or not norm_text:
            continue
        pred_by_column.setdefault(col, []).append(norm_text)

    gt_by_column = {}
    for _, row in amazon_page.iterrows():
        col = safe_int(row.get("column"))
        norm_text = (
            ""
            if row.get("line") is None or (isinstance(row.get("line"), float) and np.isnan(row.get("line")))
            else re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(row.get("line")).lower().strip())).strip()
        )
        if col is None or not norm_text:
            continue
        gt_by_column.setdefault(col, []).append(norm_text)

    columns = sorted(set(pred_by_column.keys()) | set(gt_by_column.keys()))
    if not columns:
        return []

    page_records = []
    for column in columns:
        pred_lines = pred_by_column.get(column, [])
        gt_lines = gt_by_column.get(column, [])
        tp, fp, fn, extra_pred_samples, missed_gt_samples = match_pred_gt_lines(
            pred_lines,
            gt_lines,
            matching_mode,
            fuzzy_threshold,
        )

        precision = safe_ratio(tp, tp + fp)
        recall = safe_ratio(tp, tp + fn)
        f1 = safe_ratio(2 * precision * recall, precision + recall)

        page_records.append({
            "page": int(page_num),
            "column": int(column),
            "ocr_name": ocr_key,
            "amazon_lines": int(len(gt_lines)),
            "predicted_lines": int(len(pred_lines)),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "selection_mode": "ocr_direct",
            "selection_rule": f"dataset == {ocr_key}",
            "dynamic_threshold": None,
            "available_ocrs": 1,
            "absent_ocrs": "n/a",
            "corrupted_ocrs": "n/a",
            "threshold_reasoning": "Direct OCR-to-Amazon comparison",
            "matching_mode": matching_mode,
            "fuzzy_threshold": float(fuzzy_threshold) if matching_mode == "fuzzy" else None,
            "extra_prediction_sample": " | ".join(extra_pred_samples),
            "missing_from_prediction_sample": " | ".join(missed_gt_samples),
        })

    return page_records


def evaluate_consensus_league_vs_amazon_for_page(
    page_num,
    page_data,
    matching_mode,
    fuzzy_threshold,
):
    """
    Consensus baseline for league comparison in direct OCR mode.
    Uses the same consensus settings as the default Tab 5 run:
    dynamic threshold, distance=5, position=median.
    """
    page_records = evaluate_consensus_vs_amazon_for_page(
        page_num=page_num,
        page_data=page_data,
        threshold=5,
        position_method="median",
        consensus_target=5,
        consensus_mode="dynamic",
        matching_mode=matching_mode,
        fuzzy_threshold=fuzzy_threshold,
    )
    for record in page_records:
        record["ocr_name"] = TAB5_CONSENSUS_LEAGUE_KEY
    return page_records


def build_page_data_for_worker(page_num, entry_filter="all"):
    """Extract per-page data once in main process to minimize worker payload."""
    page_data = {}
    for ocr_name, df in dataframes_num_char_excluded.items():
        page_df = df[df['page'] == page_num].copy()
        page_data[ocr_name] = filter_tab5_entries(page_df, entry_filter)
    return page_data


def initialize_tab5_job(job_id, total_pages, unit_label="pages"):
    with tab5_jobs_lock:
        tab5_jobs[job_id] = {
            "status": "running",
            "progress": 0,
            "total": total_pages,
            "unit_label": str(unit_label or "pages"),
            "message": "Queued",
            "result": None,
            "error": None,
        }


def update_tab5_job(job_id, progress, message):
    with tab5_jobs_lock:
        job = tab5_jobs.get(job_id)
        if not job:
            return
        job["progress"] = progress
        job["message"] = message


def finish_tab5_job(job_id, result=None, error_message=None, success_message=None):
    with tab5_jobs_lock:
        job = tab5_jobs.get(job_id)
        if not job:
            return
        if error_message:
            job["status"] = "error"
            job["error"] = error_message
            job["message"] = "Failed"
        else:
            job["status"] = "done"
            job["result"] = result
            job["progress"] = job.get("total", job.get("progress", 0))
            job["message"] = success_message or "Completed"


def run_tab5_direct_ocr_vs_amazon_job(
    job_id,
    matching_mode,
    fuzzy_threshold,
    entry_filter,
    selected_ocrs,
):
    """Run direct OCR-to-Amazon evaluation over selected OCR datasets."""
    entry_filter = normalize_tab5_entry_filter(entry_filter)
    entry_filter_label = get_tab5_entry_filter_label(entry_filter)
    selected_ocrs = normalize_tab5_direct_ocrs(selected_ocrs)
    selected_ocr_labels = [get_tab5_ocr_display_name(ocr_name) for ocr_name in selected_ocrs]
    bug_summary = get_tab5_bug_summary(entry_filter)

    page_map, page_stats, amazon_pages = get_tab5_ocr_vs_amazon_page_map(selected_ocrs, entry_filter)
    direct_task_pairs = [
        (ocr_name, page_num)
        for ocr_name in selected_ocrs
        for page_num in page_map.get(ocr_name, [])
    ]
    consensus_pages = sorted({page_num for _, page_num in direct_task_pairs})
    page_map[TAB5_CONSENSUS_LEAGUE_KEY] = consensus_pages
    page_stats[TAB5_CONSENSUS_LEAGUE_KEY] = {
        "pages_with_ocr": int(len(consensus_pages)),
        "pages_with_amazon": int(len(amazon_pages)),
        "comparable_pages": int(len(consensus_pages)),
        "excluded_missing_ocr_pages": 0,
    }
    all_methods = selected_ocrs + [TAB5_CONSENSUS_LEAGUE_KEY]
    total_tasks = len(direct_task_pairs) + len(consensus_pages)

    if total_tasks == 0:
        params = {
            "evaluation_mode": "ocr_direct",
            "distance_threshold": "not-used",
            "position_method": "not-used",
            "consensus_target": None,
            "consensus_mode": "ocr_direct",
            "matching_mode": matching_mode,
            "fuzzy_threshold": fuzzy_threshold,
            "entry_filter": entry_filter,
            "entry_filter_label": entry_filter_label,
            "bug_summary": bug_summary,
            "merge_strategy": "direct_ocr_vs_amazon",
            "selected_ocrs": selected_ocrs,
            "selected_ocr_labels": selected_ocr_labels,
            "league_methods": all_methods,
            "league_method_labels": [get_tab5_ocr_display_name(m) for m in all_methods],
            "consensus_league_enabled": True,
            "consensus_league_settings": {
                "selection_mode": "dynamic",
                "distance_threshold": 5,
                "position_method": "median",
            },
            "ocr_page_stats": page_stats,
            "amazon_pages_considered": int(len(amazon_pages)),
        }
        discrepancy_info = save_tab5_discrepancies(pd.DataFrame(), params)
        params["discrepancy_summary_path"] = discrepancy_info["summary_path"]
        params["discrepancy_detail_path"] = discrepancy_info["detail_path"]
        params["discrepancy_summary_rows"] = discrepancy_info["summary_rows"]
        params["discrepancy_detail_rows"] = discrepancy_info["detail_rows"]
        params["discrepancy_file_path"] = discrepancy_info["summary_path"]
        params["discrepancy_rows_saved"] = discrepancy_info["summary_rows"]

        finish_tab5_job(
            job_id,
            result={
                "comparison_records": [],
                "page_records": [],
                "ocr_summary_records": [],
                "overall": {
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "total_pages": 0,
                    "workers": 0,
                    "total_tasks": 0,
                    "macro_precision": 0.0,
                    "macro_recall": 0.0,
                    "macro_f1": 0.0,
                    "avg_tp_per_page": 0.0,
                    "avg_fp_per_page": 0.0,
                    "avg_fn_per_page": 0.0,
                    "amazon_pages": int(len(amazon_pages)),
                },
                "params": params,
            },
            success_message=(
                f"Completed. Discrepancies saved: {discrepancy_info['summary_path']} "
                f"(summary) and {discrepancy_info['detail_path']} (detail)"
            ),
        )
        return

    cpu_workers = os.cpu_count() or 1
    if matching_mode == "fuzzy":
        max_workers = min(40, cpu_workers, total_tasks)
    else:
        max_workers = min(90, cpu_workers, total_tasks)
    comparison_records = []
    completed = 0

    update_tab5_job(
        job_id,
        0,
        (
            f"Running direct OCR + consensus league mode with {max_workers} workers "
            f"({matching_mode}, {entry_filter_label})"
        ),
    )

    executor = ProcessPoolExecutor(max_workers=max_workers)
    future_to_task = {}
    try:
        for ocr_name, page_num in direct_task_pairs:
            page_data = build_page_data_for_worker(page_num, entry_filter)
            future = executor.submit(
                evaluate_direct_ocr_vs_amazon_for_page,
                page_num,
                page_data,
                ocr_name,
                matching_mode,
                fuzzy_threshold,
            )
            future_to_task[future] = (ocr_name, int(page_num))

        for page_num in consensus_pages:
            page_data = build_page_data_for_worker(page_num, entry_filter)
            future = executor.submit(
                evaluate_consensus_league_vs_amazon_for_page,
                page_num,
                page_data,
                matching_mode,
                fuzzy_threshold,
            )
            future_to_task[future] = (TAB5_CONSENSUS_LEAGUE_KEY, int(page_num))

        for future in as_completed(future_to_task):
            method_name, page_num = future_to_task[future]
            page_records = future.result()
            comparison_records.extend(page_records)
            completed += 1
            update_tab5_job(
                job_id,
                completed,
                (
                    f"Processed {get_tab5_ocr_display_name(method_name)} page {page_num} "
                    f"({completed}/{total_tasks})"
                ),
            )
    finally:
        executor.shutdown(wait=False, cancel_futures=False)

    update_tab5_job(
        job_id,
        completed,
        f"Finalizing direct OCR metrics... ({completed}/{total_tasks})",
    )

    comparison_df = pd.DataFrame(comparison_records)
    if comparison_df.empty:
        page_df = pd.DataFrame(columns=["ocr_name", "page", "tp", "fp", "fn", "precision", "recall", "f1"])
        total_tp = total_fp = total_fn = 0
    else:
        page_df = (
            comparison_df.groupby(["ocr_name", "page"], as_index=False)[["tp", "fp", "fn"]]
            .sum()
            .sort_values(["ocr_name", "page"])
        )
        page_df["precision"] = page_df.apply(
            lambda r: safe_ratio(r["tp"], r["tp"] + r["fp"]), axis=1
        )
        page_df["recall"] = page_df.apply(
            lambda r: safe_ratio(r["tp"], r["tp"] + r["fn"]), axis=1
        )
        page_df["f1"] = page_df.apply(
            lambda r: safe_ratio(2 * r["precision"] * r["recall"], r["precision"] + r["recall"]), axis=1
        )
        total_tp = int(comparison_df["tp"].sum())
        total_fp = int(comparison_df["fp"].sum())
        total_fn = int(comparison_df["fn"].sum())

    overall_precision = safe_ratio(total_tp, total_tp + total_fp)
    overall_recall = safe_ratio(total_tp, total_tp + total_fn)
    overall_f1 = safe_ratio(2 * overall_precision * overall_recall, overall_precision + overall_recall)

    ocr_summary_records = []
    for ocr_name in all_methods:
        if comparison_df.empty:
            ocr_df = pd.DataFrame()
            ocr_tp = ocr_fp = ocr_fn = 0
        else:
            ocr_df = comparison_df[comparison_df["ocr_name"] == ocr_name]
            ocr_tp = int(ocr_df["tp"].sum())
            ocr_fp = int(ocr_df["fp"].sum())
            ocr_fn = int(ocr_df["fn"].sum())

        comparable_pages = int(len(page_map.get(ocr_name, [])))
        ocr_precision = safe_ratio(ocr_tp, ocr_tp + ocr_fp)
        ocr_recall = safe_ratio(ocr_tp, ocr_tp + ocr_fn)
        ocr_f1 = safe_ratio(2 * ocr_precision * ocr_recall, ocr_precision + ocr_recall)

        stats_row = page_stats.get(ocr_name, {})
        ocr_summary_records.append({
            "ocr_name": ocr_name,
            "ocr_label": get_tab5_ocr_display_name(ocr_name),
            "comparable_pages": comparable_pages,
            "pages_with_ocr": int(stats_row.get("pages_with_ocr", 0)),
            "excluded_missing_ocr_pages": int(stats_row.get("excluded_missing_ocr_pages", 0)),
            "tp": ocr_tp,
            "fp": ocr_fp,
            "fn": ocr_fn,
            "precision": ocr_precision,
            "recall": ocr_recall,
            "f1": ocr_f1,
            "avg_tp_per_page": safe_ratio(ocr_tp, comparable_pages),
            "avg_fp_per_page": safe_ratio(ocr_fp, comparable_pages),
            "avg_fn_per_page": safe_ratio(ocr_fn, comparable_pages),
        })

    if ocr_summary_records:
        macro_precision = float(np.mean([row["precision"] for row in ocr_summary_records]))
        macro_recall = float(np.mean([row["recall"] for row in ocr_summary_records]))
        macro_f1 = float(np.mean([row["f1"] for row in ocr_summary_records]))
        avg_tp_per_page = float(np.mean([row["avg_tp_per_page"] for row in ocr_summary_records]))
        avg_fp_per_page = float(np.mean([row["avg_fp_per_page"] for row in ocr_summary_records]))
        avg_fn_per_page = float(np.mean([row["avg_fn_per_page"] for row in ocr_summary_records]))
    else:
        macro_precision = macro_recall = macro_f1 = 0.0
        avg_tp_per_page = avg_fp_per_page = avg_fn_per_page = 0.0

    params = {
        "evaluation_mode": "ocr_direct",
        "distance_threshold": "not-used",
        "position_method": "not-used",
        "consensus_target": None,
        "consensus_mode": "ocr_direct",
        "matching_mode": matching_mode,
        "fuzzy_threshold": fuzzy_threshold,
        "entry_filter": entry_filter,
        "entry_filter_label": entry_filter_label,
        "bug_summary": bug_summary,
        "merge_strategy": "direct_ocr_vs_amazon",
        "selected_ocrs": selected_ocrs,
        "selected_ocr_labels": selected_ocr_labels,
        "league_methods": all_methods,
        "league_method_labels": [get_tab5_ocr_display_name(m) for m in all_methods],
        "consensus_league_enabled": True,
        "consensus_league_settings": {
            "selection_mode": "dynamic",
            "distance_threshold": 5,
            "position_method": "median",
        },
        "ocr_page_stats": page_stats,
        "amazon_pages_considered": int(len(amazon_pages)),
    }
    discrepancy_info = save_tab5_discrepancies(comparison_df, params)
    params["discrepancy_summary_path"] = discrepancy_info["summary_path"]
    params["discrepancy_detail_path"] = discrepancy_info["detail_path"]
    params["discrepancy_summary_rows"] = discrepancy_info["summary_rows"]
    params["discrepancy_detail_rows"] = discrepancy_info["detail_rows"]
    params["discrepancy_file_path"] = discrepancy_info["summary_path"]
    params["discrepancy_rows_saved"] = discrepancy_info["summary_rows"]

    result = {
        "comparison_records": comparison_df.to_dict("records"),
        "page_records": page_df.to_dict("records"),
        "ocr_summary_records": ocr_summary_records,
        "overall": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": overall_precision,
            "recall": overall_recall,
            "f1": overall_f1,
            "total_pages": int(sum(len(page_map.get(method_name, [])) for method_name in all_methods)),
            "workers": max_workers,
            "total_tasks": total_tasks,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "avg_tp_per_page": avg_tp_per_page,
            "avg_fp_per_page": avg_fp_per_page,
            "avg_fn_per_page": avg_fn_per_page,
            "amazon_pages": int(len(amazon_pages)),
        },
        "params": params,
    }
    finish_tab5_job(
        job_id,
        result=result,
        success_message=(
            f"Completed. Discrepancies saved: {discrepancy_info['summary_path']} "
            f"(summary) and {discrepancy_info['detail_path']} (detail)"
        ),
    )


def run_tab5_evaluation_job(
    job_id,
    threshold,
    position_method,
    consensus_target=5,
    consensus_mode="fixed5",
    matching_mode="exact",
    fuzzy_threshold=0.90,
    entry_filter="all",
    evaluation_mode="consensus",
    selected_ocrs=None,
):
    """Background runner with process-level parallelization over pages."""
    try:
        evaluation_mode = normalize_tab5_evaluation_mode(evaluation_mode)
        matching_mode = str(matching_mode or "exact").strip().lower()
        fuzzy_threshold = float(fuzzy_threshold if fuzzy_threshold is not None else 0.90)
        fuzzy_threshold = max(0.0, min(1.0, fuzzy_threshold))
        entry_filter = normalize_tab5_entry_filter(entry_filter)

        if evaluation_mode == "ocr_direct":
            run_tab5_direct_ocr_vs_amazon_job(
                job_id=job_id,
                matching_mode=matching_mode,
                fuzzy_threshold=fuzzy_threshold,
                entry_filter=entry_filter,
                selected_ocrs=selected_ocrs,
            )
            return

        entry_filter_label = get_tab5_entry_filter_label(entry_filter)
        bug_summary = get_tab5_bug_summary(entry_filter)

        pages = get_tab5_filtered_pages(entry_filter)
        total_pages = len(pages)
        if total_pages == 0:
            params = {
                "evaluation_mode": "consensus",
                "distance_threshold": threshold,
                "position_method": position_method,
                "consensus_target": consensus_target,
                "consensus_mode": consensus_mode,
                "matching_mode": matching_mode,
                "fuzzy_threshold": fuzzy_threshold,
                "entry_filter": entry_filter,
                "entry_filter_label": entry_filter_label,
                "bug_summary": bug_summary,
                "merge_strategy": "closest_partner",
            }
            discrepancy_info = save_tab5_discrepancies(pd.DataFrame(), params)
            params["discrepancy_summary_path"] = discrepancy_info["summary_path"]
            params["discrepancy_detail_path"] = discrepancy_info["detail_path"]
            params["discrepancy_summary_rows"] = discrepancy_info["summary_rows"]
            params["discrepancy_detail_rows"] = discrepancy_info["detail_rows"]
            # Backward-compatible keys for older UI paths.
            params["discrepancy_file_path"] = discrepancy_info["summary_path"]
            params["discrepancy_rows_saved"] = discrepancy_info["summary_rows"]

            finish_tab5_job(job_id, result={
                "comparison_records": [],
                "page_records": [],
                "overall": {
                    "tp": 0, "fp": 0, "fn": 0,
                    "precision": 0.0, "recall": 0.0, "f1": 0.0,
                    "total_pages": 0, "workers": 0,
                },
                "params": params,
            }, success_message=(
                f"Completed. Discrepancies saved: {discrepancy_info['summary_path']} "
                f"(summary) and {discrepancy_info['detail_path']} (detail)"
            ))
            return

        cpu_workers = os.cpu_count() or 1
        if matching_mode == "fuzzy":
            max_workers = min(40, cpu_workers, total_pages)
        else:
            max_workers = min(90, cpu_workers, total_pages)
        comparison_records = []
        completed = 0

        update_tab5_job(
            job_id,
            0,
            f"Running with {max_workers} workers ({consensus_mode}, {matching_mode}, {entry_filter_label})"
        )

        executor = ProcessPoolExecutor(max_workers=max_workers)
        future_to_page = {}
        try:
            for page_num in pages:
                page_data = build_page_data_for_worker(page_num, entry_filter)
                future = executor.submit(
                    evaluate_consensus_vs_amazon_for_page,
                    page_num,
                    page_data,
                    threshold,
                    position_method,
                    consensus_target,
                    consensus_mode,
                    matching_mode,
                    fuzzy_threshold,
                )
                future_to_page[future] = int(page_num)

            for future in as_completed(future_to_page):
                page_num = future_to_page[future]
                page_records = future.result()
                comparison_records.extend(page_records)
                completed += 1
                update_tab5_job(
                    job_id,
                    completed,
                    f"Processed page {page_num} ({completed}/{total_pages})",
                )
        finally:
            # Prevent rare hangs on pool teardown after all futures are collected.
            executor.shutdown(wait=False, cancel_futures=False)

        update_tab5_job(
            job_id,
            completed,
            f"Finalizing metrics and saving discrepancies... ({completed}/{total_pages})",
        )

        comparison_df = pd.DataFrame(comparison_records)
        if comparison_df.empty:
            page_df = pd.DataFrame(columns=["page", "tp", "fp", "fn", "precision", "recall", "f1"])
            total_tp = total_fp = total_fn = 0
        else:
            page_df = (
                comparison_df.groupby("page", as_index=False)[["tp", "fp", "fn"]]
                .sum()
                .sort_values("page")
            )
            page_df["precision"] = page_df.apply(
                lambda r: safe_ratio(r["tp"], r["tp"] + r["fp"]), axis=1
            )
            page_df["recall"] = page_df.apply(
                lambda r: safe_ratio(r["tp"], r["tp"] + r["fn"]), axis=1
            )
            page_df["f1"] = page_df.apply(
                lambda r: safe_ratio(2 * r["precision"] * r["recall"], r["precision"] + r["recall"]), axis=1
            )

            total_tp = int(comparison_df["tp"].sum())
            total_fp = int(comparison_df["fp"].sum())
            total_fn = int(comparison_df["fn"].sum())

        overall_precision = safe_ratio(total_tp, total_tp + total_fp)
        overall_recall = safe_ratio(total_tp, total_tp + total_fn)
        overall_f1 = safe_ratio(2 * overall_precision * overall_recall, overall_precision + overall_recall)

        params = {
            "evaluation_mode": "consensus",
            "distance_threshold": threshold,
            "position_method": position_method,
            "consensus_target": consensus_target,
            "consensus_mode": consensus_mode,
            "matching_mode": matching_mode,
            "fuzzy_threshold": fuzzy_threshold,
            "entry_filter": entry_filter,
            "entry_filter_label": entry_filter_label,
            "bug_summary": bug_summary,
            "merge_strategy": "closest_partner",
        }
        discrepancy_info = save_tab5_discrepancies(comparison_df, params)
        params["discrepancy_summary_path"] = discrepancy_info["summary_path"]
        params["discrepancy_detail_path"] = discrepancy_info["detail_path"]
        params["discrepancy_summary_rows"] = discrepancy_info["summary_rows"]
        params["discrepancy_detail_rows"] = discrepancy_info["detail_rows"]
        # Backward-compatible keys for older UI paths.
        params["discrepancy_file_path"] = discrepancy_info["summary_path"]
        params["discrepancy_rows_saved"] = discrepancy_info["summary_rows"]

        result = {
            "comparison_records": comparison_df.to_dict("records"),
            "page_records": page_df.to_dict("records"),
            "overall": {
                "tp": total_tp,
                "fp": total_fp,
                "fn": total_fn,
                "precision": overall_precision,
                "recall": overall_recall,
                "f1": overall_f1,
                "total_pages": total_pages,
                "workers": max_workers,
            },
            "params": params,
        }
        finish_tab5_job(
            job_id,
            result=result,
            success_message=(
                f"Completed. Discrepancies saved: {discrepancy_info['summary_path']} "
                f"(summary) and {discrepancy_info['detail_path']} (detail)"
            )
        )
    except Exception as e:
        import traceback
        finish_tab5_job(job_id, error_message=f"{str(e)}\n{traceback.format_exc()}")


def render_tab5_progress(job):
    progress = int(job.get("progress", 0))
    total = int(job.get("total", 0))
    status = job.get("status", "running")
    message = job.get("message", "")
    unit_label = str(job.get("unit_label", "pages") or "pages")
    ratio = safe_ratio(progress, total) if total else 0.0

    progress_color = "#3498db"
    if status == "done":
        progress_color = "#27ae60"
    elif status == "error":
        progress_color = "#e74c3c"

    return html.Div([
        html.H4("Evaluation Progress", style={"color": "#2c3e50", "marginBottom": "12px"}),
        html.Progress(value=progress, max=max(total, 1),
                      style={"width": "100%", "height": "28px", "accentColor": progress_color}),
        html.Div([
            html.Span(f"{progress}/{total} {unit_label}", style={"fontWeight": "bold", "marginRight": "12px"}),
            html.Span(f"{ratio:.1%}", style={"color": progress_color, "fontWeight": "bold"}),
        ], style={"marginTop": "10px"}),
        html.P(message, style={"marginTop": "8px", "color": "#555"}),
    ], style={
        "background": "white",
        "padding": "20px",
        "borderRadius": "12px",
        "boxShadow": "0 2px 8px rgba(0,0,0,0.1)",
        "marginBottom": "20px",
    })


def format_tab5_rank_label(rank_value):
    rank_int = int(rank_value)
    if 10 <= (rank_int % 100) <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(rank_int % 10, "th")
    return f"{rank_int}{suffix}"


def build_tab5_league_rank_distribution(page_df, metric_col):
    """Rank methods per page (descending metric), then aggregate rank frequencies."""
    required_cols = {"page", "ocr_name", metric_col}
    if page_df is None or page_df.empty or not required_cols.issubset(set(page_df.columns)):
        return pd.DataFrame(), pd.DataFrame()

    working_df = page_df[["page", "ocr_name", metric_col]].copy()
    working_df["page"] = pd.to_numeric(working_df["page"], errors="coerce")
    working_df[metric_col] = pd.to_numeric(working_df[metric_col], errors="coerce")
    working_df = working_df.dropna(subset=["page", "ocr_name", metric_col])
    if working_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Deterministic tie-break: metric desc, then method name asc.
    working_df["ocr_name"] = working_df["ocr_name"].astype(str)
    working_df = working_df.sort_values(
        ["page", metric_col, "ocr_name"],
        ascending=[True, False, True],
    )
    working_df["rank"] = working_df.groupby("page").cumcount() + 1

    rank_counts = (
        working_df.groupby(["rank", "ocr_name"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    rank_totals = (
        rank_counts.groupby("rank", as_index=False)["count"]
        .sum()
        .rename(columns={"count": "rank_total"})
    )
    rank_counts = rank_counts.merge(rank_totals, on="rank", how="left")
    rank_counts["percent"] = (
        rank_counts["count"] / rank_counts["rank_total"].replace(0, np.nan) * 100
    ).fillna(0.0)
    rank_counts["rank_label"] = rank_counts["rank"].apply(format_tab5_rank_label)
    return rank_counts, rank_totals


def build_tab5_league_pie_figure(page_df, metric_col, metric_label):
    """Create pie charts by finish rank: 1st, 2nd, 3rd, ..."""
    rank_counts, rank_totals = build_tab5_league_rank_distribution(page_df, metric_col)
    if rank_counts.empty:
        return None

    rank_values = sorted(rank_counts["rank"].unique().tolist())
    num_ranks = len(rank_values)
    cols = min(3, num_ranks)
    rows = int(np.ceil(num_ranks / cols))

    subplot_titles = []
    for rank_val in rank_values:
        rank_label = format_tab5_rank_label(rank_val)
        rank_total = int(rank_totals.loc[rank_totals["rank"] == rank_val, "rank_total"].sum())
        subplot_titles.append(f"{rank_label} Place (n={rank_total})")

    specs = []
    for _ in range(rows):
        row_specs = [{"type": "domain"} for _ in range(cols)]
        specs.append(row_specs)

    total_slots = rows * cols
    if len(subplot_titles) < total_slots:
        subplot_titles.extend([""] * (total_slots - len(subplot_titles)))

    fig = make_subplots(
        rows=rows,
        cols=cols,
        specs=specs,
        subplot_titles=subplot_titles,
    )

    for idx, rank_val in enumerate(rank_values):
        row = idx // cols + 1
        col = idx % cols + 1
        rank_df = rank_counts[rank_counts["rank"] == rank_val].copy()
        rank_df = rank_df.sort_values(["percent", "ocr_name"], ascending=[False, True])

        labels = [get_tab5_ocr_display_name(name) for name in rank_df["ocr_name"].tolist()]
        values = rank_df["percent"].tolist()
        colors_list = [colors.get(name, "#7f8c8d") for name in rank_df["ocr_name"].tolist()]
        customdata = np.stack(
            [
                rank_df["count"].to_numpy(),
                rank_df["rank_total"].to_numpy(),
            ],
            axis=-1,
        )

        fig.add_trace(
            go.Pie(
                labels=labels,
                values=values,
                hole=0.35,
                sort=False,
                marker=dict(colors=colors_list),
                customdata=customdata,
                texttemplate="%{label}<br>%{percent}",
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Share: %{value:.1f}%<br>"
                    "Count: %{customdata[0]}/%{customdata[1]}<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )

    fig.update_layout(
        height=max(360, 340 * rows),
        margin=dict(l=20, r=20, t=60, b=20),
        title=f"League Finish Distribution by Page ({metric_label})",
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="left", x=0),
    )
    return fig


def build_tab5_direct_ocr_result_components(result):
    overall = result.get("overall", {})
    params = result.get("params", {})
    page_df = pd.DataFrame(result.get("page_records", []))
    ocr_summary_df = pd.DataFrame(result.get("ocr_summary_records", []))

    matching_mode = params.get("matching_mode", "exact")
    fuzzy_threshold = params.get("fuzzy_threshold", 0.90)
    entry_filter_label = params.get(
        "entry_filter_label",
        get_tab5_entry_filter_label(params.get("entry_filter", "all"))
    )
    selected_ocr_labels = params.get("selected_ocr_labels", [])
    if not selected_ocr_labels:
        selected_ocrs = params.get("selected_ocrs", [])
        selected_ocr_labels = [get_tab5_ocr_display_name(ocr_name) for ocr_name in selected_ocrs]
    selected_ocr_text = ", ".join(selected_ocr_labels) if selected_ocr_labels else "None"

    matching_label = (
        f"Fuzzy matching (similarity >= {float(fuzzy_threshold):.2f})"
        if matching_mode == "fuzzy"
        else "Exact normalized matching"
    )

    bug_summary = params.get("bug_summary", {})
    bug_total = int(bug_summary.get("total_bug_rows", 0) or 0)
    bug_by_ocr = bug_summary.get("by_ocr", {})
    bug_by_ocr_text = ", ".join(
        f"{ocr_name}: {count}" for ocr_name, count in sorted(bug_by_ocr.items())
    )
    discrepancy_summary_path = params.get(
        "discrepancy_summary_path",
        params.get("discrepancy_file_path", ""),
    )
    discrepancy_detail_path = params.get("discrepancy_detail_path", "")
    discrepancy_summary_rows = int(
        params.get("discrepancy_summary_rows", params.get("discrepancy_rows_saved", 0)) or 0
    )
    discrepancy_detail_rows = int(params.get("discrepancy_detail_rows", 0) or 0)

    bug_display = None
    if bug_total > 0:
        bug_display = html.Div([
            html.Strong("Data Bug Detected: "),
            html.Span(
                f"{bug_total} rows have firm_dummy=1 and estate_dummy=1"
                + (f" ({bug_by_ocr_text})" if bug_by_ocr_text else "")
            ),
        ], style={
            "marginTop": "12px",
            "padding": "10px 12px",
            "background": "#f8d7da",
            "border": "1px solid #f5c6cb",
            "borderRadius": "8px",
            "color": "#721c24",
            "textAlign": "center",
            "fontWeight": "bold",
        })

    discrepancy_saved_display = None
    if discrepancy_summary_path:
        detail_suffix = (
            f" | detail: {discrepancy_detail_rows} rows -> {discrepancy_detail_path}"
            if discrepancy_detail_path
            else ""
        )
        discrepancy_saved_display = html.Div([
            html.Strong("Discrepancies saved on server: "),
            html.Span(
                f"summary: {discrepancy_summary_rows} rows -> {discrepancy_summary_path}{detail_suffix}"
            ),
        ], style={
            "marginTop": "12px",
            "padding": "10px 12px",
            "background": "#d4edda",
            "border": "1px solid #c3e6cb",
            "borderRadius": "8px",
            "color": "#155724",
            "textAlign": "center",
            "fontWeight": "bold",
        })

    summary_children = [
        html.H3("Direct OCR vs Amazon Evaluation",
                style={"color": "#1f4e79", "marginBottom": "20px"}),
        html.Div([
            html.Div([
                html.H4(f"{overall.get('macro_precision', 0.0):.1%}",
                        style={"margin": "0", "color": "#1f77b4", "fontSize": "30px"}),
                html.P("Avg Precision (Across OCRs)", style={"margin": "6px 0 0 0", "color": "#7f8c8d"})
            ], style={"textAlign": "center", "padding": "16px"}),
            html.Div([
                html.H4(f"{overall.get('macro_recall', 0.0):.1%}",
                        style={"margin": "0", "color": "#2ca02c", "fontSize": "30px"}),
                html.P("Avg Recall (Across OCRs)", style={"margin": "6px 0 0 0", "color": "#7f8c8d"})
            ], style={"textAlign": "center", "padding": "16px"}),
            html.Div([
                html.H4(f"{overall.get('macro_f1', 0.0):.1%}",
                        style={"margin": "0", "color": "#ff7f0e", "fontSize": "30px"}),
                html.P("Avg F1 (Across OCRs)", style={"margin": "6px 0 0 0", "color": "#7f8c8d"})
            ], style={"textAlign": "center", "padding": "16px"}),
            html.Div([
                html.H4(
                    (
                        f"{overall.get('avg_tp_per_page', 0.0):.2f} / "
                        f"{overall.get('avg_fp_per_page', 0.0):.2f} / "
                        f"{overall.get('avg_fn_per_page', 0.0):.2f}"
                    ),
                    style={"margin": "0", "color": "#2c3e50", "fontSize": "24px"},
                ),
                html.P("Avg TP / FP / FN Per Comparable Page",
                       style={"margin": "6px 0 0 0", "color": "#7f8c8d"})
            ], style={"textAlign": "center", "padding": "16px"}),
        ], style={"display": "flex", "flexWrap": "wrap", "justifyContent": "space-around"}),
        html.P(
            (
                f"Total TP {overall.get('tp', 0)} | FP {overall.get('fp', 0)} | FN {overall.get('fn', 0)} | "
                f"Comparable page tasks: {overall.get('total_tasks', 0)} | Workers: {overall.get('workers', 0)}"
            ),
            style={"marginTop": "14px", "color": "#555", "textAlign": "center"},
        ),
        html.P(
            (
                f"Selected OCR datasets: {selected_ocr_text} | "
                f"Entry filter: {entry_filter_label} | Matching: {matching_label}"
            ),
            style={"marginTop": "6px", "color": "#555", "textAlign": "center", "fontWeight": "bold"},
        ),
        html.P(
            "Pages where a selected OCR dataset is absent are excluded before scoring that dataset.",
            style={"marginTop": "6px", "color": "#555", "textAlign": "center", "fontWeight": "bold"},
        ),
        html.P(
            "League comparison also includes a Consensus (dynamic) baseline on the same comparable pages.",
            style={"marginTop": "6px", "color": "#555", "textAlign": "center", "fontWeight": "bold"},
        ),
        discrepancy_saved_display,
        bug_display,
    ]

    if not ocr_summary_df.empty:
        table_df = ocr_summary_df.copy().sort_values("ocr_label")
        for col_name in [
            "precision", "recall", "f1",
            "avg_tp_per_page", "avg_fp_per_page", "avg_fn_per_page",
        ]:
            table_df[col_name] = table_df[col_name].map(lambda val: round(float(val), 4))

        summary_children.append(
            html.Div([
                html.H4("Per-OCR Metrics", style={"color": "#1f4e79", "marginBottom": "12px"}),
                dash_table.DataTable(
                    data=table_df.to_dict("records"),
                    columns=[
                        {"name": "OCR", "id": "ocr_label"},
                        {"name": "Comparable Pages", "id": "comparable_pages"},
                        {"name": "Excluded (OCR Missing)", "id": "excluded_missing_ocr_pages"},
                        {"name": "TP", "id": "tp"},
                        {"name": "FP", "id": "fp"},
                        {"name": "FN", "id": "fn"},
                        {"name": "Precision", "id": "precision"},
                        {"name": "Recall", "id": "recall"},
                        {"name": "F1", "id": "f1"},
                        {"name": "Avg TP/Page", "id": "avg_tp_per_page"},
                        {"name": "Avg FP/Page", "id": "avg_fp_per_page"},
                        {"name": "Avg FN/Page", "id": "avg_fn_per_page"},
                    ],
                    page_size=10,
                    sort_action="native",
                    style_table={"overflowX": "auto"},
                    style_header={"backgroundColor": "#ecf0f1", "fontWeight": "bold"},
                    style_cell={"padding": "8px", "textAlign": "center", "fontSize": "13px"},
                ),
            ], style={"marginTop": "20px"})
        )

    summary_display = html.Div(
        summary_children,
        style={"background": "white", "padding": "25px", "borderRadius": "12px",
               "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "30px"},
    )

    definitions_display = html.Div([
        html.H4("TP / FP / FN Explanation", style={"color": "#1f4e79", "marginBottom": "12px"}),
        html.Ul([
            html.Li("TP (True Positive): an OCR line matched to an Amazon line."),
            html.Li("FP (False Positive): an OCR line with no Amazon match."),
            html.Li("FN (False Negative): an Amazon line with no match from that OCR."),
        ], style={"lineHeight": "1.8"}),
        html.P(
            (
                "This mode compares each selected OCR dataset directly with Amazon, "
                "excluding pages where that OCR dataset is absent."
            ),
            style={"color": "#555", "fontStyle": "italic", "marginBottom": "10px"},
        ),
        html.P(
            "League pies rank methods per page by each metric (higher is better).",
            style={"color": "#555", "fontStyle": "italic", "marginBottom": "0"},
        ),
    ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
              "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "30px"})

    if page_df.empty:
        plots_display = html.Div([
            html.Div("No comparable page-level data produced.", style={"padding": "20px"}),
            definitions_display,
        ])
    else:
        page_df_plot = page_df.copy()
        page_df_plot["page"] = pd.to_numeric(page_df_plot["page"], errors="coerce")
        page_df_plot = page_df_plot.dropna(subset=["page"])

        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=("Precision", "Recall", "F1"),
        )
        for ocr_name in sorted(page_df_plot["ocr_name"].dropna().unique()):
            ocr_page_df = page_df_plot[page_df_plot["ocr_name"] == ocr_name].sort_values("page")
            if ocr_page_df.empty:
                continue
            x_pages = ocr_page_df["page"].astype(int)
            trace_name = get_tab5_ocr_display_name(ocr_name)
            trace_color = colors.get(ocr_name, "#34495e")

            fig.add_trace(go.Scatter(
                x=x_pages,
                y=ocr_page_df["precision"],
                mode="lines+markers",
                name=trace_name,
                line=dict(color=trace_color),
                showlegend=True,
            ), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=x_pages,
                y=ocr_page_df["recall"],
                mode="lines+markers",
                name=trace_name,
                line=dict(color=trace_color),
                showlegend=False,
            ), row=2, col=1)
            fig.add_trace(go.Scatter(
                x=x_pages,
                y=ocr_page_df["f1"],
                mode="lines+markers",
                name=trace_name,
                line=dict(color=trace_color),
                showlegend=False,
            ), row=3, col=1)

        fig.update_xaxes(title_text="Page", row=3, col=1)
        fig.update_yaxes(title_text="Score", range=[0, 1], row=1, col=1)
        fig.update_yaxes(title_text="Score", range=[0, 1], row=2, col=1)
        fig.update_yaxes(title_text="Score", range=[0, 1], row=3, col=1)
        fig.update_layout(height=900, hovermode="x unified")

        league_metric_specs = [
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1"),
        ]
        league_figures = []
        for metric_col, metric_label in league_metric_specs:
            league_fig = build_tab5_league_pie_figure(page_df_plot, metric_col, metric_label)
            if league_fig is not None:
                league_figures.append(
                    html.Div([
                        dcc.Graph(figure=league_fig),
                    ], style={"marginTop": "20px"})
                )

        plots_children = [
            html.H3("Per-Page Precision / Recall / F1 by OCR Dataset",
                    style={"color": "#1f4e79", "marginBottom": "15px"}),
            dcc.Graph(figure=fig),
        ]
        if league_figures:
            plots_children.append(
                html.H3(
                    "League Comparison: Method Finish Percentages (1st, 2nd, 3rd, ...)",
                    style={"color": "#1f4e79", "marginTop": "20px", "marginBottom": "5px"},
                )
            )
            plots_children.extend(league_figures)
        plots_children.append(definitions_display)

        plots_display = html.Div(
            plots_children,
            style={"background": "white", "padding": "25px", "borderRadius": "12px",
                   "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "30px"},
        )

    return summary_display, plots_display


def build_tab5_result_components(result):
    params = result.get("params", {})
    evaluation_mode = normalize_tab5_evaluation_mode(params.get("evaluation_mode", "consensus"))
    if evaluation_mode == "ocr_direct":
        return build_tab5_direct_ocr_result_components(result)

    overall = result["overall"]
    params = result["params"]
    comparison_df = pd.DataFrame(result["comparison_records"])
    page_df = pd.DataFrame(result["page_records"])

    consensus_mode = params.get("consensus_mode", "fixed5")
    matching_mode = params.get("matching_mode", "exact")
    fuzzy_threshold = params.get("fuzzy_threshold", 0.90)
    merge_strategy = params.get("merge_strategy", "closest_partner")
    entry_filter_label = params.get(
        "entry_filter_label",
        get_tab5_entry_filter_label(params.get("entry_filter", "all"))
    )
    bug_summary = params.get("bug_summary", {})
    bug_total = int(bug_summary.get("total_bug_rows", 0) or 0)
    bug_by_ocr = bug_summary.get("by_ocr", {})
    bug_by_ocr_text = ", ".join(
        f"{ocr_name}: {count}" for ocr_name, count in sorted(bug_by_ocr.items())
    )
    discrepancy_summary_path = params.get(
        "discrepancy_summary_path",
        params.get("discrepancy_file_path", ""),
    )
    discrepancy_detail_path = params.get("discrepancy_detail_path", "")
    discrepancy_summary_rows = int(
        params.get("discrepancy_summary_rows", params.get("discrepancy_rows_saved", 0)) or 0
    )
    discrepancy_detail_rows = int(params.get("discrepancy_detail_rows", 0) or 0)

    selection_label = (
        "Dynamic threshold (consensus > per-page threshold)"
        if consensus_mode == "dynamic"
        else f"Fixed threshold (consensus = {params.get('consensus_target', 5)})"
    )
    matching_label = (
        f"Fuzzy matching (similarity >= {float(fuzzy_threshold):.2f})"
        if matching_mode == "fuzzy"
        else "Exact normalized matching"
    )
    merge_label = (
        "Closest Partner (single-stage, over-merge control)"
        if merge_strategy == "closest_partner"
        else str(merge_strategy)
    )

    bug_display = None
    if bug_total > 0:
        bug_display = html.Div([
            html.Strong("Data Bug Detected: "),
            html.Span(
                f"{bug_total} rows have firm_dummy=1 and estate_dummy=1"
                + (f" ({bug_by_ocr_text})" if bug_by_ocr_text else "")
            ),
        ], style={
            "marginTop": "12px",
            "padding": "10px 12px",
            "background": "#f8d7da",
            "border": "1px solid #f5c6cb",
            "borderRadius": "8px",
            "color": "#721c24",
            "textAlign": "center",
            "fontWeight": "bold",
        })

    discrepancy_saved_display = None
    if discrepancy_summary_path:
        detail_suffix = (
            f" | detail: {discrepancy_detail_rows} rows -> {discrepancy_detail_path}"
            if discrepancy_detail_path
            else ""
        )
        discrepancy_saved_display = html.Div([
            html.Strong("Discrepancies saved on server: "),
            html.Span(
                f"summary: {discrepancy_summary_rows} rows -> {discrepancy_summary_path}{detail_suffix}"
            ),
        ], style={
            "marginTop": "12px",
            "padding": "10px 12px",
            "background": "#d4edda",
            "border": "1px solid #c3e6cb",
            "borderRadius": "8px",
            "color": "#155724",
            "textAlign": "center",
            "fontWeight": "bold",
        })

    summary_display = html.Div([
        html.H3("Amazon Ground-Truth Evaluation",
                style={"color": "#1f4e79", "marginBottom": "20px"}),
        html.Div([
            html.Div([
                html.H4(f"{overall['precision']:.1%}", style={"margin": "0", "color": "#1f77b4", "fontSize": "30px"}),
                html.P("Precision", style={"margin": "6px 0 0 0", "color": "#7f8c8d"})
            ], style={"textAlign": "center", "padding": "16px"}),
            html.Div([
                html.H4(f"{overall['recall']:.1%}", style={"margin": "0", "color": "#2ca02c", "fontSize": "30px"}),
                html.P("Recall", style={"margin": "6px 0 0 0", "color": "#7f8c8d"})
            ], style={"textAlign": "center", "padding": "16px"}),
            html.Div([
                html.H4(f"{overall['f1']:.1%}", style={"margin": "0", "color": "#ff7f0e", "fontSize": "30px"}),
                html.P("F1", style={"margin": "6px 0 0 0", "color": "#7f8c8d"})
            ], style={"textAlign": "center", "padding": "16px"}),
            html.Div([
                html.H4(f"TP {overall['tp']} | FP {overall['fp']} | FN {overall['fn']}",
                        style={"margin": "0", "color": "#2c3e50", "fontSize": "24px"}),
                html.P("Matched/Unmatched Line Counts", style={"margin": "6px 0 0 0", "color": "#7f8c8d"})
            ], style={"textAlign": "center", "padding": "16px"}),
        ], style={"display": "flex", "flexWrap": "wrap", "justifyContent": "space-around"}),
        html.P(
            f"Workers: {overall['workers']} | Pages: {overall['total_pages']} | "
            f"Distance threshold: {params['distance_threshold']} | Position: {params['position_method']}",
            style={"marginTop": "14px", "color": "#555", "textAlign": "center"}
        ),
        html.P(
            f"Selection: {selection_label} | Comparison: {matching_label}",
            style={"marginTop": "6px", "color": "#555", "textAlign": "center", "fontWeight": "bold"}
        ),
        html.P(
            f"Merge strategy: {merge_label}",
            style={"marginTop": "6px", "color": "#555", "textAlign": "center", "fontWeight": "bold"}
        ),
        html.P(
            f"Entry filter: {entry_filter_label}",
            style={"marginTop": "6px", "color": "#555", "textAlign": "center", "fontWeight": "bold"}
        ),
        discrepancy_saved_display,
        bug_display,
    ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
              "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "30px"})

    fp_examples = []
    fn_examples = []
    if not comparison_df.empty:
        fp_rows = comparison_df[
            (comparison_df["fp"] > 0) &
            (comparison_df["extra_prediction_sample"].astype(str).str.strip() != "")
        ]
        fn_rows = comparison_df[
            (comparison_df["fn"] > 0) &
            (comparison_df["missing_from_prediction_sample"].astype(str).str.strip() != "")
        ]

        for _, row in fp_rows.head(3).iterrows():
            sample = str(row["extra_prediction_sample"]).split(" | ")[0]
            fp_examples.append(f'Page {int(row["page"])}, Col {int(row["column"])}: "{sample}"')
        for _, row in fn_rows.head(3).iterrows():
            sample = str(row["missing_from_prediction_sample"]).split(" | ")[0]
            fn_examples.append(f'Page {int(row["page"])}, Col {int(row["column"])}: "{sample}"')

    definitions_display = html.Div([
        html.H4("TP / FP / FN Explanation", style={"color": "#1f4e79", "marginBottom": "12px"}),
        html.Ul([
            html.Li("TP (True Positive): a selected prediction line matched to an Amazon line."),
            html.Li("FP (False Positive): a selected prediction line with no Amazon match."),
            html.Li("FN (False Negative): an Amazon line with no selected prediction match."),
        ], style={"lineHeight": "1.8"}),
        html.P(
            f"Selected prediction lines use: {selection_label}. "
            f"Matching method: {matching_label}. Merge strategy: {merge_label}. "
            f"Entry filter: {entry_filter_label}.",
            style={"color": "#555", "fontStyle": "italic", "marginBottom": "10px"}
        ),
        html.H5("FP examples from this run", style={"color": "#1f4e79", "marginTop": "12px", "marginBottom": "8px"}),
        html.Ul([html.Li(item) for item in fp_examples] if fp_examples else [html.Li("No FP example found in sampled rows.")]),
        html.H5("FN examples from this run", style={"color": "#1f4e79", "marginTop": "12px", "marginBottom": "8px"}),
        html.Ul([html.Li(item) for item in fn_examples] if fn_examples else [html.Li("No FN example found in sampled rows.")]),
    ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
              "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "30px"})

    if page_df.empty:
        plots_display = html.Div([
            html.Div("No page-level data produced.", style={"padding": "20px"}),
            definitions_display
        ])
    else:
        page_df_plot = page_df.copy()
        page_df_plot["page"] = pd.to_numeric(page_df_plot["page"], errors="coerce")
        page_df_plot = page_df_plot.dropna(subset=["page"]).sort_values("page")

        x_pages = page_df_plot["page"].astype(int)
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=("Precision", "Recall", "F1"),
        )
        fig.add_trace(go.Scatter(
            x=x_pages,
            y=page_df_plot["precision"],
            mode="lines+markers",
            name="Precision",
            line=dict(color="#1f77b4"),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=x_pages,
            y=page_df_plot["recall"],
            mode="lines+markers",
            name="Recall",
            line=dict(color="#2ca02c"),
            showlegend=False,
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=x_pages,
            y=page_df_plot["f1"],
            mode="lines+markers",
            name="F1",
            line=dict(color="#ff7f0e"),
            showlegend=False,
        ), row=3, col=1)
        fig.update_xaxes(title_text="Page", row=3, col=1)
        fig.update_yaxes(title_text="Score", range=[0, 1], row=1, col=1)
        fig.update_yaxes(title_text="Score", range=[0, 1], row=2, col=1)
        fig.update_yaxes(title_text="Score", range=[0, 1], row=3, col=1)
        fig.update_layout(height=900, hovermode="x unified")

        plots_display = html.Div([
            html.H3("Per-Page Precision / Recall / F1",
                    style={"color": "#1f4e79", "marginBottom": "15px"}),
            dcc.Graph(figure=fig),
            definitions_display
        ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "30px"})

    return summary_display, plots_display

# === GRAPH-BASED RECONSTRUCTION FUNCTIONS ===
THRESHOLD = 5

def build_graph(page_num, threshold=5, dataframes_dict=None):
    """Build graph where nodes=lines, edges=matches between OCR systems"""
    if dataframes_dict is None:
        dataframes_dict = dataframes_all_types
    
    G = nx.Graph()
    
    # Add all lines as nodes
    for ocr_name, df in dataframes_dict.items():
        page_df = df[df['page'] == page_num]
        for idx, row in page_df.iterrows():
            node_id = f"{ocr_name}_{idx}"
            G.add_node(node_id, 
                      ocr=ocr_name,
                      text=str(row.get('line', '')),
                      row=float(row.get('row', 0)),
                      col=float(row.get('column', 0)))
    
    # Add edges between matching lines
    for ocr_name, df in dataframes_dict.items():
        page_df = df[df['page'] == page_num]
        for idx, row in page_df.iterrows():
            node_id = f"{ocr_name}_{idx}"
            
            # Calculate line length to determine strictness
            text_len = len(str(row.get('line', '')))
            
            for other_ocr, suffix in suffixes.items():
                if other_ocr == ocr_name:
                    continue
                    
                dist_col = f"nearest_{suffix}_dist"
                if dist_col in row.index and pd.notna(row[dist_col]):
                    dist_val = row[dist_col]
                    
                    # === DYNAMIC THRESHOLD LOGIC ===
                    if text_len < 10:
                        effective_threshold = 0
                    elif text_len < 20:
                        effective_threshold = min(threshold, 1)
                    else:
                        effective_threshold = threshold
                    
                    if dist_val <= effective_threshold:
                        # Find the matching node
                        other_page_df = dataframes_dict[other_ocr][dataframes_dict[other_ocr]['page'] == page_num]
                        for other_idx, other_row in other_page_df.iterrows():
                            if other_row['line'] == row[f"nearest_{suffix}_line"]:
                                other_node_id = f"{other_ocr}_{other_idx}"
                                if G.has_node(other_node_id):
                                    G.add_edge(node_id, other_node_id)
                                break
    
    return G


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_effective_threshold(text_len, threshold):
    """Dynamic threshold by line length (same logic as build_graph)."""
    if text_len < 10:
        return 0
    if text_len < 20:
        return min(threshold, 1)
    return threshold


def build_page_data(page_num, dataframes_dict):
    """Extract one page per OCR while preserving original row indices."""
    page_data = {}
    for ocr_name, df in dataframes_dict.items():
        if df is None or df.empty or 'page' not in df.columns:
            page_data[ocr_name] = pd.DataFrame()
            continue
        page_data[ocr_name] = df[df['page'] == page_num]
    return page_data


def add_graph_nodes_from_page_data(G, page_data):
    for ocr_name, page_df in page_data.items():
        if page_df.empty:
            continue
        for idx, row in page_df.iterrows():
            node_id = f"{ocr_name}_{idx}"
            G.add_node(
                node_id,
                ocr=ocr_name,
                text=str(row.get('line', '')),
                row=safe_float(row.get('row', 0)),
                col=safe_float(row.get('column', 0))
            )


def collect_graph_candidates(G, page_data, threshold):
    """
    Collect candidate edges in the same way as build_graph, but keep distance.
    Each item is (dist, node_id, other_node_id).
    """
    candidates = []
    for ocr_name, page_df in page_data.items():
        if page_df.empty:
            continue
        for idx, row in page_df.iterrows():
            node_id = f"{ocr_name}_{idx}"
            text_len = len(str(row.get('line', '')))
            effective_threshold = get_effective_threshold(text_len, threshold)

            for other_ocr, suffix in suffixes.items():
                if other_ocr == ocr_name:
                    continue

                dist_col = f"nearest_{suffix}_dist"
                nearest_col = f"nearest_{suffix}_line"
                if dist_col not in row.index or pd.isna(row[dist_col]):
                    continue
                if nearest_col not in row.index:
                    continue

                dist_val = safe_float(row[dist_col], default=float("inf"))
                if dist_val > effective_threshold:
                    continue

                other_page_df = page_data.get(other_ocr, pd.DataFrame())
                if other_page_df.empty:
                    continue

                target_text = row[nearest_col]
                for other_idx, other_row in other_page_df.iterrows():
                    if other_row.get('line') == target_text:
                        other_node_id = f"{other_ocr}_{other_idx}"
                        if G.has_node(other_node_id):
                            candidates.append((dist_val, node_id, other_node_id))
                        break
    return candidates


def build_graph_original_from_page_data(page_data, threshold):
    """Approach 1: current graph build (over-merging can remain)."""
    G = nx.Graph()
    add_graph_nodes_from_page_data(G, page_data)
    for dist_val, node_id, other_node_id in collect_graph_candidates(G, page_data, threshold):
        G.add_edge(node_id, other_node_id, dist=dist_val)
    return G


def apply_strict_split(G, available_ocrs_on_page, strict_dist=2.0):
    """
    Approach A (two-stage):
    For suspicious components (size > available OCRs), keep only strong edges.
    """
    G_after = nx.Graph()
    G_after.add_nodes_from(G.nodes(data=True))
    split_actions = 0

    for component in nx.connected_components(G):
        sub = G.subgraph(component)
        is_suspicious = len(component) > available_ocrs_on_page
        if not is_suspicious:
            G_after.add_edges_from(sub.edges(data=True))
            continue

        split_actions += 1
        kept_edges = [
            (u, v, d) for u, v, d in sub.edges(data=True)
            if safe_float(d.get("dist", float("inf")), default=float("inf")) <= strict_dist
        ]
        G_after.add_edges_from(kept_edges)

    return G_after, split_actions


def build_graph_closest_partner(page_data, threshold):
    """
    Approach B (single-stage):
    Each node can connect to at most one partner per OCR, chosen by smallest dist.
    """
    G = nx.Graph()
    add_graph_nodes_from_page_data(G, page_data)
    candidates = collect_graph_candidates(G, page_data, threshold)
    candidates.sort(key=lambda x: x[0])

    ocr_slots = {}
    for dist_val, node_id, other_node_id in candidates:
        node_ocr = G.nodes[node_id]['ocr']
        other_ocr = G.nodes[other_node_id]['ocr']

        if node_id not in ocr_slots:
            ocr_slots[node_id] = set()
        if other_node_id not in ocr_slots:
            ocr_slots[other_node_id] = set()

        if other_ocr in ocr_slots[node_id]:
            continue
        if node_ocr in ocr_slots[other_node_id]:
            continue

        G.add_edge(node_id, other_node_id, dist=dist_val)
        ocr_slots[node_id].add(other_ocr)
        ocr_slots[other_node_id].add(node_ocr)

    return G


def get_available_ocrs_on_page(page_data):
    return sum(1 for df in page_data.values() if not df.empty)


def get_overmerge_metrics(G, available_ocrs_on_page):
    components = list(nx.connected_components(G))
    suspicious_components = 0
    suspicious_nodes = 0
    components_with_duplicate_ocr_nodes = 0
    max_consensus_raw = 0

    for comp in components:
        comp_size = len(comp)
        unique_ocr_count = len(set(G.nodes[n]['ocr'] for n in comp))
        max_consensus_raw = max(max_consensus_raw, comp_size)

        if comp_size > available_ocrs_on_page:
            suspicious_components += 1
            suspicious_nodes += comp_size
        if comp_size > unique_ocr_count:
            components_with_duplicate_ocr_nodes += 1

    return {
        'available_ocrs_on_page': available_ocrs_on_page,
        'suspicious_components': suspicious_components,
        'suspicious_nodes': suspicious_nodes,
        'components_with_duplicate_ocr_nodes': components_with_duplicate_ocr_nodes,
        'max_consensus_raw': max_consensus_raw,
    }


def summarize_merge_mode(G, available_ocrs_on_page):
    graph_stats = get_graph_stats(G)
    overmerge_stats = get_overmerge_metrics(G, available_ocrs_on_page)
    return {**graph_stats, **overmerge_stats}

def merge_lines(G, position_method='mean'):
    """Each connected component = one consensus line"""
    results = []
    
    for component in nx.connected_components(G):
        nodes = [G.nodes[n] for n in component]
        
        # # Count unique OCRs in this component
        # ocrs = set(n['ocr'] for n in nodes)
        ocrs = [n['ocr'] for n in nodes]

        # Choose longest text (no priority among OCRs)
        best_text = max(nodes, key=lambda n: len(n['text']))['text']
        
        # Calculate position based on selected method
        rows = [n['row'] for n in nodes]
        cols = [n['col'] for n in nodes]
        
        if position_method == 'median':
            avg_row = np.median(rows)
            avg_col = np.median(cols)
        else:  # mean
            avg_row = np.mean(rows)
            avg_col = np.mean(cols)
        
        results.append({
            'text': best_text,
            'consensus': len(ocrs),
            'ocrs': ','.join(sorted(ocrs)),
            'row': avg_row,
            'col': avg_col
        })
    
    # Lexicographic sort: column first (primary), then row (secondary)
    results.sort(key=lambda x: (x['col'], x['row']))
    
    return results

def get_graph_stats(G):
    """Calculate statistics about the graph structure"""
    components = list(nx.connected_components(G))
    
    consensus_levels = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
    for component in components:
        ocrs = set(G.nodes[n]['ocr'] for n in component)
        level = len(ocrs)
        if level in consensus_levels:
            consensus_levels[level] += 1
    
    return {
        'total_nodes': G.number_of_nodes(),
        'total_edges': G.number_of_edges(),
        'components': len(components),
        'consensus_levels': consensus_levels,
        'avg_component_size': np.mean([len(c) for c in components]) if components else 0
    }

# === NEW: SUBSET/SUPERSET DETECTION FUNCTIONS ===
def find_subset_superset_relationships(merged_lines, min_consensus=3, proximity=5):
    """
    Find pairs of lines where one text is subset/superset of another
    Both lines must have at least min_consensus
    Only checks lines within 'proximity' positions in the sorted list
    
    Args:
        merged_lines: list of merged line dictionaries (already sorted by col, row)
        min_consensus: minimum consensus level required
        proximity: only check lines within +/- this many positions
    
    Returns:
        relationships: list of relationship dictionaries
        line_groups: dict mapping line index to group id
    """
    relationships = []
    line_groups = {}
    group_counter = 0
    
    for i, line_a in enumerate(merged_lines):
        if line_a['consensus'] < min_consensus:
            continue
        
        # Only check lines within proximity range
        start_j = max(0, i - proximity)
        end_j = min(len(merged_lines), i + proximity + 1)
        
        for j in range(start_j, end_j):
            if i == j:  # Skip self-comparison
                continue
            
            line_b = merged_lines[j]
            if line_b['consensus'] < min_consensus:
                continue
            
            text_a = line_a['text'].strip()
            text_b = line_b['text'].strip()
            
            # Check if one is substring of the other
            is_subset = False
            superset_idx = None
            subset_idx = None
            relationship_type = None
            
            if text_a in text_b and text_a != text_b:
                is_subset = True
                superset_idx = j
                subset_idx = i
                relationship_type = f"Line {i+1} ⊂ Line {j+1}"
            elif text_b in text_a and text_a != text_b:
                is_subset = True
                superset_idx = i
                subset_idx = j
                relationship_type = f"Line {j+1} ⊂ Line {i+1}"
            
            if is_subset:
                # Assign to same group (Union-Find logic)
                if i not in line_groups and j not in line_groups:
                    group_counter += 1
                    line_groups[i] = group_counter
                    line_groups[j] = group_counter
                elif i in line_groups and j not in line_groups:
                    line_groups[j] = line_groups[i]
                elif j in line_groups and i not in line_groups:
                    line_groups[i] = line_groups[j]
                elif line_groups[i] != line_groups[j]:
                    # Merge groups
                    old_group = line_groups[j]
                    new_group = line_groups[i]
                    for k in line_groups:
                        if line_groups[k] == old_group:
                            line_groups[k] = new_group
                
                relationships.append({
                    'idx_a': i,
                    'idx_b': j,
                    'line_num_a': i + 1,
                    'line_num_b': j + 1,
                    'text_a': text_a,
                    'text_b': text_b,
                    'superset_idx': superset_idx,
                    'subset_idx': subset_idx,
                    'superset_line_num': superset_idx + 1,
                    'subset_line_num': subset_idx + 1,
                    'relationship': relationship_type,
                    'len_a': len(text_a),
                    'len_b': len(text_b),
                    'distance': abs(i - j)
                })
    
    return relationships, line_groups

# === DYNAMIC THRESHOLD FUNCTIONS ===
def detect_absent_ocrs(G):
    """
    Detect which OCRs are completely absent from the graph
    Returns set of OCRs that contributed to the graph
    """
    ocrs_present = set()
    for node in G.nodes():
        ocrs_present.add(G.nodes[node]['ocr'])
    
    all_ocrs = {'nvidia', 'mineru', 'amazon', 'dpsk_half', 'qwen', 'nano'}
    absent_ocrs = all_ocrs - ocrs_present
    
    return ocrs_present, absent_ocrs

def detect_corrupted_ocrs(merged_lines, low_consensus_threshold=3, corruption_ratio_threshold=0.4):
    """
    Detect which OCRs are producing mostly low-consensus (unreliable) lines
    
    Args:
        merged_lines: list of consensus lines
        low_consensus_threshold: lines with consensus < this are considered low-quality
        corruption_ratio_threshold: if >40% of an OCR's lines are low-consensus, flag as corrupted
    
    Returns:
        corrupted_ocrs: set of OCR names that are corrupted
        ocr_stats: dict with detailed statistics per OCR
    """
    ocr_total_lines = {ocr: 0 for ocr in ['nvidia', 'mineru', 'amazon', 'dpsk_half', 'qwen', 'nano']}
    ocr_low_consensus_lines = {ocr: 0 for ocr in ['nvidia', 'mineru', 'amazon', 'dpsk_half', 'qwen', 'nano']}
    
    for line in merged_lines:
        ocr_list = line['ocrs'].split(',')
        is_low_consensus = line['consensus'] < low_consensus_threshold
        
        for ocr in ocr_list:
            ocr = ocr.strip()
            if ocr in ocr_total_lines:
                ocr_total_lines[ocr] += 1
                if is_low_consensus:
                    ocr_low_consensus_lines[ocr] += 1
    
    # Calculate corruption ratio for each OCR
    ocr_stats = {}
    corrupted_ocrs = set()
    
    for ocr in ocr_total_lines:
        if ocr_total_lines[ocr] > 0:
            corruption_ratio = ocr_low_consensus_lines[ocr] / ocr_total_lines[ocr]
            ocr_stats[ocr] = {
                'total_lines': ocr_total_lines[ocr],
                'low_consensus_lines': ocr_low_consensus_lines[ocr],
                'corruption_ratio': corruption_ratio
            }
            
            if corruption_ratio > corruption_ratio_threshold:
                corrupted_ocrs.add(ocr)
        else:
            ocr_stats[ocr] = {
                'total_lines': 0,
                'low_consensus_lines': 0,
                'corruption_ratio': 0.0
            }
    
    return corrupted_ocrs, ocr_stats

def calculate_dynamic_threshold(ocrs_present, corrupted_ocrs):
    """
    Calculate optimal consensus threshold based on available reliable OCRs
    
    Args:
        ocrs_present: set of OCRs that contributed to this page
        corrupted_ocrs: set of OCRs that are corrupted
    
    Returns:
        threshold: optimal consensus threshold
        available_ocrs: number of reliable OCRs
        reasoning: explanation of the choice
    """
    # Calculate number of reliable OCRs
    reliable_ocrs = ocrs_present - corrupted_ocrs
    available_ocrs = len(reliable_ocrs)
    
    # Dynamic threshold formula: half of available reliable OCRs
    threshold = available_ocrs / 2
    
    # Generate reasoning
    reasoning_parts = []
    if len(corrupted_ocrs) > 0:
        reasoning_parts.append(f"Corrupted: {', '.join(sorted(corrupted_ocrs))}")
    
    absent_ocrs = {'nvidia', 'mineru', 'amazon', 'dpsk_half', 'qwen', 'nano'} - ocrs_present
    if len(absent_ocrs) > 0:
        reasoning_parts.append(f"Absent: {', '.join(sorted(absent_ocrs))}")
    
    if len(reasoning_parts) == 0:
        reasoning = f"All 6 OCRs reliable → threshold {threshold}"
    else:
        reasoning = f"{available_ocrs}/6 reliable OCRs ({'; '.join(reasoning_parts)}) → threshold {threshold}"
    
    return threshold, available_ocrs, reasoning
    """
    Find pairs of lines where one text is subset/superset of another
    Both lines must have at least min_consensus
    Only checks lines within 'proximity' positions in the sorted list
    
    Args:
        merged_lines: list of merged line dictionaries (already sorted by col, row)
        min_consensus: minimum consensus level required
        proximity: only check lines within +/- this many positions
    
    Returns:
        relationships: list of relationship dictionaries
        line_groups: dict mapping line index to group id
    """
    relationships = []
    line_groups = {}
    group_counter = 0
    
    for i, line_a in enumerate(merged_lines):
        if line_a['consensus'] < min_consensus:
            continue
        
        # Only check lines within proximity range
        start_j = max(0, i - proximity)
        end_j = min(len(merged_lines), i + proximity + 1)
        
        for j in range(start_j, end_j):
            if i == j:  # Skip self-comparison
                continue
            
            line_b = merged_lines[j]
            if line_b['consensus'] < min_consensus:
                continue
            
            text_a = line_a['text'].strip()
            text_b = line_b['text'].strip()
            
            # Check if one is substring of the other
            is_subset = False
            superset_idx = None
            subset_idx = None
            relationship_type = None
            
            if text_a in text_b and text_a != text_b:
                is_subset = True
                superset_idx = j
                subset_idx = i
                relationship_type = f"Line {i+1} ⊂ Line {j+1}"
            elif text_b in text_a and text_a != text_b:
                is_subset = True
                superset_idx = i
                subset_idx = j
                relationship_type = f"Line {j+1} ⊂ Line {i+1}"
            
            if is_subset:
                # Assign to same group (Union-Find logic)
                if i not in line_groups and j not in line_groups:
                    group_counter += 1
                    line_groups[i] = group_counter
                    line_groups[j] = group_counter
                elif i in line_groups and j not in line_groups:
                    line_groups[j] = line_groups[i]
                elif j in line_groups and i not in line_groups:
                    line_groups[i] = line_groups[j]
                elif line_groups[i] != line_groups[j]:
                    # Merge groups
                    old_group = line_groups[j]
                    new_group = line_groups[i]
                    for k in line_groups:
                        if line_groups[k] == old_group:
                            line_groups[k] = new_group
                
                relationships.append({
                    'idx_a': i,
                    'idx_b': j,
                    'line_num_a': i + 1,
                    'line_num_b': j + 1,
                    'text_a': text_a,
                    'text_b': text_b,
                    'superset_idx': superset_idx,
                    'subset_idx': subset_idx,
                    'superset_line_num': superset_idx + 1,
                    'subset_line_num': subset_idx + 1,
                    'relationship': relationship_type,
                    'len_a': len(text_a),
                    'len_b': len(text_b),
                    'distance': abs(i - j)
                })
    
    return relationships, line_groups

# === LAYOUT ===
app.layout = html.Div([
    # Header
    html.Div([
        html.H1("OCR Consensus Dashboard - 6 Systems", style={'margin': '0', 'color': 'white'}),
        html.P("Multi-OCR Analysis & Consensus Reconstruction", style={'margin': '5px 0 0 0', 'color': '#ecf0f1'})
    ], style={
        'background': 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
        'padding': '30px',
        'textAlign': 'center',
        'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'
    }),
    
    # Navigation Buttons
    html.Div([
        html.Button('Consensus All Lines', id='btn-tab1', n_clicks=0,
                   style={'margin': '10px', 'padding': '15px 30px', 'fontSize': '16px',
                          'border': 'none', 'borderRadius': '8px', 'cursor': 'pointer',
                          'background': '#667eea', 'color': 'white', 'fontWeight': 'bold',
                          'boxShadow': '0 2px 4px rgba(0,0,0,0.2)', 'transition': 'all 0.3s'}),
        html.Button('Consensus (Text Only)', id='btn-tab2', n_clicks=0,
                   style={'margin': '10px', 'padding': '15px 30px', 'fontSize': '16px',
                          'border': 'none', 'borderRadius': '8px', 'cursor': 'pointer',
                          'background': '#667eea', 'color': 'white', 'fontWeight': 'bold',
                          'boxShadow': '0 2px 4px rgba(0,0,0,0.2)', 'transition': 'all 0.3s'}),
        html.Button('Subset/Superset Analysis', id='btn-tab3', n_clicks=0,
                   style={'margin': '10px', 'padding': '15px 30px', 'fontSize': '16px',
                          'border': 'none', 'borderRadius': '8px', 'cursor': 'pointer',
                          'background': '#e74c3c', 'color': 'white', 'fontWeight': 'bold',
                          'boxShadow': '0 2px 4px rgba(0,0,0,0.2)', 'transition': 'all 0.3s'}),
        html.Button('Evaluation', id='btn-tab4', n_clicks=0,
                   style={'margin': '10px', 'padding': '15px 30px', 'fontSize': '16px',
                          'border': 'none', 'borderRadius': '8px', 'cursor': 'pointer',
                          'background': '#27ae60', 'color': 'white', 'fontWeight': 'bold',
                          'boxShadow': '0 2px 4px rgba(0,0,0,0.2)', 'transition': 'all 0.3s'}),
        html.Button('Line Diff vs RealGT', id='btn-tab9', n_clicks=0,
                   style={'margin': '10px', 'padding': '15px 30px', 'fontSize': '16px',
                          'border': 'none', 'borderRadius': '8px', 'cursor': 'pointer',
                          'background': '#16a085', 'color': 'white', 'fontWeight': 'bold',
                          'boxShadow': '0 2px 4px rgba(0,0,0,0.2)', 'transition': 'all 0.3s'}),
        html.Button('Evaluation vs Amazon', id='btn-tab5', n_clicks=0,
                   style={'margin': '10px', 'padding': '15px 30px', 'fontSize': '16px',
                          'border': 'none', 'borderRadius': '8px', 'cursor': 'pointer',
                          'background': '#1f4e79', 'color': 'white', 'fontWeight': 'bold',
                          'boxShadow': '0 2px 4px rgba(0,0,0,0.2)', 'transition': 'all 0.3s'}),
        html.Button('FP Inspector', id='btn-tab6', n_clicks=0,
                   style={'margin': '10px', 'padding': '15px 30px', 'fontSize': '16px',
                          'border': 'none', 'borderRadius': '8px', 'cursor': 'pointer',
                          'background': '#8e44ad', 'color': 'white', 'fontWeight': 'bold',
                          'boxShadow': '0 2px 4px rgba(0,0,0,0.2)', 'transition': 'all 0.3s'}),
        html.Button('Final Union Dataset', id='btn-tab7', n_clicks=0,
                   style={'margin': '10px', 'padding': '15px 30px', 'fontSize': '16px',
                          'border': 'none', 'borderRadius': '8px', 'cursor': 'pointer',
                          'background': '#c0392b', 'color': 'white', 'fontWeight': 'bold',
                          'boxShadow': '0 2px 4px rgba(0,0,0,0.2)', 'transition': 'all 0.3s'}),
        html.Button('Character Refinement', id='btn-tab8', n_clicks=0,
                   style={'margin': '10px', 'padding': '15px 30px', 'fontSize': '16px',
                          'border': 'none', 'borderRadius': '8px', 'cursor': 'pointer',
                          'background': '#6c5ce7', 'color': 'white', 'fontWeight': 'bold',
                          'boxShadow': '0 2px 4px rgba(0,0,0,0.2)', 'transition': 'all 0.3s'})
    ], style={'textAlign': 'center', 'padding': '20px', 'background': '#f8f9fa'}),
    
    # Content Area
    dcc.Store(id='tab5-job-id', storage_type='memory'),
    html.Div(id='tab-content', style={'padding': '20px', 'maxWidth': '1400px', 'margin': 'auto'})
], style={'fontFamily': 'Arial, sans-serif', 'background': '#f8f9fa', 'minHeight': '100vh'})

# === TAB 1: CONSENSUS RECONSTRUCTION - ALL LINES ===
def create_tab1():
    # Get all available pages
    all_pages = set()
    for df in dataframes_all_types.values():
        if 'page' in df.columns:
            all_pages.update(df['page'].unique())
    all_pages = sorted(list(all_pages))
    
    return html.Div([
        html.H2('Consensus Reconstruction - All Lines', style={'color': '#2c3e50', 'marginBottom': '20px'}),
        
        # Controls
        html.Div([
            html.Div([
                html.Label("Select Page:", style={'fontWeight': 'bold', 'marginBottom': '8px', 'display': 'block'}),
                dcc.Dropdown(
                    id='page-dropdown-all',
                    options=[{'label': f'Page {int(p)}', 'value': p} for p in all_pages],
                    value=all_pages[0] if all_pages else None,
                    clearable=False,
                    style={'width': '200px'}
                )
            ], style={'marginRight': '30px'}),
            
            html.Div([
                html.Label("Distance Threshold:", style={'fontWeight': 'bold', 'marginBottom': '8px', 'display': 'block'}),
                dcc.Slider(
                    id='reconstruction-threshold-all',
                    min=0,
                    max=15,
                    step=1,
                    value=7,
                    marks={i: str(i) for i in range(0, 16, 2)},
                    tooltip={"placement": "bottom"}
                )
            ], style={'flex': '1', 'marginRight': '30px'}),
            
            html.Div([
                html.Label("Position Method:", style={'fontWeight': 'bold', 'marginBottom': '8px', 'display': 'block'}),
                dcc.RadioItems(
                    id='position-method-all',
                    options=[
                        {'label': ' Mean', 'value': 'mean'},
                        {'label': ' Median', 'value': 'median'}
                    ],
                    value='mean',
                    inline=True,
                    style={'display': 'flex', 'gap': '15px'}
                )
            ], style={'minWidth': '150px'})
        ], style={'display': 'flex', 'alignItems': 'flex-end', 'background': 'white', 
                  'padding': '25px', 'borderRadius': '12px', 'boxShadow': '0 2px 8px rgba(0,0,0,0.1)',
                  'marginBottom': '30px'}),
        
        # Graph statistics
        html.Div(id='graph-stats-display-all'),
        
        # Reconstructed text table
        html.Div(id='reconstructed-text-display-all'),
        
        # Page image
        html.Div(id='page-image-display-all'),
        
        # Explanation section
        html.Div([
            html.H3('📖 What This Does', style={'color': '#34495e', 'marginBottom': '15px'}),
            html.P([
                "This tab uses a ",
                html.Strong("graph-based algorithm"),
                " to merge OCR outputs from ",
                html.Strong("six systems (NVIDIA Nemotron, MinerU, Amazon Textract, DPSK Half, Qwen, Nano)"),
                " into a single consensus text reconstruction for all line types."
            ], style={'marginBottom': '10px'}),
            
            html.H4('🔧 How It Works:', style={'color': '#555', 'marginTop': '15px', 'marginBottom': '10px'}),
            html.Ul([
                html.Li([
                    html.Strong("Graph Construction: "),
                    "Each line from each OCR system becomes a node. If two lines from different OCRs are within a distance threshold, they're connected by an edge."
                ]),
                html.Li([
                    html.Strong("Community Detection: "),
                    "Connected components in the graph represent the same logical line detected by multiple OCRs."
                ]),
                html.Li([
                    html.Strong("Text Selection: "),
                    "For each component, the longest text is chosen (no OCR priority)."
                ]),
                html.Li([
                    html.Strong("Position Averaging: "),
                    "The row and column positions are averaged across all nodes in the component."
                ]),
                html.Li([
                    html.Strong("Sorting: "),
                    "Results are sorted by column first, then by row to ensure natural reading order."
                ])
            ], style={'lineHeight': '1.8'}),
            
            html.Div([
                html.Strong("📊 Consensus Levels:", style={'display': 'block', 'marginBottom': '8px'}),
                html.Div([
                    html.Span('●', style={'color': '#e74c3c', 'fontSize': '20px', 'marginRight': '5px'}),
                    html.Span('1 = Single OCR', style={'marginRight': '15px'}),
                    html.Span('●', style={'color': '#f39c12', 'fontSize': '20px', 'marginRight': '5px'}),
                    html.Span('2 = Two OCRs', style={'marginRight': '15px'}),
                    html.Span('●', style={'color': '#3498db', 'fontSize': '20px', 'marginRight': '5px'}),
                    html.Span('3 = Three OCRs', style={'marginRight': '15px'}),
                    html.Span('●', style={'color': '#2ecc71', 'fontSize': '20px', 'marginRight': '5px'}),
                    html.Span('4 = Four OCRs', style={'marginRight': '15px'}),
                    html.Span('●', style={'color': '#9b59b6', 'fontSize': '20px', 'marginRight': '5px'}),
                    html.Span('5 = Five OCRs', style={'marginRight': '15px'}),
                    html.Span('●', style={'color': '#34495e', 'fontSize': '20px', 'marginRight': '5px'}),
                    html.Span('6 = All six OCRs', style={})
                ], style={'display': 'flex', 'flexWrap': 'wrap', 'alignItems': 'center'})
            ], style={'marginTop': '15px', 'padding': '15px', 'background': '#f8f9fa', 'borderRadius': '8px'})
            
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'marginTop': '30px'})
    ])

# === TAB 2: CONSENSUS RECONSTRUCTION - Text Only ===
def create_tab2():
    # Get all available pages
    all_pages = set()
    for df in dataframes_num_char_excluded.values():
        if 'page' in df.columns:
            all_pages.update(df['page'].unique())
    all_pages = sorted(list(all_pages))
    
    return html.Div([
        html.H2('Consensus Reconstruction (Text Only)', style={'color': '#2c3e50', 'marginBottom': '20px'}),
        
        # Controls
        html.Div([
            html.Div([
                html.Label("Select Page:", style={'fontWeight': 'bold', 'marginBottom': '8px', 'display': 'block'}),
                dcc.Dropdown(
                    id='page-dropdown-text',
                    options=[{'label': f'Page {int(p)}', 'value': p} for p in all_pages],
                    value=all_pages[0] if all_pages else None,
                    clearable=False,
                    style={'width': '200px'}
                )
            ], style={'marginRight': '30px'}),
            
            html.Div([
                html.Label("Distance Threshold:", style={'fontWeight': 'bold', 'marginBottom': '8px', 'display': 'block'}),
                dcc.Slider(
                    id='reconstruction-threshold-text',
                    min=1,
                    max=15,
                    step=1,
                    value=5,
                    marks={i: str(i) for i in range(1, 16, 2)},
                    tooltip={"placement": "bottom"}
                )
            ], style={'flex': '1', 'marginRight': '30px'}),
            
            html.Div([
                html.Label("Position Method:", style={'fontWeight': 'bold', 'marginBottom': '8px', 'display': 'block'}),
                dcc.RadioItems(
                    id='position-method-text',
                    options=[
                        {'label': ' Mean', 'value': 'mean'},
                        {'label': ' Median', 'value': 'median'}
                    ],
                    value='mean',
                    inline=True,
                    style={'display': 'flex', 'gap': '15px'}
                )
            ], style={'minWidth': '170px', 'marginRight': '30px'}),

            html.Div([
                html.Label("Merge State:", style={'fontWeight': 'bold', 'marginBottom': '8px', 'display': 'block'}),
                dcc.Dropdown(
                    id='merge-mode-text',
                    options=[
                        {'label': 'State 1: Original (over-merging exists)', 'value': 'original'},
                        {'label': 'State 2: Approach A - Strict Split (two-stage)', 'value': 'strict_split'},
                        {'label': 'State 3: Approach B - Closest Partner (single-stage)', 'value': 'closest_partner'}
                    ],
                    value='original',
                    clearable=False,
                    style={'minWidth': '430px'}
                )
            ], style={'minWidth': '320px'})
        ], style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '10px', 'alignItems': 'flex-end', 'background': 'white',
                  'padding': '25px', 'borderRadius': '12px', 'boxShadow': '0 2px 8px rgba(0,0,0,0.1)',
                  'marginBottom': '30px'}),
        
        # Graph statistics
        html.Div(id='graph-stats-display-text'),
        
        # Reconstructed text table
        html.Div(id='reconstructed-text-display-text'),
        
        # Page image
        html.Div(id='page-image-display-text'),
        
        # Explanation section
        html.Div([
            html.H3('📖 What This Does', style={'color': '#34495e', 'marginBottom': '15px'}),
            html.P([
                "This tab uses the same ",
                html.Strong("graph-based algorithm"),
                " but processes ",
                html.Strong("Text Only"),
                " — lines containing numbers and special characters have been excluded."
            ], style={'marginBottom': '10px'}),
            
            html.H4('🔧 How It Works:', style={'color': '#555', 'marginTop': '15px', 'marginBottom': '10px'}),
            html.Ul([
                html.Li([
                    html.Strong("Filtered Input: "),
                    "Only lines that passed the number and special character exclusion filter are used as input."
                ]),
                html.Li([
                    html.Strong("Graph Construction: "),
                    "Each text line from each OCR system becomes a node. Matches within threshold create edges."
                ]),
                html.Li([
                    html.Strong("Community Detection: "),
                    "Connected components represent the same logical line."
                ]),
                html.Li([
                    html.Strong("State 1 - Original: "),
                    "Builds the graph directly from nearest-line matches. This can over-merge similar GT lines."
                ]),
                html.Li([
                    html.Strong("State 2 - Approach A (Strict Split): "),
                    "Starts from the original graph, then re-splits suspicious components using stricter edge distance (<=2)."
                ]),
                html.Li([
                    html.Strong("State 3 - Approach B (Closest Partner): "),
                    "Builds graph in one stage, allowing each node at most one partner per OCR (closest first)."
                ]),
                html.Li([
                    html.Strong("Text Selection: "),
                    "Longest text from each component is chosen."
                ]),
                html.Li([
                    html.Strong("Sorting: "),
                    "Results sorted by column then row for natural reading order."
                ])
            ], style={'lineHeight': '1.8'}),
            
            html.Div([
                html.Strong("📊 Consensus Levels:", style={'display': 'block', 'marginBottom': '8px'}),
                html.Div([
                    html.Span('●', style={'color': '#e74c3c', 'fontSize': '20px', 'marginRight': '5px'}),
                    html.Span('1 = Single OCR', style={'marginRight': '15px'}),
                    html.Span('●', style={'color': '#f39c12', 'fontSize': '20px', 'marginRight': '5px'}),
                    html.Span('2 = Two OCRs', style={'marginRight': '15px'}),
                    html.Span('●', style={'color': '#3498db', 'fontSize': '20px', 'marginRight': '5px'}),
                    html.Span('3 = Three OCRs', style={'marginRight': '15px'}),
                    html.Span('●', style={'color': '#2ecc71', 'fontSize': '20px', 'marginRight': '5px'}),
                    html.Span('4 = Four OCRs', style={'marginRight': '15px'}),
                    html.Span('●', style={'color': '#9b59b6', 'fontSize': '20px', 'marginRight': '5px'}),
                    html.Span('5 = Five OCRs', style={'marginRight': '15px'}),
                    html.Span('●', style={'color': '#34495e', 'fontSize': '20px', 'marginRight': '5px'}),
                    html.Span('6 = All six OCRs', style={})
                ], style={'display': 'flex', 'flexWrap': 'wrap', 'alignItems': 'center'})
            ], style={'marginTop': '15px', 'padding': '15px', 'background': '#f8f9fa', 'borderRadius': '8px'})
            
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'marginTop': '30px'})
    ])

# === NEW TAB 3: SUBSET/SUPERSET ANALYSIS ===
def create_tab3():
    # Get all available pages
    all_pages = set()
    for df in dataframes_num_char_excluded.values():
        if 'page' in df.columns:
            all_pages.update(df['page'].unique())
    all_pages = sorted(list(all_pages))
    
    return html.Div([
        html.H2('🔍 Subset/Superset Analysis (Text Only)', 
               style={'color': '#e74c3c', 'marginBottom': '20px'}),
        
        # Controls
        html.Div([
            html.Div([
                html.Label("Select Page:", style={'fontWeight': 'bold', 'marginBottom': '8px', 'display': 'block'}),
                dcc.Dropdown(
                    id='page-dropdown-subset',
                    options=[{'label': f'Page {int(p)}', 'value': p} for p in all_pages],
                    value=all_pages[0] if all_pages else None,
                    clearable=False,
                    style={'width': '200px'}
                )
            ], style={'marginRight': '30px'}),
            
            html.Div([
                html.Label("Distance Threshold:", style={'fontWeight': 'bold', 'marginBottom': '8px', 'display': 'block'}),
                dcc.Slider(
                    id='reconstruction-threshold-subset',
                    min=1,
                    max=15,
                    step=1,
                    value=5,
                    marks={i: str(i) for i in range(1, 16, 2)},
                    tooltip={"placement": "bottom"}
                )
            ], style={'flex': '1', 'marginRight': '30px'}),
            
            html.Div([
                html.Label("Proximity Range:", style={'fontWeight': 'bold', 'marginBottom': '8px', 'display': 'block'}),
                dcc.Slider(
                    id='proximity-slider-subset',
                    min=1,
                    max=20,
                    step=1,
                    value=5,
                    marks={i: str(i) for i in [1, 5, 10, 15, 20]},
                    tooltip={"placement": "bottom", "always_visible": True}
                )
            ], style={'flex': '1', 'marginRight': '30px'}),
            
            html.Div([
                html.Label("Minimum Consensus:", style={'fontWeight': 'bold', 'marginBottom': '8px', 'display': 'block'}),
                dcc.Dropdown(
                    id='min-consensus-subset',
                    options=[{'label': f'{i} OCRs', 'value': i} for i in range(2, 7)],
                    value=3,
                    clearable=False,
                    style={'width': '150px'}
                )
            ], style={'marginRight': '30px'}),
            
            html.Div([
                html.Label("Position Method:", style={'fontWeight': 'bold', 'marginBottom': '8px', 'display': 'block'}),
                dcc.RadioItems(
                    id='position-method-subset',
                    options=[
                        {'label': ' Mean', 'value': 'mean'},
                        {'label': ' Median', 'value': 'median'}
                    ],
                    value='mean',
                    inline=True,
                    style={'display': 'flex', 'gap': '15px'}
                )
            ], style={'minWidth': '150px'})
        ], style={'display': 'flex', 'alignItems': 'flex-end', 'background': 'white', 
                  'padding': '25px', 'borderRadius': '12px', 'boxShadow': '0 2px 8px rgba(0,0,0,0.1)',
                  'marginBottom': '30px'}),
        
        # Summary statistics
        html.Div(id='subset-stats-display'),
        
        # Relationship pairs table
        html.Div(id='subset-pairs-display'),
        
        # Full reconstructed text with labeling
        html.Div(id='subset-full-text-display'),
        
        # Page image
        html.Div(id='page-image-display-subset'),
        
        # Explanation section
        html.Div([
            html.H3('📖 What This Does', style={'color': '#34495e', 'marginBottom': '15px'}),
            html.P([
                "This tab identifies ",
                html.Strong("subset/superset relationships"),
                " between consensus lines that are ",
                html.Strong("spatially close to each other"),
                ". It finds pairs where one line's text is completely contained within another, but only checks lines within a proximity range."
            ], style={'marginBottom': '10px'}),
            
            html.H4('🎯 Detection Logic:', style={'color': '#555', 'marginTop': '15px', 'marginBottom': '10px'}),
            html.Ul([
                html.Li([
                    html.Strong("Spatial Ordering: "),
                    "Lines are already sorted by (column, row) position from the graph reconstruction."
                ]),
                html.Li([
                    html.Strong("Proximity Constraint: "),
                    "For each line at position i, only check lines within [i-proximity, i+proximity] range (default: ±5 positions)."
                ]),
                html.Li([
                    html.Strong("Consensus Filter: "),
                    "Only lines with consensus ≥ minimum threshold are analyzed (default: 3 OCRs)."
                ]),
                html.Li([
                    html.Strong("Substring Detection: "),
                    "Within the proximity range, check if text_a is substring of text_b or vice versa."
                ]),
                html.Li([
                    html.Strong("Group Assignment: "),
                    "Lines with subset/superset relationships are grouped together with a Group ID."
                ])
            ], style={'lineHeight': '1.8'}),
            
            html.Div([
                html.Strong("🏷️ Table Indicators:", style={'display': 'block', 'marginBottom': '8px'}),
                html.Div([
                    html.Div([
                        html.Span('🔴 Group ID: ', style={'fontWeight': 'bold', 'marginRight': '5px'}),
                        html.Span('Lines with same ID are related')
                    ], style={'marginBottom': '5px'}),
                    html.Div([
                        html.Span('📏 Distance: ', style={'fontWeight': 'bold', 'marginRight': '5px'}),
                        html.Span('Number of positions apart in sorted order')
                    ], style={'marginBottom': '5px'}),
                    html.Div([
                        html.Span('⊃ Superset: ', style={'fontWeight': 'bold', 'marginRight': '5px'}),
                        html.Span('Longer text containing the other')
                    ], style={'marginBottom': '5px'}),
                    html.Div([
                        html.Span('⊂ Subset: ', style={'fontWeight': 'bold', 'marginRight': '5px'}),
                        html.Span('Shorter text contained in the other')
                    ])
                ])
            ], style={'marginTop': '15px', 'padding': '15px', 'background': '#fff5f5', 
                     'borderRadius': '8px', 'borderLeft': '4px solid #e74c3c'})
            
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'marginTop': '30px'})
    ])

# === TAB 4: Evaluation vs RealGT ===
TAB4_DIRECT_OCR_OPTIONS = ["amazon", "nvidia", "mineru", "dpsk_half", "qwen", "nano"]
TAB4_CONSENSUS_OPTIONS = ["dynamic", "fixed5", "amazon_mineru_fixed2"]
TAB4_CONSENSUS_LABELS = {
    "dynamic": "Consensus (dynamic)",
    "fixed5": "Consensus (fixed=5)",
    "amazon_mineru_fixed2": "Consensus (Amazon+MinerU, fixed=2)",
}


def tab4_get_real_gt_pages():
    if real_gt.empty:
        return []
    return sorted(int(page) for page in real_gt["page"].dropna().unique())


def tab4_build_page_data_for_worker_all_types(page_num):
    """Build per-page OCR payload for Tab 4 from *_all_types datasets."""
    page_payload = {
        "nvidia": df_nvidia_all_types[df_nvidia_all_types["page"] == page_num].copy(),
        "mineru": df_mineru_all_types[df_mineru_all_types["page"] == page_num].copy(),
        "amazon": vdf_all_types[vdf_all_types["page"] == page_num].copy(),
        "dpsk_half": df_half_all_types[df_half_all_types["page"] == page_num].copy(),
        "qwen": df_qwen_all_types[df_qwen_all_types["page"] == page_num].copy(),
        "nano": df_nano_all_types[df_nano_all_types["page"] == page_num].copy(),
    }
    return page_payload


def tab4_group_records_by_column(records):
    grouped = {}
    for record in records:
        column_value = safe_int(record.get("column"))
        if column_value is None:
            continue
        grouped.setdefault(int(column_value), []).append(record)
    return grouped


def tab4_build_gt_records_for_page(page_num):
    page_df = real_gt[real_gt["page"] == int(page_num)].copy()
    records = []
    if page_df.empty:
        return records

    for _, row in page_df.iterrows():
        column_value = safe_int(row.get("column"))
        if column_value is None:
            continue
        text_raw = str(row.get("true_line", "") or "").strip()
        text_norm = normalize_tab5_compare_text(text_raw)
        if not text_norm:
            continue
        row_value = safe_float(row.get("row"), default=np.nan)
        records.append({
            "column": int(column_value),
            "row": float(row_value) if not np.isnan(row_value) else np.nan,
            "text_raw": text_raw,
            "text_norm": text_norm,
        })
    return records


def tab4_collect_direct_ocr_records_for_page(page_data, ocr_name):
    ocr_key = str(ocr_name or "").strip().lower()
    ocr_df = page_data.get(ocr_key, pd.DataFrame())
    records = []
    if ocr_df is None or ocr_df.empty:
        return records

    for _, row in ocr_df.iterrows():
        column_value = safe_int(row.get("column"))
        if column_value is None:
            continue
        text_raw = str(row.get("line", "") or "").strip()
        text_norm = normalize_tab5_compare_text(text_raw)
        if not text_norm:
            continue
        row_value = safe_float(row.get("row"), default=np.nan)
        records.append({
            "column": int(column_value),
            "row": float(row_value) if not np.isnan(row_value) else np.nan,
            "text_raw": text_raw,
            "text_norm": text_norm,
        })
    return records


def tab4_collect_consensus_records_for_page(merged_lines, consensus_mode, dynamic_threshold):
    mode = str(consensus_mode or "dynamic").strip().lower()
    if mode not in {"dynamic", "fixed5", "amazon_mineru_fixed2"}:
        mode = "dynamic"

    if mode == "dynamic":
        selected_lines = [line for line in merged_lines if line.get("consensus", 0) > dynamic_threshold]
        selection_rule = f"consensus > {dynamic_threshold:.2f}"
    elif mode == "fixed5":
        selected_lines = [line for line in merged_lines if line.get("consensus") == 5]
        selection_rule = "consensus == 5"
    else:
        # Only valid for merged lines built from Amazon+MinerU subset
        selected_lines = [line for line in merged_lines if line.get("consensus") == 2]
        selection_rule = "amazon+mineru only; consensus == 2"

    records = []
    for line in selected_lines:
        column_value = safe_int(line.get("col"))
        if column_value is None:
            continue
        text_raw = str(line.get("text", "") or "").strip()
        text_norm = normalize_tab5_compare_text(text_raw)
        if not text_norm:
            continue
        row_value = safe_float(line.get("row"), default=np.nan)
        records.append({
            "column": int(column_value),
            "row": float(row_value) if not np.isnan(row_value) else np.nan,
            "text_raw": text_raw,
            "text_norm": text_norm,
        })
    return records, selection_rule


def tab4_collect_consensus_amazon_mineru_records_for_page(page_data, threshold, position_method):
    """Consensus using only Amazon + MinerU, then select consensus == 2."""
    subset_page_data = {
        "amazon": page_data.get("amazon", pd.DataFrame()),
        "mineru": page_data.get("mineru", pd.DataFrame()),
    }
    G_subset = build_graph_closest_partner(subset_page_data, threshold)
    merged_subset = merge_lines(G_subset, position_method)
    return tab4_collect_consensus_records_for_page(
        merged_lines=merged_subset,
        consensus_mode="amazon_mineru_fixed2",
        dynamic_threshold=np.nan,
    )


def tab4_match_predictions_to_gt(
    pred_records,
    gt_records,
    matching_mode="fuzzy",
    fuzzy_threshold=0.90,
    row_decay=6.0,
):
    matching_mode = str(matching_mode or "fuzzy").strip().lower()
    if matching_mode not in {"exact", "fuzzy"}:
        matching_mode = "fuzzy"

    fuzzy_threshold = max(0.0, min(1.0, float(fuzzy_threshold if fuzzy_threshold is not None else 0.90)))
    row_decay = max(0.5, float(row_decay if row_decay is not None else 6.0))

    if not pred_records and not gt_records:
        return {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "mean_similarity": np.nan,
            "row_mae": np.nan,
            "matched_with_row": 0,
            "extra_prediction_sample": "",
            "missing_gt_sample": "",
        }

    used_gt = set()
    matched = []
    ratio_cache = {}

    for pred_idx, pred in enumerate(pred_records):
        pred_norm = pred.get("text_norm", "")
        if not pred_norm:
            continue

        best_gt_idx = None
        best_similarity = 0.0
        best_row_gap = np.nan
        best_score = -1.0

        for gt_idx, gt in enumerate(gt_records):
            if gt_idx in used_gt:
                continue

            gt_norm = gt.get("text_norm", "")
            if not gt_norm:
                continue

            if matching_mode == "exact":
                similarity = 1.0 if pred_norm == gt_norm else 0.0
                if similarity < 1.0:
                    continue
            else:
                similarity = tab5_similarity_ratio(pred_norm, gt_norm, ratio_cache)
                if similarity < fuzzy_threshold:
                    continue

            pred_row = pred.get("row", np.nan)
            gt_row = gt.get("row", np.nan)
            if np.isnan(pred_row) or np.isnan(gt_row):
                row_gap = np.nan
                row_score = 0.5
            else:
                row_gap = abs(float(pred_row) - float(gt_row))
                row_score = 1.0 / (1.0 + (row_gap / row_decay))

            score = 0.92 * float(similarity) + 0.08 * float(row_score)
            if score > best_score:
                best_score = score
                best_similarity = float(similarity)
                best_row_gap = row_gap
                best_gt_idx = gt_idx

        if best_gt_idx is not None:
            used_gt.add(best_gt_idx)
            matched.append({
                "pred_idx": pred_idx,
                "gt_idx": best_gt_idx,
                "similarity": best_similarity,
                "row_gap": best_row_gap,
            })

    tp = int(len(matched))
    fp = int(max(len(pred_records) - tp, 0))
    fn = int(max(len(gt_records) - tp, 0))
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    f1 = safe_ratio(2 * precision * recall, precision + recall)

    matched_sims = [m["similarity"] for m in matched]
    row_gaps = [m["row_gap"] for m in matched if not np.isnan(m["row_gap"])]

    matched_pred_idx = {m["pred_idx"] for m in matched}
    matched_gt_idx = {m["gt_idx"] for m in matched}

    extra_samples = [
        str(pred_records[idx].get("text_raw", "")).strip()
        for idx in range(len(pred_records))
        if idx not in matched_pred_idx and str(pred_records[idx].get("text_raw", "")).strip()
    ][:4]
    missing_samples = [
        str(gt_records[idx].get("text_raw", "")).strip()
        for idx in range(len(gt_records))
        if idx not in matched_gt_idx and str(gt_records[idx].get("text_raw", "")).strip()
    ][:4]

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mean_similarity": float(np.mean(matched_sims)) if matched_sims else np.nan,
        "row_mae": float(np.mean(row_gaps)) if row_gaps else np.nan,
        "matched_with_row": int(len(row_gaps)),
        "extra_prediction_sample": " | ".join(extra_samples),
        "missing_gt_sample": " | ".join(missing_samples),
    }


def create_tab4():
    """Create Evaluation tab using RealGT line-level truth."""
    gt_pages = tab4_get_real_gt_pages()
    page_options = [{"label": "All GT pages", "value": "all"}]
    page_options.extend(
        [{"label": f"Page {page_num}", "value": int(page_num)} for page_num in gt_pages]
    )

    return html.Div([
        html.H2("Evaluation vs RealGT", style={"color": "#27ae60", "marginBottom": "18px"}),
        html.P(
            "Compares direct OCR datasets and consensus outputs against RealGT.csv "
            "(page, column, row, true_line). Includes overall ranking plus optional page drilldown.",
            style={"color": "#555", "marginBottom": "18px"},
        ),

        html.Div([
            html.Div([
                html.Label("Direct OCR datasets:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="tab4-direct-ocrs",
                    options=[{"label": get_tab5_ocr_display_name(k), "value": k} for k in TAB4_DIRECT_OCR_OPTIONS],
                    value=TAB4_DIRECT_OCR_OPTIONS.copy(),
                    multi=True,
                    clearable=False,
                    style={"width": "320px"},
                ),
            ], style={"marginRight": "25px", "minWidth": "300px"}),

            html.Div([
                html.Label("Consensus methods:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Checklist(
                    id="tab4-consensus-modes",
                    options=[{"label": TAB4_CONSENSUS_LABELS[m], "value": m} for m in TAB4_CONSENSUS_OPTIONS],
                    value=TAB4_CONSENSUS_OPTIONS.copy(),
                    inline=False,
                    style={"display": "grid", "rowGap": "6px"},
                ),
            ], style={"marginRight": "25px", "minWidth": "220px"}),

            html.Div([
                html.Label("Matching mode:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="tab4-matching-mode",
                    options=[
                        {"label": " Exact", "value": "exact"},
                        {"label": " Fuzzy", "value": "fuzzy"},
                    ],
                    value="fuzzy",
                    inline=True,
                    style={"display": "flex", "gap": "15px"},
                ),
            ], style={"marginRight": "25px", "minWidth": "190px"}),

            html.Div([
                html.Label("Fuzzy threshold:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab4-fuzzy-threshold",
                    min=0.70,
                    max=1.00,
                    step=0.01,
                    value=0.90,
                    marks={0.70: "0.70", 0.80: "0.80", 0.90: "0.90", 1.00: "1.00"},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "260px"}),
        ], style={"display": "flex", "flexWrap": "wrap", "rowGap": "16px", "alignItems": "flex-end",
                  "background": "white", "padding": "20px 25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "18px"}),

        html.Div([
            html.Div([
                html.Label("Consensus distance threshold:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab4-distance-threshold",
                    min=1,
                    max=15,
                    step=1,
                    value=5,
                    marks={i: str(i) for i in range(1, 16, 2)},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "marginRight": "25px", "minWidth": "280px"}),

            html.Div([
                html.Label("Position method:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="tab4-position-method",
                    options=[
                        {"label": " Mean", "value": "mean"},
                        {"label": " Median", "value": "median"},
                    ],
                    value="median",
                    inline=True,
                    style={"display": "flex", "gap": "15px"},
                ),
            ], style={"minWidth": "190px", "marginRight": "25px"}),

            html.Div([
                html.Label("Page drilldown:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="tab4-page-focus",
                    options=page_options,
                    value="all",
                    clearable=False,
                    style={"width": "210px"},
                ),
            ], style={"marginRight": "25px"}),

            html.Div([
                html.Button(
                    "Run RealGT Evaluation",
                    id="btn-calculate-tab4-realgt",
                    n_clicks=0,
                    style={
                        "padding": "11px 24px",
                        "fontSize": "15px",
                        "fontWeight": "bold",
                        "background": "#27ae60",
                        "color": "white",
                        "border": "none",
                        "borderRadius": "8px",
                        "cursor": "pointer",
                        "marginTop": "24px",
                    },
                ),
            ]),
        ], style={"display": "flex", "flexWrap": "wrap", "rowGap": "16px", "alignItems": "flex-end",
                  "background": "white", "padding": "20px 25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"}),

        dcc.Loading(
            id="loading-hustru",
            type="default",
            children=[
                html.Div(id="hustru-summary-stats"),
                html.Div(id="hustru-plots-display"),
                html.Div(id="hustru-detailed-table"),
            ],
        ),
    ])

# === TAB 9: Line-Level Diff vs RealGT ===
TAB9_STATUS_ORDER = {
    "matched": 0,
    "missing_gt": 1,
    "extra_prediction": 2,
}
TAB9_STATUS_LABELS = {
    "matched": "Matched",
    "missing_gt": "Missing In Prediction",
    "extra_prediction": "Extra Prediction",
}


def tab9_compact_line_diff(gt_text, pred_text, max_len=240):
    gt_text = "" if gt_text is None else str(gt_text)
    pred_text = "" if pred_text is None else str(pred_text)
    if not gt_text and not pred_text:
        return ""

    diff_parts = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, gt_text, pred_text).get_opcodes():
        gt_chunk = gt_text[i1:i2]
        pred_chunk = pred_text[j1:j2]
        if tag == "equal":
            diff_parts.append(gt_chunk)
        elif tag == "replace":
            if gt_chunk and pred_chunk:
                diff_parts.append(f"[{gt_chunk}->{pred_chunk}]")
            elif gt_chunk:
                diff_parts.append(f"[-{gt_chunk}-]")
            elif pred_chunk:
                diff_parts.append(f"[+{pred_chunk}+]")
        elif tag == "delete":
            diff_parts.append(f"[-{gt_chunk}-]")
        elif tag == "insert":
            diff_parts.append(f"[+{pred_chunk}+]")

    compact = re.sub(r"\s+", " ", "".join(diff_parts)).strip()
    if len(compact) > max_len:
        return compact[: max_len - 3] + "..."
    return compact


def tab9_match_predictions_to_gt_with_details(
    pred_records,
    gt_records,
    page_num,
    column_num,
    method_label,
    selection_rule,
    matching_mode="fuzzy",
    fuzzy_threshold=0.90,
    row_decay=6.0,
):
    matching_mode = str(matching_mode or "fuzzy").strip().lower()
    if matching_mode not in {"exact", "fuzzy"}:
        matching_mode = "fuzzy"

    fuzzy_threshold = max(0.0, min(1.0, float(fuzzy_threshold if fuzzy_threshold is not None else 0.90)))
    row_decay = max(0.5, float(row_decay if row_decay is not None else 6.0))

    used_gt = set()
    matched_pairs = []
    ratio_cache = {}

    for pred_idx, pred in enumerate(pred_records):
        pred_norm = str(pred.get("text_norm", "") or "").strip()
        if not pred_norm:
            continue

        best_gt_idx = None
        best_similarity = 0.0
        best_row_gap = np.nan
        best_row_score = 0.5
        best_match_score = -1.0

        for gt_idx, gt in enumerate(gt_records):
            if gt_idx in used_gt:
                continue

            gt_norm = str(gt.get("text_norm", "") or "").strip()
            if not gt_norm:
                continue

            if matching_mode == "exact":
                similarity = 1.0 if pred_norm == gt_norm else 0.0
                if similarity < 1.0:
                    continue
            else:
                similarity = tab5_similarity_ratio(pred_norm, gt_norm, ratio_cache)
                if similarity < fuzzy_threshold:
                    continue

            pred_row = pred.get("row", np.nan)
            gt_row = gt.get("row", np.nan)
            if np.isnan(pred_row) or np.isnan(gt_row):
                row_gap = np.nan
                row_score = 0.5
            else:
                row_gap = abs(float(pred_row) - float(gt_row))
                row_score = 1.0 / (1.0 + (row_gap / row_decay))

            match_score = 0.92 * float(similarity) + 0.08 * float(row_score)
            if match_score > best_match_score:
                best_match_score = match_score
                best_similarity = float(similarity)
                best_row_gap = row_gap
                best_row_score = float(row_score)
                best_gt_idx = gt_idx

        if best_gt_idx is not None:
            used_gt.add(best_gt_idx)
            matched_pairs.append({
                "pred_idx": pred_idx,
                "gt_idx": best_gt_idx,
                "similarity": best_similarity,
                "row_gap": best_row_gap,
                "row_score": best_row_score,
                "match_score": float(best_match_score),
            })

    matched_pred_idx = {item["pred_idx"] for item in matched_pairs}
    matched_gt_idx = {item["gt_idx"] for item in matched_pairs}
    detail_records = []

    for item in matched_pairs:
        pred = pred_records[item["pred_idx"]]
        gt = gt_records[item["gt_idx"]]
        gt_text = str(gt.get("text_raw", "") or "").strip()
        pred_text = str(pred.get("text_raw", "") or "").strip()
        detail_records.append({
            "page": int(page_num),
            "column": int(column_num),
            "status": "matched",
            "status_label": TAB9_STATUS_LABELS["matched"],
            "method_label": method_label,
            "selection_rule": selection_rule,
            "gt_row": gt.get("row", np.nan),
            "pred_row": pred.get("row", np.nan),
            "row_gap": item["row_gap"],
            "row_score": item["row_score"],
            "similarity": item["similarity"],
            "match_score": item["match_score"],
            "is_exact": bool(item["similarity"] >= 0.9999),
            "gt_text": gt_text,
            "pred_text": pred_text,
            "diff_preview": tab9_compact_line_diff(gt_text, pred_text),
        })

    for gt_idx, gt in enumerate(gt_records):
        if gt_idx in matched_gt_idx:
            continue
        gt_text = str(gt.get("text_raw", "") or "").strip()
        detail_records.append({
            "page": int(page_num),
            "column": int(column_num),
            "status": "missing_gt",
            "status_label": TAB9_STATUS_LABELS["missing_gt"],
            "method_label": method_label,
            "selection_rule": selection_rule,
            "gt_row": gt.get("row", np.nan),
            "pred_row": np.nan,
            "row_gap": np.nan,
            "row_score": np.nan,
            "similarity": np.nan,
            "match_score": np.nan,
            "is_exact": False,
            "gt_text": gt_text,
            "pred_text": "",
            "diff_preview": f"GT only: {gt_text[:180]}",
        })

    for pred_idx, pred in enumerate(pred_records):
        if pred_idx in matched_pred_idx:
            continue
        pred_text = str(pred.get("text_raw", "") or "").strip()
        detail_records.append({
            "page": int(page_num),
            "column": int(column_num),
            "status": "extra_prediction",
            "status_label": TAB9_STATUS_LABELS["extra_prediction"],
            "method_label": method_label,
            "selection_rule": selection_rule,
            "gt_row": np.nan,
            "pred_row": pred.get("row", np.nan),
            "row_gap": np.nan,
            "row_score": np.nan,
            "similarity": np.nan,
            "match_score": np.nan,
            "is_exact": False,
            "gt_text": "",
            "pred_text": pred_text,
            "diff_preview": f"Prediction only: {pred_text[:180]}",
        })

    stats = {
        "tp": int(len(matched_pairs)),
        "fp": int(max(len(pred_records) - len(matched_pairs), 0)),
        "fn": int(max(len(gt_records) - len(matched_pairs), 0)),
        "exact_matches": int(sum(1 for item in matched_pairs if item["similarity"] >= 0.9999)),
        "matched_sim_mean": (
            float(np.mean([item["similarity"] for item in matched_pairs]))
            if matched_pairs else np.nan
        ),
    }
    return detail_records, stats


def tab9_collect_prediction_records_for_page(
    page_num,
    prediction_source,
    direct_ocr,
    consensus_mode,
    threshold,
    position_method,
):
    page_data = tab4_build_page_data_for_worker_all_types(page_num)
    source_mode = str(prediction_source or "direct").strip().lower()
    if source_mode not in {"direct", "consensus"}:
        source_mode = "direct"

    if source_mode == "direct":
        ocr_name = str(direct_ocr or "amazon").strip().lower()
        if ocr_name not in TAB4_DIRECT_OCR_OPTIONS:
            ocr_name = "amazon"
        records = tab4_collect_direct_ocr_records_for_page(page_data, ocr_name)
        return (
            records,
            f"Direct OCR - {get_tab5_ocr_display_name(ocr_name)}",
            f"dataset == {ocr_name}",
            np.nan,
        )

    mode = str(consensus_mode or "dynamic").strip().lower()
    if mode not in {"dynamic", "fixed5"}:
        mode = "dynamic"
    threshold_value = safe_float(threshold, default=5.0)
    position_mode = str(position_method or "median").strip().lower()
    if position_mode not in {"mean", "median"}:
        position_mode = "median"

    G = build_graph_closest_partner(page_data, threshold_value)
    merged_lines = merge_lines(G, position_mode)
    ocrs_present, _absent_ocrs = detect_absent_ocrs(G)
    corrupted_ocrs, _ocr_stats = detect_corrupted_ocrs(merged_lines)
    dynamic_threshold, _available_ocrs, _reasoning = calculate_dynamic_threshold(
        ocrs_present, corrupted_ocrs
    )
    records, selection_rule = tab4_collect_consensus_records_for_page(
        merged_lines=merged_lines,
        consensus_mode=mode,
        dynamic_threshold=dynamic_threshold,
    )
    return (
        records,
        TAB4_CONSENSUS_LABELS.get(mode, f"Consensus ({mode})"),
        selection_rule,
        float(dynamic_threshold) if mode == "dynamic" else np.nan,
    )


def create_tab9():
    gt_pages = tab4_get_real_gt_pages()
    page_options = [{"label": "All GT pages", "value": "all"}]
    page_options.extend(
        [{"label": f"Page {page_num}", "value": int(page_num)} for page_num in gt_pages]
    )

    return html.Div([
        html.H2("Line Diff vs RealGT", style={"color": "#16a085", "marginBottom": "18px"}),
        html.P(
            "Shows line-level differences against RealGT.csv for all GT pages. "
            "You can compare either one direct OCR dataset or one consensus method.",
            style={"color": "#555", "marginBottom": "18px"},
        ),

        html.Div([
            html.Div([
                html.Label("Prediction source:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="tab9-source-mode",
                    options=[
                        {"label": "Direct OCR", "value": "direct"},
                        {"label": "Consensus", "value": "consensus"},
                    ],
                    value="direct",
                    clearable=False,
                    style={"width": "210px"},
                ),
            ], style={"marginRight": "25px", "minWidth": "210px"}),

            html.Div([
                html.Label("Direct OCR:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="tab9-direct-ocr",
                    options=[{"label": get_tab5_ocr_display_name(k), "value": k} for k in TAB4_DIRECT_OCR_OPTIONS],
                    value="amazon",
                    clearable=False,
                    style={"width": "260px"},
                ),
            ], style={"marginRight": "25px", "minWidth": "250px"}),

            html.Div([
                html.Label("Consensus mode:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="tab9-consensus-mode",
                    options=[
                        {"label": " Dynamic", "value": "dynamic"},
                        {"label": " Fixed=5", "value": "fixed5"},
                    ],
                    value="dynamic",
                    inline=True,
                    style={"display": "flex", "gap": "15px"},
                ),
            ], style={"marginRight": "25px", "minWidth": "230px"}),

            html.Div([
                html.Label("Matching mode:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="tab9-matching-mode",
                    options=[
                        {"label": " Exact", "value": "exact"},
                        {"label": " Fuzzy", "value": "fuzzy"},
                    ],
                    value="fuzzy",
                    inline=True,
                    style={"display": "flex", "gap": "15px"},
                ),
            ], style={"marginRight": "25px", "minWidth": "190px"}),

            html.Div([
                html.Label("Fuzzy threshold:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab9-fuzzy-threshold",
                    min=0.70,
                    max=1.00,
                    step=0.01,
                    value=0.90,
                    marks={0.70: "0.70", 0.80: "0.80", 0.90: "0.90", 1.00: "1.00"},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "260px"}),
        ], style={"display": "flex", "flexWrap": "wrap", "rowGap": "16px", "alignItems": "flex-end",
                  "background": "white", "padding": "20px 25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "18px"}),

        html.Div([
            html.Div([
                html.Label("Consensus distance threshold:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab9-distance-threshold",
                    min=1,
                    max=15,
                    step=1,
                    value=5,
                    marks={i: str(i) for i in range(1, 16, 2)},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "marginRight": "25px", "minWidth": "280px"}),

            html.Div([
                html.Label("Position method:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="tab9-position-method",
                    options=[
                        {"label": " Mean", "value": "mean"},
                        {"label": " Median", "value": "median"},
                    ],
                    value="median",
                    inline=True,
                    style={"display": "flex", "gap": "15px"},
                ),
            ], style={"minWidth": "190px", "marginRight": "25px"}),

            html.Div([
                html.Label("Page view:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="tab9-page-focus",
                    options=page_options,
                    value="all",
                    clearable=False,
                    style={"width": "210px"},
                ),
            ], style={"marginRight": "25px"}),

            html.Div([
                html.Label("Show statuses:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Checklist(
                    id="tab9-status-filter",
                    options=[
                        {"label": TAB9_STATUS_LABELS["matched"], "value": "matched"},
                        {"label": TAB9_STATUS_LABELS["missing_gt"], "value": "missing_gt"},
                        {"label": TAB9_STATUS_LABELS["extra_prediction"], "value": "extra_prediction"},
                    ],
                    value=["matched", "missing_gt", "extra_prediction"],
                    inline=False,
                    style={"display": "grid", "rowGap": "6px"},
                ),
            ], style={"marginRight": "25px", "minWidth": "210px"}),

            html.Div([
                html.Button(
                    "Run Line Diff",
                    id="btn-calculate-tab9",
                    n_clicks=0,
                    style={
                        "padding": "11px 24px",
                        "fontSize": "15px",
                        "fontWeight": "bold",
                        "background": "#16a085",
                        "color": "white",
                        "border": "none",
                        "borderRadius": "8px",
                        "cursor": "pointer",
                        "marginTop": "24px",
                    },
                ),
            ]),
        ], style={"display": "flex", "flexWrap": "wrap", "rowGap": "16px", "alignItems": "flex-end",
                  "background": "white", "padding": "20px 25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"}),

        dcc.Loading(
            id="loading-tab9-realgt",
            type="default",
            children=[
                html.Div(id="tab9-summary-stats"),
                html.Div(id="tab9-plots-display"),
                html.Div(id="tab9-detailed-table"),
            ],
        ),
    ])

# === NEW TAB 5: Evaluation vs Amazon (Ground Truth) ===
def create_tab5():
    """Evaluate consensus or direct OCR lines against Amazon lines as ground truth."""
    total_pages = len(vdf_num_char_excluded["page"].dropna().unique())
    max_workers = min(90, os.cpu_count() or 1, max(total_pages, 1))

    return html.Div([
        html.H2("Evaluation vs Amazon",
                style={"color": "#1f4e79", "marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.Label("Evaluation Mode:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="evaluation-mode-tab5",
                    options=[
                        {"label": TAB5_EVALUATION_MODE_LABELS["consensus"], "value": "consensus"},
                        {"label": TAB5_EVALUATION_MODE_LABELS["ocr_direct"], "value": "ocr_direct"},
                    ],
                    value="consensus",
                    clearable=False,
                    style={"width": "290px"},
                ),
            ], style={"marginRight": "30px", "minWidth": "280px"}),

            html.Div([
                html.Label("Direct OCR Datasets:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="ocr-datasets-tab5",
                    options=[
                        {"label": get_tab5_ocr_display_name(ocr_name), "value": ocr_name}
                        for ocr_name in TAB5_DIRECT_OCR_OPTIONS
                    ],
                    value=TAB5_DIRECT_OCR_OPTIONS.copy(),
                    multi=True,
                    clearable=False,
                    style={"width": "320px"},
                ),
            ], style={"marginRight": "30px", "minWidth": "300px"}),

            html.Div([
                html.Label("Selection Mode:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="selection-mode-tab5",
                    options=[
                        {"label": "Fixed (consensus = 5)", "value": "fixed5"},
                        {"label": "Dynamic threshold (like Tab 4)", "value": "dynamic"},
                    ],
                    value="dynamic",
                    clearable=False,
                    style={"width": "260px"},
                ),
            ], style={"marginRight": "30px", "minWidth": "220px"}),

            html.Div([
                html.Label("Distance Threshold:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="distance-threshold-tab5",
                    min=1,
                    max=15,
                    step=1,
                    value=5,
                    marks={i: str(i) for i in range(1, 16, 2)},
                    tooltip={"placement": "bottom"}
                )
            ], style={"flex": "1", "marginRight": "30px"}),

            html.Div([
                html.Label("Position Method:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="position-method-tab5",
                    options=[
                        {"label": " Mean", "value": "mean"},
                        {"label": " Median", "value": "median"},
                    ],
                    value="median",
                    inline=True,
                    style={"display": "flex", "gap": "15px"}
                )
            ], style={"minWidth": "160px", "marginRight": "20px"}),

            html.Div([
                html.Label("Matching:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="matching-mode-tab5",
                    options=[
                        {"label": " Exact", "value": "exact"},
                        {"label": " Fuzzy", "value": "fuzzy"},
                    ],
                    value="exact",
                    inline=True,
                    style={"display": "flex", "gap": "15px"},
                ),
            ], style={"minWidth": "170px", "marginRight": "20px"}),

            html.Div([
                html.Label("Entry Filter:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="entry-filter-tab5",
                    options=[
                        {"label": "All entries (no filter)", "value": "all"},
                        {"label": "Person entries (firm=0, estate=0)", "value": "person"},
                        {"label": "Firm entries (firm=1)", "value": "firm"},
                        {"label": "Starbhus entries (estate=1)", "value": "starbhus"},
                    ],
                    value="all",
                    clearable=False,
                    style={"width": "290px"},
                ),
            ], style={"minWidth": "280px", "marginRight": "20px"}),

            html.Div([
                html.Button(
                    "Run Evaluation",
                    id="btn-calculate-tab5",
                    n_clicks=0,
                    style={"padding": "10px 30px", "fontSize": "16px", "fontWeight": "bold",
                           "background": "#1f4e79", "color": "white", "border": "none",
                           "borderRadius": "8px", "cursor": "pointer", "marginTop": "24px"}
                )
            ])
        ], style={"display": "flex", "alignItems": "flex-end", "flexWrap": "wrap", "rowGap": "18px", "background": "white",
                  "padding": "25px", "borderRadius": "12px", "boxShadow": "0 2px 8px rgba(0,0,0,0.1)",
                  "marginBottom": "20px"}),

        html.Div([
            html.Label("Fuzzy Similarity Threshold (used only when Matching=Fuzzy):",
                       style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
            dcc.Slider(
                id="fuzzy-threshold-tab5",
                min=0.70,
                max=1.00,
                step=0.01,
                value=0.90,
                marks={0.70: "0.70", 0.80: "0.80", 0.90: "0.90", 1.00: "1.00"},
                tooltip={"placement": "bottom"},
            ),
        ], style={"background": "white", "padding": "20px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"}),

        html.Div([
            html.Strong("Parallelization: "),
            html.Span(
                f"Exact mode: up to {max_workers} workers (capped at 90). "
                "Fuzzy mode: up to 40 workers. "
                "Direct OCR mode parallelizes by (dataset, page)."
            )
        ], style={"background": "#eaf2f8", "padding": "12px 16px", "borderRadius": "8px",
                  "marginBottom": "20px", "color": "#1f4e79"}),

        html.Div([
            html.Strong("Mode behavior: "),
            html.Span(
                "Consensus mode uses Selection/Distance/Position controls. "
                "Direct OCR mode compares selected OCR datasets directly to Amazon, "
                "and league charts also include a Consensus (dynamic) baseline."
            )
        ], style={"background": "#fff8e1", "padding": "12px 16px", "borderRadius": "8px",
                  "marginBottom": "20px", "color": "#7a5d00"}),

        html.Div([
            html.Strong("Merge Strategy: "),
            html.Span(
                "Closest Partner (single-stage) is applied in Consensus mode. "
                "Direct OCR mode compares raw OCR lines without merging."
            )
        ], style={"background": "#eef7ff", "padding": "12px 16px", "borderRadius": "8px",
                  "marginBottom": "20px", "color": "#1f4e79"}),

        dcc.Interval(id="tab5-progress-interval", interval=1000, n_intervals=0, disabled=True),

        html.Div(id="tab5-progress-display"),

        dcc.Loading(
            id="loading-tab5",
            type="default",
            children=[
                html.Div(id="tab5-summary-stats"),
                html.Div(id="tab5-plots-display"),
            ],
        ),
    ])

# === NEW TAB 6: FP Inspector (Evaluation vs Amazon) ===
def create_tab6():
    amazon_pages = sorted(get_tab5_page_ids(
        filter_tab5_entries(dataframes_num_char_excluded.get(TAB5_AMAZON_OCR_KEY, pd.DataFrame()), "all")
    ))

    return html.Div([
        html.H2("False Positive Inspector (Evaluation vs Amazon)",
                style={"color": "#8e44ad", "marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.Label("Page:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="fp-page-tab6",
                    options=[{"label": f"Page {int(page)}", "value": int(page)} for page in amazon_pages],
                    value=int(amazon_pages[0]) if amazon_pages else None,
                    clearable=False,
                    style={"width": "190px"},
                ),
            ], style={"marginRight": "25px"}),

            html.Div([
                html.Label("Evaluation Mode:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="evaluation-mode-tab6",
                    options=[
                        {"label": TAB5_EVALUATION_MODE_LABELS["consensus"], "value": "consensus"},
                        {"label": TAB5_EVALUATION_MODE_LABELS["ocr_direct"], "value": "ocr_direct"},
                    ],
                    value="consensus",
                    clearable=False,
                    style={"width": "290px"},
                ),
            ], style={"marginRight": "25px"}),

            html.Div([
                html.Label("Direct OCR Dataset:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="direct-ocr-tab6",
                    options=[
                        {"label": get_tab5_ocr_display_name(ocr_name), "value": ocr_name}
                        for ocr_name in TAB5_DIRECT_OCR_OPTIONS
                    ],
                    value=TAB5_DIRECT_OCR_OPTIONS[0],
                    clearable=False,
                    style={"width": "240px"},
                ),
            ], style={"marginRight": "25px"}),

            html.Div([
                html.Label("Entry Filter:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="entry-filter-tab6",
                    options=[
                        {"label": "All entries (no filter)", "value": "all"},
                        {"label": "Person entries (firm=0, estate=0)", "value": "person"},
                        {"label": "Firm entries (firm=1)", "value": "firm"},
                        {"label": "Starbhus entries (estate=1)", "value": "starbhus"},
                    ],
                    value="all",
                    clearable=False,
                    style={"width": "290px"},
                ),
            ], style={"marginRight": "25px"}),

            html.Div([
                html.Label("Selection Mode:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="selection-mode-tab6",
                    options=[
                        {"label": "Dynamic threshold", "value": "dynamic"},
                        {"label": "Fixed (consensus = 5)", "value": "fixed5"},
                    ],
                    value="dynamic",
                    clearable=False,
                    style={"width": "220px"},
                ),
            ], style={"marginRight": "25px"}),

            html.Div([
                html.Label("Matching:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="matching-mode-tab6",
                    options=[
                        {"label": " Exact", "value": "exact"},
                        {"label": " Fuzzy", "value": "fuzzy"},
                    ],
                    value="fuzzy",
                    inline=True,
                    style={"display": "flex", "gap": "15px"},
                ),
            ], style={"minWidth": "160px", "marginRight": "25px"}),

            html.Div([
                html.Label("Position Method:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="position-method-tab6",
                    options=[
                        {"label": " Mean", "value": "mean"},
                        {"label": " Median", "value": "median"},
                    ],
                    value="median",
                    inline=True,
                    style={"display": "flex", "gap": "15px"},
                ),
            ], style={"minWidth": "170px"}),

            html.Div([
                html.Label("Distance Threshold:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="distance-threshold-tab6",
                    min=1,
                    max=15,
                    step=1,
                    value=5,
                    marks={i: str(i) for i in range(1, 16, 2)},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "260px"}),
        ], style={"display": "flex", "flexWrap": "wrap", "rowGap": "18px", "alignItems": "flex-end",
                  "background": "white", "padding": "25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"}),

        html.Div([
            html.Label("Fuzzy Similarity Threshold (for FP matching):",
                       style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
            dcc.Slider(
                id="fuzzy-threshold-tab6",
                min=0.70,
                max=1.00,
                step=0.01,
                value=0.90,
                marks={0.70: "0.70", 0.80: "0.80", 0.90: "0.90", 1.00: "1.00"},
                tooltip={"placement": "bottom"},
            ),
        ], style={"background": "white", "padding": "20px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"}),

        html.Div([
            html.Strong("How to read this tab: "),
            html.Span(
                "For each false-positive prediction line, the table shows the nearest Amazon line and similarity score. "
                "This lets you inspect near misses below the fuzzy threshold (for example 0.80 vs threshold 0.90)."
            ),
        ], style={"background": "#f3e5f5", "padding": "12px 16px", "borderRadius": "8px",
                  "marginBottom": "20px", "color": "#5e3370"}),

        dcc.Loading(
            id="loading-tab6-fp",
            type="default",
            children=[
                html.Div(id="tab6-fp-summary"),
                html.Div(id="tab6-fp-table"),
                html.Div(id="tab6-page-image"),
            ],
        ),
    ])


def create_tab7():
    return html.Div([
        html.H2("Final Union Dataset Builder (Text-Only Lines)",
                style={"color": "#c0392b", "marginBottom": "20px"}),

        html.Div([
            html.Strong("Dataset logic: "),
            html.Span(
                "Build final lines as Union(Amazon lines + Consensus FPs + MinerU FPs). "
                "This tab uses the number/character-excluded datasets only."
            ),
        ], style={"background": "#fdecea", "padding": "12px 16px", "borderRadius": "8px",
                  "marginBottom": "20px", "color": "#7b241c"}),

        html.Div([
            html.Strong("Parallelization: "),
            html.Span(
                f"FP extraction runs with process workers on both methods, up to {TAB7_MAX_WORKERS} workers each "
                "(bounded by CPU cores and page count)."
            ),
        ], style={"background": "#eaf2f8", "padding": "12px 16px", "borderRadius": "8px",
                  "marginBottom": "20px", "color": "#1f4e79"}),

        html.Div([
            html.Div([
                html.Label("Entry Filter:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="tab7-entry-filter",
                    options=[
                        {"label": "All entries (no filter)", "value": "all"},
                        {"label": "Person entries (firm=0, estate=0)", "value": "person"},
                        {"label": "Firm entries (firm=1)", "value": "firm"},
                        {"label": "Starbhus entries (estate=1)", "value": "starbhus"},
                    ],
                    value="all",
                    clearable=False,
                    style={"width": "290px"},
                ),
            ], style={"marginRight": "25px"}),

            html.Div([
                html.Label("Consensus Selection:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="tab7-selection-mode",
                    options=[
                        {"label": "Dynamic threshold", "value": "dynamic"},
                        {"label": "Fixed (consensus = 5)", "value": "fixed5"},
                    ],
                    value="dynamic",
                    clearable=False,
                    style={"width": "220px"},
                ),
            ], style={"marginRight": "25px"}),

            html.Div([
                html.Label("Position Method:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="tab7-position-method",
                    options=[
                        {"label": " Mean", "value": "mean"},
                        {"label": " Median", "value": "median"},
                    ],
                    value="median",
                    inline=True,
                    style={"display": "flex", "gap": "15px"},
                ),
            ], style={"minWidth": "170px", "marginRight": "25px"}),

            html.Div([
                html.Label("FP vs Amazon Matching:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="tab7-matching-mode",
                    options=[
                        {"label": " Exact", "value": "exact"},
                        {"label": " Fuzzy", "value": "fuzzy"},
                    ],
                    value="fuzzy",
                    inline=True,
                    style={"display": "flex", "gap": "15px"},
                ),
            ], style={"minWidth": "190px", "marginRight": "25px"}),

            html.Div([
                html.Label("Consensus Distance Threshold:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab7-distance-threshold",
                    min=1,
                    max=15,
                    step=1,
                    value=5,
                    marks={i: str(i) for i in range(1, 16, 2)},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "280px"}),
        ], style={"display": "flex", "flexWrap": "wrap", "rowGap": "18px", "alignItems": "flex-end",
                  "background": "white", "padding": "25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.Label("Fuzzy Threshold (FP vs Amazon):",
                           style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab7-fuzzy-threshold",
                    min=0.70,
                    max=1.00,
                    step=0.01,
                    value=0.90,
                    marks={0.70: "0.70", 0.80: "0.80", 0.90: "0.90", 1.00: "1.00"},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "320px", "marginRight": "25px"}),

            html.Div([
                html.Label("Consensus vs MinerU FP Equality Threshold:",
                           style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab7-fp-equality-threshold",
                    min=0.70,
                    max=1.00,
                    step=0.01,
                    value=0.90,
                    marks={0.70: "0.70", 0.80: "0.80", 0.90: "0.90", 1.00: "1.00"},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "320px"}),
        ], style={"display": "flex", "flexWrap": "wrap", "rowGap": "18px", "alignItems": "flex-end",
                  "background": "white", "padding": "20px 25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"}),

        html.Button(
            "Build / Refresh Final Dataset",
            id="tab7-build-btn",
            n_clicks=0,
            style={
                "padding": "14px 24px",
                "fontSize": "16px",
                "border": "none",
                "borderRadius": "8px",
                "cursor": "pointer",
                "background": "#c0392b",
                "color": "white",
                "fontWeight": "bold",
                "boxShadow": "0 2px 4px rgba(0,0,0,0.2)",
                "marginBottom": "20px",
            },
        ),

        dcc.Loading(
            id="loading-tab7-union",
            type="default",
            children=[
                html.Div(id="tab7-summary"),
                html.Div(id="tab7-breakdown-table"),
                html.Div(id="tab7-enriched-table"),
                html.Div(id="tab7-export-info"),
            ],
        ),
    ])


def create_tab8():
    return html.Div([
        html.H2("Character-Wise Refinement (Weighted OCR Voting)",
                style={"color": "#6c5ce7", "marginBottom": "20px"}),

        html.Div([
            html.Strong("Refinement logic: "),
            html.Span(
                "For each enriched line from Tab 7, pick the best candidate line from each OCR "
                "(same page/column), weight candidates by global OCR quality and local match quality, "
                "align texts at character level, then vote per character."
            ),
        ], style={"background": "#f2edff", "padding": "12px 16px", "borderRadius": "8px",
                  "marginBottom": "20px", "color": "#4a3a94"}),

        html.Div([
            html.Strong("Low-confidence policy: "),
            html.Span(
                "If confidence is low and line exists in Amazon -> keep Amazon text + flag. "
                "If FP-only -> keep highest-weight OCR candidate + flag."
            ),
        ], style={"background": "#eef7ff", "padding": "12px 16px", "borderRadius": "8px",
                  "marginBottom": "20px", "color": "#1f4e79"}),

        html.Div([
            html.Div([
                html.Label("Entry Filter:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="tab8-entry-filter",
                    options=[
                        {"label": "All entries (no filter)", "value": "all"},
                        {"label": "Person entries (firm=0, estate=0)", "value": "person"},
                        {"label": "Firm entries (firm=1)", "value": "firm"},
                        {"label": "Starbhus entries (estate=1)", "value": "starbhus"},
                    ],
                    value="all",
                    clearable=False,
                    style={"width": "290px"},
                ),
            ], style={"marginRight": "25px"}),

            html.Div([
                html.Label("Consensus Selection:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Dropdown(
                    id="tab8-selection-mode",
                    options=[
                        {"label": "Dynamic threshold", "value": "dynamic"},
                        {"label": "Fixed (consensus = 5)", "value": "fixed5"},
                    ],
                    value="dynamic",
                    clearable=False,
                    style={"width": "220px"},
                ),
            ], style={"marginRight": "25px"}),

            html.Div([
                html.Label("Position Method:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="tab8-position-method",
                    options=[
                        {"label": " Mean", "value": "mean"},
                        {"label": " Median", "value": "median"},
                    ],
                    value="median",
                    inline=True,
                    style={"display": "flex", "gap": "15px"},
                ),
            ], style={"minWidth": "170px", "marginRight": "25px"}),

            html.Div([
                html.Label("FP vs Amazon Matching:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.RadioItems(
                    id="tab8-matching-mode",
                    options=[
                        {"label": " Exact", "value": "exact"},
                        {"label": " Fuzzy", "value": "fuzzy"},
                    ],
                    value="fuzzy",
                    inline=True,
                    style={"display": "flex", "gap": "15px"},
                ),
            ], style={"minWidth": "190px", "marginRight": "25px"}),

            html.Div([
                html.Label("Consensus Distance Threshold:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab8-distance-threshold",
                    min=1,
                    max=15,
                    step=1,
                    value=5,
                    marks={i: str(i) for i in range(1, 16, 2)},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "280px"}),
        ], style={"display": "flex", "flexWrap": "wrap", "rowGap": "18px", "alignItems": "flex-end",
                  "background": "white", "padding": "25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.Label("Fuzzy Threshold (FP vs Amazon):",
                           style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab8-fuzzy-threshold",
                    min=0.70,
                    max=1.00,
                    step=0.01,
                    value=0.90,
                    marks={0.70: "0.70", 0.80: "0.80", 0.90: "0.90", 1.00: "1.00"},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "300px", "marginRight": "20px"}),

            html.Div([
                html.Label("Consensus vs MinerU FP Equality Threshold:",
                           style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab8-fp-equality-threshold",
                    min=0.70,
                    max=1.00,
                    step=0.01,
                    value=0.90,
                    marks={0.70: "0.70", 0.80: "0.80", 0.90: "0.90", 1.00: "1.00"},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "300px", "marginRight": "20px"}),

            html.Div([
                html.Label("Candidate Similarity Floor:",
                           style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab8-min-similarity",
                    min=0.50,
                    max=1.00,
                    step=0.01,
                    value=0.70,
                    marks={0.50: "0.50", 0.70: "0.70", 0.85: "0.85", 1.00: "1.00"},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "300px"}),
        ], style={"display": "flex", "flexWrap": "wrap", "rowGap": "18px", "alignItems": "flex-end",
                  "background": "white", "padding": "20px 25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"}),

        html.Div([
            html.Div([
                html.Label("Row Distance Decay:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab8-row-decay",
                    min=1,
                    max=20,
                    step=1,
                    value=6,
                    marks={1: "1", 6: "6", 12: "12", 20: "20"},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "260px", "marginRight": "20px"}),

            html.Div([
                html.Label("Consensus Support Threshold:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab8-support-threshold",
                    min=0.70,
                    max=1.00,
                    step=0.01,
                    value=0.88,
                    marks={0.70: "0.70", 0.80: "0.80", 0.90: "0.90", 1.00: "1.00"},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "260px", "marginRight": "20px"}),

            html.Div([
                html.Label("Low-Confidence Threshold:", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Slider(
                    id="tab8-low-confidence-threshold",
                    min=0.40,
                    max=0.95,
                    step=0.01,
                    value=0.62,
                    marks={0.40: "0.40", 0.62: "0.62", 0.80: "0.80", 0.95: "0.95"},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "1", "minWidth": "260px", "marginRight": "20px"}),

            html.Div([
                html.Label("Max Lines to Process (0 = all):", style={"fontWeight": "bold", "marginBottom": "8px", "display": "block"}),
                dcc.Input(
                    id="tab8-max-lines",
                    type="number",
                    value=0,
                    min=0,
                    step=1,
                    style={"width": "220px", "padding": "8px", "borderRadius": "6px", "border": "1px solid #dcdcdc"},
                ),
            ], style={"minWidth": "250px"}),
        ], style={"display": "flex", "flexWrap": "wrap", "rowGap": "18px", "alignItems": "flex-end",
                  "background": "white", "padding": "20px 25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"}),

        html.Button(
            "Build / Refresh Character Refinement",
            id="tab8-build-btn",
            n_clicks=0,
            style={
                "padding": "14px 24px",
                "fontSize": "16px",
                "border": "none",
                "borderRadius": "8px",
                "cursor": "pointer",
                "background": "#6c5ce7",
                "color": "white",
                "fontWeight": "bold",
                "boxShadow": "0 2px 4px rgba(0,0,0,0.2)",
                "marginBottom": "20px",
            },
        ),

        dcc.Loading(
            id="loading-tab8-refinement",
            type="default",
            children=[
                html.Div(id="tab8-summary"),
                html.Div(id="tab8-global-metrics"),
                html.Div(id="tab8-refined-table"),
                html.Div(id="tab8-candidates-table"),
                html.Div(id="tab8-char-table"),
                html.Div(id="tab8-export-info"),
            ],
        ),
    ])


# === CALLBACK: Tab Navigation ===
@app.callback(
    Output('tab-content', 'children'),
    Input('btn-tab1', 'n_clicks'),
    Input('btn-tab2', 'n_clicks'),
    Input('btn-tab3', 'n_clicks'),
    Input('btn-tab4', 'n_clicks'),
    Input('btn-tab9', 'n_clicks'),
    Input('btn-tab5', 'n_clicks'),
    Input('btn-tab6', 'n_clicks'),
    Input('btn-tab7', 'n_clicks'),
    Input('btn-tab8', 'n_clicks')
)
def display_tab(btn1, btn2, btn3, btn4, btn9, btn5, btn6, btn7, btn8):
    from dash import callback_context
    
    if not callback_context.triggered:
        return create_tab1()
    
    button_id = callback_context.triggered[0]['prop_id'].split('.')[0]
    
    try:
        if button_id == 'btn-tab1':
            return create_tab1()
        elif button_id == 'btn-tab2':
            return create_tab2()
        elif button_id == 'btn-tab3':
            return create_tab3()
        elif button_id == 'btn-tab4':
            return create_tab4()
        elif button_id == 'btn-tab9':
            return create_tab9()
        elif button_id == 'btn-tab5':
            return create_tab5()
        elif button_id == 'btn-tab6':
            return create_tab6()
        elif button_id == 'btn-tab7':
            return create_tab7()
        elif button_id == 'btn-tab8':
            return create_tab8()
    except Exception as e:
        return html.Div([
            html.H3(f"Error loading tab: {str(e)}", style={'color': 'red'}),
            html.Pre(str(e))
        ])
    
    return create_tab1()

# === CALLBACK: Update reconstruction display for All Lines (Tab 1) ===
@app.callback(
    [Output('graph-stats-display-all', 'children'),
     Output('reconstructed-text-display-all', 'children'),
     Output('page-image-display-all', 'children')],
    [Input('page-dropdown-all', 'value'),
     Input('reconstruction-threshold-all', 'value'),
     Input('position-method-all', 'value')]
)
def update_reconstruction_all(page_num, threshold, position_method):
    if page_num is None:
        return html.Div("No page selected"), html.Div(), html.Div()
    
    try:
        # Build graph for this page using all_types data
        G = build_graph(page_num, threshold, dataframes_all_types)
        
        # Get statistics
        stats = get_graph_stats(G)
        
        # Merge lines with selected position method
        merged_lines = merge_lines(G, position_method)
        
        # Create statistics display
        stats_display = html.Div([
            html.H3(f'Graph Statistics for Page {int(page_num)} (All Lines)', style={'color': '#34495e', 'marginBottom': '15px'}),
            html.Div([
                html.Div([
                    html.Div([
                        html.H4(stats['total_nodes'], style={'margin': '0', 'color': '#3498db', 'fontSize': '32px'}),
                        html.P('Total Nodes', style={'margin': '5px 0 0 0', 'color': '#7f8c8d'})
                    ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                              'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                              'margin': '10px'}),
                    
                    html.Div([
                        html.H4(stats['total_edges'], style={'margin': '0', 'color': '#9b59b6', 'fontSize': '32px'}),
                        html.P('Edges (Matches)', style={'margin': '5px 0 0 0', 'color': '#7f8c8d'})
                    ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                              'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                              'margin': '10px'}),
                    
                    html.Div([
                        html.H4(stats['components'], style={'margin': '0', 'color': '#e67e22', 'fontSize': '32px'}),
                        html.P('Consensus Lines', style={'margin': '5px 0 0 0', 'color': '#7f8c8d'})
                    ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                              'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                              'margin': '10px'}),
                    
                    html.Div([
                        html.H4(f"{stats['avg_component_size']:.1f}", style={'margin': '0', 'color': '#2ecc71', 'fontSize': '32px'}),
                        html.P('Avg OCRs per Line', style={'margin': '5px 0 0 0', 'color': '#7f8c8d'})
                    ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                              'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                              'margin': '10px'})
                ], style={'display': 'flex', 'flexWrap': 'wrap', 'justifyContent': 'center'}),
                
                html.Div([
                    html.H4('Consensus Distribution:', style={'color': '#555', 'marginTop': '20px'}),
                    html.Div([
                        html.Div([
                            html.Span(f"{stats['consensus_levels'][i]} lines", 
                                     style={'fontSize': '18px', 'fontWeight': 'bold'}),
                            html.Span(f" with {i} OCR{'s' if i > 1 else ''}", 
                                     style={'color': '#7f8c8d', 'marginLeft': '5px'})
                        ], style={'padding': '10px', 'margin': '5px', 'background': '#f8f9fa',
                                 'borderRadius': '5px', 'borderLeft': f'4px solid {["#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#9b59b6", "#34495e"][i-1]}'})
                        for i in range(1, 7)
                    ])
                ], style={'marginTop': '20px'})
            ])
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'marginBottom': '30px'})
        
        # Create table data
        table_data = []
        for idx, line in enumerate(merged_lines, 1):
            table_data.append({
                'Line #': idx,
                'Text': line['text'],
                'Consensus': line['consensus'],
                'OCR Sources': line['ocrs'],
                'Avg Row': f"{line['row']:.1f}",
                'Avg Col': f"{line['col']:.1f}"
            })
        
        # Create text display
        text_display = html.Div([
            html.H3('Reconstructed Text (All Lines)', 
                   style={'color': '#34495e', 'marginBottom': '15px'}),
            
            dash_table.DataTable(
                data=table_data,
                columns=[
                    {'name': 'Line #', 'id': 'Line #'},
                    {'name': 'Text', 'id': 'Text'},
                    {'name': 'Consensus', 'id': 'Consensus'},
                    {'name': 'OCR Sources', 'id': 'OCR Sources'},
                    {'name': 'Avg Row', 'id': 'Avg Row'},
                    {'name': 'Avg Col', 'id': 'Avg Col'}
                ],
                style_cell={
                    'textAlign': 'left',
                    'padding': '12px',
                    'fontSize': '14px',
                    'whiteSpace': 'normal',
                    'height': 'auto'
                },
                style_cell_conditional=[
                    {'if': {'column_id': 'Line #'}, 'width': '80px', 'textAlign': 'center'},
                    {'if': {'column_id': 'Text'}, 'minWidth': '400px'},
                    {'if': {'column_id': 'Consensus'}, 'width': '100px', 'textAlign': 'center'},
                    {'if': {'column_id': 'Avg Row'}, 'width': '90px', 'textAlign': 'center'},
                    {'if': {'column_id': 'Avg Col'}, 'width': '90px', 'textAlign': 'center'}
                ],
                style_header={
                    'backgroundColor': '#667eea',
                    'color': 'white',
                    'fontWeight': 'bold'
                },
                style_data_conditional=[
                    {'if': {'row_index': 'odd'}, 'backgroundColor': '#f8f9fa'},
                    {'if': {'filter_query': '{Consensus} = 1', 'column_id': 'Consensus'},
                    'backgroundColor': '#ffcdd2', 'fontWeight': 'bold', 'color': '#c62828'},
                    {'if': {'filter_query': '{Consensus} = 2', 'column_id': 'Consensus'},
                    'backgroundColor': '#ffcc80', 'fontWeight': 'bold', 'color': '#e65100'},
                    {'if': {'filter_query': '{Consensus} = 3', 'column_id': 'Consensus'},
                    'backgroundColor': '#fff9c4', 'fontWeight': 'bold', 'color': '#f57f17'},
                    {'if': {'filter_query': '{Consensus} = 4', 'column_id': 'Consensus'},
                    'backgroundColor': '#c8e6c9', 'fontWeight': 'bold', 'color': '#2e7d32'},
                    {'if': {'filter_query': '{Consensus} = 5', 'column_id': 'Consensus'},
                    'backgroundColor': '#81c784', 'fontWeight': 'bold', 'color': '#1b5e20'},
                    {'if': {'filter_query': '{Consensus} = 6', 'column_id': 'Consensus'},
                    'backgroundColor': '#4caf50', 'fontWeight': 'bold', 'color': '#ffffff'}
                ],
                page_action="native",
                page_size=100,
                sort_action="native",
                filter_action="native"
            )
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'marginBottom': '30px'})
        
        # Create page image display
        try:
            image_filename = f"{int(page_num):03d}.jpg"
            image_path = IMAGE_DIR / image_filename
            
            if image_path.exists():
                with open(image_path, 'rb') as f:
                    encoded_image = base64.b64encode(f.read()).decode()
                
                image_display = html.Div([
                    html.H3(f"📄 Page {int(page_num)} Image", style={'color': '#34495e', 'marginBottom': '15px'}),
                    html.Img(
                        src=f"data:image/jpeg;base64,{encoded_image}",
                        style={'maxWidth': '100%', 'height': 'auto', 'borderRadius': '8px',
                               'boxShadow': '0 4px 12px rgba(0,0,0,0.15)'}
                    )
                ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                          'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'textAlign': 'center',
                          'marginBottom': '30px'})
            else:
                image_display = html.Div(
                    f"Image not found: {image_filename}", 
                    style={'color': '#e74c3c', 'padding': '20px', 'textAlign': 'center'}
                )
        except Exception as img_error:
            image_display = html.Div(
                f"Error loading image: {str(img_error)}", 
                style={'color': '#e74c3c', 'padding': '20px', 'textAlign': 'center'}
            )
        
        return stats_display, text_display, image_display
        
    except Exception as e:
        error_display = html.Div([
            html.H3('Error processing page', style={'color': '#e74c3c'}),
            html.Pre(str(e))
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)'})
        return error_display, html.Div(), html.Div()

# === CALLBACK: Update Text Only reconstruction display (Tab 2) ===
@app.callback(
    [Output('graph-stats-display-text', 'children'),
     Output('reconstructed-text-display-text', 'children'),
     Output('page-image-display-text', 'children')],
    [Input('page-dropdown-text', 'value'),
     Input('reconstruction-threshold-text', 'value'),
     Input('position-method-text', 'value'),
     Input('merge-mode-text', 'value')]
)
def update_reconstruction_text(page_num, threshold, position_method, merge_mode):
    if page_num is None:
        return html.Div("No page selected"), html.Div(), html.Div()
    
    try:
        mode_labels = {
            'original': "State 1: Original (over-merging exists)",
            'strict_split': "State 2: Approach A - Strict Split (two-stage)",
            'closest_partner': "State 3: Approach B - Closest Partner (single-stage)",
        }
        selected_mode = merge_mode if merge_mode in mode_labels else 'original'

        strict_dist = 2.0

        page_data = build_page_data(page_num, dataframes_num_char_excluded)
        available_ocrs_on_page = get_available_ocrs_on_page(page_data)

        # Build all three states for side-by-side diagnostics.
        G_original = build_graph_original_from_page_data(page_data, threshold)
        G_strict_split, split_actions = apply_strict_split(
            G_original, available_ocrs_on_page, strict_dist=strict_dist
        )
        G_closest_partner = build_graph_closest_partner(page_data, threshold)

        mode_graphs = {
            'original': G_original,
            'strict_split': G_strict_split,
            'closest_partner': G_closest_partner,
        }
        G = mode_graphs[selected_mode]

        mode_summaries = {
            key: summarize_merge_mode(graph, available_ocrs_on_page)
            for key, graph in mode_graphs.items()
        }
        selected_summary = mode_summaries[selected_mode]

        # Existing statistics for selected state
        stats = get_graph_stats(G)

        # Merge lines with selected position method (consensus uses raw component size)
        merged_lines = merge_lines(G, position_method)

        comparison_table = []
        for mode_key in ['original', 'strict_split', 'closest_partner']:
            summary = mode_summaries[mode_key]
            comparison_table.append({
                'State': mode_labels[mode_key],
                'Nodes': summary['total_nodes'],
                'Edges': summary['total_edges'],
                'Components': summary['components'],
                'Suspicious Components': summary['suspicious_components'],
                'Max Consensus Raw': summary['max_consensus_raw'],
                'Components w/ Duplicate OCR Nodes': summary['components_with_duplicate_ocr_nodes']
            })
        
        # Create statistics display
        stats_display = html.Div([
            html.H3(
                f'Graph Statistics for Page {int(page_num)} (Text Only)',
                style={'color': '#34495e', 'marginBottom': '8px'}
            ),
            html.P(
                f"Selected state: {mode_labels[selected_mode]}. "
                f"Available OCRs on this page: {available_ocrs_on_page}. "
                f"Strict distance for Approach A: {strict_dist:g}. "
                f"Split actions applied in Approach A: {split_actions}.",
                style={'color': '#555', 'marginBottom': '15px'}
            ),
            html.Div([
                html.Div([
                    html.Div([
                        html.H4(stats['total_nodes'], style={'margin': '0', 'color': '#3498db', 'fontSize': '32px'}),
                        html.P('Total Nodes', style={'margin': '5px 0 0 0', 'color': '#7f8c8d'})
                    ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                              'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                              'margin': '10px'}),
                    
                    html.Div([
                        html.H4(stats['total_edges'], style={'margin': '0', 'color': '#9b59b6', 'fontSize': '32px'}),
                        html.P('Edges (Matches)', style={'margin': '5px 0 0 0', 'color': '#7f8c8d'})
                    ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                              'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                              'margin': '10px'}),
                    
                    html.Div([
                        html.H4(stats['components'], style={'margin': '0', 'color': '#e67e22', 'fontSize': '32px'}),
                        html.P('Consensus Lines', style={'margin': '5px 0 0 0', 'color': '#7f8c8d'})
                    ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                              'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                              'margin': '10px'}),
                    
                    html.Div([
                        html.H4(
                            f"{stats['avg_component_size']:.1f}",
                            style={'margin': '0', 'color': '#2ecc71', 'fontSize': '32px'}
                        ),
                        html.P('Avg OCRs per Line', style={'margin': '5px 0 0 0', 'color': '#7f8c8d'})
                    ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                              'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                              'margin': '10px'}),

                    html.Div([
                        html.H4(
                            selected_summary['suspicious_components'],
                            style={'margin': '0', 'color': '#c0392b', 'fontSize': '32px'}
                        ),
                        html.P(
                            'Suspicious Components',
                            style={'margin': '5px 0 0 0', 'color': '#7f8c8d'}
                        )
                    ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                              'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                              'margin': '10px'}),

                    html.Div([
                        html.H4(
                            selected_summary['max_consensus_raw'],
                            style={'margin': '0', 'color': '#8e44ad', 'fontSize': '32px'}
                        ),
                        html.P(
                            'Max Consensus (Raw)',
                            style={'margin': '5px 0 0 0', 'color': '#7f8c8d'}
                        )
                    ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                              'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                              'margin': '10px'})
                ], style={'display': 'flex', 'flexWrap': 'wrap', 'justifyContent': 'center'}),

                html.Div([
                    html.H4('Over-Merge Comparison Across States:', style={'color': '#555', 'marginTop': '20px'}),
                    dash_table.DataTable(
                        data=comparison_table,
                        columns=[
                            {'name': 'State', 'id': 'State'},
                            {'name': 'Nodes', 'id': 'Nodes'},
                            {'name': 'Edges', 'id': 'Edges'},
                            {'name': 'Components', 'id': 'Components'},
                            {'name': 'Suspicious Components', 'id': 'Suspicious Components'},
                            {'name': 'Max Consensus Raw', 'id': 'Max Consensus Raw'},
                            {
                                'name': 'Components w/ Duplicate OCR Nodes',
                                'id': 'Components w/ Duplicate OCR Nodes'
                            }
                        ],
                        style_cell={
                            'textAlign': 'left',
                            'padding': '10px',
                            'fontSize': '13px',
                            'whiteSpace': 'normal',
                            'height': 'auto'
                        },
                        style_cell_conditional=[
                            {'if': {'column_id': 'State'}, 'minWidth': '360px'},
                            {'if': {'column_id': 'Nodes'}, 'width': '80px', 'textAlign': 'center'},
                            {'if': {'column_id': 'Edges'}, 'width': '80px', 'textAlign': 'center'},
                            {'if': {'column_id': 'Components'}, 'width': '100px', 'textAlign': 'center'},
                            {'if': {'column_id': 'Suspicious Components'}, 'width': '140px', 'textAlign': 'center'},
                            {'if': {'column_id': 'Max Consensus Raw'}, 'width': '130px', 'textAlign': 'center'},
                            {
                                'if': {'column_id': 'Components w/ Duplicate OCR Nodes'},
                                'width': '200px',
                                'textAlign': 'center'
                            }
                        ],
                        style_header={
                            'backgroundColor': '#34495e',
                            'color': 'white',
                            'fontWeight': 'bold'
                        },
                        style_data_conditional=[
                            {'if': {'row_index': 'odd'}, 'backgroundColor': '#f8f9fa'},
                            {
                                'if': {'filter_query': '{State} = "State 1: Original (over-merging exists)"'},
                                'borderLeft': '4px solid #e74c3c'
                            },
                            {
                                'if': {'filter_query': '{State} = "State 2: Approach A - Strict Split (two-stage)"'},
                                'borderLeft': '4px solid #2980b9'
                            },
                            {
                                'if': {'filter_query': '{State} = "State 3: Approach B - Closest Partner (single-stage)"'},
                                'borderLeft': '4px solid #27ae60'
                            }
                        ]
                    )
                ], style={'marginTop': '20px'}),

                html.Div([
                    html.H4('Consensus Distribution:', style={'color': '#555', 'marginTop': '20px'}),
                    html.Div([
                        html.Div([
                            html.Span(f"{stats['consensus_levels'][i]} lines", 
                                     style={'fontSize': '18px', 'fontWeight': 'bold'}),
                            html.Span(f" with {i} OCR{'s' if i > 1 else ''}", 
                                     style={'color': '#7f8c8d', 'marginLeft': '5px'})
                        ], style={'padding': '10px', 'margin': '5px', 'background': '#f8f9fa',
                                 'borderRadius': '5px', 'borderLeft': f'4px solid {["#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#9b59b6", "#34495e"][i-1]}'})
                        for i in range(1, 7)
                    ])
                ], style={'marginTop': '20px'})
            ])
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'marginBottom': '30px'})
        
        # Create table data
        table_data = []
        for idx, line in enumerate(merged_lines, 1):
            table_data.append({
                'Line #': idx,
                'Text': line['text'],
                'Consensus': line['consensus'],
                'OCR Sources': line['ocrs'],
                'Avg Row': f"{line['row']:.1f}",
                'Avg Col': f"{line['col']:.1f}"
            })
        
        # Create text display
        text_display = html.Div([
            html.H3(
                f'Reconstructed Text (Text Only) - {mode_labels[selected_mode]}',
                   style={'color': '#34495e', 'marginBottom': '15px'}),
            
            dash_table.DataTable(
                data=table_data,
                columns=[
                    {'name': 'Line #', 'id': 'Line #'},
                    {'name': 'Text', 'id': 'Text'},
                    {'name': 'Consensus', 'id': 'Consensus'},
                    {'name': 'OCR Sources', 'id': 'OCR Sources'},
                    {'name': 'Avg Row', 'id': 'Avg Row'},
                    {'name': 'Avg Col', 'id': 'Avg Col'}
                ],
                style_cell={
                    'textAlign': 'left',
                    'padding': '12px',
                    'fontSize': '14px',
                    'whiteSpace': 'normal',
                    'height': 'auto'
                },
                style_cell_conditional=[
                    {'if': {'column_id': 'Line #'}, 'width': '80px', 'textAlign': 'center'},
                    {'if': {'column_id': 'Text'}, 'minWidth': '400px'},
                    {'if': {'column_id': 'Consensus'}, 'width': '100px', 'textAlign': 'center'},
                    {'if': {'column_id': 'Avg Row'}, 'width': '90px', 'textAlign': 'center'},
                    {'if': {'column_id': 'Avg Col'}, 'width': '90px', 'textAlign': 'center'}
                ],
                style_header={
                    'backgroundColor': '#667eea',
                    'color': 'white',
                    'fontWeight': 'bold'
                },
                style_data_conditional=[
                    {'if': {'row_index': 'odd'}, 'backgroundColor': '#f8f9fa'},
                    {'if': {'filter_query': '{Consensus} = 1', 'column_id': 'Consensus'},
                    'backgroundColor': '#ffcdd2', 'fontWeight': 'bold', 'color': '#c62828'},
                    {'if': {'filter_query': '{Consensus} = 2', 'column_id': 'Consensus'},
                    'backgroundColor': '#ffcc80', 'fontWeight': 'bold', 'color': '#e65100'},
                    {'if': {'filter_query': '{Consensus} = 3', 'column_id': 'Consensus'},
                    'backgroundColor': '#fff9c4', 'fontWeight': 'bold', 'color': '#f57f17'},
                    {'if': {'filter_query': '{Consensus} = 4', 'column_id': 'Consensus'},
                    'backgroundColor': '#c8e6c9', 'fontWeight': 'bold', 'color': '#2e7d32'},
                    {'if': {'filter_query': '{Consensus} = 5', 'column_id': 'Consensus'},
                    'backgroundColor': '#81c784', 'fontWeight': 'bold', 'color': '#1b5e20'},
                    {'if': {'filter_query': '{Consensus} = 6', 'column_id': 'Consensus'},
                    'backgroundColor': '#4caf50', 'fontWeight': 'bold', 'color': '#ffffff'},
                    {'if': {'filter_query': '{Consensus} > 6', 'column_id': 'Consensus'},
                    'backgroundColor': '#b71c1c', 'fontWeight': 'bold', 'color': '#ffffff'}
                ],
                page_action="native",
                page_size=100,
                sort_action="native",
                filter_action="native"
            )
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'marginBottom': '30px'})
        
        # Create page image display
        try:
            image_filename = f"{int(page_num):03d}.jpg"
            image_path = IMAGE_DIR / image_filename
            
            if image_path.exists():
                with open(image_path, 'rb') as f:
                    encoded_image = base64.b64encode(f.read()).decode()
                
                image_display = html.Div([
                    html.H3(f"📄 Page {int(page_num)} Image", style={'color': '#34495e', 'marginBottom': '15px'}),
                    html.Img(
                        src=f"data:image/jpeg;base64,{encoded_image}",
                        style={'maxWidth': '100%', 'height': 'auto', 'borderRadius': '8px',
                               'boxShadow': '0 4px 12px rgba(0,0,0,0.15)'}
                    )
                ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                          'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'textAlign': 'center',
                          'marginBottom': '30px'})
            else:
                image_display = html.Div(
                    f"Image not found: {image_filename}", 
                    style={'color': '#e74c3c', 'padding': '20px', 'textAlign': 'center'}
                )
        except Exception as img_error:
            image_display = html.Div(
                f"Error loading image: {str(img_error)}", 
                style={'color': '#e74c3c', 'padding': '20px', 'textAlign': 'center'}
            )
        
        return stats_display, text_display, image_display
        
    except Exception as e:
        error_display = html.Div([
            html.H3('Error processing page', style={'color': '#e74c3c'}),
            html.Pre(str(e))
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)'})
        return error_display, html.Div(), html.Div()

# === NEW CALLBACK: Update subset/superset analysis display (Tab 3) ===
@app.callback(
    [Output('subset-stats-display', 'children'),
     Output('subset-pairs-display', 'children'),
     Output('subset-full-text-display', 'children'),
     Output('page-image-display-subset', 'children')],
    [Input('page-dropdown-subset', 'value'),
     Input('reconstruction-threshold-subset', 'value'),
     Input('proximity-slider-subset', 'value'),
     Input('min-consensus-subset', 'value'),
     Input('position-method-subset', 'value')]
)
def update_subset_analysis(page_num, threshold, proximity, min_consensus, position_method):
    if page_num is None:
        return html.Div("No page selected"), html.Div(), html.Div(), html.Div()
    
    try:
        # Build graph and get merged lines
        G = build_graph(page_num, threshold, dataframes_num_char_excluded)
        merged_lines = merge_lines(G, position_method)
        
        # Find subset/superset relationships with proximity constraint
        relationships, line_groups = find_subset_superset_relationships(
            merged_lines, min_consensus, proximity
        )
        
        # Create summary statistics
        num_groups = len(set(line_groups.values())) if line_groups else 0
        num_affected_lines = len(line_groups)
        
        stats_display = html.Div([
            html.H3(f'Subset/Superset Summary for Page {int(page_num)}', 
                   style={'color': '#e74c3c', 'marginBottom': '15px'}),
            html.Div([
                html.Div([
                    html.H4(len(relationships), 
                           style={'margin': '0', 'color': '#e74c3c', 'fontSize': '32px'}),
                    html.P('Relationships Found', style={'margin': '5px 0 0 0', 'color': '#7f8c8d'})
                ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                         'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                         'margin': '10px'}),
                
                html.Div([
                    html.H4(num_groups, 
                           style={'margin': '0', 'color': '#f39c12', 'fontSize': '32px'}),
                    html.P('Related Groups', style={'margin': '5px 0 0 0', 'color': '#7f8c8d'})
                ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                         'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                         'margin': '10px'}),
                
                html.Div([
                    html.H4(num_affected_lines, 
                           style={'margin': '0', 'color': '#3498db', 'fontSize': '32px'}),
                    html.P('Lines Affected', style={'margin': '5px 0 0 0', 'color': '#7f8c8d'})
                ], style={'textAlign': 'center', 'padding': '20px', 'background': 'white',
                         'borderRadius': '8px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
                         'margin': '10px'})
            ], style={'display': 'flex', 'flexWrap': 'wrap', 'justifyContent': 'center'})
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'marginBottom': '30px'})
        
        # Create relationship pairs table
        if relationships:
            pairs_data = []
            for rel in relationships:
                pairs_data.append({
                    'Group': line_groups.get(rel['idx_a'], '-'),
                    'Distance': rel['distance'],
                    'Relationship': rel['relationship'],
                    'Superset Line #': rel['superset_line_num'],
                    'Superset Text': rel['text_a'] if rel['superset_idx'] == rel['idx_a'] else rel['text_b'],
                    'Superset Length': rel['len_a'] if rel['superset_idx'] == rel['idx_a'] else rel['len_b'],
                    'Subset Line #': rel['subset_line_num'],
                    'Subset Text': rel['text_a'] if rel['subset_idx'] == rel['idx_a'] else rel['text_b'],
                    'Subset Length': rel['len_a'] if rel['subset_idx'] == rel['idx_a'] else rel['len_b']
                })
            
            pairs_display = html.Div([
                html.H3('Detected Subset/Superset Pairs', 
                       style={'color': '#e74c3c', 'marginBottom': '15px'}),
                dash_table.DataTable(
                    data=pairs_data,
                    columns=[
                        {'name': 'Group', 'id': 'Group'},
                        {'name': 'Distance', 'id': 'Distance'},
                        {'name': 'Relationship', 'id': 'Relationship'},
                        {'name': 'Superset Line #', 'id': 'Superset Line #'},
                        {'name': 'Superset Text', 'id': 'Superset Text'},
                        {'name': 'Length', 'id': 'Superset Length'},
                        {'name': 'Subset Line #', 'id': 'Subset Line #'},
                        {'name': 'Subset Text', 'id': 'Subset Text'},
                        {'name': 'Length', 'id': 'Subset Length'}
                    ],
                    style_cell={
                        'textAlign': 'left',
                        'padding': '12px',
                        'fontSize': '14px',
                        'whiteSpace': 'normal',
                        'height': 'auto'
                    },
                    style_cell_conditional=[
                        {'if': {'column_id': 'Group'}, 'width': '80px', 'textAlign': 'center', 'fontWeight': 'bold'},
                        {'if': {'column_id': 'Distance'}, 'width': '80px', 'textAlign': 'center'},
                        {'if': {'column_id': 'Relationship'}, 'width': '150px'},
                        {'if': {'column_id': 'Superset Line #'}, 'width': '80px', 'textAlign': 'center'},
                        {'if': {'column_id': 'Subset Line #'}, 'width': '80px', 'textAlign': 'center'},
                        {'if': {'column_id': 'Superset Length'}, 'width': '80px', 'textAlign': 'center'},
                        {'if': {'column_id': 'Subset Length'}, 'width': '80px', 'textAlign': 'center'}
                    ],
                    style_header={
                        'backgroundColor': '#e74c3c',
                        'color': 'white',
                        'fontWeight': 'bold'
                    },
                    style_data_conditional=[
                        {'if': {'row_index': 'odd'}, 'backgroundColor': '#fff5f5'}
                    ],
                    page_action="native",
                    page_size=20
                )
            ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                      'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'marginBottom': '30px'})
        else:
            pairs_display = html.Div([
                html.H3('No Subset/Superset Relationships Found', 
                       style={'color': '#2ecc71', 'marginBottom': '15px'}),
                html.P('No lines with the specified minimum consensus have subset/superset relationships.',
                      style={'color': '#7f8c8d'})
            ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                      'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'marginBottom': '30px'})
        
        # Create full text table with labeling
        full_table_data = []
        for idx, line in enumerate(merged_lines):
            group_id = line_groups.get(idx, '')
            
            # Determine relationship label
            relationship_label = ''
            if idx in line_groups:
                # Find if this is superset or subset in any relationship
                for rel in relationships:
                    if rel['superset_idx'] == idx:
                        relationship_label = '⊃ Superset'
                        break
                    elif rel['subset_idx'] == idx:
                        relationship_label = '⊂ Subset'
                        break
            
            full_table_data.append({
                'Line #': idx + 1,
                'Group ID': group_id,
                'Role': relationship_label,
                'Text': line['text'],
                'Consensus': line['consensus'],
                'Length': len(line['text'])
            })
        
        full_text_display = html.Div([
            html.H3('Full Reconstructed Text with Labels', 
                   style={'color': '#34495e', 'marginBottom': '15px'}),
            dash_table.DataTable(
                data=full_table_data,
                columns=[
                    {'name': 'Line #', 'id': 'Line #'},
                    {'name': 'Group ID', 'id': 'Group ID'},
                    {'name': 'Role', 'id': 'Role'},
                    {'name': 'Text', 'id': 'Text'},
                    {'name': 'Consensus', 'id': 'Consensus'},
                    {'name': 'Length', 'id': 'Length'}
                ],
                style_cell={
                    'textAlign': 'left',
                    'padding': '12px',
                    'fontSize': '14px',
                    'whiteSpace': 'normal',
                    'height': 'auto'
                },
                style_cell_conditional=[
                    {'if': {'column_id': 'Line #'}, 'width': '80px', 'textAlign': 'center'},
                    {'if': {'column_id': 'Group ID'}, 'width': '100px', 'textAlign': 'center'},
                    {'if': {'column_id': 'Role'}, 'width': '120px', 'textAlign': 'center'},
                    {'if': {'column_id': 'Text'}, 'minWidth': '400px'},
                    {'if': {'column_id': 'Consensus'}, 'width': '100px', 'textAlign': 'center'},
                    {'if': {'column_id': 'Length'}, 'width': '80px', 'textAlign': 'center'}
                ],
                style_header={
                    'backgroundColor': '#667eea',
                    'color': 'white',
                    'fontWeight': 'bold'
                },
                style_data_conditional=[
                    {'if': {'row_index': 'odd'}, 'backgroundColor': '#f8f9fa'},
                    # Highlight lines in groups
                    {'if': {'filter_query': '{Group ID} != ""', 'column_id': 'Group ID'},
                     'backgroundColor': '#ffebee', 'fontWeight': 'bold', 'color': '#c62828'},
                    {'if': {'filter_query': '{Role} contains "Superset"'},
                     'backgroundColor': '#fff3e0', 'borderLeft': '4px solid #ff9800'},
                    {'if': {'filter_query': '{Role} contains "Subset"'},
                     'backgroundColor': '#e3f2fd', 'borderLeft': '4px solid #2196f3'}
                ],
                page_action="native",
                page_size=50,
                sort_action="native",
                filter_action="native"
            )
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'marginBottom': '30px'})
        
        # Create page image display
        try:
            image_filename = f"{int(page_num):03d}.jpg"
            image_path = IMAGE_DIR / image_filename
            
            if image_path.exists():
                with open(image_path, 'rb') as f:
                    encoded_image = base64.b64encode(f.read()).decode()
                
                image_display = html.Div([
                    html.H3(f"📄 Page {int(page_num)} Image", style={'color': '#34495e', 'marginBottom': '15px'}),
                    html.Img(
                        src=f"data:image/jpeg;base64,{encoded_image}",
                        style={'maxWidth': '100%', 'height': 'auto', 'borderRadius': '8px',
                               'boxShadow': '0 4px 12px rgba(0,0,0,0.15)'}
                    )
                ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                          'boxShadow': '0 2px 8px rgba(0,0,0,0.1)', 'textAlign': 'center',
                          'marginBottom': '30px'})
            else:
                image_display = html.Div(
                    f"Image not found: {image_filename}", 
                    style={'color': '#e74c3c', 'padding': '20px', 'textAlign': 'center'}
                )
        except Exception as img_error:
            image_display = html.Div(
                f"Error loading image: {str(img_error)}", 
                style={'color': '#e74c3c', 'padding': '20px', 'textAlign': 'center'}
            )
        
        return stats_display, pairs_display, full_text_display, image_display
        
    except Exception as e:
        error_display = html.Div([
            html.H3('Error processing subset analysis', style={'color': '#e74c3c'}),
            html.Pre(str(e))
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)'})
        return error_display, html.Div(), html.Div(), html.Div()

# === CALLBACK: Evaluation (Tab 4) ===
@app.callback(
    [Output('hustru-summary-stats', 'children'),
     Output('hustru-plots-display', 'children'),
     Output('hustru-detailed-table', 'children')],
    [Input('btn-calculate-tab4-realgt', 'n_clicks')],
    [State('tab4-direct-ocrs', 'value'),
     State('tab4-consensus-modes', 'value'),
     State('tab4-matching-mode', 'value'),
     State('tab4-fuzzy-threshold', 'value'),
     State('tab4-distance-threshold', 'value'),
     State('tab4-position-method', 'value'),
     State('tab4-page-focus', 'value')]
)
def update_hustru_evaluation(
    n_clicks,
    selected_direct_ocrs,
    selected_consensus_modes,
    matching_mode,
    fuzzy_threshold,
    threshold,
    position_method,
    page_focus,
):
    if n_clicks == 0:
        return html.Div(), html.Div(), html.Div()

    try:
        if real_gt.empty:
            error_display = html.Div(
                "RealGT.csv is empty or could not be parsed.",
                style={"color": "#e74c3c", "padding": "20px"},
            )
            return error_display, html.Div(), html.Div()

        if isinstance(selected_direct_ocrs, str):
            selected_direct_ocrs = [selected_direct_ocrs]
        normalized_direct = {
            str(ocr_name).strip().lower()
            for ocr_name in (selected_direct_ocrs or [])
        }
        selected_direct_ocrs = [
            ocr_name for ocr_name in TAB4_DIRECT_OCR_OPTIONS
            if ocr_name in normalized_direct
        ]
        selected_consensus_modes = [
            str(mode).strip().lower()
            for mode in (selected_consensus_modes or [])
            if str(mode).strip().lower() in TAB4_CONSENSUS_OPTIONS
        ]
        if not selected_direct_ocrs and not selected_consensus_modes:
            selected_direct_ocrs = TAB4_DIRECT_OCR_OPTIONS.copy()

        matching_mode = str(matching_mode or "fuzzy").strip().lower()
        if matching_mode not in {"exact", "fuzzy"}:
            matching_mode = "fuzzy"
        fuzzy_threshold = float(fuzzy_threshold if fuzzy_threshold is not None else 0.90)
        fuzzy_threshold = max(0.0, min(1.0, fuzzy_threshold))
        threshold = safe_float(threshold, default=5.0)
        position_method = str(position_method or "median").strip().lower()
        if position_method not in {"mean", "median"}:
            position_method = "median"

        gt_pages = tab4_get_real_gt_pages()
        comparison_records = []

        for page_num in gt_pages:
            gt_records = tab4_build_gt_records_for_page(page_num)
            if not gt_records:
                continue
            gt_by_column = tab4_group_records_by_column(gt_records)
            page_data = tab4_build_page_data_for_worker_all_types(page_num)

            merged_lines = []
            dynamic_threshold = np.nan
            global_consensus_modes = {"dynamic", "fixed5"}
            if any(mode in global_consensus_modes for mode in selected_consensus_modes):
                G = build_graph_closest_partner(page_data, threshold)
                merged_lines = merge_lines(G, position_method)
                ocrs_present, _absent_ocrs = detect_absent_ocrs(G)
                corrupted_ocrs, _ocr_stats = detect_corrupted_ocrs(merged_lines)
                dynamic_threshold, _available_ocrs, _reasoning = calculate_dynamic_threshold(
                    ocrs_present, corrupted_ocrs
                )

            for ocr_name in selected_direct_ocrs:
                pred_records = tab4_collect_direct_ocr_records_for_page(page_data, ocr_name)
                pred_by_column = tab4_group_records_by_column(pred_records)
                method_label = f"Direct OCR - {get_tab5_ocr_display_name(ocr_name)}"
                columns = sorted(set(gt_by_column.keys()) | set(pred_by_column.keys()))
                for column in columns:
                    stats = tab4_match_predictions_to_gt(
                        pred_records=pred_by_column.get(column, []),
                        gt_records=gt_by_column.get(column, []),
                        matching_mode=matching_mode,
                        fuzzy_threshold=fuzzy_threshold,
                        row_decay=6.0,
                    )
                    comparison_records.append({
                        "page": int(page_num),
                        "column": int(column),
                        "method_type": "direct",
                        "method_key": str(ocr_name),
                        "method_label": method_label,
                        "selection_rule": f"dataset == {ocr_name}",
                        "dynamic_threshold": np.nan,
                        "matching_mode": matching_mode,
                        "tp": int(stats["tp"]),
                        "fp": int(stats["fp"]),
                        "fn": int(stats["fn"]),
                        "predicted_lines": int(len(pred_by_column.get(column, []))),
                        "gt_lines": int(len(gt_by_column.get(column, []))),
                        "precision": float(stats["precision"]),
                        "recall": float(stats["recall"]),
                        "f1": float(stats["f1"]),
                        "mean_similarity": stats["mean_similarity"],
                        "row_mae": stats["row_mae"],
                        "matched_with_row": int(stats["matched_with_row"]),
                        "extra_prediction_sample": stats["extra_prediction_sample"],
                        "missing_gt_sample": stats["missing_gt_sample"],
                    })

            for mode in selected_consensus_modes:
                if mode == "amazon_mineru_fixed2":
                    pred_records, selection_rule = tab4_collect_consensus_amazon_mineru_records_for_page(
                        page_data=page_data,
                        threshold=threshold,
                        position_method=position_method,
                    )
                    dynamic_threshold_value = np.nan
                else:
                    pred_records, selection_rule = tab4_collect_consensus_records_for_page(
                        merged_lines=merged_lines,
                        consensus_mode=mode,
                        dynamic_threshold=dynamic_threshold,
                    )
                    dynamic_threshold_value = float(dynamic_threshold) if mode == "dynamic" else np.nan
                pred_by_column = tab4_group_records_by_column(pred_records)
                method_label = TAB4_CONSENSUS_LABELS.get(mode, mode)
                columns = sorted(set(gt_by_column.keys()) | set(pred_by_column.keys()))
                for column in columns:
                    stats = tab4_match_predictions_to_gt(
                        pred_records=pred_by_column.get(column, []),
                        gt_records=gt_by_column.get(column, []),
                        matching_mode=matching_mode,
                        fuzzy_threshold=fuzzy_threshold,
                        row_decay=6.0,
                    )
                    comparison_records.append({
                        "page": int(page_num),
                        "column": int(column),
                        "method_type": "consensus",
                        "method_key": f"consensus_{mode}",
                        "method_label": method_label,
                        "selection_rule": selection_rule,
                        "dynamic_threshold": dynamic_threshold_value,
                        "matching_mode": matching_mode,
                        "tp": int(stats["tp"]),
                        "fp": int(stats["fp"]),
                        "fn": int(stats["fn"]),
                        "predicted_lines": int(len(pred_by_column.get(column, []))),
                        "gt_lines": int(len(gt_by_column.get(column, []))),
                        "precision": float(stats["precision"]),
                        "recall": float(stats["recall"]),
                        "f1": float(stats["f1"]),
                        "mean_similarity": stats["mean_similarity"],
                        "row_mae": stats["row_mae"],
                        "matched_with_row": int(stats["matched_with_row"]),
                        "extra_prediction_sample": stats["extra_prediction_sample"],
                        "missing_gt_sample": stats["missing_gt_sample"],
                    })

        comparison_df = pd.DataFrame(comparison_records)
        if comparison_df.empty:
            warn_display = html.Div(
                "No comparison rows generated. Check RealGT page values and selected datasets.",
                style={"color": "#e74c3c", "padding": "20px"},
            )
            return warn_display, html.Div(), html.Div()

        method_summary_rows = []
        for (method_key, method_label, method_type), method_df in comparison_df.groupby(
            ["method_key", "method_label", "method_type"], as_index=False
        ):
            tp = int(method_df["tp"].sum())
            fp = int(method_df["fp"].sum())
            fn = int(method_df["fn"].sum())
            pred_total = int(method_df["predicted_lines"].sum())
            gt_total = int(method_df["gt_lines"].sum())
            precision = safe_ratio(tp, tp + fp)
            recall = safe_ratio(tp, tp + fn)
            f1 = safe_ratio(2 * precision * recall, precision + recall)

            sim_mask = method_df["mean_similarity"].notna()
            sim_weight = method_df.loc[sim_mask, "tp"].sum()
            weighted_sim = (
                (method_df.loc[sim_mask, "mean_similarity"] * method_df.loc[sim_mask, "tp"]).sum() / sim_weight
                if sim_weight > 0
                else np.nan
            )

            row_mask = method_df["row_mae"].notna()
            row_weight = method_df.loc[row_mask, "matched_with_row"].sum()
            weighted_row_mae = (
                (method_df.loc[row_mask, "row_mae"] * method_df.loc[row_mask, "matched_with_row"]).sum() / row_weight
                if row_weight > 0
                else np.nan
            )

            method_summary_rows.append({
                "method_type": method_type,
                "method_key": method_key,
                "method_label": method_label,
                "pages_covered": int(method_df["page"].nunique()),
                "gt_lines": gt_total,
                "predicted_lines": pred_total,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "mean_similarity": weighted_sim,
                "row_mae": weighted_row_mae,
            })

        method_summary_df = pd.DataFrame(method_summary_rows).sort_values(
            by=["f1", "recall", "precision"],
            ascending=[False, False, False],
        ).reset_index(drop=True)

        page_method_df = (
            comparison_df.groupby(["page", "method_key", "method_label", "method_type"], as_index=False)[
                ["tp", "fp", "fn", "predicted_lines", "gt_lines"]
            ]
            .sum()
            .sort_values(["page", "method_label"])
            .reset_index(drop=True)
        )
        page_method_df["precision"] = page_method_df.apply(
            lambda r: safe_ratio(r["tp"], r["tp"] + r["fp"]), axis=1
        )
        page_method_df["recall"] = page_method_df.apply(
            lambda r: safe_ratio(r["tp"], r["tp"] + r["fn"]), axis=1
        )
        page_method_df["f1"] = page_method_df.apply(
            lambda r: safe_ratio(2 * r["precision"] * r["recall"], r["precision"] + r["recall"]), axis=1
        )

        total_gt_lines = int(real_gt[real_gt["page"].isin(gt_pages)].shape[0])
        total_pages = int(len(gt_pages))
        methods_evaluated = int(len(method_summary_df))
        best_row = method_summary_df.iloc[0] if not method_summary_df.empty else None
        best_direct = (
            method_summary_df[method_summary_df["method_type"] == "direct"].sort_values("f1", ascending=False).head(1)
        )
        best_consensus = (
            method_summary_df[method_summary_df["method_type"] == "consensus"].sort_values("f1", ascending=False).head(1)
        )

        summary_display = html.Div([
            html.H3("RealGT Overall Comparison", style={"color": "#27ae60", "marginBottom": "14px"}),
            html.Div([
                html.Div([
                    html.H4(f"{total_pages}", style={"margin": "0", "fontSize": "30px", "color": "#2d3436"}),
                    html.P("GT pages", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{total_gt_lines}", style={"margin": "0", "fontSize": "30px", "color": "#2d3436"}),
                    html.P("GT lines", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{methods_evaluated}", style={"margin": "0", "fontSize": "30px", "color": "#2d3436"}),
                    html.P("Methods compared", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(
                        f"{best_row['f1']:.3f}" if best_row is not None else "n/a",
                        style={"margin": "0", "fontSize": "30px", "color": "#00b894"},
                    ),
                    html.P(
                        f"Best F1: {best_row['method_label']}" if best_row is not None else "Best F1: n/a",
                        style={"margin": "6px 0 0 0", "color": "#7f8c8d"},
                    ),
                ], style={"textAlign": "center", "padding": "14px"}),
            ], style={"display": "flex", "flexWrap": "wrap", "justifyContent": "space-around"}),
            html.P(
                f"Matching: {matching_mode} | Fuzzy threshold: {fuzzy_threshold:.2f} | "
                f"Consensus distance: {threshold:.1f} | Position: {position_method}",
                style={"marginTop": "10px", "color": "#555", "textAlign": "center", "fontWeight": "bold"},
            ),
            html.P(
                f"Best direct: {best_direct.iloc[0]['method_label']} ({best_direct.iloc[0]['f1']:.3f})"
                if not best_direct.empty else "Best direct: n/a",
                style={"marginTop": "4px", "color": "#555", "textAlign": "center"},
            ),
            html.P(
                f"Best consensus: {best_consensus.iloc[0]['method_label']} ({best_consensus.iloc[0]['f1']:.3f})"
                if not best_consensus.empty else "Best consensus: n/a",
                style={"marginTop": "2px", "color": "#555", "textAlign": "center"},
            ),
        ], style={"background": "white", "padding": "24px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        plot_metrics_df = method_summary_df.melt(
            id_vars=["method_label"],
            value_vars=["precision", "recall", "f1"],
            var_name="metric",
            value_name="score",
        )
        fig_overall = px.bar(
            plot_metrics_df,
            x="method_label",
            y="score",
            color="metric",
            barmode="group",
            title="Overall Precision / Recall / F1 by Method",
        )
        fig_overall.update_layout(
            xaxis_title="Method",
            yaxis_title="Score",
            yaxis_range=[0, 1.0],
            legend_title="Metric",
            height=520,
        )
        fig_overall.update_xaxes(tickangle=-20)

        selected_page = safe_int(page_focus) if str(page_focus) != "all" else None
        if selected_page is None:
            fig_page = px.line(
                page_method_df,
                x="page",
                y="f1",
                color="method_label",
                markers=True,
                title="Page-by-Page F1 (All GT Pages)",
            )
            fig_page.update_layout(yaxis_range=[0, 1.0], height=520)
            detail_df = page_method_df.copy()
            detail_columns = [
                "page", "method_label", "gt_lines", "predicted_lines",
                "tp", "fp", "fn", "precision", "recall", "f1",
            ]
        else:
            page_detail_df = comparison_df[comparison_df["page"] == int(selected_page)].copy()
            page_detail_df["column_label"] = page_detail_df["column"].apply(lambda c: f"Col {int(c)}")
            fig_page = px.bar(
                page_detail_df,
                x="column_label",
                y="f1",
                color="method_label",
                barmode="group",
                title=f"Per-Column F1 on Page {int(selected_page)}",
                hover_data=["tp", "fp", "fn", "predicted_lines", "gt_lines", "selection_rule"],
            )
            fig_page.update_layout(yaxis_range=[0, 1.0], height=520)
            detail_df = page_detail_df.copy()
            detail_columns = [
                "page", "column", "method_label", "selection_rule", "dynamic_threshold",
                "gt_lines", "predicted_lines", "tp", "fp", "fn",
                "precision", "recall", "f1", "mean_similarity", "row_mae",
                "extra_prediction_sample", "missing_gt_sample",
            ]

        display_method_df = method_summary_df.copy()
        for col in ["precision", "recall", "f1", "mean_similarity", "row_mae"]:
            if col in display_method_df.columns:
                display_method_df[col] = pd.to_numeric(display_method_df[col], errors="coerce").round(4)

        display_detail_df = detail_df.copy()
        for col in ["precision", "recall", "f1", "dynamic_threshold", "mean_similarity", "row_mae"]:
            if col in display_detail_df.columns:
                display_detail_df[col] = pd.to_numeric(display_detail_df[col], errors="coerce").round(4)

        mismatch_df = comparison_df[
            (comparison_df["extra_prediction_sample"].astype(str) != "") |
            (comparison_df["missing_gt_sample"].astype(str) != "")
        ].copy()
        if selected_page is not None:
            mismatch_df = mismatch_df[mismatch_df["page"] == int(selected_page)].copy()
        mismatch_df = mismatch_df.sort_values(["page", "column", "method_label"]).head(200)

        plots_display = html.Div([
            html.Div([
                dcc.Graph(figure=fig_overall),
                dcc.Graph(figure=fig_page),
            ], style={"background": "white", "padding": "18px 24px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"}),
        ])

        detailed_table = html.Div([
            html.H3("Method Ranking (Total)", style={"color": "#27ae60", "marginBottom": "12px"}),
            dash_table.DataTable(
                data=display_method_df.to_dict("records"),
                columns=[{"name": col.replace("_", " ").title(), "id": col} for col in display_method_df.columns],
                style_cell={"textAlign": "left", "padding": "10px", "fontSize": "13px"},
                style_cell_conditional=[
                    {"if": {"column_id": "method_label"}, "minWidth": "220px"},
                    {"if": {"column_id": "f1"}, "width": "90px", "textAlign": "center"},
                    {"if": {"column_id": "precision"}, "width": "90px", "textAlign": "center"},
                    {"if": {"column_id": "recall"}, "width": "90px", "textAlign": "center"},
                    {"if": {"column_id": "row_mae"}, "width": "95px", "textAlign": "center"},
                ],
                style_header={"backgroundColor": "#27ae60", "color": "white", "fontWeight": "bold"},
                style_data_conditional=[
                    {"if": {"row_index": 0}, "backgroundColor": "#eafaf1", "fontWeight": "bold"},
                    {"if": {"row_index": "odd"}, "backgroundColor": "#f8f9fa"},
                ],
                page_action="none",
                sort_action="native",
            ),

            html.H3(
                f"Page Detail ({'All pages' if selected_page is None else f'Page {int(selected_page)}'})",
                style={"color": "#27ae60", "marginTop": "22px", "marginBottom": "12px"},
            ),
            dash_table.DataTable(
                data=display_detail_df[detail_columns].to_dict("records"),
                columns=[{"name": col.replace("_", " ").title(), "id": col} for col in detail_columns],
                style_cell={
                    "textAlign": "left",
                    "padding": "10px",
                    "fontSize": "12px",
                    "whiteSpace": "normal",
                    "height": "auto",
                },
                style_header={"backgroundColor": "#1f4e79", "color": "white", "fontWeight": "bold"},
                style_data_conditional=[
                    {"if": {"row_index": "odd"}, "backgroundColor": "#f8f9fa"},
                    {"if": {"filter_query": "{f1} >= 0.90"}, "backgroundColor": "#eafaf1"},
                    {"if": {"filter_query": "{f1} < 0.60"}, "backgroundColor": "#fff3cd"},
                ],
                page_action="native",
                page_size=30,
                sort_action="native",
                filter_action="native",
            ),

            html.H3("Mismatch Samples", style={"color": "#27ae60", "marginTop": "22px", "marginBottom": "12px"}),
            dash_table.DataTable(
                data=mismatch_df.to_dict("records"),
                columns=[
                    {"name": "Page", "id": "page"},
                    {"name": "Column", "id": "column"},
                    {"name": "Method", "id": "method_label"},
                    {"name": "Extra Prediction Sample", "id": "extra_prediction_sample"},
                    {"name": "Missing GT Sample", "id": "missing_gt_sample"},
                ],
                style_cell={
                    "textAlign": "left",
                    "padding": "10px",
                    "fontSize": "12px",
                    "whiteSpace": "normal",
                    "height": "auto",
                },
                style_cell_conditional=[
                    {"if": {"column_id": "page"}, "width": "70px", "textAlign": "center"},
                    {"if": {"column_id": "column"}, "width": "80px", "textAlign": "center"},
                    {"if": {"column_id": "method_label"}, "width": "220px"},
                    {"if": {"column_id": "extra_prediction_sample"}, "minWidth": "280px"},
                    {"if": {"column_id": "missing_gt_sample"}, "minWidth": "280px"},
                ],
                style_header={"backgroundColor": "#6c5ce7", "color": "white", "fontWeight": "bold"},
                style_data_conditional=[{"if": {"row_index": "odd"}, "backgroundColor": "#f8f9fa"}],
                page_action="native",
                page_size=20,
                sort_action="native",
                filter_action="native",
            ),
        ], style={"background": "white", "padding": "24px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        return summary_display, plots_display, detailed_table

    except Exception as e:
        import traceback
        error_display = html.Div([
            html.H3('Error processing RealGT evaluation', style={'color': '#e74c3c'}),
            html.Pre(str(e)),
            html.Pre(traceback.format_exc())
        ], style={'background': 'white', 'padding': '25px', 'borderRadius': '12px',
                  'boxShadow': '0 2px 8px rgba(0,0,0,0.1)'})
        return error_display, html.Div(), html.Div()

# === CALLBACK: Tab 9 Line Diff vs RealGT ===
@app.callback(
    [Output("tab9-summary-stats", "children"),
     Output("tab9-plots-display", "children"),
     Output("tab9-detailed-table", "children")],
    [Input("btn-calculate-tab9", "n_clicks")],
    [State("tab9-source-mode", "value"),
     State("tab9-direct-ocr", "value"),
     State("tab9-consensus-mode", "value"),
     State("tab9-matching-mode", "value"),
     State("tab9-fuzzy-threshold", "value"),
     State("tab9-distance-threshold", "value"),
     State("tab9-position-method", "value"),
     State("tab9-page-focus", "value"),
     State("tab9-status-filter", "value")]
)
def update_tab9_realgt_line_diff(
    n_clicks,
    source_mode,
    direct_ocr,
    consensus_mode,
    matching_mode,
    fuzzy_threshold,
    threshold,
    position_method,
    page_focus,
    status_filter,
):
    if n_clicks == 0:
        return html.Div(), html.Div(), html.Div()

    try:
        if real_gt.empty:
            error_display = html.Div(
                "RealGT.csv is empty or could not be parsed.",
                style={"color": "#e74c3c", "padding": "20px"},
            )
            return error_display, html.Div(), html.Div()

        source_mode = str(source_mode or "direct").strip().lower()
        if source_mode not in {"direct", "consensus"}:
            source_mode = "direct"

        direct_ocr = str(direct_ocr or "amazon").strip().lower()
        if direct_ocr not in TAB4_DIRECT_OCR_OPTIONS:
            direct_ocr = "amazon"

        consensus_mode = str(consensus_mode or "dynamic").strip().lower()
        if consensus_mode not in TAB4_CONSENSUS_OPTIONS:
            consensus_mode = "dynamic"

        matching_mode = str(matching_mode or "fuzzy").strip().lower()
        if matching_mode not in {"exact", "fuzzy"}:
            matching_mode = "fuzzy"

        fuzzy_threshold = float(fuzzy_threshold if fuzzy_threshold is not None else 0.90)
        fuzzy_threshold = max(0.0, min(1.0, fuzzy_threshold))
        threshold = safe_float(threshold, default=5.0)
        position_method = str(position_method or "median").strip().lower()
        if position_method not in {"mean", "median"}:
            position_method = "median"

        if isinstance(status_filter, str):
            status_filter = [status_filter]
        valid_statuses = {
            str(status).strip().lower()
            for status in (status_filter or [])
            if str(status).strip().lower() in TAB9_STATUS_ORDER
        }
        if not valid_statuses:
            valid_statuses = set(TAB9_STATUS_ORDER.keys())

        selected_page = safe_int(page_focus) if str(page_focus) != "all" else None
        gt_pages = tab4_get_real_gt_pages()

        all_diff_records = []
        method_label_used = ""
        selection_rules_seen = set()

        for page_num in gt_pages:
            gt_records = tab4_build_gt_records_for_page(page_num)
            if not gt_records:
                continue

            gt_by_column = tab4_group_records_by_column(gt_records)
            pred_records, method_label, selection_rule, _dynamic_threshold = tab9_collect_prediction_records_for_page(
                page_num=page_num,
                prediction_source=source_mode,
                direct_ocr=direct_ocr,
                consensus_mode=consensus_mode,
                threshold=threshold,
                position_method=position_method,
            )
            method_label_used = method_label
            selection_rules_seen.add(selection_rule)

            pred_by_column = tab4_group_records_by_column(pred_records)
            columns = sorted(set(gt_by_column.keys()) | set(pred_by_column.keys()))

            for column in columns:
                detail_records, _stats = tab9_match_predictions_to_gt_with_details(
                    pred_records=pred_by_column.get(column, []),
                    gt_records=gt_by_column.get(column, []),
                    page_num=page_num,
                    column_num=column,
                    method_label=method_label,
                    selection_rule=selection_rule,
                    matching_mode=matching_mode,
                    fuzzy_threshold=fuzzy_threshold,
                    row_decay=6.0,
                )
                all_diff_records.extend(detail_records)

        if not all_diff_records:
            warn_display = html.Div(
                "No line-level differences generated. Check RealGT page values and selected source.",
                style={"color": "#e74c3c", "padding": "20px"},
            )
            return warn_display, html.Div(), html.Div()

        diff_df = pd.DataFrame(all_diff_records)
        diff_df["status_rank"] = (
            diff_df["status"].map(TAB9_STATUS_ORDER).fillna(99).astype(int)
        )
        diff_df["sort_row"] = diff_df["gt_row"].where(diff_df["gt_row"].notna(), diff_df["pred_row"])
        diff_df = diff_df.sort_values(
            by=["page", "column", "sort_row", "status_rank"],
            ascending=[True, True, True, True],
        ).reset_index(drop=True)

        scope_df = diff_df.copy()
        if selected_page is not None:
            scope_df = scope_df[scope_df["page"] == int(selected_page)].copy()

        if scope_df.empty:
            warn_display = html.Div(
                "No rows available for the selected page.",
                style={"color": "#e74c3c", "padding": "20px"},
            )
            return warn_display, html.Div(), html.Div()

        tp = int((scope_df["status"] == "matched").sum())
        fp = int((scope_df["status"] == "extra_prediction").sum())
        fn = int((scope_df["status"] == "missing_gt").sum())
        gt_total = int(tp + fn)
        pred_total = int(tp + fp)
        precision = safe_ratio(tp, pred_total)
        recall = safe_ratio(tp, gt_total)
        f1 = safe_ratio(2 * precision * recall, precision + recall)

        matched_scope_df = scope_df[scope_df["status"] == "matched"].copy()
        exact_matches = int(matched_scope_df["is_exact"].fillna(False).sum())
        exact_rate = safe_ratio(exact_matches, tp)
        # mean_similarity = (
        #     float(matched_scope_df["similarity"].mean())
        #     if not matched_scope_df.empty else np.nan
        # )
        mean_similarity = (
            len(matched_scope_df.loc[matched_scope_df["similarity"] != 1])
            if not matched_scope_df.empty else np.nan
        )
        mean_row_gap = (
            float(matched_scope_df["row_gap"].dropna().mean())
            if not matched_scope_df.empty and matched_scope_df["row_gap"].notna().any()
            else np.nan
        )

        page_summary_rows = []
        for page_num, page_df in scope_df.groupby("page", as_index=False):
            page_tp = int((page_df["status"] == "matched").sum())
            page_fp = int((page_df["status"] == "extra_prediction").sum())
            page_fn = int((page_df["status"] == "missing_gt").sum())
            page_gt = int(page_tp + page_fn)
            page_pred = int(page_tp + page_fp)
            page_precision = safe_ratio(page_tp, page_pred)
            page_recall = safe_ratio(page_tp, page_gt)
            page_f1 = safe_ratio(2 * page_precision * page_recall, page_precision + page_recall)
            page_matched = page_df[page_df["status"] == "matched"]
            page_exact = int(page_matched["is_exact"].fillna(False).sum())
            page_summary_rows.append({
                "page": int(page_num),
                "gt_lines": page_gt,
                "predicted_lines": page_pred,
                "matched": page_tp,
                "missing_gt": page_fn,
                "extra_prediction": page_fp,
                "precision": float(page_precision),
                "recall": float(page_recall),
                "f1": float(page_f1),
                "exact_match_rate": float(safe_ratio(page_exact, page_tp)),
                "mean_similarity": (
                    float(page_matched["similarity"].mean())
                    if not page_matched.empty else np.nan
                ),
            })

        page_summary_df = pd.DataFrame(page_summary_rows).sort_values("page").reset_index(drop=True)

        summary_display = html.Div([
            html.H3("Line-Level Diff Summary", style={"color": "#16a085", "marginBottom": "14px"}),
            html.Div([
                html.Div([
                    html.H4(f"{int(scope_df['page'].nunique())}", style={"margin": "0", "fontSize": "30px", "color": "#2d3436"}),
                    html.P("Pages in view", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{gt_total}", style={"margin": "0", "fontSize": "30px", "color": "#2d3436"}),
                    html.P("GT lines", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{pred_total}", style={"margin": "0", "fontSize": "30px", "color": "#2d3436"}),
                    html.P("Predicted lines", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{f1:.3f}", style={"margin": "0", "fontSize": "30px", "color": "#16a085"}),
                    html.P("F1", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{exact_rate:.3f}", style={"margin": "0", "fontSize": "30px", "color": "#00b894"}),
                    html.P("Exact match rate", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
            ], style={"display": "flex", "flexWrap": "wrap", "justifyContent": "space-around"}),
            html.P(
                f"Source: {method_label_used or 'n/a'} | Matching: {matching_mode} | "
                f"Fuzzy threshold: {fuzzy_threshold:.2f} | "
                f"Consensus distance: {threshold:.1f} | Position: {position_method}",
                style={"marginTop": "10px", "color": "#555", "textAlign": "center", "fontWeight": "bold"},
            ),
            html.P(
                f"Precision: {precision:.3f} | Recall: {recall:.3f} | "
                f"Mean matched similarity: {mean_similarity:.3f}" if not np.isnan(mean_similarity)
                else f"Precision: {precision:.3f} | Recall: {recall:.3f} | Mean matched similarity: n/a",
                style={"marginTop": "4px", "color": "#555", "textAlign": "center"},
            ),
            html.P(
                f"Mean row gap (matched lines): {mean_row_gap:.2f}" if not np.isnan(mean_row_gap)
                else "Mean row gap (matched lines): n/a",
                style={"marginTop": "2px", "color": "#555", "textAlign": "center"},
            ),
            html.P(
                "Selection rule(s): " + " | ".join(sorted(selection_rules_seen)[:4]),
                style={"marginTop": "2px", "color": "#555", "textAlign": "center"},
            ),
        ], style={"background": "white", "padding": "24px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        if selected_page is None:
            status_plot_df = (
                scope_df.groupby(["page", "status_label"], as_index=False)
                .size()
                .rename(columns={"size": "count"})
            )
            fig_status = px.bar(
                status_plot_df,
                x="page",
                y="count",
                color="status_label",
                barmode="stack",
                title="Line-Level Status by Page (All GT Pages)",
            )
            fig_status.update_layout(height=500, xaxis_title="Page", yaxis_title="Lines")

            metric_plot_df = page_summary_df.melt(
                id_vars=["page"],
                value_vars=["precision", "recall", "f1"],
                var_name="metric",
                value_name="score",
            )
            fig_quality = px.line(
                metric_plot_df,
                x="page",
                y="score",
                color="metric",
                markers=True,
                title="Page-by-Page Precision / Recall / F1",
            )
            fig_quality.update_layout(height=500, yaxis_range=[0, 1.0], xaxis_title="Page", yaxis_title="Score")
        else:
            status_plot_df = (
                scope_df.groupby(["column", "status_label"], as_index=False)
                .size()
                .rename(columns={"size": "count"})
            )
            status_plot_df["column_label"] = status_plot_df["column"].apply(lambda c: f"Col {int(c)}")
            fig_status = px.bar(
                status_plot_df,
                x="column_label",
                y="count",
                color="status_label",
                barmode="stack",
                title=f"Line-Level Status by Column (Page {int(selected_page)})",
            )
            fig_status.update_layout(height=500, xaxis_title="Column", yaxis_title="Lines")

            column_summary_rows = []
            for column, col_df in scope_df.groupby("column", as_index=False):
                col_tp = int((col_df["status"] == "matched").sum())
                col_fp = int((col_df["status"] == "extra_prediction").sum())
                col_fn = int((col_df["status"] == "missing_gt").sum())
                col_gt = int(col_tp + col_fn)
                col_pred = int(col_tp + col_fp)
                col_precision = safe_ratio(col_tp, col_pred)
                col_recall = safe_ratio(col_tp, col_gt)
                col_f1 = safe_ratio(2 * col_precision * col_recall, col_precision + col_recall)
                column_summary_rows.append({
                    "column_label": f"Col {int(column)}",
                    "precision": float(col_precision),
                    "recall": float(col_recall),
                    "f1": float(col_f1),
                })

            column_summary_df = pd.DataFrame(column_summary_rows).sort_values("column_label").reset_index(drop=True)
            metric_plot_df = column_summary_df.melt(
                id_vars=["column_label"],
                value_vars=["precision", "recall", "f1"],
                var_name="metric",
                value_name="score",
            )
            fig_quality = px.bar(
                metric_plot_df,
                x="column_label",
                y="score",
                color="metric",
                barmode="group",
                title=f"Precision / Recall / F1 by Column (Page {int(selected_page)})",
            )
            fig_quality.update_layout(height=500, yaxis_range=[0, 1.0], xaxis_title="Column", yaxis_title="Score")

        plots_display = html.Div([
            html.Div([
                dcc.Graph(figure=fig_status),
                dcc.Graph(figure=fig_quality),
            ], style={"background": "white", "padding": "18px 24px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"}),
        ])

        detail_df = scope_df.copy()
        detail_df = detail_df[detail_df["status"].isin(valid_statuses)].copy()
        for col in ["gt_row", "pred_row", "row_gap", "row_score", "similarity", "match_score"]:
            if col in detail_df.columns:
                detail_df[col] = pd.to_numeric(detail_df[col], errors="coerce").round(4)

        display_page_summary_df = page_summary_df.copy()
        for col in ["precision", "recall", "f1", "exact_match_rate", "mean_similarity"]:
            if col in display_page_summary_df.columns:
                display_page_summary_df[col] = pd.to_numeric(display_page_summary_df[col], errors="coerce").round(4)

        detailed_table = html.Div([
            html.H3(
                f"Page Summary ({'All pages' if selected_page is None else f'Page {int(selected_page)}'})",
                style={"color": "#16a085", "marginBottom": "12px"},
            ),
            dash_table.DataTable(
                data=display_page_summary_df.to_dict("records"),
                columns=[{"name": col.replace("_", " ").title(), "id": col} for col in display_page_summary_df.columns],
                style_cell={"textAlign": "left", "padding": "10px", "fontSize": "13px"},
                style_header={"backgroundColor": "#16a085", "color": "white", "fontWeight": "bold"},
                style_data_conditional=[{"if": {"row_index": "odd"}, "backgroundColor": "#f8f9fa"}],
                page_action="native",
                page_size=20,
                sort_action="native",
                filter_action="native",
            ),

            html.H3(
                f"Line Differences ({len(detail_df)} rows shown)",
                style={"color": "#16a085", "marginTop": "22px", "marginBottom": "12px"},
            ),
            dash_table.DataTable(
                data=detail_df.to_dict("records"),
                columns=[
                    {"name": "Page", "id": "page"},
                    {"name": "Column", "id": "column"},
                    {"name": "Status", "id": "status_label"},
                    {"name": "GT Row", "id": "gt_row"},
                    {"name": "Pred Row", "id": "pred_row"},
                    {"name": "Row Gap", "id": "row_gap"},
                    {"name": "Similarity", "id": "similarity"},
                    {"name": "Exact Match", "id": "is_exact"},
                    {"name": "GT Line", "id": "gt_text"},
                    {"name": "Predicted Line", "id": "pred_text"},
                    {"name": "Diff Preview", "id": "diff_preview"},
                    {"name": "Method", "id": "method_label"},
                    {"name": "Selection Rule", "id": "selection_rule"},
                ],
                style_cell={
                    "textAlign": "left",
                    "padding": "10px",
                    "fontSize": "12px",
                    "whiteSpace": "normal",
                    "height": "auto",
                },
                style_cell_conditional=[
                    {"if": {"column_id": "page"}, "width": "70px", "textAlign": "center"},
                    {"if": {"column_id": "column"}, "width": "80px", "textAlign": "center"},
                    {"if": {"column_id": "status_label"}, "width": "170px"},
                    {"if": {"column_id": "gt_row"}, "width": "90px", "textAlign": "center"},
                    {"if": {"column_id": "pred_row"}, "width": "90px", "textAlign": "center"},
                    {"if": {"column_id": "row_gap"}, "width": "90px", "textAlign": "center"},
                    {"if": {"column_id": "similarity"}, "width": "90px", "textAlign": "center"},
                    {"if": {"column_id": "is_exact"}, "width": "90px", "textAlign": "center"},
                    {"if": {"column_id": "gt_text"}, "minWidth": "260px"},
                    {"if": {"column_id": "pred_text"}, "minWidth": "260px"},
                    {"if": {"column_id": "diff_preview"}, "minWidth": "320px"},
                    {"if": {"column_id": "method_label"}, "width": "200px"},
                    {"if": {"column_id": "selection_rule"}, "minWidth": "190px"},
                ],
                style_header={"backgroundColor": "#1f4e79", "color": "white", "fontWeight": "bold"},
                style_data_conditional=[
                    {"if": {"row_index": "odd"}, "backgroundColor": "#f8f9fa"},
                    {"if": {"filter_query": "{status_label} = \"Missing In Prediction\""}, "backgroundColor": "#ffecec"},
                    {"if": {"filter_query": "{status_label} = \"Extra Prediction\""}, "backgroundColor": "#fff6e5"},
                    {"if": {"filter_query": "{status_label} = \"Matched\""}, "backgroundColor": "#ecfff5"},
                    {"if": {"filter_query": "{status_label} = \"Matched\" && {similarity} < 0.90"}, "fontWeight": "bold"},
                ],
                page_action="native",
                page_size=40,
                sort_action="native",
                filter_action="native",
            ),
        ], style={"background": "white", "padding": "24px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        return summary_display, plots_display, detailed_table

    except Exception as e:
        import traceback
        error_display = html.Div([
            html.H3("Error processing line differences vs RealGT", style={"color": "#e74c3c"}),
            html.Pre(str(e)),
            html.Pre(traceback.format_exc()),
        ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)"})
        return error_display, html.Div(), html.Div()

# === CALLBACK: Tab 5 Job Control + Progress Polling ===
@app.callback(
    [Output("tab5-job-id", "data"),
     Output("tab5-progress-display", "children"),
     Output("tab5-summary-stats", "children"),
     Output("tab5-plots-display", "children"),
     Output("tab5-progress-interval", "disabled"),
     Output("tab5-progress-interval", "n_intervals")],
    [Input("btn-calculate-tab5", "n_clicks"),
     Input("tab5-progress-interval", "n_intervals")],
    [State("distance-threshold-tab5", "value"),
     State("position-method-tab5", "value"),
     State("selection-mode-tab5", "value"),
     State("matching-mode-tab5", "value"),
     State("fuzzy-threshold-tab5", "value"),
     State("entry-filter-tab5", "value"),
     State("evaluation-mode-tab5", "value"),
     State("ocr-datasets-tab5", "value"),
     State("tab5-job-id", "data")],
    prevent_initial_call=True
)
def control_tab5_evaluation(
    n_clicks,
    _n_intervals,
    threshold,
    position_method,
    selection_mode,
    matching_mode,
    fuzzy_threshold,
    entry_filter,
    evaluation_mode,
    selected_ocrs,
    job_id,
):
    from dash import callback_context

    if not callback_context.triggered:
        return no_update, no_update, no_update, no_update, True, no_update

    trigger_id = callback_context.triggered[0]["prop_id"].split(".")[0]

    if trigger_id == "btn-calculate-tab5":
        if not n_clicks or n_clicks <= 0:
            return no_update, no_update, no_update, no_update, True, no_update

        normalized_entry_filter = normalize_tab5_entry_filter(entry_filter)
        normalized_evaluation_mode = normalize_tab5_evaluation_mode(evaluation_mode)
        normalized_selected_ocrs = normalize_tab5_direct_ocrs(selected_ocrs)

        if normalized_evaluation_mode == "ocr_direct":
            page_map, _page_stats, _amazon_pages = get_tab5_ocr_vs_amazon_page_map(
                normalized_selected_ocrs,
                normalized_entry_filter,
            )
            direct_tasks = int(sum(len(page_list) for page_list in page_map.values()))
            consensus_tasks = len({
                page_num for page_list in page_map.values() for page_num in page_list
            })
            total_pages = direct_tasks + int(consensus_tasks)
            progress_unit = "dataset-page tasks"
        else:
            pages = get_tab5_filtered_pages(normalized_entry_filter)
            total_pages = len(pages)
            progress_unit = "pages"

        new_job_id = str(uuid.uuid4())

        initialize_tab5_job(new_job_id, total_pages, unit_label=progress_unit)
        initial_progress = render_tab5_progress({
            "progress": 0,
            "total": total_pages,
            "unit_label": progress_unit,
            "status": "running",
            "message": "Starting parallel workers...",
        })

        worker = threading.Thread(
            target=run_tab5_evaluation_job,
            args=(
                new_job_id,
                threshold,
                position_method,
                5,
                selection_mode or "fixed5",
                matching_mode or "exact",
                float(fuzzy_threshold if fuzzy_threshold is not None else 0.90),
                normalized_entry_filter,
                normalized_evaluation_mode,
                normalized_selected_ocrs,
            ),
            daemon=True,
        )
        worker.start()

        return new_job_id, initial_progress, html.Div(), html.Div(), False, 0

    if trigger_id == "tab5-progress-interval":
        if not job_id:
            return no_update, no_update, no_update, no_update, True, no_update

        with tab5_jobs_lock:
            job = tab5_jobs.get(job_id)

        if job is None:
            missing = html.Div("Job not found or expired.", style={"color": "#e74c3c", "padding": "12px"})
            return no_update, missing, html.Div(), html.Div(), True, no_update

        progress_display = render_tab5_progress(job)
        status = job.get("status")

        if status == "running":
            return no_update, progress_display, no_update, no_update, False, no_update

        if status == "error":
            error_display = html.Div([
                html.H4("Evaluation Failed", style={"color": "#e74c3c"}),
                html.Pre(job.get("error", "Unknown error"))
            ], style={"background": "white", "padding": "20px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)"})
            return no_update, progress_display, error_display, html.Div(), True, no_update

        if status == "done":
            result = job.get("result", {})
            summary_display, plots_display = build_tab5_result_components(result)
            return no_update, progress_display, summary_display, plots_display, True, no_update

    return no_update, no_update, no_update, no_update, no_update, no_update


# === CALLBACK: Tab 6 page options ===
@app.callback(
    [Output("fp-page-tab6", "options"),
     Output("fp-page-tab6", "value")],
    [Input("entry-filter-tab6", "value"),
     Input("evaluation-mode-tab6", "value"),
     Input("direct-ocr-tab6", "value")],
    State("fp-page-tab6", "value"),
)
def update_tab6_page_options(entry_filter, evaluation_mode, direct_ocr_name, current_page):
    entry_filter = normalize_tab5_entry_filter(entry_filter)
    evaluation_mode = normalize_tab5_evaluation_mode(evaluation_mode)

    amazon_df = filter_tab5_entries(
        dataframes_num_char_excluded.get(TAB5_AMAZON_OCR_KEY, pd.DataFrame()),
        entry_filter,
    )
    candidate_pages = set(get_tab5_page_ids(amazon_df))

    if evaluation_mode == "ocr_direct":
        ocr_key = str(direct_ocr_name or "").strip().lower()
        if ocr_key not in TAB5_DIRECT_OCR_OPTIONS:
            ocr_key = TAB5_DIRECT_OCR_OPTIONS[0]
        ocr_df = filter_tab5_entries(
            dataframes_num_char_excluded.get(ocr_key, pd.DataFrame()),
            entry_filter,
        )
        candidate_pages = candidate_pages & set(get_tab5_page_ids(ocr_df))

    pages = sorted(int(page) for page in candidate_pages)
    options = [{"label": f"Page {page}", "value": int(page)} for page in pages]

    if not pages:
        return options, None

    selected_page = current_page if current_page in pages else pages[0]
    return options, selected_page


# === CALLBACK: Tab 6 FP Inspector ===
@app.callback(
    [Output("tab6-fp-summary", "children"),
     Output("tab6-fp-table", "children"),
     Output("tab6-page-image", "children")],
    [Input("fp-page-tab6", "value"),
     Input("distance-threshold-tab6", "value"),
     Input("position-method-tab6", "value"),
     Input("selection-mode-tab6", "value"),
     Input("matching-mode-tab6", "value"),
     Input("fuzzy-threshold-tab6", "value"),
     Input("entry-filter-tab6", "value"),
     Input("evaluation-mode-tab6", "value"),
     Input("direct-ocr-tab6", "value")],
)
def update_tab6_false_positive_inspector(
    page_num,
    distance_threshold,
    position_method,
    selection_mode,
    matching_mode,
    fuzzy_threshold,
    entry_filter,
    evaluation_mode,
    direct_ocr_name,
):
    if page_num is None:
        message = html.Div(
            "No comparable pages found for the selected mode/filter.",
            style={"background": "white", "padding": "20px", "borderRadius": "12px", "color": "#e74c3c"}
        )
        return message, html.Div(), html.Div()

    try:
        summary, fp_df = analyze_tab5_false_positives_for_page(
            page_num=page_num,
            distance_threshold=distance_threshold,
            position_method=position_method,
            consensus_mode=selection_mode,
            matching_mode=matching_mode,
            fuzzy_threshold=fuzzy_threshold,
            entry_filter=entry_filter,
            evaluation_mode=evaluation_mode,
            direct_ocr_name=direct_ocr_name,
        )

        if "error" in summary:
            error_card = html.Div([
                html.H3("FP Inspector Error", style={"color": "#e74c3c", "marginBottom": "12px"}),
                html.Pre(summary["error"]),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
            return error_card, html.Div(), html.Div()

        if summary.get("evaluation_mode") == "ocr_direct":
            mode_label = f"Direct OCR ({get_tab5_ocr_display_name(summary.get('selected_ocr'))}) vs Amazon"
            consensus_meta = html.P(
                "Selection mode controls are ignored in direct OCR mode.",
                style={"color": "#7f8c8d", "marginTop": "8px", "fontStyle": "italic"}
            )
        else:
            mode_label = "Consensus vs Amazon"
            consensus_meta = html.Div([
                html.P(
                    f"Selection rule: {summary.get('selection_rule')}",
                    style={"color": "#555", "marginTop": "8px", "fontWeight": "bold"}
                ),
                html.P(
                    f"Dynamic threshold: {summary.get('dynamic_threshold'):.2f} | "
                    f"Reliable OCRs: {summary.get('available_ocrs')} | "
                    f"Absent: {summary.get('absent_ocrs')} | Corrupted: {summary.get('corrupted_ocrs')}",
                    style={"color": "#555", "marginTop": "4px"}
                ) if summary.get("dynamic_threshold") is not None else html.Div(),
            ])

        matching_label = (
            f"Fuzzy (threshold={summary.get('fuzzy_threshold', 0.90):.2f})"
            if summary.get("matching_mode") == "fuzzy"
            else "Exact"
        )

        summary_display = html.Div([
            html.H3(f"FP Inspector - Page {int(summary.get('page'))}",
                    style={"color": "#8e44ad", "marginBottom": "15px"}),
            html.Div([
                html.Div([
                    html.H4(f"{summary.get('fp', 0)}", style={"margin": "0", "color": "#c0392b", "fontSize": "30px"}),
                    html.P("False Positives", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('tp', 0)}", style={"margin": "0", "color": "#27ae60", "fontSize": "30px"}),
                    html.P("True Positives", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('fn', 0)}", style={"margin": "0", "color": "#2980b9", "fontSize": "30px"}),
                    html.P("False Negatives", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('precision', 0.0):.1%}", style={"margin": "0", "color": "#8e44ad", "fontSize": "30px"}),
                    html.P("Precision", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
            ], style={"display": "flex", "flexWrap": "wrap", "justifyContent": "space-around"}),
            html.P(
                f"Mode: {mode_label} | Matching: {matching_label} | Entry filter: {get_tab5_entry_filter_label(summary.get('entry_filter'))}",
                style={"marginTop": "12px", "color": "#555", "fontWeight": "bold", "textAlign": "center"}
            ),
            html.P(
                f"Predicted lines: {summary.get('total_predicted_lines', 0)} | Amazon lines: {summary.get('total_amazon_lines', 0)}",
                style={"marginTop": "6px", "color": "#555", "textAlign": "center"}
            ),
            consensus_meta,
        ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        if fp_df.empty:
            table_display = html.Div([
                html.H3("False Positive Details", style={"color": "#8e44ad", "marginBottom": "12px"}),
                html.P("No false positives were found for the selected configuration.",
                       style={"color": "#2e7d32", "fontWeight": "bold"}),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
        else:
            table_df = fp_df.copy()
            table_df = table_df.sort_values(by=["column", "nearest_similarity"], ascending=[True, False])

            table_display = html.Div([
                html.H3("False Positive Lines and Nearest Amazon Match",
                        style={"color": "#8e44ad", "marginBottom": "12px"}),
                dash_table.DataTable(
                    data=table_df.to_dict("records"),
                    columns=[
                        {"name": "Column", "id": "column"},
                        {"name": "FP Text", "id": "prediction_text"},
                        {"name": "Prediction Source", "id": "prediction_source"},
                        {"name": "Consensus", "id": "prediction_consensus"},
                        {"name": "Nearest Amazon Line", "id": "nearest_amazon_line"},
                        {"name": "Nearest Similarity", "id": "nearest_similarity"},
                        {"name": "Fuzzy Threshold", "id": "fuzzy_threshold"},
                        {"name": "Gap (sim-threshold)", "id": "threshold_gap"},
                        {"name": "Within Threshold", "id": "within_threshold"},
                        {"name": "Col TP", "id": "tp_in_column"},
                        {"name": "Col FP", "id": "fp_in_column"},
                        {"name": "Col FN", "id": "fn_in_column"},
                    ],
                    style_cell={
                        "textAlign": "left",
                        "padding": "12px",
                        "fontSize": "13px",
                        "whiteSpace": "normal",
                        "height": "auto",
                    },
                    style_cell_conditional=[
                        {"if": {"column_id": "column"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "prediction_consensus"}, "width": "90px", "textAlign": "center"},
                        {"if": {"column_id": "nearest_similarity"}, "width": "120px", "textAlign": "center"},
                        {"if": {"column_id": "fuzzy_threshold"}, "width": "120px", "textAlign": "center"},
                        {"if": {"column_id": "threshold_gap"}, "width": "140px", "textAlign": "center"},
                        {"if": {"column_id": "within_threshold"}, "width": "120px", "textAlign": "center"},
                        {"if": {"column_id": "tp_in_column"}, "width": "80px", "textAlign": "center"},
                        {"if": {"column_id": "fp_in_column"}, "width": "80px", "textAlign": "center"},
                        {"if": {"column_id": "fn_in_column"}, "width": "80px", "textAlign": "center"},
                        {"if": {"column_id": "prediction_text"}, "minWidth": "260px"},
                        {"if": {"column_id": "nearest_amazon_line"}, "minWidth": "260px"},
                    ],
                    style_header={
                        "backgroundColor": "#8e44ad",
                        "color": "white",
                        "fontWeight": "bold",
                    },
                    style_data_conditional=[
                        {"if": {"row_index": "odd"}, "backgroundColor": "#f8f3fb"},
                        {
                            "if": {"filter_query": "{threshold_gap} >= -0.10 && {threshold_gap} < 0", "column_id": "threshold_gap"},
                            "backgroundColor": "#fff3cd",
                            "color": "#7a5d00",
                            "fontWeight": "bold",
                        },
                    ],
                    page_action="native",
                    page_size=25,
                    sort_action="native",
                    filter_action="native",
                ),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        image_display = get_tab5_page_image_component(page_num)
        return summary_display, table_display, image_display

    except Exception as e:
        error_display = html.Div([
            html.H3("Error in FP Inspector", style={"color": "#e74c3c"}),
            html.Pre(str(e)),
        ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
        return error_display, html.Div(), html.Div()


# === CALLBACK: Tab 7 Final Union Dataset ===
@app.callback(
    [Output("tab7-summary", "children"),
     Output("tab7-breakdown-table", "children"),
     Output("tab7-enriched-table", "children"),
     Output("tab7-export-info", "children")],
    Input("tab7-build-btn", "n_clicks"),
    [State("tab7-entry-filter", "value"),
     State("tab7-selection-mode", "value"),
     State("tab7-distance-threshold", "value"),
     State("tab7-position-method", "value"),
     State("tab7-matching-mode", "value"),
     State("tab7-fuzzy-threshold", "value"),
     State("tab7-fp-equality-threshold", "value")],
    prevent_initial_call=False,
)
def update_tab7_union_dataset(
    n_clicks,
    entry_filter,
    selection_mode,
    distance_threshold,
    position_method,
    matching_mode,
    fuzzy_threshold,
    fp_equality_threshold,
):
    if not n_clicks:
        intro = html.Div([
            html.H3("Ready to Build", style={"color": "#c0392b", "marginBottom": "10px"}),
            html.P(
                "Press 'Build / Refresh Final Dataset' to construct the text-only union dataset.",
                style={"margin": "0", "color": "#555"},
            ),
        ], style={"background": "white", "padding": "20px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
        return intro, html.Div(), html.Div(), html.Div()

    try:
        result = build_tab7_union_datasets(
            entry_filter=entry_filter,
            selection_mode=selection_mode,
            distance_threshold=distance_threshold,
            position_method=position_method,
            matching_mode=matching_mode,
            fuzzy_threshold=fuzzy_threshold,
            fp_equality_threshold=fp_equality_threshold,
        )

        summary = result.get("summary", {})
        fp_breakdown_df = result.get("fp_breakdown_df", pd.DataFrame())
        enriched_df = result.get("enriched_df", pd.DataFrame())
        cache_status = result.get("cache_status", "miss")

        matching_label = (
            f"fuzzy ({summary.get('fuzzy_threshold', 0.90):.2f})"
            if summary.get("matching_mode") == "fuzzy"
            else "exact"
        )

        summary_display = html.Div([
            html.H3("Union Summary", style={"color": "#c0392b", "marginBottom": "14px"}),
            html.Div([
                html.Div([
                    html.H4(f"{summary.get('amazon_unique_lines', 0)}", style={"margin": "0", "color": "#1f4e79", "fontSize": "30px"}),
                    html.P("Amazon lines", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('mineru_fp_total', 0)}", style={"margin": "0", "color": "#d35400", "fontSize": "30px"}),
                    html.P("MinerU FP", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('consensus_fp_total', 0)}", style={"margin": "0", "color": "#8e44ad", "fontSize": "30px"}),
                    html.P("Consensus FP", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('intersection_count', 0)}", style={"margin": "0", "color": "#16a085", "fontSize": "30px"}),
                    html.P("FP intersection", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('fp_union_count', 0)}", style={"margin": "0", "color": "#c0392b", "fontSize": "30px"}),
                    html.P("FP union", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('enriched_total_lines', 0)}", style={"margin": "0", "color": "#2e7d32", "fontSize": "30px"}),
                    html.P("Final dataset lines", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
            ], style={"display": "flex", "flexWrap": "wrap", "justifyContent": "space-around"}),
            html.P(
                f"Entry filter: {get_tab5_entry_filter_label(summary.get('entry_filter'))} | "
                f"Consensus selection: {summary.get('selection_mode')} | "
                f"Matching: {matching_label} | "
                f"Equality threshold (Consensus vs MinerU): {summary.get('fp_equality_threshold', 0.90):.2f}",
                style={"marginTop": "10px", "color": "#555", "fontWeight": "bold", "textAlign": "center"},
            ),
            html.P(
                f"Intersection: {summary.get('intersection_pct_of_union', 0.0):.1f}% | "
                f"MinerU-only: {summary.get('mineru_only_pct_of_union', 0.0):.1f}% | "
                f"Consensus-only: {summary.get('consensus_only_pct_of_union', 0.0):.1f}% | "
                f"Added vs Amazon: {summary.get('added_lines_vs_amazon', 0)} lines",
                style={"marginTop": "6px", "color": "#555", "textAlign": "center"},
            ),
        ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        if fp_breakdown_df.empty:
            breakdown_display = html.Div([
                html.H3("FP Set Breakdown", style={"color": "#c0392b", "marginBottom": "12px"}),
                html.P("No false-positive lines were found with the selected configuration.",
                       style={"color": "#2e7d32", "fontWeight": "bold"}),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
        else:
            breakdown_df = fp_breakdown_df.copy()
            breakdown_df["category"] = breakdown_df["category"].map({
                "fp_intersection": "Intersection",
                "fp_mineru_only": "MinerU only",
                "fp_consensus_only": "Consensus only",
            }).fillna(breakdown_df["category"])

            breakdown_display = html.Div([
                html.H3("FP Set Breakdown (Consensus vs MinerU)",
                        style={"color": "#c0392b", "marginBottom": "12px"}),
                dash_table.DataTable(
                    data=breakdown_df.to_dict("records"),
                    columns=[
                        {"name": "Category", "id": "category"},
                        {"name": "Page", "id": "page"},
                        {"name": "Column", "id": "column"},
                        {"name": "Union Text", "id": "line_text"},
                        {"name": "MinerU Text", "id": "mineru_text"},
                        {"name": "Consensus Text", "id": "consensus_text"},
                        {"name": "Similarity", "id": "similarity"},
                    ],
                    style_cell={
                        "textAlign": "left",
                        "padding": "12px",
                        "fontSize": "13px",
                        "whiteSpace": "normal",
                        "height": "auto",
                    },
                    style_cell_conditional=[
                        {"if": {"column_id": "page"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "column"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "similarity"}, "width": "100px", "textAlign": "center"},
                        {"if": {"column_id": "category"}, "width": "150px"},
                        {"if": {"column_id": "line_text"}, "minWidth": "230px"},
                        {"if": {"column_id": "mineru_text"}, "minWidth": "220px"},
                        {"if": {"column_id": "consensus_text"}, "minWidth": "220px"},
                    ],
                    style_header={
                        "backgroundColor": "#c0392b",
                        "color": "white",
                        "fontWeight": "bold",
                    },
                    style_data_conditional=[
                        {"if": {"row_index": "odd"}, "backgroundColor": "#fef5f4"},
                    ],
                    page_action="native",
                    page_size=25,
                    sort_action="native",
                    filter_action="native",
                ),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        if enriched_df.empty:
            enriched_display = html.Div([
                html.H3("Final Enriched Dataset", style={"color": "#c0392b", "marginBottom": "12px"}),
                html.P("Result is empty for the selected configuration.", style={"color": "#e74c3c", "fontWeight": "bold"}),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
        else:
            display_columns = [
                "page",
                "column",
                "line_text",
                "source_type",
                "from_amazon",
                "from_consensus_fp",
                "from_mineru_fp",
                "fp_overlap_similarity",
            ]
            enriched_display = html.Div([
                html.H3("Final Enriched Dataset (Amazon + FP Union)",
                        style={"color": "#c0392b", "marginBottom": "12px"}),
                dash_table.DataTable(
                    data=enriched_df[display_columns].to_dict("records"),
                    columns=[
                        {"name": "Page", "id": "page"},
                        {"name": "Column", "id": "column"},
                        {"name": "Line", "id": "line_text"},
                        {"name": "Source Type", "id": "source_type"},
                        {"name": "Amazon", "id": "from_amazon"},
                        {"name": "Consensus FP", "id": "from_consensus_fp"},
                        {"name": "MinerU FP", "id": "from_mineru_fp"},
                        {"name": "FP Overlap Similarity", "id": "fp_overlap_similarity"},
                    ],
                    style_cell={
                        "textAlign": "left",
                        "padding": "12px",
                        "fontSize": "13px",
                        "whiteSpace": "normal",
                        "height": "auto",
                    },
                    style_cell_conditional=[
                        {"if": {"column_id": "page"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "column"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "from_amazon"}, "width": "80px", "textAlign": "center"},
                        {"if": {"column_id": "from_consensus_fp"}, "width": "110px", "textAlign": "center"},
                        {"if": {"column_id": "from_mineru_fp"}, "width": "100px", "textAlign": "center"},
                        {"if": {"column_id": "fp_overlap_similarity"}, "width": "150px", "textAlign": "center"},
                        {"if": {"column_id": "source_type"}, "width": "220px"},
                        {"if": {"column_id": "line_text"}, "minWidth": "320px"},
                    ],
                    style_header={
                        "backgroundColor": "#1f4e79",
                        "color": "white",
                        "fontWeight": "bold",
                    },
                    style_data_conditional=[
                        {"if": {"row_index": "odd"}, "backgroundColor": "#f8f9fa"},
                        {
                            "if": {"filter_query": "{source_type} = fp_intersection", "column_id": "source_type"},
                            "backgroundColor": "#d4efdf",
                            "fontWeight": "bold",
                            "color": "#1e8449",
                        },
                    ],
                    page_action="native",
                    page_size=30,
                    sort_action="native",
                    filter_action="native",
                ),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        export_display = html.Div([
            html.H4("Saved Outputs", style={"color": "#34495e", "marginBottom": "10px"}),
            html.P(
                f"Enriched dataset CSV: {result.get('enriched_path')}",
                style={"marginBottom": "6px", "color": "#2c3e50"},
            ),
            html.P(
                f"FP breakdown CSV: {result.get('fp_breakdown_path')}",
                style={"marginBottom": "6px", "color": "#2c3e50"},
            ),
            html.P(
                f"Cache status: {'reused previous computation' if cache_status == 'hit' else 'computed fresh'}",
                style={"marginBottom": "6px", "color": "#7f8c8d", "fontStyle": "italic"},
            ),
            html.P(
                f"Pages considered: {summary.get('pages_considered', 0)} | "
                f"Consensus errors: {summary.get('consensus_error_pages', 0)} | "
                f"MinerU errors: {summary.get('mineru_error_pages', 0)} | "
                f"Workers (Consensus/MinerU): "
                f"{summary.get('consensus_workers', 0)}/{summary.get('mineru_workers', 0)} "
                f"(target up to {summary.get('max_workers_target', TAB7_MAX_WORKERS)})",
                style={"margin": "0", "color": "#7f8c8d"},
            ),
        ], style={"background": "white", "padding": "20px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        return summary_display, breakdown_display, enriched_display, export_display

    except Exception as e:
        error_display = html.Div([
            html.H3("Error building final union dataset", style={"color": "#e74c3c"}),
            html.Pre(str(e)),
        ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
        return error_display, html.Div(), html.Div(), html.Div()


# === CALLBACK: Tab 8 Character-Wise Refinement ===
@app.callback(
    [
        Output("tab8-summary", "children"),
        Output("tab8-global-metrics", "children"),
        Output("tab8-refined-table", "children"),
        Output("tab8-candidates-table", "children"),
        Output("tab8-char-table", "children"),
        Output("tab8-export-info", "children"),
    ],
    Input("tab8-build-btn", "n_clicks"),
    [
        State("tab8-entry-filter", "value"),
        State("tab8-selection-mode", "value"),
        State("tab8-distance-threshold", "value"),
        State("tab8-position-method", "value"),
        State("tab8-matching-mode", "value"),
        State("tab8-fuzzy-threshold", "value"),
        State("tab8-fp-equality-threshold", "value"),
        State("tab8-min-similarity", "value"),
        State("tab8-row-decay", "value"),
        State("tab8-support-threshold", "value"),
        State("tab8-low-confidence-threshold", "value"),
        State("tab8-max-lines", "value"),
    ],
    prevent_initial_call=False,
)
def update_tab8_character_refinement(
    n_clicks,
    entry_filter,
    selection_mode,
    distance_threshold,
    position_method,
    matching_mode,
    fuzzy_threshold,
    fp_equality_threshold,
    min_similarity,
    row_decay,
    support_threshold,
    low_conf_threshold,
    max_lines,
):
    if not n_clicks:
        intro = html.Div([
            html.H3("Ready to Refine", style={"color": "#6c5ce7", "marginBottom": "10px"}),
            html.P(
                "Press 'Build / Refresh Character Refinement' to generate weighted character-level outputs from Tab 7 enriched lines.",
                style={"margin": "0", "color": "#555"},
            ),
        ], style={"background": "white", "padding": "20px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
        return intro, html.Div(), html.Div(), html.Div(), html.Div(), html.Div()

    try:
        result = build_tab8_character_refinement_dataset(
            entry_filter=entry_filter,
            selection_mode=selection_mode,
            distance_threshold=distance_threshold,
            position_method=position_method,
            matching_mode=matching_mode,
            fuzzy_threshold=fuzzy_threshold,
            fp_equality_threshold=fp_equality_threshold,
            min_similarity=min_similarity,
            row_decay=row_decay,
            support_threshold=support_threshold,
            low_conf_threshold=low_conf_threshold,
            max_lines=max_lines,
        )

        summary = result.get("summary", {})
        refined_df = result.get("refined_df", pd.DataFrame())
        candidate_df = result.get("candidate_df", pd.DataFrame())
        char_df = result.get("char_df", pd.DataFrame())
        global_metrics_df = result.get("global_metrics_df", pd.DataFrame())
        cache_status = result.get("cache_status", "miss")

        summary_display = html.Div([
            html.H3("Character Refinement Summary", style={"color": "#6c5ce7", "marginBottom": "14px"}),
            html.Div([
                html.Div([
                    html.H4(f"{summary.get('processed_lines', 0)}", style={"margin": "0", "color": "#2d3436", "fontSize": "30px"}),
                    html.P("Processed lines", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('low_confidence_lines', 0)}", style={"margin": "0", "color": "#d63031", "fontSize": "30px"}),
                    html.P("Low-confidence lines", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('low_confidence_pct', 0.0):.1f}%", style={"margin": "0", "color": "#e17055", "fontSize": "30px"}),
                    html.P("Low-confidence rate", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('avg_line_confidence', 0.0):.3f}", style={"margin": "0", "color": "#00b894", "fontSize": "30px"}),
                    html.P("Avg line confidence", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('fallback_amazon_count', 0)}", style={"margin": "0", "color": "#0984e3", "fontSize": "30px"}),
                    html.P("Amazon fallbacks", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
                html.Div([
                    html.H4(f"{summary.get('fallback_best_ocr_count', 0)}", style={"margin": "0", "color": "#6c5ce7", "fontSize": "30px"}),
                    html.P("FP-only fallbacks", style={"margin": "6px 0 0 0", "color": "#7f8c8d"}),
                ], style={"textAlign": "center", "padding": "14px"}),
            ], style={"display": "flex", "flexWrap": "wrap", "justifyContent": "space-around"}),
            html.P(
                f"Entry filter: {get_tab5_entry_filter_label(summary.get('entry_filter'))} | "
                f"Selection: {summary.get('selection_mode')} | Matching: {summary.get('matching_mode')} | "
                f"Fuzzy: {summary.get('fuzzy_threshold', 0.90):.2f} | Similarity floor: {summary.get('min_similarity', 0.70):.2f}",
                style={"marginTop": "10px", "color": "#555", "fontWeight": "bold", "textAlign": "center"},
            ),
            html.P(
                f"Row decay: {summary.get('row_decay', 6.0):.1f} | Support threshold: {summary.get('support_threshold', 0.88):.2f} | "
                f"Low-confidence threshold: {summary.get('low_conf_threshold', 0.62):.2f} | "
                f"Max lines: {summary.get('max_lines', 0)} (0 means all)",
                style={"marginTop": "6px", "color": "#555", "textAlign": "center"},
            ),
        ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        if global_metrics_df.empty:
            global_display = html.Div([
                html.H3("Global OCR Weights", style={"color": "#6c5ce7", "marginBottom": "12px"}),
                html.P("No OCR metric rows were generated.", style={"color": "#e74c3c", "fontWeight": "bold"}),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
        else:
            metrics_df = global_metrics_df.copy()
            for col in ["precision", "recall", "f1", "global_weight"]:
                if col in metrics_df.columns:
                    metrics_df[col] = metrics_df[col].round(4)
            global_display = html.Div([
                html.H3("Global OCR Weights (Precision/F1 Blend)", style={"color": "#6c5ce7", "marginBottom": "12px"}),
                dash_table.DataTable(
                    data=metrics_df.to_dict("records"),
                    columns=[
                        {"name": "OCR", "id": "ocr_label"},
                        {"name": "TP", "id": "tp"},
                        {"name": "FP", "id": "fp"},
                        {"name": "FN", "id": "fn"},
                        {"name": "Precision", "id": "precision"},
                        {"name": "Recall", "id": "recall"},
                        {"name": "F1", "id": "f1"},
                        {"name": "Global Weight", "id": "global_weight"},
                        {"name": "Comparable Columns", "id": "comparable_columns"},
                    ],
                    style_cell={"textAlign": "left", "padding": "12px", "fontSize": "13px"},
                    style_cell_conditional=[
                        {"if": {"column_id": "tp"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "fp"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "fn"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "precision"}, "width": "90px", "textAlign": "center"},
                        {"if": {"column_id": "recall"}, "width": "90px", "textAlign": "center"},
                        {"if": {"column_id": "f1"}, "width": "90px", "textAlign": "center"},
                        {"if": {"column_id": "global_weight"}, "width": "120px", "textAlign": "center"},
                        {"if": {"column_id": "comparable_columns"}, "width": "150px", "textAlign": "center"},
                    ],
                    style_header={"backgroundColor": "#6c5ce7", "color": "white", "fontWeight": "bold"},
                    style_data_conditional=[
                        {"if": {"row_index": "odd"}, "backgroundColor": "#f7f5ff"},
                    ],
                    page_action="none",
                    sort_action="native",
                ),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        if refined_df.empty:
            refined_display = html.Div([
                html.H3("Refined Lines", style={"color": "#6c5ce7", "marginBottom": "12px"}),
                html.P("No refined lines were generated.", style={"color": "#e74c3c", "fontWeight": "bold"}),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
        else:
            refined_display_df = refined_df.copy()
            for col in ["line_confidence", "best_candidate_weight"]:
                if col in refined_display_df.columns:
                    refined_display_df[col] = refined_display_df[col].round(4)
            refined_columns = [
                "page", "column", "source_type", "line_text", "refined_text", "final_text",
                "line_confidence", "is_low_confidence", "final_strategy",
                "best_candidate_ocr", "best_candidate_weight",
            ]
            refined_columns = [col for col in refined_columns if col in refined_display_df.columns]
            refined_display = html.Div([
                html.H3("Refined Dataset (Line-Level Output)", style={"color": "#6c5ce7", "marginBottom": "12px"}),
                dash_table.DataTable(
                    data=refined_display_df[refined_columns].to_dict("records"),
                    columns=[{"name": col.replace("_", " ").title(), "id": col} for col in refined_columns],
                    style_cell={
                        "textAlign": "left",
                        "padding": "12px",
                        "fontSize": "13px",
                        "whiteSpace": "normal",
                        "height": "auto",
                    },
                    style_cell_conditional=[
                        {"if": {"column_id": "page"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "column"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "line_confidence"}, "width": "120px", "textAlign": "center"},
                        {"if": {"column_id": "is_low_confidence"}, "width": "120px", "textAlign": "center"},
                        {"if": {"column_id": "best_candidate_weight"}, "width": "140px", "textAlign": "center"},
                        {"if": {"column_id": "source_type"}, "width": "180px"},
                        {"if": {"column_id": "line_text"}, "minWidth": "260px"},
                        {"if": {"column_id": "refined_text"}, "minWidth": "260px"},
                        {"if": {"column_id": "final_text"}, "minWidth": "260px"},
                    ],
                    style_header={"backgroundColor": "#5d4ec5", "color": "white", "fontWeight": "bold"},
                    style_data_conditional=[
                        {"if": {"row_index": "odd"}, "backgroundColor": "#f9f8ff"},
                        {
                            "if": {"filter_query": "{is_low_confidence} = 1"},
                            "backgroundColor": "#fff3cd",
                        },
                    ],
                    page_action="native",
                    page_size=25,
                    sort_action="native",
                    filter_action="native",
                ),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        if candidate_df.empty:
            candidates_display = html.Div([
                html.H3("Per-OCR Candidate Details", style={"color": "#6c5ce7", "marginBottom": "12px"}),
                html.P("No candidate details available.", style={"color": "#e74c3c", "fontWeight": "bold"}),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
        else:
            candidate_display_df = candidate_df.copy()
            for col in ["similarity", "row_distance", "consensus_support", "global_weight", "local_weight", "final_weight"]:
                if col in candidate_display_df.columns:
                    candidate_display_df[col] = pd.to_numeric(candidate_display_df[col], errors="coerce").round(4)
            candidate_columns = [
                "page", "column", "line_text", "ocr_label", "candidate_rank", "candidate_text",
                "similarity", "row_distance", "row_score", "consensus_support",
                "global_weight", "local_weight", "final_weight", "is_best_candidate",
            ]
            candidate_columns = [col for col in candidate_columns if col in candidate_display_df.columns]
            candidates_display = html.Div([
                html.H3("Per-OCR Candidate Details", style={"color": "#6c5ce7", "marginBottom": "12px"}),
                dash_table.DataTable(
                    data=candidate_display_df[candidate_columns].to_dict("records"),
                    columns=[{"name": col.replace("_", " ").title(), "id": col} for col in candidate_columns],
                    style_cell={
                        "textAlign": "left",
                        "padding": "12px",
                        "fontSize": "13px",
                        "whiteSpace": "normal",
                        "height": "auto",
                    },
                    style_cell_conditional=[
                        {"if": {"column_id": "page"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "column"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "candidate_rank"}, "width": "90px", "textAlign": "center"},
                        {"if": {"column_id": "similarity"}, "width": "90px", "textAlign": "center"},
                        {"if": {"column_id": "row_distance"}, "width": "110px", "textAlign": "center"},
                        {"if": {"column_id": "row_score"}, "width": "90px", "textAlign": "center"},
                        {"if": {"column_id": "consensus_support"}, "width": "120px", "textAlign": "center"},
                        {"if": {"column_id": "global_weight"}, "width": "110px", "textAlign": "center"},
                        {"if": {"column_id": "local_weight"}, "width": "100px", "textAlign": "center"},
                        {"if": {"column_id": "final_weight"}, "width": "100px", "textAlign": "center"},
                        {"if": {"column_id": "is_best_candidate"}, "width": "130px", "textAlign": "center"},
                        {"if": {"column_id": "line_text"}, "minWidth": "230px"},
                        {"if": {"column_id": "candidate_text"}, "minWidth": "230px"},
                    ],
                    style_header={"backgroundColor": "#8075e4", "color": "white", "fontWeight": "bold"},
                    style_data_conditional=[
                        {"if": {"row_index": "odd"}, "backgroundColor": "#f9f8ff"},
                        {
                            "if": {"filter_query": "{is_best_candidate} = 1"},
                            "backgroundColor": "#e8f8f5",
                            "fontWeight": "bold",
                        },
                    ],
                    page_action="native",
                    page_size=30,
                    sort_action="native",
                    filter_action="native",
                ),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        if char_df.empty:
            char_display = html.Div([
                html.H3("Character Confidence Details", style={"color": "#6c5ce7", "marginBottom": "12px"}),
                html.P("No character-level details were generated.", style={"color": "#e74c3c", "fontWeight": "bold"}),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
        else:
            char_display_df = char_df.copy()
            for col in ["line_confidence", "char_confidence", "chosen_char_weight", "top_alt_weight"]:
                if col in char_display_df.columns:
                    char_display_df[col] = pd.to_numeric(char_display_df[col], errors="coerce").round(4)
            char_columns = [
                "page", "column", "alignment_col", "column_type", "chosen_char",
                "char_confidence", "top_alt_char", "top_alt_weight", "amazon_char",
                "is_low_confidence_line", "final_strategy", "vote_debug",
            ]
            char_columns = [col for col in char_columns if col in char_display_df.columns]
            char_display = html.Div([
                html.H3("Character Confidence Details", style={"color": "#6c5ce7", "marginBottom": "12px"}),
                dash_table.DataTable(
                    data=char_display_df[char_columns].to_dict("records"),
                    columns=[{"name": col.replace("_", " ").title(), "id": col} for col in char_columns],
                    style_cell={
                        "textAlign": "left",
                        "padding": "12px",
                        "fontSize": "12px",
                        "whiteSpace": "normal",
                        "height": "auto",
                    },
                    style_cell_conditional=[
                        {"if": {"column_id": "page"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "column"}, "width": "70px", "textAlign": "center"},
                        {"if": {"column_id": "alignment_col"}, "width": "90px", "textAlign": "center"},
                        {"if": {"column_id": "column_type"}, "width": "100px", "textAlign": "center"},
                        {"if": {"column_id": "chosen_char"}, "width": "80px", "textAlign": "center"},
                        {"if": {"column_id": "char_confidence"}, "width": "120px", "textAlign": "center"},
                        {"if": {"column_id": "top_alt_char"}, "width": "90px", "textAlign": "center"},
                        {"if": {"column_id": "top_alt_weight"}, "width": "120px", "textAlign": "center"},
                        {"if": {"column_id": "amazon_char"}, "width": "90px", "textAlign": "center"},
                        {"if": {"column_id": "is_low_confidence_line"}, "width": "140px", "textAlign": "center"},
                        {"if": {"column_id": "final_strategy"}, "width": "190px"},
                        {"if": {"column_id": "vote_debug"}, "minWidth": "260px"},
                    ],
                    style_header={"backgroundColor": "#a29bfe", "color": "white", "fontWeight": "bold"},
                    style_data_conditional=[
                        {"if": {"row_index": "odd"}, "backgroundColor": "#fbfaff"},
                        {
                            "if": {"filter_query": "{char_confidence} < 0.55"},
                            "backgroundColor": "#fff3cd",
                            "fontWeight": "bold",
                        },
                    ],
                    page_action="native",
                    page_size=35,
                    sort_action="native",
                    filter_action="native",
                ),
            ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                      "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        export_display = html.Div([
            html.H4("Saved Outputs", style={"color": "#34495e", "marginBottom": "10px"}),
            html.P(f"Refined line-level CSV: {result.get('refined_path')}", style={"marginBottom": "6px", "color": "#2c3e50"}),
            html.P(f"Per-OCR candidate CSV: {result.get('candidate_path')}", style={"marginBottom": "6px", "color": "#2c3e50"}),
            html.P(f"Character confidence CSV: {result.get('char_path')}", style={"marginBottom": "6px", "color": "#2c3e50"}),
            html.P(f"Global OCR weights CSV: {result.get('global_metrics_path')}", style={"marginBottom": "6px", "color": "#2c3e50"}),
            html.P(f"Tab 7 source dataset CSV: {result.get('tab7_source_path')}", style={"marginBottom": "6px", "color": "#2c3e50"}),
            html.P(
                f"Cache status: {'reused previous computation' if cache_status == 'hit' else 'computed fresh'}",
                style={"marginBottom": "6px", "color": "#7f8c8d", "fontStyle": "italic"},
            ),
        ], style={"background": "white", "padding": "20px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})

        return (
            summary_display,
            global_display,
            refined_display,
            candidates_display,
            char_display,
            export_display,
        )

    except Exception as e:
        error_display = html.Div([
            html.H3("Error building character-wise refinement dataset", style={"color": "#e74c3c"}),
            html.Pre(str(e)),
        ], style={"background": "white", "padding": "25px", "borderRadius": "12px",
                  "boxShadow": "0 2px 8px rgba(0,0,0,0.1)", "marginBottom": "20px"})
        return error_display, html.Div(), html.Div(), html.Div(), html.Div(), html.Div()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8082, debug=False)
