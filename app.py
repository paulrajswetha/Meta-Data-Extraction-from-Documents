import os
import json
import uuid
import shutil
import html
import traceback
from datetime import datetime

import pandas as pd
import streamlit as st

from src.document_processor import process_document
from src.gemini_extractor import extract_metadata, MODEL_NAME as ACTIVE_MODEL


from src.prediction import load_few_shot_examples

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Agreement Metadata Extractor",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS = {".docx", ".png", ".jpg", ".jpeg"}

# UPDATED: Added agreement_value as the first field
EXPECTED_FIELDS = [
    ("agreement_value", "Agreement Value", "💰"),
    ("agreement_start_date", "Agreement Start Date", "📅"),
    ("agreement_end_date", "Agreement End Date", "📅"),
    ("renewal_notice_days", "Renewal Notice (Days)", "🔔"),
    ("party_one", "Party One (Landlord / Owner)", "👤"),
    ("party_two", "Party Two (Tenant / Resident)", "👥"),
]

TEMP_DIR = "temp_uploads"
os.makedirs(TEMP_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
    .main-title {
        font-size: 2.6rem; font-weight: 800;
        background: linear-gradient(90deg, #1E3A8A 0%, #2563EB 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle { font-size: 1.15rem; color: #4B5563; margin-bottom: 2rem; }
    .section-header {
        font-size: 1.35rem; font-weight: 700; color: #1E3A8A;
        margin-top: 2rem; margin-bottom: 1rem;
        border-bottom: 2px solid #DBEAFE; padding-bottom: 0.4rem;
    }
    .meta-card {
        border-radius: 12px; padding: 1.1rem 1.3rem; margin-bottom: 1rem;
        border-left: 5px solid;
    }
    .meta-found {
        background: #F0F9FF; border-left-color: #2563EB;
        border-top: 1px solid #DBEAFE; border-right: 1px solid #DBEAFE; border-bottom: 1px solid #DBEAFE;
    }
    .meta-missing {
        background: #F9FAFB; border-left-color: #9CA3AF;
        border-top: 1px dashed #D1D5DB; border-right: 1px dashed #D1D5DB; border-bottom: 1px dashed #D1D5DB;
    }
    .meta-label {
        font-size: 0.78rem; font-weight: 700; color: #475569;
        text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.4rem;
    }
    .meta-value { font-size: 1.2rem; font-weight: 700; color: #0F172A; word-break: break-word; }
    .meta-value-missing { font-size: 1rem; font-weight: 500; color: #9CA3AF; font-style: italic; }
    .status-banner {
        padding: 1rem 1.4rem; border-radius: 12px; font-weight: 500; margin: 1rem 0;
    }
    .status-success { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
    .status-error   { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
    .status-warning { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
    .status-info    { background: #EFF6FF; color: #1E40AF; border: 1px solid #BFDBFE; }
    .error-detail {
        background: #1E293B; color: #F1F5F9;
        padding: 1rem; border-radius: 8px;
        font-family: 'Courier New', monospace;
        font-size: 0.85rem; overflow-x: auto; white-space: pre-wrap;
    }
    .file-chip {
        display: inline-flex; align-items: center; gap: 0.5rem;
        background: #F1F5F9; border: 1px solid #E2E8F0;
        border-radius: 8px; padding: 0.5rem 1rem;
        font-weight: 600; color: #0F172A; font-size: 0.95rem;
    }
    .file-result-header {
        background: #F8FAFC; border: 1px solid #E2E8F0;
        border-radius: 10px; padding: 0.8rem 1.2rem;
        margin: 1.5rem 0 0.8rem 0;
        font-weight: 700; color: #1E3A8A;
        display: flex; justify-content: space-between; align-items: center;
    }
    .file-result-header.error { background: #FEF2F2; border-color: #FECACA; color: #991B1B; }
    .file-badge {
        font-size: 0.72rem; font-weight: 700; padding: 0.2rem 0.6rem;
        border-radius: 6px; letter-spacing: 0.05em;
    }
    .badge-success { background: #D1FAE5; color: #065F46; }
    .badge-error   { background: #FEE2E2; color: #991B1B; }
    .stButton>button {
        background: linear-gradient(90deg, #2563EB 0%, #1D4ED8 100%);
        color: white; font-weight: 600; border: none;
        border-radius: 10px; padding: 0.6rem 1.8rem; font-size: 1rem;
    }
    .stDownloadButton>button {
        background: #F8FAFC; color: #0F172A; font-weight: 600;
        border: 1px solid #CBD5E1; border-radius: 10px; padding: 0.55rem 1.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _display(value) -> str:
    if value is None: return "Not Found"
    if isinstance(value, str) and not value.strip(): return "Not Found"
    if isinstance(value, float) and pd.isna(value): return "Not Found"
    return str(value).strip()


def _render_card(label: str, value, icon: str = ""):
    display_val = _display(value)
    is_missing = display_val == "Not Found"
    card_class = "meta-missing" if is_missing else "meta-found"
    value_class = "meta-value-missing" if is_missing else "meta-value"
    st.markdown(
        f"""
        <div class="meta-card {card_class}">
            <div class="meta-label">{icon} {label}</div>
            <div class="{value_class}">{display_val}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _show_error(title: str, message: str, exception: Exception = None):
    st.markdown(
        f"""
        <div class="status-banner status-error">
            ❌ <b>{title}</b><br/>
            <span style="font-size:0.9rem;">{message}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if exception is not None:
        with st.expander("🔧 Technical details"):
            detail = "".join(traceback.format_exception(type(exception), exception, exception.__traceback__))
            st.markdown(
                f'<div class="error-detail">{html.escape(detail)}</div>',
                unsafe_allow_html=True,
            )


def _file_result_header(filename: str, success: bool, subtitle: str = ""):
    badge = '<span class="file-badge badge-success">✅ SUCCESS</span>' if success \
            else '<span class="file-badge badge-error">❌ FAILED</span>'
    header_class = "" if success else "error"
    st.markdown(
        f"""
        <div class="file-result-header {header_class}">
            <span>📎 {filename} {('<span style=\"font-weight:400;color:#64748B;font-size:0.85rem;\">— ' + subtitle + '</span>') if subtitle else ''}</span>
            {badge}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _process_single(uploaded_file, examples) -> dict:
    """
    Process one uploaded file and return a result dict.
    Never raises — always returns a dict with status.
    """
    ext = os.path.splitext(uploaded_file.name)[1].lower()
    result = {
        "filename": uploaded_file.name,
        "success": False,
        "error_title": None,
        "error_message": None,
        "exception": None,
        "metadata": None,
    }

    # Validate extension
    if ext not in ALLOWED_EXTENSIONS:
        result["error_title"] = "Unsupported File Format"
        result["error_message"] = f"'{ext}' is not supported."
        return result

    temp_path = os.path.join(TEMP_DIR, f"{uuid.uuid4()}{ext}")
    try:
        # Save uploaded file
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(uploaded_file, f)

        # Step 1: Extract text
        try:
            text = process_document(temp_path)
        except Exception as e:
            result["error_title"] = "DOCX Processing Failed" if ext == ".docx" else "OCR Processing Failed"
            result["error_message"] = (
                "Could not read the Word document." if ext == ".docx"
                else "Tesseract could not read this image."
            )
            result["exception"] = e
            return result

        if not text or not text.strip():
            result["error_title"] = "Empty Document" if ext == ".docx" else "OCR Returned No Text"
            result["error_message"] = "No readable text was found in this document."
            return result

        # Step 2: Gemini extraction
        try:
            metadata = extract_metadata(text, few_shot_examples=examples)
        except Exception as e:
            err = str(e).lower()
            if "quota" in err or "429" in err:
                result["error_title"] = "Gemini API Quota Exceeded"
                result["error_message"] = "The daily API quota was reached."
            elif "api key" in err or "auth" in err or "401" in err:
                result["error_title"] = "Gemini Authentication Failed"
                result["error_message"] = "The API key is invalid or missing."
            else:
                result["error_title"] = "Gemini Extraction Failed"
                result["error_message"] = "The AI model returned an unexpected error."
            result["exception"] = e
            return result

        # Step 3: Validate response
        if not metadata or not isinstance(metadata, dict):
            result["error_title"] = "Empty Gemini Response"
            result["error_message"] = "The model returned no structured data."
            return result

        if not any(metadata.get(k) for k, _, _ in EXPECTED_FIELDS):
            result["error_title"] = "No Metadata Extracted"
            result["error_message"] = "None of the expected fields were populated."
            return result

        # Success
        result["success"] = True
        result["metadata"] = metadata
        return result

    except Exception as e:
        result["error_title"] = "Unexpected Error"
        result["error_message"] = "An unexpected error occurred."
        result["exception"] = e
        return result

    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


@st.cache_resource(show_spinner=False)
def get_few_shot_examples():
    try:
        return load_few_shot_examples() or []
    except Exception as e:
        st.warning(f"⚠️ Could not load training examples: {e}")
        return []


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="main-title">📄 Agreement Metadata Extractor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">AI-Powered Document Understanding and Metadata Extraction</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ℹ️ About")
    st.markdown(
        """
        Extract metadata from **one or many** rental agreements using **Google Gemini**.

        **Supported:** `.docx` · `.png` · `.jpg` · `.jpeg`
        """
    )
    st.divider()
    st.markdown("### ⚙️ System Status")
    examples = get_few_shot_examples()
    st.success(f"✅ {len(examples)} training examples loaded")
    st.caption(f"Model: `{ACTIVE_MODEL}`")
    st.divider()
    st.markdown("### 🛡️ Batch Mode")
    st.caption(
        "Upload multiple files at once. Each file is processed independently — "
        "one failure will not stop the batch."
    )

# ---------------------------------------------------------------------------
# UPLOAD SECTION (multiple)
# ---------------------------------------------------------------------------
st.markdown('<div class="section-header">📤 Upload Documents</div>', unsafe_allow_html=True)

uploaded_files = st.file_uploader(
    "Choose one or more DOCX or image files",
    type=["docx", "png", "jpg", "jpeg"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("ℹ️ Please upload one or more `.docx` or image files to begin.")
    extract_btn = False
else:
    st.markdown(f"**{len(uploaded_files)} file(s) selected:**")
    for f in uploaded_files:
        st.markdown(
            f'<div class="file-chip" style="display:block;margin-bottom:0.4rem;">'
            f'📎 {f.name} <span style="color:#64748B;font-weight:400;">({f.size / 1024:.1f} KB)</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    extract_btn = st.button(f"🚀 Extract Metadata from {len(uploaded_files)} file(s)")

# ---------------------------------------------------------------------------
# PROCESSING (batch)
# ---------------------------------------------------------------------------
if uploaded_files and extract_btn:
    total = len(uploaded_files)
    progress_bar = st.progress(0, text=f"Processing 0 of {total}...")
    results = []

    # Process each file individually
    for i, uploaded_file in enumerate(uploaded_files):
        progress_bar.progress(
            i / total,
            text=f"Processing {i + 1} of {total}: {uploaded_file.name}",
        )
        result = _process_single(uploaded_file, examples)
        results.append(result)

    progress_bar.progress(1.0, text=f"✅ Completed {total} of {total}")

    # ---------------------------------------------------------------
    # BATCH SUMMARY
    # ---------------------------------------------------------------
    successes = [r for r in results if r["success"]]
    failures = [r for r in results if not r["success"]]

    completion_time = datetime.now().strftime("%d %b %Y · %H:%M:%S")
    st.markdown(
        f"""
        <div class="status-banner status-success">
            ✅ <b>Batch completed</b> — {len(successes)} succeeded, {len(failures)} failed
            <span style="margin-left:auto;font-size:0.85rem;opacity:0.8;">{completion_time}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------------
    # PER-DOCUMENT RESULTS
    # ---------------------------------------------------------------
    st.markdown('<div class="section-header">📊 Extracted Metadata</div>', unsafe_allow_html=True)

    for result in results:
        filename = result["filename"]

        if result["success"]:
            meta = result["metadata"]
            # UPDATED: Now counts out of 6 fields
            extracted = sum(1 for k, _, _ in EXPECTED_FIELDS if _display(meta.get(k)) != "Not Found")
            _file_result_header(filename, True, f"{extracted}/6 fields extracted")

            # UPDATED: First row has 4 cards to fit Value, Start, End, Notice
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                _render_card("Agreement Value", meta.get("agreement_value"), "💰")
            with c2:
                _render_card("Agreement Start Date", meta.get("agreement_start_date"), "📅")
            with c3:
                _render_card("Agreement End Date", meta.get("agreement_end_date"), "📅")
            with c4:
                _render_card("Renewal Notice (Days)", meta.get("renewal_notice_days"), "🔔")

            # Second row: Parties
            c5, c6 = st.columns(2)
            with c5:
                _render_card("Party One (Landlord / Owner)", meta.get("party_one"), "👤")
            with c6:
                _render_card("Party Two (Tenant / Resident)", meta.get("party_two"), "👥")

            with st.expander(f"🔍 View raw JSON — {filename}"):
                st.json(meta)
        else:
            _file_result_header(filename, False, result["error_title"] or "Error")
            _show_error(
                result["error_title"] or "Processing Error",
                result["error_message"] or "An unknown error occurred.",
                result["exception"],
            )

    # ---------------------------------------------------------------
    # BATCH DOWNLOADS
    # ---------------------------------------------------------------
    if successes:
        st.markdown('<div class="section-header">💾 Download Batch Results</div>', unsafe_allow_html=True)

        # Build CSV from all successful results
        csv_rows = []
        for r in successes:
            meta = r["metadata"]
            base_name = os.path.splitext(r["filename"])[0]
            csv_rows.append({
                "File Name": base_name,
                "Aggrement Value": meta.get("agreement_value"),
                "Aggrement Start Date": meta.get("agreement_start_date"),
                "Aggrement End Date": meta.get("agreement_end_date"),
                "Renewal Notice (Days)": meta.get("renewal_notice_days"),
                "Party One": meta.get("party_one"),
                "Party Two": meta.get("party_two"),
            })

        csv_bytes = pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8")

        # Build JSON from all successful results
        json_payload = {
            "extraction_timestamp": datetime.now().isoformat(timespec="seconds"),
            "total_files": len(results),
            "succeeded": len(successes),
            "failed": len(failures),
            "results": [
                {
                    "filename": r["filename"],
                    "status": "success" if r["success"] else "failed",
                    "error": r["error_title"] if not r["success"] else None,
                    "metadata": r["metadata"],
                }
                for r in results
            ],
        }
        json_bytes = json.dumps(json_payload, indent=2, ensure_ascii=False).encode("utf-8")

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                f"⬇️ Download all results ({len(successes)} rows) as CSV",
                data=csv_bytes,
                file_name=f"batch_metadata_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                f"⬇️ Download full batch report as JSON",
                data=json_bytes,
                file_name=f"batch_metadata_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True,
            )
    elif failures:
        st.markdown(
            '<div class="status-banner status-warning">⚠️ No successful extractions — nothing to download.</div>',
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    f"Agreement Metadata Extractor · {datetime.now().year} · "
    "Streamlit + Google Gemini + Tesseract OCR + python-docx · "
    "Batch mode enabled"
)