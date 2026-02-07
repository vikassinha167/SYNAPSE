import sys
from pathlib import Path
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# ==========================================
# STANDARD IMPORTS
# ==========================================
import streamlit as st
import shutil
import pandas as pd
import time
import zipfile
from io import BytesIO
from utils.loader import load_text
from utils.persistence import persist_run_state
from orchestration.graph import app
from openpyxl.utils import get_column_letter

# ==========================================
# SESSION STATE INIT
# ==========================================
if "results" not in st.session_state:
    st.session_state.results = []

if "completed" not in st.session_state:
    st.session_state.completed = False

if "run_id" not in st.session_state:
    st.session_state.run_id = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

# ==========================================
# FOLDER STRUCTURE
# ==========================================
INPUT_DIR = ROOT_DIR / "inputs"
PROCESSED_DIR = INPUT_DIR / "processed"

SHORTLISTED_DIR = PROCESSED_DIR / "shortlisted"
REVIEW_DIR = PROCESSED_DIR / "review"
REJECTED_DIR = PROCESSED_DIR / "rejected"

OUTPUT_DIR = ROOT_DIR / "outputs" / "runs"

INPUT_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)
SHORTLISTED_DIR.mkdir(exist_ok=True)
REVIEW_DIR.mkdir(exist_ok=True)
REJECTED_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# STREAMLIT CONFIG
# ==========================================
st.set_page_config(
    page_title="Neuro-Symbolic CV Screening Platform",
    layout="wide"
)

# ==========================================
# CLEAN PROFESSIONAL CSS
# ==========================================
st.markdown("""
<style>
html, body {
    font-family: Inter, Segoe UI, Arial, sans-serif;
    background-color: #f7f9fc;
}
.block-container {
    max-width: 1400px;
    padding-top: 2rem;
}
h1, h2, h3 {
    font-weight: 600;
    color: #ffffff !important;
}
.stCaption {
    color: #6b7280;
}

.streamlit-expanderHeader {
    font-size: 15px;
    font-weight: 500;
}
pre {
    background-color: #f3f4f6 !important;
    border-radius: 6px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================
st.markdown(
    """
    <div style="text-align:center; margin-bottom:10px;">
        <h1 style="color:#FCFFE9; margin-bottom:4px;">
            SYNAPSE
        </h1>
        <p style="color:#FFF2CC; font-size:16px;">
            Symbolic-Neural Augmented Platform for Screening & Evaluation
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
st.divider()
# ==========================================
# FILE UPLOAD
# ==========================================
jd_file = st.file_uploader(
    "Upload Job Description",
    type=["pdf", "docx", "txt"]
)

resume_files = st.file_uploader(
    "Upload Candidate CVs",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True
)

# ==========================================
# HIRING CONTROLS
# ==========================================
st.subheader("Hiring Preferences")

# ==========================================
# INTERNAL HIRING CONTROLS (DEMO / DUMMY)
# ==========================================
internal_hiring_mode = st.toggle(
    "Enable Internal Hiring Mode",
    value=False,
    help="Enable additional preferences applicable for internal mobility or redeployment scenarios"
)

internal_controls = {}

if internal_hiring_mode:
    st.caption("Internal mobility and redeployment considerations")

    internal_controls["internal_mobility_bias"] = st.slider(
        "Internal Mobility Bias",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.1,
        help="Preference to promote or redeploy internal talent over external hires"
    )

    internal_controls["domain_familiarity_preference"] = st.slider(
        "Domain Familiarity Preference",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1,
        help="Weight given to prior familiarity with company domain, data, or systems"
    )

    internal_controls["upskilling_willingness"] = st.slider(
        "Upskilling Investment Willingness",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.1,
        help="Tolerance for skill gaps assuming structured upskilling programs"
    )

    internal_controls["retention_risk_sensitivity"] = st.slider(
        "Retention Risk Sensitivity",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="Considers potential attrition risk when rejecting internal candidates"
    )

match_strictness = st.slider(
    "Match Strictness (Exact Fit ↔ Growth Potential)",
    min_value=0.00,
    max_value=1.0,
    value=0.50,
    step=0.1
)

risk_tolerance = st.slider(
    "Risk Tolerance (Learning Curve Acceptance)",
    min_value=0.0,
    max_value=1.0,
    value=0.6,
    step=0.1
)

start_btn = st.button(
    "Start Screening",
    type="primary",
    disabled=not (jd_file and resume_files)
)

reset_btn = st.button("Reset Session")

# ==========================================
# RESET HANDLER
# ==========================================
if reset_btn:
    st.session_state.results = []
    st.session_state.completed = False
    st.session_state.run_id = None
    st.session_state.processed_files = set()
    st.rerun()

# ==========================================
# HELPERS
# ==========================================
def preview_or_download_cv(file_path: Path):
    with open(file_path, "rb") as f:
        st.download_button(
            label="Open / Download CV",
            data=f,
            file_name=file_path.name
        )

def create_zip(paths):
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for p in paths:
            zf.write(p, arcname=Path(p).name)
    buffer.seek(0)
    return buffer

def build_review_dataframe(results, jd_name):
    """
    results: st.session_state.results
    jd_name: uploaded JD filename
    """
    rows = []

    for r in results:
        explanation = r.get("explanation", {}) or {}

        rows.append({
            "JD Name": jd_name,
            "CV Name": r.get("CV Name"),
            "Decision": r.get("Decision"),
            "Final Score": r.get("Final Score"),
            "Confidence": r.get("Confidence"),
            "Reasoning Summary": explanation.get("reasoning_summary", "")
        })

    return pd.DataFrame(rows)

def dataframe_to_excel(df):
    buffer = BytesIO()

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Screening Results")
        worksheet = writer.sheets["Screening Results"]

        # Auto-size columns (openpyxl-safe)
        for col_idx, column_cells in enumerate(worksheet.columns, start=1):
            max_length = 0
            for cell in column_cells:
                if cell.value:
                    max_length = max(max_length, len(str(cell.value)))
            worksheet.column_dimensions[get_column_letter(col_idx)].width = min(max_length + 2, 50)

    buffer.seek(0)
    return buffer

# ==========================================
# MAIN EXECUTION
# ==========================================
if start_btn and not st.session_state.completed:
    st.session_state.results = []
    run_id = f"run_{int(time.time())}"
    st.session_state.run_id = run_id

    jd_text = load_text(jd_file)

    progress = st.progress(0)
    status = st.empty()

    total = len(resume_files)

    for idx, resume_file in enumerate(resume_files, start=1):
        status.info(f"Processing {resume_file.name} ({idx}/{total})")

        if resume_file.name in st.session_state.processed_files:
            progress.progress(idx / total)
            status.info(f"The file {resume_file.name} is already processed. Skipping it.")
            continue

        temp_resume_path = INPUT_DIR / resume_file.name
        with open(temp_resume_path, "wb") as f:
            f.write(resume_file.read())

        resume_text = load_text(temp_resume_path)

        final_state = app.invoke({
            "jd_text": jd_text,
            "resume_text": resume_text,
            "controls": {
                "match_strictness": match_strictness,
                "risk_tolerance": risk_tolerance,
                "internal_hiring_mode": internal_hiring_mode,
                **internal_controls
            }
        })

        decision = final_state.get(
            "final_decision",
            final_state.get("decision", "REVIEW")
        )

        final_score = round(final_state.get("final_score", 0.0), 3)
        confidence = final_state.get("confidence", None)
        explanation = final_state.get("explanation", {}) or {}
        opinion_summary = explanation.get("reasoning_summary", "")

        if decision == "SHORTLIST":
            final_path = SHORTLISTED_DIR / resume_file.name
        elif decision == "REVIEW":
            final_path = REVIEW_DIR / resume_file.name
        else:
            final_path = REJECTED_DIR / resume_file.name

        shutil.move(temp_resume_path, final_path)
        st.session_state.processed_files.add(resume_file.name)

        st.session_state.results.append({
            "CV Name": resume_file.name,
            "Decision": decision,
            "Final Score": final_score,
            "Confidence": confidence,
            "Opinion" : opinion_summary,
            "CV Path": final_path
        })

        progress.progress(idx / total)

        persist_run_state(
            state=final_state,
            run_id=run_id,
            cv_name=resume_file.name,
            jd_name=jd_file.name,
            base_output_dir=OUTPUT_DIR
        )

        print (final_state)
    status.success("Screening completed")
    st.session_state.completed = True

# ==========================================
# DASHBOARD
# ==========================================
if st.session_state.completed and st.session_state.results:
    st.divider()
    st.header("Screening Results Dashboard")

    df = pd.DataFrame(st.session_state.results)
    print(df)
    for _, row in df.iterrows():
        with st.expander(
            f"{row['CV Name']} | {row['Decision']} | Score {row['Final Score']}"
        ):
            st.write(f"Decision: {row['Decision']}")
            st.write(f"Final Score: {row['Final Score']}")
            st.write(f"Confidence: {row['Confidence']}")
            st.write(f"Opinion: {row['Opinion']}")
            preview_or_download_cv(row["CV Path"])

    st.divider()
    st.subheader("Bulk Export")

    shortlisted_paths = df[df["Decision"].isin(["SHORTLIST", "REVIEW"])]["CV Path"].tolist()

    if shortlisted_paths:
        zip_buffer = create_zip(shortlisted_paths)
        st.download_button(
            "Download All Shortlisted CVs or CVs marked for Review (ZIP)",
            data=zip_buffer,
            file_name="shortlisted_cvs.zip",
            mime="application/zip"
        )

    st.divider()
    st.subheader("Summary")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total CVs", len(df))
    c2.metric("Shortlisted", (df["Decision"] == "SHORTLIST").sum())
    c3.metric("Rejected", (df["Decision"] == "REJECT").sum())
    c4.metric("Review", (df["Decision"] == "REVIEW").sum())

    st.divider()
    st.subheader("Download Screening Decision Report")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    excel_file = dataframe_to_excel(df)

    st.download_button(
        label="Download Screening Results (Excel)",
        data=excel_file,
        file_name=f"cv_screening_results_{st.session_state.run_id}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

