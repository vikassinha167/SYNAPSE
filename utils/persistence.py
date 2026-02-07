import json
import shutil
from pathlib import Path
from datetime import datetime


def create_run_dir(base_dir: str = "outputs/runs") -> Path:
    timestamp = datetime.utcnow().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir = Path(base_dir) / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_text(file_path: Path, content: str):
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)


def save_json(file_path: Path, data: dict):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def persist_run_state(
    state: dict,
    run_id: str,
    cv_name: str,
    jd_name: str,
    base_output_dir: Path
):
    """
    Persists the full pipeline state into:
    outputs/runs/{run_id}/
    outputs/latest/
    outputs/archive/ (optional later)
    """

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    decision = state.get("decision")
    final_score = state.get("final_score")
    confidence_score = state.get("confidence")

    run_dir = base_output_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "metadata": {
            "run_id": run_id,
            "timestamp": timestamp,
            "jd_name": jd_name,
            "cv_name": cv_name,
            "final_score": final_score,
            "decision": decision,
            "confidence": confidence_score
        },
        "state": state
    }

    # File name is CV-specific
    file_name = f"{cv_name.replace(' ', '_')}_{decision}.json"
    run_file = run_dir / file_name

    with open(run_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # ---- Maintain "latest" pointer ----
    latest_dir = base_output_dir / "latest"
    latest_dir.mkdir(exist_ok=True)

    latest_file = latest_dir / f"{cv_name.replace(' ', '_')}_{decision}.json"
    shutil.copy(run_file, latest_file)

    return run_file