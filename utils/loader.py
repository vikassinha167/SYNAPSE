from pathlib import Path
import fitz  # PyMuPDF
import docx

def load_text(file):
    """
    Supports:
    - Streamlit UploadedFile
    - pathlib.Path
    - string file paths
    """

    # ------------------------------------
    # Normalize Path vs UploadedFile
    # ------------------------------------
    if isinstance(file, (str, Path)):
        path = Path(file)
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            doc = fitz.open(path)
            return " ".join(page.get_text() for page in doc)

        elif suffix == ".docx":
            d = docx.Document(path)
            return " ".join(p.text for p in d.paragraphs)

        else:
            return path.read_text(encoding="utf-8", errors="ignore")

    # ------------------------------------
    # Streamlit UploadedFile
    # ------------------------------------
    filename = file.name.lower()

    if filename.endswith(".pdf"):
        doc = fitz.open(stream=file.read(), filetype="pdf")
        return " ".join(page.get_text() for page in doc)

    elif filename.endswith(".docx"):
        d = docx.Document(file)
        return " ".join(p.text for p in d.paragraphs)

    else:
        return file.read().decode("utf-8", errors="ignore")


def move_to_processed(cv_path):
    """
    Move processed CV to processed folder to prevent reprocessing
    """
    cv_path = Path(cv_path)
    processed_dir = cv_path.parent.parent / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    target = processed_dir / cv_path.name
    shutil.move(str(cv_path), str(target))

    return str(target)

