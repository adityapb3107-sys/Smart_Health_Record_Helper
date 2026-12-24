from pathlib import Path
from typing import Optional
import xml.etree.ElementTree as ET
import zipfile
import easyocr
import ollama
import pandas as pd
import pdfplumber
from pydantic import BaseModel, Field

DEFAULT_MODEL = "thiagomoraes/medgemma-1.5-4b-it:Q4_K_M"

_OCR_READER = None


def _get_ocr_reader() -> easyocr.Reader:
    global _OCR_READER
    if _OCR_READER is None:
        _OCR_READER = easyocr.Reader(["en"], gpu=False)
    return _OCR_READER


class ExtractedMedicine(BaseModel):
    name: str = Field(description="Medicine or tablet name.")
    dose: str = Field(default="", description="Dosage, e.g., 500mg, 1 tablet.")
    timing: str = Field(default="", description="Timing/frequency, e.g., Morning after food, 1-0-1.")


class ReportMetadata(BaseModel):
    report_date: str = Field(
        description="Date of the report in YYYY-MM-DD format. Use 'Unknown' if not found."
    )
    report_type: str = Field(
        description="Folder/type of medical document, e.g., Sugar Report, Blood Test, Prescription, X-Ray, Discharge Summary."
    )
    doctor_name: str = Field(
        description="Doctor or clinic/lab name if mentioned, otherwise 'Unknown'."
    )
    illness: str = Field(
        default="",
        description="Primary illness, diagnosis, or complaint mentioned in the document, if any.",
    )
    summary: str = Field(
        description="Concise 1-2 line clinical summary of key values, diagnosis, or prescribed medicines."
    )
    fbs: Optional[float] = Field(
        default=None, description="Fasting Blood Sugar/Glucose in mg/dL if present, else null."
    )
    hba1c: Optional[float] = Field(
        default=None, description="HbA1c percentage value if present, else null."
    )
    bp_sys: Optional[int] = Field(
        default=None, description="Systolic Blood Pressure (top number) if present, else null."
    )
    bp_dia: Optional[int] = Field(
        default=None, description="Diastolic Blood Pressure (bottom number) if present, else null."
    )
    medicines: list[ExtractedMedicine] = Field(
        default_factory=list,
        description="List of prescribed medicines with dose and timing if present.",
    )


def _read_xlsx_fallback(path: Path) -> str:
    """Read basic cell text from an .xlsx archive without requiring openpyxl."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall(f"{ns}si"):
                shared_strings.append("".join(t.text or "" for t in si.iter(f"{ns}t")))

        sheets = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        out_lines: list[str] = []
        for sheet_name in sheets:
            out_lines.append(f"--- {Path(sheet_name).stem} ---")
            root = ET.fromstring(zf.read(sheet_name))
            for row in root.iter(f"{ns}row"):
                vals = []
                for cell in row.findall(f"{ns}c"):
                    val_el = cell.find(f"{ns}v")
                    if val_el is None or val_el.text is None:
                        continue
                    if cell.attrib.get("t") == "s":
                        idx = int(val_el.text)
                        vals.append(shared_strings[idx] if idx < len(shared_strings) else val_el.text)
                    else:
                        vals.append(val_el.text)
                if vals:
                    out_lines.append(" | ".join(vals))
        return "\n".join(out_lines).strip()


def extract_text(file_path: str, model_name: str = DEFAULT_MODEL) -> str:
    """Extract raw text locally from a PDF, Image, Excel, CSV, or text file."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        pages_text = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    pages_text.append(f"--- Page {i} ---\n{text.strip()}")
        return "\n\n".join(pages_text).strip()

    elif ext in {".png", ".jpg", ".jpeg", ".webp"}:
        reader = _get_ocr_reader()
        lines = reader.readtext(str(path), detail=0, paragraph=True)
        return "\n".join(lines).strip()

    elif ext in {".xlsx", ".xls"}:
        try:
            sheets = pd.read_excel(path, sheet_name=None)
            parts = [f"--- {name} ---\n{df.to_string(index=False)}" for name, df in sheets.items()]
            return "\n\n".join(parts).strip()
        except ImportError:
            if ext == ".xlsx":
                return _read_xlsx_fallback(path)
            raise ValueError("Reading legacy .xls files requires openpyxl or xlrd.")

    elif ext == ".csv":
        df = pd.read_csv(path)
        return df.to_string(index=False).strip()

    elif ext == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore").strip()

    else:
        raise ValueError(f"Unsupported file format: {ext}")


def parse_metadata(raw_text: str, model_name: str = DEFAULT_MODEL) -> dict:
    """Extract structured metadata, medicines, and Sugar/BP vitals using local MedGemma 1.5 4B."""
    if not raw_text or not raw_text.strip():
        return {
            "report_date": "Unknown",
            "report_type": "Unknown",
            "doctor_name": "Unknown",
            "illness": "",
            "summary": "No readable text found in document.",
            "fbs": None,
            "hba1c": None,
            "bp_sys": None,
            "bp_dia": None,
            "medicines": [],
        }

    prompt = (
        "Extract structured metadata, illness/diagnosis, prescribed medicines (name, dose, timing), "
        "and numeric vitals (fbs, hba1c, bp_sys, bp_dia) from the medical report below. "
        "Convert dates to YYYY-MM-DD if possible.\n\n"
        f"REPORT TEXT:\n{raw_text[:3500]}"
    )

    try:
        response = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            format=ReportMetadata.model_json_schema(),
            options={"temperature": 0.0, "num_ctx": 4096},
        )
        parsed = ReportMetadata.model_validate_json(response["message"]["content"])
        return parsed.model_dump()
    except Exception:
        return {
            "report_date": "Unknown",
            "report_type": "Medical Report",
            "doctor_name": "Unknown",
            "illness": "",
            "summary": raw_text[:200].replace("\n", " ") + "...",
            "fbs": None,
            "hba1c": None,
            "bp_sys": None,
            "bp_dia": None,
            "medicines": [],
        }