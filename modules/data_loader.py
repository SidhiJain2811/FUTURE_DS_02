from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")


class DatasetLoadError(ValueError):
    """Raised when an uploaded file cannot be read as a valid tabular dataset."""


@dataclass
class DatasetMeta:
    filename: str
    extension: str
    size_bytes: int
    row_count: int
    col_count: int
    sheet_name: Optional[str] = None
    available_sheets: Optional[List[str]] = None
    encoding_used: Optional[str] = None
    source_kind: str = "upload"


def get_extension(filename: str) -> str:
    return Path(filename).suffix.lower().strip()


def inspect_excel_sheets(file_bytes: bytes, extension: str) -> List[str]:
    if extension not in (".xlsx", ".xls"):
        return []
    engine = "openpyxl" if extension == ".xlsx" else "xlrd"
    try:
        with pd.ExcelFile(io.BytesIO(file_bytes), engine=engine) as xl:
            return list(xl.sheet_names)
    except Exception as exc:
        raise DatasetLoadError(
            f"Could not read Excel workbook ({extension}). The file may be corrupted, "
            f"password-protected, or saved in an unsupported format. Details: {exc}"
        ) from exc


def _clean_header_names(df: pd.DataFrame) -> pd.DataFrame:
    seen: dict[str, int] = {}
    new_cols: List[str] = []
    for i, col in enumerate(df.columns):
        raw = str(col).replace("\ufeff", "").strip()
        if not raw or raw.startswith("Unnamed:"):
            raw = f"column_{i + 1}"
        if raw in seen:
            seen[raw] += 1
            raw = f"{raw}_{seen[raw]}"
        else:
            seen[raw] = 0
        new_cols.append(raw)
    out = df.copy()
    out.columns = new_cols
    return out


def _read_csv_with_fallback(file_bytes: bytes) -> Tuple[pd.DataFrame, str]:
    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(
                io.BytesIO(file_bytes),
                encoding=enc,
                low_memory=False,
                keep_default_na=True,
                na_values=["", "NA", "N/A", "null", "NULL", "None", "none", "-", "--"],
            )
            return df, enc
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise DatasetLoadError("The uploaded CSV file is empty.") from exc
        except pd.errors.ParserError as exc:
            raise DatasetLoadError(
                f"The CSV file could not be parsed cleanly. Check delimiters and quoting. Details: {exc}"
            ) from exc
    raise DatasetLoadError(
        f"Unable to decode the CSV file using standard encodings (UTF-8, CP1252, Latin-1). Details: {last_err}"
    )


def load_dataset(
    file_bytes: bytes,
    filename: str,
    sheet_name: Optional[str] = None,
    source_kind: str = "upload",
) -> Tuple[pd.DataFrame, DatasetMeta]:
    if not file_bytes:
        raise DatasetLoadError("The uploaded file is empty (0 bytes).")

    ext = get_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise DatasetLoadError(
            f"Unsupported file type '{ext or 'unknown'}'. Upload a CSV (.csv) or Excel (.xlsx, .xls) file."
        )

    sheets: List[str] = []
    chosen_sheet: Optional[str] = None
    encoding_used: Optional[str] = None

    if ext == ".csv":
        df, encoding_used = _read_csv_with_fallback(file_bytes)
    else:
        sheets = inspect_excel_sheets(file_bytes, ext)
        if not sheets:
            raise DatasetLoadError("The Excel workbook contains no sheets.")
        chosen_sheet = sheet_name if (sheet_name and sheet_name in sheets) else sheets[0]
        engine = "openpyxl" if ext == ".xlsx" else "xlrd"
        try:
            df = pd.read_excel(
                io.BytesIO(file_bytes),
                sheet_name=chosen_sheet,
                engine=engine,
                keep_default_na=True,
                na_values=["", "NA", "N/A", "null", "NULL", "None", "none", "-", "--"],
            )
        except Exception as exc:
            raise DatasetLoadError(
                f"Failed to read sheet '{chosen_sheet}' from '{filename}'. Details: {exc}"
            ) from exc

    if df.empty or len(df.columns) == 0:
        raise DatasetLoadError(
            f"'{filename}' contains no usable rows or columns."
        )

    df = _clean_header_names(df)

    # Drop completely empty trailing rows often left behind by Excel exports
    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise DatasetLoadError("All rows in the uploaded file are blank.")

    meta = DatasetMeta(
        filename=filename,
        extension=ext,
        size_bytes=len(file_bytes),
        row_count=int(len(df)),
        col_count=int(len(df.columns)),
        sheet_name=chosen_sheet,
        available_sheets=sheets or None,
        encoding_used=encoding_used,
        source_kind=source_kind,
    )
    return df, meta


def load_sample_file(path: Path) -> Tuple[pd.DataFrame, DatasetMeta]:
    if not path.exists():
        raise DatasetLoadError(f"Sample file not found: {path.name}")
    return load_dataset(path.read_bytes(), path.name, source_kind="sample")
