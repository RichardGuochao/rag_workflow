from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pdfplumber
from loguru import logger


class TableExtractor:
    """Table extraction utility using pdfplumber."""

    def extract_tables(self, pdf_path: str) -> List[Dict[str, Any]]:
        source = Path(pdf_path)
        if not source.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        tables: List[Dict[str, Any]] = []
        with pdfplumber.open(str(source)) as pdf:
            for page_index, page in enumerate(pdf.pages, start=1):
                for table in page.extract_tables() or []:
                    tables.append(
                        {
                            "source": str(source.resolve()),
                            "page": page_index,
                            "rows": table,
                            "row_count": len(table),
                            "col_count": len(table[0]) if table else 0,
                        }
                    )

        logger.info("Extracted {} tables from {}", len(tables), pdf_path)
        return tables
