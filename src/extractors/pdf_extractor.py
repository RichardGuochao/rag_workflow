from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz
from loguru import logger


@dataclass
class ExtractedContent:
    """Container for extracted PDF content."""

    text: str
    metadata: Dict[str, Any]
    page_number: int
    images: Optional[List[bytes]] = field(default=None)
    tables: Optional[List[Dict[str, Any]]] = field(default=None)


class PDFExtractor:
    """Advanced PDF extraction using PyMuPDF."""

    def __init__(self, extract_images: bool = False, extract_tables: bool = True):
        self.extract_images = extract_images
        self.extract_tables = extract_tables

    def extract(self, pdf_path: str) -> List[ExtractedContent]:
        """Extract text, tables, and optionally images from a PDF."""
        source_path = Path(pdf_path)
        if not source_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        logger.info("Extracting content from {}", pdf_path)
        extracted_pages: List[ExtractedContent] = []

        try:
            with fitz.open(pdf_path) as doc:
                for page_num in range(len(doc)):
                    page = doc[page_num]

                    text = page.get_text("text", sort=True)
                    metadata = {
                        "source": str(source_path.resolve()),
                        "page": page_num + 1,
                        "total_pages": len(doc),
                        "width": page.rect.width,
                        "height": page.rect.height,
                    }

                    tables = self._extract_tables(page) if self.extract_tables else None
                    images = self._extract_images(page) if self.extract_images else None

                    extracted_pages.append(
                        ExtractedContent(
                            text=text,
                            metadata=metadata,
                            page_number=page_num + 1,
                            images=images,
                            tables=tables,
                        )
                    )

            logger.info("Successfully extracted {} pages", len(extracted_pages))
            return extracted_pages
        except Exception:
            logger.exception("Error extracting PDF")
            raise

    def _extract_tables(self, page: fitz.Page) -> Optional[List[Dict[str, Any]]]:
        """Extract tables using PyMuPDF's table detection."""
        tables: List[Dict[str, Any]] = []

        try:
            table_finder = page.find_tables()
        except Exception:
            logger.debug("Table extraction unavailable for current page")
            return None

        for table in table_finder.tables:
            tables.append(
                {
                    "bbox": table.bbox,
                    "data": table.extract(),
                    "row_count": table.row_count,
                    "col_count": table.col_count,
                }
            )

        return tables or None

    def _extract_images(self, page: fitz.Page) -> Optional[List[bytes]]:
        """Extract raw image bytes from a page."""
        images: List[bytes] = []
        image_list = page.get_images()

        for img in image_list:
            xref = img[0]
            base_image = page.parent.extract_image(xref)
            image_data = base_image.get("image")
            if image_data:
                images.append(image_data)

        return images or None
