from .pdf_extractor import extract_pdf_text, is_scanned_pdf, PDFExtractionResult
from .ocr_extractor import extract_scanned_pdf_text, extract_image_text, OCRExtractionResult
from .docx_extractor import extract_docx_text, DocxExtractionResult
from .html_extractor import extract_html_text, HTMLExtractionResult

__all__ = [
    "extract_pdf_text",
    "is_scanned_pdf",
    "PDFExtractionResult",
    "extract_scanned_pdf_text",
    "extract_image_text",
    "OCRExtractionResult",
    "extract_docx_text",
    "DocxExtractionResult",
    "extract_html_text",
    "HTMLExtractionResult",
]
