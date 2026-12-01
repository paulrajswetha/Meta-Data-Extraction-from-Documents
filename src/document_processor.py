import os
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn
from src.ocr_processor import extract_text_from_image

def extract_text_from_docx(file_path: str) -> str:
    """
    Extracts text from a DOCX file, preserving the sequence of paragraphs and tables.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"DOCX file not found: {file_path}")

    doc = Document(file_path)
    full_text = []

    # Iterate through the document's body elements in order
    for child in doc.element.body.iterchildren():
        if child.tag == qn('w:p'):
            # It's a paragraph
            para = Paragraph(child, doc)
            if para.text.strip():
                full_text.append(para.text.strip())
        elif child.tag == qn('w:tbl'):
            # It's a table
            table = Table(child, doc)
            for row in table.rows:
                # Extract cell text, ignoring empty cells
                row_data = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_data:
                    full_text.append(" | ".join(row_data))

    return "\n".join(full_text)


def process_document(file_path: str) -> str:
    """
    Router function that detects the file type and calls the appropriate extractor.
    """
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == '.docx':
        return extract_text_from_docx(file_path)
    elif ext in ['.png', '.jpg', '.jpeg']:
        return extract_text_from_image(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")