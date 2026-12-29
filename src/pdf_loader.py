from pathlib import Path
from pypdf import PdfReader


def load_single_pdf(pdf_path):
    reader = PdfReader(pdf_path)

    pages_text = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text:
            pages_text.append({
                "page": page_number,
                "text": text
            })

    return pages_text


def load_all_pdfs(folder_path):
    folder = Path(folder_path)

    documents = []

    pdf_files = list(folder.glob("*.pdf"))

    for pdf_file in pdf_files:

        pages = load_single_pdf(pdf_file)

        for page in pages:

            documents.append({
                "source": pdf_file.name,
                "page": page["page"],
                "text": page["text"]
            })

    return documents