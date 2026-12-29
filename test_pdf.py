from src.pdf_loader import load_all_pdfs

documents = load_all_pdfs("data/company_pdfs")

print("Total pages:", len(documents))

for doc in documents[:3]:

    print("\nSource:", doc["source"])
    print("Page:", doc["page"])
    print("Text:", doc["text"][:500])