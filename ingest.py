from src.pdf_loader import load_all_pdfs
from src.text_splitter import split_documents
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


PDF_FOLDER = "data/company_pdfs"
VECTOR_FOLDER = "vector_store"


def main():

    print("Loading PDF documents...")

    documents = load_all_pdfs(PDF_FOLDER)

    if not documents:
        print("No PDF documents found.")
        return

    print("Total pages:", len(documents))

    print("Splitting documents...")

    chunks = split_documents(
        documents,
        chunk_size=1000,
        overlap=200
    )

    if not chunks:
        print("No text chunks generated.")
        return

    print("Total chunks:", len(chunks))

    print("Loading embedding model...")

    embedding_model = EmbeddingModel()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("Generating embeddings...")

    embeddings = embedding_model.generate_embeddings(texts)

    dimension = embeddings.shape[1]

    print("Embedding dimension:", dimension)

    vector_store = VectorStore(dimension)

    print("Adding vectors to FAISS...")

    vector_store.add_documents(
        chunks,
        embeddings
    )

    print("Saving vector database...")

    vector_store.save(VECTOR_FOLDER)

    print("Ingestion completed successfully!")


if __name__ == "__main__":
    main()