def split_text(text, chunk_size=1000, overlap=200):

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk.strip())

        start += chunk_size - overlap

    return chunks


def split_documents(documents, chunk_size=1000, overlap=200):

    chunked_documents = []

    for doc in documents:

        text = doc["text"]

        chunks = split_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk_number, chunk in enumerate(chunks):

            chunked_documents.append({
                "source": doc["source"],
                "page": doc["page"],
                "chunk_id": chunk_number,
                "text": chunk
            })

    return chunked_documents