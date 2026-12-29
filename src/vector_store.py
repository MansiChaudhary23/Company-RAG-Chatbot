import faiss
import numpy as np
import pickle
from pathlib import Path


class VectorStore:

    def __init__(self, dimension):

        self.dimension = dimension

        self.index = faiss.IndexFlatIP(dimension)

        self.documents = []

    def add_documents(self, documents, embeddings):

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        self.index.add(embeddings)

        self.documents.extend(documents)

    def search(self, query_embedding, top_k=3):

        query_embedding = np.asarray(
            [query_embedding],
            dtype="float32"
        )

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, index_position in zip(
            scores[0], indices[0]
        ):

            if index_position == -1:
                continue

            results.append({
                "score": float(score),
                "document": self.documents[index_position]
            })

        return results

    def save(self, folder_path):

        folder = Path(folder_path)

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        faiss.write_index(
            self.index,
            str(folder / "index.faiss")
        )

        with open(folder / "documents.pkl", "wb") as file:

            pickle.dump(
                self.documents,
                file
            )

    @classmethod
    def load(cls, folder_path):

        folder = Path(folder_path)

        index = faiss.read_index(
            str(folder / "index.faiss")
        )

        with open(folder / "documents.pkl", "rb") as file:

            documents = pickle.load(file)

        store = cls(index.d)

        store.index = index

        store.documents = documents

        return store