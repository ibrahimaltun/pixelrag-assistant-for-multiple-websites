import faiss
import numpy as np


class VisualVectorStore:
    """
    Ekran görüntüsü dilimlerinin embedding'lerini FAISS ile indeksler
    ve benzerlik aramasıyla ilgili dilimlerin metadata'sını döner.
    """

    def __init__(self):
        self.index = None
        self.metadata: list[dict] = []

    def build_index(self, embeddings: np.ndarray, tiles_metadata: list[dict]) -> None:
        """Görsel vektörlerden FAISS IndexFlatIP (Cosine Similarity) oluşturur."""
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.metadata = tiles_metadata

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[dict]:
        """Sorgu vektörüne en yakın top_k ekran görüntüsü dilimini döndürür."""
        if self.index is None or len(self.metadata) == 0:
            return []

        k = min(top_k, len(self.metadata))
        scores, indices = self.index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                item = self.metadata[idx].copy()
                item["similarity_score"] = float(score)
                results.append(item)

        return results
