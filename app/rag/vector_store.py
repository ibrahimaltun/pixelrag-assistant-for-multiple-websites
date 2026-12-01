import os
import json
import faiss
import numpy as np


class VisualVectorStore:
    """
    Ekran görüntüsü dilimlerinin embedding'lerini FAISS ile indeksler,
    diske (data/index/<session_id>/) kaydeder ve benzerlik araması yapar.
    """

    def __init__(self, base_index_dir: str = "data/index"):
        self.base_index_dir = base_index_dir
        self.index = None
        self.metadata: list[dict] = []
        self.index_path: str | None = None
        self.meta_path: str | None = None

    def build_index(
        self,
        embeddings: np.ndarray,
        tiles_metadata: list[dict],
        session_id: str = "default",
    ) -> str:
        """Görsel vektörlerden FAISS indeksi oluşturur ve diske kaydeder."""
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.metadata = tiles_metadata

        # İndeksi ve metadata'yı fiziksel olarak diske kaydet
        session_index_dir = os.path.join(self.base_index_dir, session_id)
        os.makedirs(session_index_dir, exist_ok=True)

        self.index_path = os.path.join(session_index_dir, "visual.index")
        self.meta_path = os.path.join(session_index_dir, "metadata.json")

        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

        return session_index_dir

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
