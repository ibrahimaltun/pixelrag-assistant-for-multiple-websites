import torch
import numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModel


class MultimodalEmbedder:
    """
    Görselleri (ekran görüntüsü dilimleri) ve kullanıcı metin sorgularını
    ortak bir çok modlu (multimodal) vektör uzayına dönüştürür.
    """

    def __init__(self, model_name: str = "google/siglip-base-patch16-384"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def embed_images(self, image_paths: list[str]) -> np.ndarray:
        """Verilen görsel yolları için L2-normalize edilmiş vektör matrisi döner."""
        images = [Image.open(path).convert("RGB") for path in image_paths]
        inputs = self.processor(
            images=images, return_tensors="pt", padding=True).to(self.device)
        outputs = self.model.get_image_features(**inputs)
        embeddings = outputs.cpu().numpy().astype("float32")
        # Kosinüs benzerliği (Cosine Similarity) için L2 normalizasyonu
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / np.clip(norms, a_min=1e-10, a_max=None)

    @torch.no_grad()
    def embed_text(self, query: str) -> np.ndarray:
        """Kullanıcı sorusunu L2-normalize edilmiş vektöre dönüştürür."""
        inputs = self.processor(
            text=[query], return_tensors="pt", padding="max_length").to(self.device)
        outputs = self.model.get_text_features(**inputs)
        embedding = outputs.cpu().numpy().astype("float32")
        norms = np.linalg.norm(embedding, axis=1, keepdims=True)
        return embedding / np.clip(norms, a_min=1e-10, a_max=None)
