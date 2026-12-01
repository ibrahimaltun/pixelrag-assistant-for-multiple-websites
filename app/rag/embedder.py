import os
import torch
import open_clip
import numpy as np
from PIL import Image


class MultimodalEmbedder:
    """
    Görselleri (ekran görüntüsü dilimleri) ve kullanıcı metin sorgularını
    ortak bir çok modlu (multimodal) vektör uzayına dönüştürür.
    Yerel OpenCLIP ViT-B-32 ağırlıklarını kullanır.
    """

    def __init__(
        self,
        weights_path: str = "/home/ibrahim/works/pixelrag-assistant-for-multiple-websites/models/vit_b_32-laion2b_e16-af8dbd0c.pth",
    ):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"Model ağırlık dosyası bulunamadı: {weights_path}")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained=weights_path,
            device=self.device,
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.model.eval()

    @torch.no_grad()
    def embed_images(self, image_paths: list[str]) -> np.ndarray:
        """Verilen görsel yolları için L2-normalize edilmiş vektör matrisi döner."""
        images = torch.stack([self.preprocess(Image.open(p).convert(
            "RGB")) for p in image_paths]).to(self.device)
        features = self.model.encode_image(images)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype("float32")

    @torch.no_grad()
    def embed_text(self, query: str) -> np.ndarray:
        """Kullanıcı sorusunu L2-normalize edilmiş vektöre dönüştürür."""
        tokens = self.tokenizer([query]).to(self.device)
        features = self.model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype("float32")
