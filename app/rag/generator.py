import os
import io
import base64
from PIL import Image
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class VLMResponseGenerator:
    """
    Retrieved ekran görüntüsü dilimlerini yerel (Ollama/vLLM/LM Studio) veya
    bulut tabanlı (OpenAI) Vision-Language Model'e ileterek yanıt üretir.
    Context taşmasını önlemek için görselleri bellek üzerinde optimize eder.
    """

    def __init__(
        self,
        model: str = "qwen2.5vl:7b",
        provider: str = "Local (Ollama)",
        base_url: str = "http://localhost:11434/v1",
        max_image_dim: int = 1024,
    ):
        self.model = model
        self.provider = provider
        self.max_image_dim = max_image_dim

        if provider == "Local (Ollama)":
            self.client = OpenAI(base_url=base_url, api_key="ollama")
        elif provider == "Local (Custom OpenAI-Compatible)":
            custom_url = base_url or os.getenv(
                "OPENAI_BASE_URL", "http://localhost:8000/v1")
            self.client = OpenAI(base_url=custom_url, api_key="local-key")
        else:
            api_key = os.getenv("OPENAI_API_KEY")
            self.client = OpenAI(api_key=api_key)

    def _encode_optimized_image(self, image_path: str) -> str:
        """
        Görseli diskteki orijinal haline dokunmadan bellek üzerinde yeniden boyutlandırır
        ve JPEG olarak sıkıştırarak VLM token tüketimini %70 azaltır.
        """
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            img.thumbnail((self.max_image_dim, self.max_image_dim),
                          Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def generate_answer(self, query: str, retrieved_tiles: list[dict]) -> str:
        if not retrieved_tiles:
            return "İlgili bir web sayfası görüntüsü bulunamadı."

        system_prompt = (
            "You are PixelRAG Assistant, a visual web intelligence agent. "
            "Answer the user's question strictly based on the provided website screenshot tiles. "
            "Cite which website (domain/URL) each piece of information comes from. "
            "If comparing multiple websites, present structured comparisons clearly. "
            "Respond in the same language as the user's question."
        )

        user_content = [
            {
                "type": "text",
                "text": f"User Question: {query}\n\nAnalyze the following retrieved website screenshot tiles:",
            }
        ]

        for idx, tile in enumerate(retrieved_tiles, start=1):
            base64_img = self._encode_optimized_image(tile["image_path"])
            user_content.append(
                {
                    "type": "text",
                    "text": f"[Source #{idx}] Website: {tile['url']} (Tile #{tile['tile_index']}, Score: {tile['similarity_score']:.3f})",
                }
            )

            image_payload = {"url": f"data:image/jpeg;base64,{base64_img}"}
            if self.provider == "OpenAI Cloud":
                image_payload["detail"] = "high"

            user_content.append(
                {
                    "type": "image_url",
                    "image_url": image_payload,
                }
            )

        extra_body = {}
        if self.provider == "Local (Ollama)":
            extra_body = {"options": {"num_ctx": 16384}}

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
            max_tokens=1000,
            extra_body=extra_body if extra_body else None,
        )

        # return response.choices.message.content
        return response.choices[0].message.content
