import os
import base64
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class VLMResponseGenerator:
    """
    Retrieved ekran görüntüsü dilimlerini yerel (Ollama/vLLM/LM Studio) veya
    bulut tabanlı (OpenAI) Vision-Language Model'e ileterek yanıt üretir.
    """

    def __init__(
        self,
        model: str = "qwen2.5vl:7b",
        provider: str = "Local (Ollama)",
        base_url: str = "http://localhost:11434/v1",
    ):
        self.model = model
        self.provider = provider

        if provider == "Local (Ollama)":
            self.client = OpenAI(base_url=base_url, api_key="ollama")
        elif provider == "Local (Custom OpenAI-Compatible)":
            custom_url = base_url or os.getenv(
                "OPENAI_BASE_URL", "http://localhost:8000/v1")
            self.client = OpenAI(base_url=custom_url, api_key="local-key")
        else:
            api_key = os.getenv("OPENAI_API_KEY")
            self.client = OpenAI(api_key=api_key)

    @staticmethod
    def _encode_image(image_path: str) -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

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
            base64_img = self._encode_image(tile["image_path"])
            user_content.append(
                {
                    "type": "text",
                    "text": f"[Source #{idx}] Website: {tile['url']} (Tile #{tile['tile_index']}, Score: {tile['similarity_score']:.3f})",
                }
            )

            image_payload = {"url": f"data:image/png;base64,{base64_img}"}
            if self.provider == "OpenAI Cloud":
                image_payload["detail"] = "high"

            user_content.append(
                {
                    "type": "image_url",
                    "image_url": image_payload,
                }
            )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
            max_tokens=1000,
        )

        return response.choices.message.content
