import os
import base64
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class VLMResponseGenerator:
    """
    Retrieved ekran görüntüsü dilimlerini doğrudan Vision-Language Model'e (VLM)
    ileterek görsel kanıta dayalı yanıt üretir.
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        api_key = os.getenv("OPENAI_API_KEY")
        # Yerel Ollama/vLLM için opsiyonel
        base_url = os.getenv("OPENAI_BASE_URL")
        self.client = OpenAI(
            api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        self.model = model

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
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{base64_img}",
                        "detail": "high",
                    },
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

        return response.choices[0].message.content
