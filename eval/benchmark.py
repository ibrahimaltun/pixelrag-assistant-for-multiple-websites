import os
import sys
import time
import argparse
import requests
from bs4 import BeautifulSoup
from app.scraper.capturer import WebScreenshotCapturer
from app.rag.embedder import MultimodalEmbedder
from app.rag.vector_store import VisualVectorStore

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def benchmark_html_baseline(urls: list[str]) -> dict:
    """Klasik HTML/DOM metin kazıma yönteminin hız ve metin bütünlüğü ölçümü."""
    start_time = time.perf_counter()
    total_chars = 0
    broken_tables = 0

    for url in urls:
        try:
            resp = requests.get(url, timeout=15)
            soup = BeautifulSoup(resp.text, "html.parser")
            # Dinamik JS/SPA içerikleri veya karmaşık tablolar düz metinde bozulur
            tables = soup.find_all("table")
            if not tables and ("pricing" in url.lower() or "plan" in url.lower()):
                broken_tables += 1
            text = soup.get_text(separator=" ", strip=True)
            total_chars += len(text)
        except Exception:
            broken_tables += 1

    elapsed = time.perf_counter() - start_time
    return {
        "method": "Traditional HTML-Text Scraper",
        "latency_sec": round(elapsed, 2),
        "extracted_chars": total_chars,
        "missed_dynamic_layouts": broken_tables,
    }


def benchmark_pixelrag(urls: list[str], sample_query: str) -> dict:
    """PixelRAG görsel dilimleme ve FAISS vektör arama ölçümü."""
    start_time = time.perf_counter()

    capturer = WebScreenshotCapturer(output_dir="data/ss")
    tiles = capturer.capture_urls(urls, session_id="benchmark_run")

    embedder = MultimodalEmbedder()
    embeddings = embedder.embed_images([t["image_path"] for t in tiles])

    store = VisualVectorStore()
    store.build_index(embeddings, tiles, session_id="benchmark_run")

    query_vec = embedder.embed_text(sample_query)
    top_matches = store.search(query_vec, top_k=3)

    elapsed = time.perf_counter() - start_time
    avg_score = sum(m["similarity_score"]
                    for m in top_matches) / max(len(top_matches), 1)

    return {
        "method": "PixelRAG (Visual Tiles + CLIP + FAISS)",
        "latency_sec": round(elapsed, 2),
        "total_visual_tiles": len(tiles),
        "top_k_avg_similarity": round(avg_score, 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark HTML-RAG vs PixelRAG")
    parser.add_argument(
        "--urls",
        nargs="+",
        default=["https://python.org", "https://streamlit.io"],
        help="Test edilecek hedef web sayfaları",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="Compare key features and documentation sections",
        help="Örnek karşılaştırma sorgusu",
    )
    args = parser.parse_args()

    print("Running Traditional HTML Baseline...")
    html_res = benchmark_html_baseline(args.urls)
    print(html_res)

    print("\nRunning PixelRAG Visual Pipeline...")
    pixel_res = benchmark_pixelrag(args.urls, args.query)
    print(pixel_res)
