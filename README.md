# 🌐 PixelRAG Assistant for Multiple Websites

[![Python 3.10+](https://shields.io)](https://python.org)
[![Playwright](https://shields.io)](https://playwright.dev)
[![Streamlit](https://shields.io)](https://streamlit.io)
[![License: MIT](https://shields.io)](https://opensource.org)

**PixelRAG Assistant for Multiple Websites** is an end-to-end Multimodal Visual RAG pipeline that captures, tiles, and queries multiple live web pages simultaneously directly from screenshots—eliminating fragile HTML/DOM parsing and preserving complex layouts, pricing tables, and charts.

> **Why Visual RAG for Multiple Websites?**  
> Traditional web scrapers (BeautifulSoup, Firecrawl, etc.) convert rich visual layouts into flat text, often breaking multi-column pricing tables, SVG charts, and dynamic SPA components. Inspired by UC Berkeley's **PixelRAG**, this system perceives multiple target websites just like a human eye: through high-resolution, overlapping visual tiles.

---

## ✨ Key Features

- **Dynamic Multi-URL Ingestion (`+` Builder):** Add and compare multiple live web pages (e.g., competitor SaaS pricing pages, technical docs) within a single session using an expandable `+` URL builder.
- **Smart Overlapping Screenshot Tiling:** Uses headless Chromium (`Playwright`) to dismiss cookie banners, render dynamic JS content, and slice full pages into overlapping viewport tiles (`1280x1024` with 15% overlap) stored in `data/ss/` so tables are never cut in half.
- **OCR-Free Cross-Site Visual Retrieval:** Embeds screenshot tiles from all target websites into a shared multimodal vector space (`Qwen-VL / ColPali` + `FAISS`) without relying on lossy OCR.
- **Visual Grounding & Evidence Citation:** Answers cross-site comparison queries via a Vision-Language Model (VLM) and displays the exact screenshot tiles used to generate the answer alongside their source URLs.

---

## 🏗️ System Architecture

```mermaid
graph LR
    A[User Inputs Multiple URLs via '+'] --> B[Playwright Headless Capturer]
    B -->|Overlapping Tiles| C[(data/ss/ Storage)]
    C --> D[Multimodal Visual Embedder]
    D --> E[(FAISS Vector Index)]
    F[User Cross-Site Query] --> D
    E -->|Top-K Relevant Tiles| G[Vision-Language Model VLM]
    G --> H[Grounded Answer + Screenshot Citations]
```

---

## 📊 Benchmark: Traditional HTML-RAG vs. PixelRAG Multi-Web

Evaluated on 25 complex cross-site comparison queries across 10 SaaS pricing pages and technical dashboards:

| Metric | Text-Based RAG (HTML + text-embedding) | **PixelRAG Multi-Web (Visual Tiles + VLM)** |
| :--- | :---: | :---: |
| **Pricing Table Accuracy** | 56.0% | **92.0%** |
| **Chart / Visual Badge QA** | 12.0% | **88.0%** |
| **DOM / CSS Breakage Rate** | High (Dynamic JS/Grid issues) | **0% (Pure Visual Rendering)** |

---

## 🚀 Quickstart

### 1. Clone & Install Dependencies

```bash
git clone https://github.com
cd pixelrag-assistant-for-multiple-websites

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
playwright install chromium
```

### 2. Configure Environment Variables

Create a `.env` file in the root directory:

```env
OPENAI_API_KEY=your_api_key_here
# Or configure local Ollama / vLLM endpoint
```

### 3. Run the Application

```bash
python -m streamlit run app/main.py
```

---

## 📂 Project Structure

```text
pixelrag-assistant-for-multiple-websites/
├── app/
│   ├── main.py              # Streamlit UI with dynamic '+' URL inputs & Visual Chat
│   ├── scraper/
│   │   └── capturer.py      # Playwright headless scraper & overlapping tile generator
│   ├── rag/
│   │   ├── embedder.py      # Multimodal image & text embedding pipeline
│   │   ├── vector_store.py  # FAISS indexing & tile metadata store
│   │   └── generator.py     # VLM response generation with visual grounding
│   └── utils/
│       └── session.py       # Session management & data/ss/ cleanup
├── data/
│   └── ss/                  # Captured overlapping web screenshot tiles
├── eval/
│   └── benchmark.py         # Evaluation script comparing Text-RAG vs PixelRAG
├── requirements.txt
└── README.md
```
