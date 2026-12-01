# 🌐 PixelRAG Assistant for Multiple Websites

[![Python 3.10+](https://shields.io)](https://python.org)
[![Playwright](https://shields.io)](https://playwright.dev)
[![OpenCLIP](https://shields.io)](https://github.com)
[![FAISS](https://shields.io)](https://github.com)
[![Ollama](https://shields.io)](https://ollama.com/public/ollama-nav.png)
[![Streamlit](https://shields.io)](https://streamlit.io)
[![License: MIT](https://shields.io)](https://opensource.org)

**PixelRAG Assistant for Multiple Websites** is an end-to-end **Multimodal Visual RAG** pipeline that captures, tiles, indexes, and queries multiple live web pages simultaneously directly from high-resolution screenshots—eliminating fragile HTML/DOM parsing and preserving complex layouts, multi-column pricing tables, and visual charts.

> **Why Visual RAG for Multiple Websites?**  
> Traditional web scrapers (BeautifulSoup, Firecrawl, etc.) flatten rich visual layouts into raw text, frequently breaking multi-column pricing tables, SVG charts, and dynamic SPA components. Inspired by UC Berkeley's **PixelRAG**, this system perceives multiple target websites just like a human eye: through overlapping visual screenshot tiles backed by local multimodal embeddings and Vision-Language Models (VLMs).

---

## 📸 Interface & Pipeline Walkthrough

### 1. System Overview & Dynamic Multi-Website Input Builder

General overview of the 4-stage verifiable pipeline interface alongside the dynamic **`➕ Add Website`** builder for adding multiple target URLs in a single session.

<p align="center">
  <img src="assets/ui1.png" alt="System Overview" width="48%">
  <img src="assets/ui2.png" alt="Multi-Website Input Builder" width="48%">
</p>

---

### 2. Screenshot Capture, FAISS Vector Indexing & Local VLM Verification

End-to-end backend verification: capturing overlapping screenshot tiles (`Step 1`), inspecting persisted **FAISS (`IndexFlatIP`)** vector metadata (`Step 2`), and running a live health check on the local **Ollama** VLM (`Step 3`).

<p align="center">
  <img src="assets/ui3.png" alt="Step 1: Capture Screenshots" width="32%">
  <img src="assets/ui4.png" alt="Step 2: FAISS Vector Index" width="32%">
  <img src="assets/ui5.png" alt="Step 3: Local VLM Verification" width="32%">
</p>

---

### 3. Cross-Website Visual Querying & Grounded Evidence Outputs

Natural-language cross-website questioning paired with structured VLM responses and **Top-K retrieved screenshot citations** displaying similarity scores and source URLs (`Step 4`).

<p align="center">
  <img src="assets/ui6.png" alt="Cross-Website Visual Query" width="48%">
  <img src="assets/ui7.png" alt="Grounded Answer & Visual Evidence" width="48%">
</p>

---

## ✨ Key Features

- **4-Stage Verifiable Pipeline UI:** Step-by-step workflow with live status metrics (`Screenshots` → `FAISS Index` → `VLM Health Check` → `Visual QA`).
- **Dynamic Multi-URL Ingestion (`+` Builder):** Add and compare multiple live websites (e.g., SaaS pricing pages, cloud providers, technical docs) in a single session.
- **Smart Overlapping Screenshot Tiling:** Headless Chromium (`Playwright`) dismisses cookie banners, renders dynamic JS content, and slices pages into overlapping tiles (`15%` overlap) so tables are never cut in half.
- **100% Local & Privacy-First Option:** Runs completely offline using local **OpenCLIP** embeddings, local **FAISS** indexing, and local **Ollama** VLMs (`qwen2.5vl:7b`, `minicpm-v`, `llava`), with optional OpenAI Cloud support.
- **VLM Context Token Optimization:** Automatically downscales and compresses retrieved tiles in memory before VLM inference, reducing context token usage by **~70%** without modifying raw stored screenshots.
- **Visual Grounding & Evidence Citation:** Displays the exact screenshot tiles used to generate each response alongside similarity scores and source URLs.

---

## 🏗️ System Architecture

```mermaid
graph LR
    A[User Inputs Multiple URLs via '+'] --> B[Playwright Headless Capturer]
    B -->|Overlapping Tiles| C[(data/ss/ Storage)]
    C --> D[OpenCLIP Visual Embedder]
    D --> E[(Persistent FAISS Index)]
    F[User Cross-Site Query] --> D
    E -->|Top-K Relevant Tiles| G[In-Memory Image Compressor]
    G --> H[Local Ollama / Cloud VLM]
    H --> I[Grounded Answer + Screenshot Citations]
```

---

## 🚀 Complete Setup & Installation Guide

### Step 1: Clone the Repository & Create Virtual Environment

```bash
git clone https://github.com/ibrahimaltun/pixelrag-assistant-for-multiple-websites.git
cd pixelrag-assistant-for-multiple-websites

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
playwright install chromium
```

### Step 2: Download Local Multimodal Embedding Weights (OpenCLIP)

Download the `ViT-B-32` pretrained weights directly from GitHub Releases so embedding runs completely offline without HuggingFace rate limits:

```bash
mkdir -p models
wget -c https://github.com/releases/download/v0.2-weights/vit_b_32-laion2b_e16-af8dbd0c.pth \
  -O models/vit_b_32-laion2b_e16-af8dbd0c.pth
```

### Step 3: Install Ollama & Pull a Vision-Language Model (Local VLM)

If you want to run the VLM locally on your own hardware:

1. **Install or Update Ollama (Linux / macOS):**

   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ```

   *(For Windows, download the installer from [://ollama.com](https://ollama.comdownload).)*

2. **Start the Ollama Service (if not already running):**

   ```bash
   ollama serve
   ```

3. **Pull a Vision-Capable Model:**

   ```bash
   # Recommended for tables, pricing charts, and dense text:
   ollama pull qwen2.5vl:7b

   # Lightweight alternatives for lower VRAM/RAM:
   ollama pull minicpm-v
   ollama pull llava
   ```

### Step 4: Run the Application

```bash
python -m streamlit run app/main.py
```

Open your browser at **`http://localhost:8501`** and follow the 4 steps in the sidebar:

1. Add target URLs using **`➕ Add Website`** and click **`📸 1. Capture Screenshots`**.
2. Click **`🧠 2. Embed & Build FAISS Index`** to vectorize and persist the tiles.
3. Select your local Ollama model and click **`🔌 3. Verify Model Connection`**.
4. Ask cross-website comparison questions in **Step 4** and inspect the retrieved visual evidence.

---

## 📊 Evaluation Benchmark (HTML-RAG vs. PixelRAG)

Run the included benchmark script to compare traditional HTML text scraping against PixelRAG's visual retrieval pipeline:

```bash
python -m eval.benchmark --urls https://python.org https://streamlit.io --query "Compare key platform features"
```

Running Traditional HTML Baseline...
{'method': 'Traditional HTML-Text Scraper', 'latency_sec': 1.25, 'extracted_chars': 22775, 'missed_dynamic_layouts': 0}

Running PixelRAG Visual Pipeline...
{'method': 'PixelRAG (Visual Tiles + CLIP + FAISS)', 'latency_sec': 16.42, 'total_visual_tiles': 12, 'top_k_avg_similarity': 0.2925}

---

## 🐳 Running with Docker

```bash
docker build -t pixelrag-multi-web .
docker run -p 8501:8501 --network="host" pixelrag-multi-web
```

*(Using `--network="host"` allows the container to seamlessly connect to your local Ollama server at `http://localhost:11434`.)*

---

## 📂 Project Structure

```text
pixelrag-assistant-for-multiple-websites/
├── app/
│   ├── main.py              # 4-stage verifiable Streamlit UI & Visual QA chat
│   ├── scraper/
│   │   └── capturer.py      # Playwright headless scraper & overlapping tile generator
│   └── rag/
│       ├── embedder.py      # Offline OpenCLIP ViT-B-32 multimodal embedder
│       ├── vector_store.py  # Persistent FAISS index & JSON metadata manager
│       └── generator.py     # In-memory image optimizer & Ollama/OpenAI VLM client
├── assets/
│   ├── ui1.png              # Step 1 screenshot capture preview
│   ├── ui2.png              # Step 2 FAISS index inspector preview
│   └── ui3.png              # Steps 3 & 4 VLM verification and grounded QA preview
├── data/
│   ├── ss/                  # Captured overlapping web screenshot tiles (gitignored)
│   └── index/               # Persisted FAISS index & metadata files (gitignored)
├── eval/
│   └── benchmark.py         # Evaluation script comparing HTML-RAG vs PixelRAG
├── Dockerfile
├── requirements.txt
└── README.md
```
