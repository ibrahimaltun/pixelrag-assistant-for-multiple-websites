from app.rag.generator import VLMResponseGenerator
from app.rag.vector_store import VisualVectorStore
from app.rag.embedder import MultimodalEmbedder
from app.scraper.capturer import WebScreenshotCapturer
import os
import sys
import uuid
import requests
import streamlit as st
from openai import OpenAI

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


st.set_page_config(
    page_title="PixelRAG Assistant for Multiple Websites",
    page_icon="🌐",
    layout="wide",
)


@st.cache_resource
def load_embedder():
    return MultimodalEmbedder()


def get_local_ollama_models(base_url: str = "http://localhost:11434") -> list[str]:
    """Bilgisayarda yüklü olan Ollama modellerini otomatik listeler."""
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=2)
        if resp.status_code == 200:
            models = [m["name"] for m in resp.json().get("models", [])]
            return models if models else ["qwen2.5vl:7b", "llava:latest", "minicpm-v:latest"]
    except Exception:
        pass
    return ["qwen2.5vl:7b", "llava:latest", "minicpm-v:latest"]


def verify_vlm_connection(provider: str, model: str, base_url: str) -> tuple[bool, str]:
    """Seçilen VLM modelinin aktif ve yanıt verir durumda olduğunu doğrular."""
    try:
        if provider == "Local (Ollama)":
            client = OpenAI(base_url=base_url, api_key="ollama")
        elif provider == "Local (Custom OpenAI-Compatible)":
            client = OpenAI(base_url=base_url, api_key="local-key")
        else:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                return False, "OPENAI_API_KEY ortam değişkeni bulunamadı!"
            client = OpenAI(api_key=api_key)

        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with OK"}],
            max_tokens=5,
            timeout=15,
        )
        reply = resp.choices[0].message.content.strip()
        return True, f"Model aktif ve yanıt verdi: '{reply}'"
    except Exception as e:
        return False, f"Bağlantı hatası: {str(e)}"


# --- SESSION STATE BAŞLATMA ---
defaults = {
    "session_id": str(uuid.uuid4())[:8],
    "url_inputs": ["https://"],
    "captured_tiles": [],
    "step1_done": False,
    "vector_store": None,
    "step2_done": False,
    "model_verified": False,
    "verified_model_info": "",
    "chat_history": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def add_url_field():
    st.session_state.url_inputs.append("https://")


def remove_url_field(index: int):
    if len(st.session_state.url_inputs) > 1:
        st.session_state.url_inputs.pop(index)


# ==========================================
# SOL PANEL: ADIM ADIM PIPELINE KONTROLÜ
# ==========================================
with st.sidebar:
    st.title("⚙️ Pipeline Kontrol Paneli")
    st.caption(f"Session ID: `{st.session_state.session_id}`")

    # --- ADIM 1: WEB SİTELERİ VE EKRAN GÖRÜNTÜSÜ ---
    st.subheader("1️⃣ Hedef Web Siteleri")
    for i, url_val in enumerate(st.session_state.url_inputs):
        col1, col2 = st.columns([0.82, 0.18])
        with col1:
            st.session_state.url_inputs[i] = st.text_input(
                label=f"Website {i+1}",
                value=url_val,
                key=f"url_input_{i}",
                label_visibility="collapsed",
                placeholder="https://example.com",
            )
        with col2:
            if len(st.session_state.url_inputs) > 1:
                st.button("➖", key=f"remove_{i}",
                          on_click=remove_url_field, args=(i,))

    st.button("➕ Site Ekle", on_click=add_url_field, width='stretch')

    if st.button("📸 1. Ekran Görüntülerini Al", type="primary", width='stretch'):
        valid_urls = [u.strip() for u in st.session_state.url_inputs if u.strip(
        ) and u.strip() != "https://"]
        if not valid_urls:
            st.warning("Lütfen en az bir geçerli URL girin.")
        else:
            with st.spinner("Siteler taranıyor ve ekran görüntüleri alınıyor..."):
                capturer = WebScreenshotCapturer(output_dir="data/ss")
                tiles = capturer.capture_urls(
                    valid_urls, session_id=st.session_state.session_id)
                st.session_state.captured_tiles = tiles
                st.session_state.step1_done = len(tiles) > 0
                st.session_state.step2_done = False  # Yeni SS alındığında indeksi sıfırla
                st.session_state.vector_store = None

    if st.session_state.step1_done:
        st.success(
            f"✅ Adım 1 Tamam: {len(st.session_state.captured_tiles)} görsel dilim hazır.")

    st.divider()

    # --- ADIM 2: GÖRSEL VEKTÖR İNDEKSLEME ---
    if st.session_state.step2_done and st.session_state.vector_store is not None:
        idx_dir = st.session_state.get("index_dir", "data/index")
        idx_file = os.path.join(idx_dir, "visual.index")
        file_size_kb = os.path.getsize(
            idx_file) / 1024 if os.path.exists(idx_file) else 0

        with st.expander("🧠 Adım 2 Çıktısı: FAISS Vektör İndeksi & Metadata Detayları", expanded=False):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Toplam Vektör",
                      st.session_state.vector_store.index.ntotal)
            m2.metric("Embedding Boyutu",
                      f"{st.session_state.vector_store.index.d}D")
            m3.metric("İndeks Dosya Boyutu", f"{file_size_kb:.1f} KB")
            m4.metric("Benzerlik Metriği", "Cosine (IP)")

            st.markdown(
                f"**Kayıtlı Dosyalar:** `{idx_dir}/visual.index` ve `{idx_dir}/metadata.json`")

            # İndekslenen dilimlerin özet tablosu
            index_rows = [
                {
                    "Vector ID": i,
                    "Domain": t["domain"],
                    "Tile #": t["tile_index"],
                    "Scroll Y (px)": t["scroll_y"],
                    "Görsel Yolu": t["image_path"],
                }
                for i, t in enumerate(st.session_state.vector_store.metadata)
            ]
            st.dataframe(index_rows, width="stretch", hide_index=True)

    st.subheader("2️⃣ Görsel İndeksleme (FAISS)")
    if st.button(
        "🧠 2. Görselleri Vektörleştir & İndeksle",
        disabled=not st.session_state.step1_done,
        width='stretch',
    ):
        with st.spinner("Görsel embedding'ler çıkarılıyor ve FAISS indeksi kuruluyor..."):
            embedder = load_embedder()
            image_paths = [t["image_path"]
                           for t in st.session_state.captured_tiles]
            embeddings = embedder.embed_images(image_paths)

            store = VisualVectorStore()
            saved_dir = store.build_index(
                embeddings,
                st.session_state.captured_tiles,
                session_id=st.session_state.session_id,
            )
            st.session_state.vector_store = store
            st.session_state.index_dir = saved_dir
            st.session_state.step2_done = True

    if st.session_state.step2_done and st.session_state.vector_store is not None:
        idx_dir = st.session_state.get("index_dir", "data/index")
        idx_file = os.path.join(idx_dir, "visual.index")
        file_size_kb = os.path.getsize(
            idx_file) / 1024 if os.path.exists(idx_file) else 0
        vec_dim = st.session_state.vector_store.index.d
        total_vecs = st.session_state.vector_store.index.ntotal

        st.success(f"✅ Adım 2 Tamam: **{total_vecs}** vektör indekslendi.")
        st.caption(
            f"📂 **Dizin:** `{idx_dir}/`\n\n"
            f"📐 **Vektör Boyutu:** `{vec_dim}d` | **Dosya:** `{file_size_kb:.1f} KB`\n\n"
            f"🔍 **Metrik:** Cosine Similarity (`IndexFlatIP`)"
        )

    elif not st.session_state.step1_done:
        st.info("Önce Adım 1'i tamamlayın.")

    st.divider()

    # --- ADIM 3: MODEL SEÇİMİ VE DOĞRULAMA ---
    st.subheader("3️⃣ VLM Model Seçimi & Doğrulama")
    provider = st.selectbox(
        "VLM Sağlayıcı",
        ["Local (Ollama)", "Local (Custom OpenAI-Compatible)", "OpenAI Cloud"],
        index=0,
        key="provider_select",
    )

    if provider == "Local (Ollama)":
        ollama_url = st.text_input(
            "Ollama Endpoint", value="http://localhost:11434/v1", key="ollama_url")
        available_models = get_local_ollama_models(
            ollama_url.replace("/v1", ""))
        vlm_model = st.selectbox(
            "Yerel VLM Modeli", available_models, index=0, key="local_vlm")
    elif provider == "Local (Custom OpenAI-Compatible)":
        ollama_url = st.text_input(
            "Local Server URL", value="http://localhost:1234/v1", key="custom_url")
        vlm_model = st.text_input(
            "Model Adı", value="local-vlm-model", key="custom_model")
    else:
        ollama_url = ""
        vlm_model = st.selectbox("OpenAI VLM Modeli", [
                                 "gpt-4o-mini", "gpt-4o"], index=0, key="openai_vlm")

    if st.button("🔌 3. Modeli Doğrula (Test Et)", width='stretch'):
        with st.spinner(f"`{vlm_model}` bağlantısı test ediliyor..."):
            is_ok, msg = verify_vlm_connection(provider, vlm_model, ollama_url)
            st.session_state.model_verified = is_ok
            st.session_state.verified_model_info = f"{provider} | {vlm_model} — {msg}"

    if st.session_state.model_verified:
        st.success(f"✅ Adım 3 Tamam: `{vlm_model}` aktif!")
    elif st.session_state.verified_model_info:
        st.error(f"❌ {st.session_state.verified_model_info}")

    st.divider()
    top_k = st.slider("Top-K Kanıt Sayısı", min_value=1,
                      max_value=6, value=3, key="top_k_slider")


# ==========================================
# ANA EKRAN: DURUM PANOSU, ÇIKTILAR VE CHAT
# ==========================================
st.title("🌐 PixelRAG Assistant for Multiple Websites")

# Üst Durum Çubuğu (Pipeline Stepper)
s1, s2, s3, s4 = st.columns(4)
with s1:
    st.metric("Adım 1: Ekran Görüntüleri",
              f"{len(st.session_state.captured_tiles)} Tile" if st.session_state.step1_done else "Bekleniyor", delta="OK" if st.session_state.step1_done else None)
with s2:
    st.metric("Adım 2: FAISS İndeksi", "Aktif" if st.session_state.step2_done else "Bekleniyor",
              delta="OK" if st.session_state.step2_done else None)
with s3:
    st.metric("Adım 3: VLM Modeli", vlm_model if st.session_state.model_verified else "Doğrulanmadı",
              delta="Aktif" if st.session_state.model_verified else None)
with s4:
    pipeline_ready = st.session_state.step1_done and st.session_state.step2_done and st.session_state.model_verified
    st.metric("Adım 4: Sorgu Sistemi", "Hazır" if pipeline_ready else "Kilitli",
              delta="Çalışıyor" if pipeline_ready else None)

st.divider()

# --- ADIM 1 ÇIKTISI: YAKALANAN EKRAN GÖRÜNTÜLERİ ---
if st.session_state.step1_done:
    with st.expander(f"📸 Adım 1 Çıktısı: Yakalanan Ekran Görüntüsü Dilimleri ({len(st.session_state.captured_tiles)} Adet)", expanded=not st.session_state.step2_done):
        st.caption(f"Kayıt Dizini: `data/ss/{st.session_state.session_id}/`")
        cols = st.columns(4)
        for idx, tile in enumerate(st.session_state.captured_tiles):
            with cols[idx % 4]:
                st.image(
                    tile["image_path"],
                    caption=f"{tile['domain']} | Tile #{tile['tile_index']}",
                    width='stretch',
                )

# --- ADIM 3 ÇIKTISI: DOĞRULANAN MODEL BİLGİSİ ---
if st.session_state.model_verified:
    st.info(
        f"🟢 **Doğrulanmış Model Durumu:** {st.session_state.verified_model_info}")

# --- ADIM 4: SOHBET VE GÖRSEL KANITLI YANITLAR ---
st.subheader("4️⃣ Çoklu Web Sitesi Görsel Sorgulama")

if not pipeline_ready:
    st.warning("Sorgulama yapabilmek için sol panelden **Adım 1 (Ekran Görüntüsü Al)**, **Adım 2 (İndeksle)** ve **Adım 3 (Modeli Doğrula)** adımlarını sırayla tamamlayın.")
else:
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "evidence" in msg and msg["evidence"]:
                with st.expander("🔍 Retrieved Visual Evidence (Kaynak Ekran Görüntüleri)", expanded=True):
                    ev_cols = st.columns(len(msg["evidence"]))
                    for idx, ev in enumerate(msg["evidence"]):
                        with ev_cols[idx]:
                            st.image(
                                ev["image_path"],
                                caption=f"{ev['domain']} | Tile #{ev['tile_index']} (Skor: {ev['similarity_score']:.2f})",
                                width='stretch',
                            )
                            st.caption(f"[Kaynak Link]({ev['url']})")

    if prompt := st.chat_input("Eklenen web siteleri hakkında bir soru sorun..."):
        st.session_state.chat_history.append(
            {"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("İlgili ekran görüntüleri aranıyor ve VLM yanıtı üretiliyor..."):
                embedder = load_embedder()
                query_vec = embedder.embed_text(prompt)
                retrieved = st.session_state.vector_store.search(
                    query_vec, top_k=top_k)

                generator = VLMResponseGenerator(
                    model=vlm_model,
                    provider=provider,
                    base_url=ollama_url,
                )
                answer = generator.generate_answer(prompt, retrieved)

            st.markdown(answer)

            if retrieved:
                with st.expander("🔍 Retrieved Visual Evidence (Kaynak Ekran Görüntüleri)", expanded=True):
                    ev_cols = st.columns(len(retrieved))
                    for idx, ev in enumerate(retrieved):
                        with ev_cols[idx]:
                            st.image(
                                ev["image_path"],
                                caption=f"{ev['domain']} | Tile #{ev['tile_index']} (Skor: {ev['similarity_score']:.2f})",
                                width='stretch',
                            )
                            st.caption(f"[Kaynak Link]({ev['url']})")

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "evidence": retrieved,
                }
            )
