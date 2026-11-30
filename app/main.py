from app.rag.generator import VLMResponseGenerator
from app.rag.vector_store import VisualVectorStore
from app.rag.embedder import MultimodalEmbedder
from app.scraper.capturer import WebScreenshotCapturer
import os
import sys
import uuid
import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


st.set_page_config(
    page_title="PixelRAG Assistant for Multiple Websites",
    page_icon="🌐",
    layout="wide",
)


@st.cache_resource
def load_embedder():
    return MultimodalEmbedder()


# Oturum (Session State) Başlatma
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

if "url_inputs" not in st.session_state:
    st.session_state.url_inputs = ["https://"]

if "captured_tiles" not in st.session_state:
    st.session_state.captured_tiles = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def add_url_field():
    st.session_state.url_inputs.append("https://")


def remove_url_field(index: int):
    if len(st.session_state.url_inputs) > 1:
        st.session_state.url_inputs.pop(index)


# --- SOL PANEL: ÇOKLU WEB SİTESİ GİRİŞİ ---
with st.sidebar:
    st.title("🌐 Target Websites")
    st.caption(
        "Karşılaştırmak veya sorgulamak istediğiniz web sayfalarını ekleyin.")

    for i, url_val in enumerate(st.session_state.url_inputs):
        col1, col2 = st.columns()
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

    st.button("➕ Add Website", on_click=add_url_field,
              use_container_width=True)

    st.divider()

    top_k = st.slider("Top-K Visual Tiles (Kanıt Sayısı)",
                      min_value=1, max_value=6, value=3)
    vlm_model = st.selectbox("VLM Model", ["gpt-4o-mini", "gpt-4o"], index=0)

    if st.button("📸 Capture & Index Websites", type="primary", use_container_width=True):
        valid_urls = [u.strip() for u in st.session_state.url_inputs if u.strip(
        ) and u.strip() != "https://"]

        if not valid_urls:
            st.warning("Lütfen en az bir geçerli web sayfası URL'si girin.")
        else:
            with st.spinner("1/2: Web sayfalarının ekran görüntüleri alınıyor..."):
                capturer = WebScreenshotCapturer(output_dir="data/ss")
                tiles = capturer.capture_urls(
                    valid_urls, session_id=st.session_state.session_id)
                st.session_state.captured_tiles = tiles

            if tiles:
                with st.spinner("2/2: Görsel dilimler vektörleştiriliyor ve indeksleniyor..."):
                    embedder = load_embedder()
                    image_paths = [t["image_path"] for t in tiles]
                    embeddings = embedder.embed_images(image_paths)

                    store = VisualVectorStore()
                    store.build_index(embeddings, tiles)
                    st.session_state.vector_store = store

                st.success(
                    f"Hazır! {len(tiles)} ekran görüntüsü dilimi indekslendi.")
            else:
                st.error(
                    "Web sayfalarından ekran görüntüsü alınamadı. URL'leri kontrol edin.")

    st.caption(f"Session ID: `{st.session_state.session_id}`")


# --- ANA EKRAN: GÖRSEL ÖNİZLEME VE SOHBET ---
st.title("PixelRAG Assistant for Multiple Websites")
st.markdown(
    "Web sayfalarını **HTML/DOM ayrıştırması olmadan** doğrudan yüksek çözünürlüklü ekran görüntüsü dilimleri üzerinden sorgulayın."
)

if st.session_state.captured_tiles:
    with st.expander(f"🖼️ Tüm Yakalanan Ekran Görüntüsü Dilimleri ({len(st.session_state.captured_tiles)} Tile)", expanded=False):
        cols = st.columns(4)
        for idx, tile in enumerate(st.session_state.captured_tiles):
            with cols[idx % 4]:
                st.image(
                    tile["image_path"],
                    caption=f"{tile['domain']} (Tile #{tile['tile_index']})",
                    use_container_width=True,
                )

st.divider()

# Sohbet Geçmişini Render Et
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
                            use_container_width=True,
                        )
                        st.caption(f"[Kaynak Link]({ev['url']})")

# Kullanıcı Sorgusu
if prompt := st.chat_input("Eklenen web siteleri hakkında bir soru sorun (Örn: Fiyat planlarını karşılaştır)..."):
    if st.session_state.vector_store is None:
        st.warning(
            "Önce sol panelden hedef web sitelerini ekleyip 'Capture & Index Websites' butonuna basın.")
    else:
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

                generator = VLMResponseGenerator(model=vlm_model)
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
                                use_container_width=True,
                            )
                            st.caption(f"[Kaynak Link]({ev['url']})")

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "evidence": retrieved,
                }
            )
