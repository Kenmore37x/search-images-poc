import streamlit as st
import requests
from PIL import Image
import io

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Image Search PoC", layout="wide")

st.title("🔍 Image & Text Search (CLIP + FAISS)")
st.caption("Prototype built with FastAPI + Streamlit")

tab1, tab2, tab3 = st.tabs(["📷 Search by Image", "💬 Search by Text", "📤 Upload & Index Images"])

# =====================
# Search by Image
# =====================
with tab1:
    uploaded_file = st.file_uploader("Upload an image to search", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Query Image", width=300)
        if st.button("Search similar images"):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            res = requests.post(f"{BACKEND_URL}/search_by_image", files=files)
            if res.ok:
                data = res.json()
                st.subheader("Results:")
                cols = st.columns(len(data["results"]))
                for i, img_url in enumerate(data["results"]):
                    cols[i].image(img_url, caption=f"Score: {data['distances'][i]:.3f}")
            else:
                st.error(res.json().get("error", "Something went wrong."))

# =====================
# Search by Text
# =====================
with tab2:
    query = st.text_input("Enter text to search for images")
    if st.button("Search by text"):
        res = requests.post(f"{BACKEND_URL}/search_by_text", data={"query": query})
        if res.ok:
            data = res.json()
            st.subheader(f"Results for: *{query}*")
            cols = st.columns(len(data["results"]))
            for i, img_url in enumerate(data["results"]):
                cols[i].image(img_url, caption=f"Score: {data['distances'][i]:.3f}")
        else:
            st.error(res.json().get("error", "Something went wrong."))

# =====================
# 📤 Upload & Index Images
# =====================
with tab3:
    new_images = st.file_uploader(
        "Upload one or more images to add to the index",
        type=["jpg", "png", "jpeg"],
        accept_multiple_files=True,
    )

    if new_images and st.button("➕ Add to index"):
        st.info("Indexing images, please wait...")
        for img in new_images:
            files = {"file": (img.name, img.getvalue())}
            res = requests.post(f"{BACKEND_URL}/add_image", files=files)
            if res.ok:
                msg = res.json().get("message", f"Added {img.name}")
                st.success(msg)
            else:
                st.error(f"Failed to add {img.name}: {res.text}")

        st.success("✅ Done indexing new images.")