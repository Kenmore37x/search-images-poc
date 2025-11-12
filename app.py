from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from sentence_transformers import SentenceTransformer
from PIL import Image
import numpy as np
import faiss
import torch
import io
import os

app = FastAPI(title="Image Search PoC")

# ====== Config ======
IMAGE_DIR = "images"
INDEX_FILE = "index.faiss"
EMBEDDING_DIM = 512
TOP_K = 2

os.makedirs(IMAGE_DIR, exist_ok=True)

# ====== Load Model ======
model = SentenceTransformer("clip-ViT-B-32")

# ====== Load or Initialize Index ======
if os.path.exists(INDEX_FILE):
    index = faiss.read_index(INDEX_FILE)
    with open("image_paths.txt", "r") as f:
        image_paths = [line.strip() for line in f]
else:
    index = faiss.IndexFlatL2(EMBEDDING_DIM)
    image_paths = []


# ====== Helper: extract embedding of an image ======
def get_embedding(image_bytes: bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    emb = model.encode([image], convert_to_tensor=True, show_progress_bar=False)
    return emb.cpu().numpy()

# ====== Endpoint: Add image to index ======
@app.post("/add_image")
async def add_image(file: UploadFile = File(...)):
    img_bytes = await file.read()
    emb = get_embedding(img_bytes)

    # Save image locally
    save_path = os.path.join(IMAGE_DIR, file.filename)
    with open(save_path, "wb") as f:
        f.write(img_bytes)

    # Add to FAISS index
    index.add(emb)
    image_paths.append(save_path)

    # Save index + paths
    faiss.write_index(index, INDEX_FILE)
    with open("image_paths.txt", "w") as f:
        f.write("\n".join(image_paths))

    return {"message": f"Added {file.filename}", "total_images": len(image_paths)}


# ====== Endpoint: Search similar images ======
@app.post("/search_by_image")
async def search_image(file: UploadFile = File(...)):
    img_bytes = await file.read()
    query_emb = get_embedding(img_bytes)

    if len(image_paths) == 0:
        return JSONResponse({"error": "Index is empty. Add images first."}, status_code=400)

    D, I = index.search(query_emb, TOP_K)
    results = [image_paths[i] for i in I[0]]

    return {"results": results, "distances": D[0].tolist()}

# ====== Endpoint: Search by text ======
@app.post("/search_by_text")
async def search_text(query: str = Form(...)):
    """
    Search for images similar to the given text description.
    Example: "a red sports car" or "a cute cat playing".
    """
    if len(image_paths) == 0:
        return JSONResponse({"error": "Index is empty. Add images first."}, status_code=400)

    query_emb = model.encode([query], convert_to_tensor=True, show_progress_bar=False)
    query_emb = query_emb.cpu().numpy()

    D, I = index.search(query_emb, TOP_K)
    results = [image_paths[i] for i in I[0]]

    return {"query": query, "results": results, "distances": D[0].tolist()}

@app.get("/")
def home():
    return {"message": "Welcome to Image Search PoC. Use /add_image, /search_image and /search_text."}

