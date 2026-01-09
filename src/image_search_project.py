# pip install ollama numpy pandas
# ollama pull llava
# ollama pull embeddinggemma

# =========================
# IMPORTS
# =========================
import json
import numpy as np
import pandas as pd
from pathlib import Path
import ollama
from IPython.display import display, Image
from PIL import Image as PILImage
import streamlit as st
import sys

# =========================
# G1: Describe image
# =========================
def describe_image(image_path: str | Path, prompt: str) -> str:
    """Generates a textual description of an image using a vision model."""
    image_path = Path(image_path)
    response = ollama.generate(
        model="ministral-3:3b",
        prompt=prompt,
        images=[str(image_path)]
    )
    return response["response"].strip()

# =========================
# G2: Compute embedding
# =========================
def compute_embedding(text: str) -> np.ndarray:
    """Computes embedding of a text string using embeddinggemma model."""
    result = ollama.embeddings(
        model="embeddinggemma",
        prompt=text
    )
    embedding = np.array(result["embedding"], dtype=np.float32)
    return embedding

# =========================
# G3: Model DataFrame
# =========================
def create_empty_model() -> pd.DataFrame:
    """Creates an empty model DataFrame."""
    return pd.DataFrame(columns=["filename", "description", "embedding"])

def add_to_model(
    model: pd.DataFrame,
    filename: str,
    description: str,
    embedding: np.ndarray
) -> pd.DataFrame:
    """Adds a new entry to the model DataFrame."""
    new_row = {"filename": filename, "description": description, "embedding": embedding}
    return pd.concat([model, pd.DataFrame([new_row])], ignore_index=True)

# =========================
# G4: Cosine similarity search
# =========================
def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def find_most_similar(model: pd.DataFrame, query_embedding: np.ndarray) -> tuple[str, str]:
    best_score = -1.0
    best_row = None
    for _, row in model.iterrows():
        score = cosine_similarity(query_embedding, row["embedding"])
        if score > best_score:
            best_score = score
            best_row = row
    return best_row["filename"], best_row["description"]

# =========================
# G5: Save / Load CSV
# =========================
def save_model_to_csv(model: pd.DataFrame, path: str):
    model_copy = model.copy()
    model_copy["embedding"] = model_copy["embedding"].apply(lambda x: json.dumps(x.tolist()))
    model_copy.to_csv(path, index=False)

def load_model_from_csv(path: str) -> pd.DataFrame:
    model = pd.read_csv(path)
    model["embedding"] = model["embedding"].apply(lambda x: np.array(json.loads(x), dtype=np.float32))
    return model

# =========================
# G9: Batch pipeline
# =========================
def batch_update_model(image_list_file: str, model_file: str):
    with open(image_list_file, "r") as f:
        image_paths = [line.strip() for line in f if line.strip()]
    
    if Path(model_file).exists():
        model = load_model_from_csv(model_file)
        print(f"Loaded existing model with {len(model)} entries.")
    else:
        model = create_empty_model()
        print("Created new empty model.")
    
    for img_path in image_paths:
        img_path_obj = Path(img_path)
        if not img_path_obj.exists():
            print(f"Warning: {img_path} does not exist, skipping.")
            continue
        print(f"Processing {img_path}...")
        desc = describe_image(img_path_obj, "Describe the animal in this image in one sentence.")
        emb = compute_embedding(desc)
        model = add_to_model(model, str(img_path_obj), desc, emb)
    
    save_model_to_csv(model, model_file)
    print(f"Model updated and saved to {model_file} with {len(model)} entries.")

# =========================
# G10: Streamlit frontend
# =========================
def run_frontend(model_file="model.csv"):
    model = load_model_from_csv(model_file)
    
    st.title("Image Search by Text Query")
    st.write("Enter a description of the animal to find the most similar image.")

    query = st.text_input("Query:")
    if query:
        query_emb = compute_embedding(query)
        filename, description = find_most_similar(model, query_emb)
        st.write("**Most similar image:**", filename)
        st.write("**Description:**", description)
        
        if Path(filename).exists():
            img = PILImage.open(filename)
            st.image(img, caption=description)
        else:
            st.write("Image file not found.")

# =========================
# G6-G8: Example usage in Jupyter
# =========================
def example_run():
    # choose 3 images for the model
    image_folder = Path("../data/raw/frames/frames/")
    image_files = list(image_folder.glob("*.jpg"))[:3]

    model = create_empty_model()

    for img_path in image_files:
        print(f"Processing {img_path.name}...")
        desc = describe_image(img_path, "Describe the animal in this image in one sentence.")
        emb = compute_embedding(desc)
        model = add_to_model(model, str(img_path), desc, emb)

    # Save Model
    save_model_to_csv(model, "model.csv")
    print("Model saved with 3 images.")

    # Test Query Search
    query = "Show me a bear"
    query_emb = compute_embedding(query)
    filename, description = find_most_similar(model, query_emb)
    print("Most similar image:", filename)
    print("Description:", description)
    
    # show image in Jupyter
    display(Image(filename))

# =========================
# MAIN: CLI
# =========================
if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("Run example in Jupyter or start Streamlit frontend using 'streamlit run <this_file>.py'")
    elif sys.argv[1] == "batch":
        # Usage: python image_search_project.py batch image_list.txt model.csv
        batch_update_model(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "frontend":
        run_frontend(sys.argv[2] if len(sys.argv) > 2 else "model.csv")
