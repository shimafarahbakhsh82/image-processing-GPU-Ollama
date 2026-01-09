#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import sys
import numpy as np
import base64
from pathlib import Path
from ollama import embeddings

# -----------------------------
# Paths and constants
# -----------------------------
CSV_PATH = "/users/farahbas/scratch/project_2017020/farahbas/scripts/model.csv"  # Path to your model CSV
HTML_OUT = "/users/farahbas/scratch/project_2017020/farahbas/scripts/results.html"  # Output HTML file

# -----------------------------
# Ollama embedding model
# -----------------------------
EMBED_MODEL = "embeddinggemma"  # Use the embedding model recommended by your professor

# -----------------------------
# Function to generate embeddings for a text query
# -----------------------------
def embed_text(text):
    """
    Generate vector embedding for input text using Ollama.
    Returns a numpy array.
    """
    response = embeddings(EMBED_MODEL, text)
    return np.array(response.embedding)

# -----------------------------
# Load CSV model file
# -----------------------------
def load_csv(csv_path):
    """
    Load CSV file containing image paths, descriptions, and embeddings.
    Converts embedding string to numpy array.
    """
    data = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert string representation of array to numpy array
            emb = np.fromstring(row["embedding"].strip("[]"), sep=",")
            data.append({
                "filename": row["filename"],
                "description": row["description"],
                "embedding": emb
            })
    return data

# -----------------------------
# Compute cosine similarity
# -----------------------------
def cosine_similarity(a, b):
    """
    Compute cosine similarity between two vectors.
    """
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# -----------------------------
# Search function
# -----------------------------
def search(query, csv_path, top_k=10):
    """
    Search for images most similar to the text query.
    Returns top_k results sorted by similarity score.
    """
    query_emb = embed_text(query)
    data = load_csv(csv_path)
    
    # Compute similarity for each item
    for item in data:
        item["score"] = cosine_similarity(query_emb, item["embedding"])
    
    # Sort descending by similarity score
    data.sort(key=lambda x: x["score"], reverse=True)
    return data[:top_k]

# -----------------------------
# Generate HTML output with embedded images (Base64)
# -----------------------------
def generate_html(results, html_path):
    """
    Generate an HTML file displaying top search results with images,
    scores, and descriptions. Images are embedded in Base64.
    """
    html = "<html><head><title>Search Results</title></head><body>"
    html += "<h1>Top Search Results</h1>"
    html += "<div style='display:flex; flex-wrap: wrap;'>"

    for res in results:
        # Convert image to Base64 string
        try:
            with open(res['filename'], "rb") as img_file:
                b64_string = base64.b64encode(img_file.read()).decode()
        except FileNotFoundError:
            b64_string = ""
        
        html += f"""
        <div style='margin:10px; border:1px solid #ccc; padding:5px; width:250px;'>
            {'<img src="data:image/jpeg;base64,' + b64_string + '" style="width:100%; height:auto;">' if b64_string else '<p>Image not found</p>'}
            <br>
            <b>Score:</b> {res['score']:.4f}<br>
            <b>Description:</b> {res['description']}
        </div>
        """

    html += "</div></body></html>"

    # Save HTML to file
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\nResults saved to {html_path}. Open it in a browser to view images.")

# -----------------------------
# Main execution
# -----------------------------
if __name__ == "__main__":
    # Check if query is provided
    if len(sys.argv) < 2:
        print("Usage: python3 SearchByName.py 'your query text here'")
        sys.exit(1)
    
    # Get query from command-line argument
    query = sys.argv[1]
    
    # Run search
    results = search(query, CSV_PATH)
    
    # Print results to terminal
    print("\nTop matches:\n")
    for res in results:
        print(res["filename"])
        print(f"Score: {res['score']:.4f}")
        print(f"Description: {res['description']}")
        print("-" * 60)
    
    # Generate HTML output for visual inspection
    generate_html(results, HTML_OUT)
