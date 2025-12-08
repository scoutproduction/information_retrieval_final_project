import os
import json
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# ---------- PARAMETERS YOU CAN CHANGE ----------
HTML_DIR = "data/html"              # where your HTML pages live
OUTPUT_INDEX_JSON = "data/output/index.json"
TOP_TERMS_PER_DOC = 15              # how many top-weighted terms to store per doc
# ------------------------------------------------


def load_documents(html_dir):
    """
    Load all .html files from html_dir.
    Returns:
      doc_ids: list of document_id strings
      texts:   list of plain-text strings
      files:   list of filenames (for debugging/report)
    """
    doc_ids = []
    texts = []
    files = []

    for filename in sorted(os.listdir(html_dir)):
        if not filename.lower().endswith(".html"):
            continue

        filepath = os.path.join(html_dir, filename)
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            html = f.read()

        soup = BeautifulSoup(html, "html.parser")

        # Simple text extraction
        # You can make this smarter (drop nav, etc.) if you want.
        text = soup.get_text(separator=" ", strip=True)

        document_id = os.path.splitext(filename)[0]  # filename without .html

        doc_ids.append(document_id)
        texts.append(text)
        files.append(filename)

    return doc_ids, texts, files


def build_tfidf_index(texts):
    """
    Fit a TF-IDF vectorizer on the given texts.
    Returns:
      vectorizer: the fitted TfidfVectorizer
      tfidf_matrix: sparse matrix (n_docs x n_terms)
    """
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)
    return vectorizer, tfidf_matrix


def compute_top_terms_per_doc(doc_ids, vectorizer, tfidf_matrix, top_k=TOP_TERMS_PER_DOC):
    """
    For each document, find its top_k TF-IDF terms.
    Returns a list of dicts: [{"document_id": ..., "top_terms": [...]}, ...]
    """
    feature_names = np.array(vectorizer.get_feature_names_out())
    n_docs = tfidf_matrix.shape[0]

    docs_info = []

    for doc_idx in range(n_docs):
        row = tfidf_matrix.getrow(doc_idx).toarray().ravel()
        if np.all(row == 0):
            # no terms, skip or store empty
            docs_info.append({
                "document_id": doc_ids[doc_idx],
                "top_terms": []
            })
            continue

        # Indices of terms sorted by weight (highest first)
        sorted_indices = row.argsort()[::-1][:top_k]
        top_terms = []
        for idx in sorted_indices:
            weight = float(row[idx])
            if weight <= 0:
                continue
            term = feature_names[idx]
            top_terms.append({
                "term": term,
                "weight": weight
            })

        docs_info.append({
            "document_id": doc_ids[doc_idx],
            "top_terms": top_terms
        })

    return docs_info


def main():
    os.makedirs(os.path.dirname(OUTPUT_INDEX_JSON), exist_ok=True)

    print(f"Loading documents from {HTML_DIR} ...")
    doc_ids, texts, files = load_documents(HTML_DIR)
    print(f"Loaded {len(doc_ids)} documents.")

    print("Building TF-IDF index ...")
    vectorizer, tfidf_matrix = build_tfidf_index(texts)
    vocab_size = len(vectorizer.get_feature_names_out())

    print("Computing top terms per document ...")
    docs_info = compute_top_terms_per_doc(doc_ids, vectorizer, tfidf_matrix)

    index_data = {
        "doc_count": len(doc_ids),
        "vocabulary_size": vocab_size,
        "documents": docs_info
    }

    print(f"Writing index to {OUTPUT_INDEX_JSON} ...")
    with open(OUTPUT_INDEX_JSON, "w", encoding="utf-8") as f:
        json.dump(index_data, f, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
