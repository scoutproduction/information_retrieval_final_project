import os
import csv
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- PARAMETERS YOU CAN CHANGE ----------
HTML_DIR = "data/html"
QUERIES_CSV = "data/queries.csv"         # put your queries.csv here
RESULTS_CSV = "data/output/results.csv"
TOP_K = 10                               # top-K results per query
# ------------------------------------------------


def load_documents(html_dir):
    doc_ids = []
    texts = []

    for filename in sorted(os.listdir(html_dir)):
        if not filename.lower().endswith(".html"):
            continue

        filepath = os.path.join(html_dir, filename)
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            html = f.read()

        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator=" ", strip=True)

        document_id = os.path.splitext(filename)[0]  # filename without .html

        doc_ids.append(document_id)
        texts.append(text)

    return doc_ids, texts


def build_tfidf(doc_texts):
    vectorizer = TfidfVectorizer(stop_words="english")
    doc_matrix = vectorizer.fit_transform(doc_texts)
    return vectorizer, doc_matrix


def read_queries(csv_path):
    queries = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            queries.append({
                "query_id": row["query_id"],
                "query_text": row["query_text"]
            })
    return queries


def write_results(results, csv_path):
    """
    results: list of dicts like
      {"query_id": ..., "rank": 1, "document_id": ...}
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["query_id", "rank", "document_id"])
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def main():
    print(f"Loading documents from {HTML_DIR} ...")
    doc_ids, doc_texts = load_documents(HTML_DIR)
    if not doc_ids:
        print("No documents found in HTML_DIR. Exiting.")
        return
    print(f"Loaded {len(doc_ids)} documents.")

    print("Building TF-IDF model for documents ...")
    vectorizer, doc_matrix = build_tfidf(doc_texts)

    print(f"Reading queries from {QUERIES_CSV} ...")
    queries = read_queries(QUERIES_CSV)
    print(f"Loaded {len(queries)} queries.")

    all_results = []

    for q in queries:
        qid = q["query_id"]
        qtext = q["query_text"]

        # Transform query into TF-IDF space
        q_vec = vectorizer.transform([qtext])

        # Cosine similarity between query and all docs
        sims = cosine_similarity(q_vec, doc_matrix)[0]  # 1 x n_docs -> array

        # Indices of docs sorted by similarity (high to low)
        ranked_indices = sims.argsort()[::-1][:TOP_K]

        rank = 1
        for idx in ranked_indices:
            doc_id = doc_ids[idx]
            all_results.append({
                "query_id": qid,
                "rank": rank,
                "document_id": doc_id
            })
            rank += 1

    print(f"Writing ranked results to {RESULTS_CSV} ...")
    write_results(all_results, RESULTS_CSV)
    print("Done.")


if __name__ == "__main__":
    main()
