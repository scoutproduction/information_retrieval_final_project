import os
import csv
import io

from flask import Flask, request, jsonify, Response
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- CONFIG ----------------

HTML_DIR = "data/html"
DEFAULT_TOP_K = 10

# ----------------------------------------


def load_documents(html_dir):
    """Load and clean all HTML documents."""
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

        document_id = os.path.splitext(filename)[0]
        doc_ids.append(document_id)
        texts.append(text)

    return doc_ids, texts


def build_tfidf(doc_texts):
    """Build TF-IDF vectorizer and document matrix."""
    vectorizer = TfidfVectorizer(stop_words="english")
    doc_matrix = vectorizer.fit_transform(doc_texts)
    return vectorizer, doc_matrix


# ---------- Initialize IR model at startup ----------

if not os.path.exists(HTML_DIR):
    raise RuntimeError(f"HTML_DIR does not exist: {HTML_DIR}")

DOC_IDS, DOC_TEXTS = load_documents(HTML_DIR)
if not DOC_IDS:
    raise RuntimeError(f"No HTML documents found in {HTML_DIR}")

VECTORIZER, DOC_MATRIX = build_tfidf(DOC_TEXTS)

# ---------- Flask app ----------

app = Flask(__name__)


@app.get("/health")
def health():
    """Simple health/status endpoint."""
    return jsonify(
        {
            "status": "ok",
            "doc_count": len(DOC_IDS),
            "vocabulary_size": len(VECTORIZER.get_feature_names_out()),
        }
    )


def validate_query_and_k(payload):
    """Common validation for /search JSON body."""
    if not isinstance(payload, dict):
        return "Request body must be JSON object", None, None

    query = payload.get("query", "")
    if not isinstance(query, str) or not query.strip():
        return "Field 'query' must be a non-empty string", None, None

    k = payload.get("k", DEFAULT_TOP_K)
    try:
        k = int(k)
    except (TypeError, ValueError):
        return "Field 'k' must be an integer", None, None

    if k <= 0:
        return "Field 'k' must be positive", None, None

    if k > len(DOC_IDS):
        k = len(DOC_IDS)  # cap at corpus size

    return None, query.strip(), k


@app.post("/search")
def search():
    """
    Single free-text query.
    JSON body:
      { "query": "information retrieval", "k": 10 }
    Returns JSON with ranked results.
    """
    try:
        payload = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "Invalid JSON body"}), 400

    error_msg, query, k = validate_query_and_k(payload)
    if error_msg:
        return jsonify({"error": error_msg}), 400

    # Compute cosine similarity
    q_vec = VECTORIZER.transform([query])
    sims = cosine_similarity(q_vec, DOC_MATRIX)[0]
    ranked_indices = sims.argsort()[::-1][:k]

    results = []
    for rank, idx in enumerate(ranked_indices, start=1):
        results.append(
            {
                "rank": rank,
                "document_id": DOC_IDS[idx],
                "score": float(sims[idx]),
            }
        )

    return jsonify({"query": query, "top_k": k, "results": results})


@app.post("/search_csv")
def search_csv():
    """
    Batch processor for queries in CSV format.
    Expects a multipart/form-data upload with a 'file' field containing
    a CSV with columns: query_id,query_text

    Returns a CSV of:
      query_id,rank,document_id,score
    """
    if "file" not in request.files:
        return jsonify({"error": "No file part named 'file' in request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    # Parse optional k from query parameter (?k=10)
    k_param = request.args.get("k", DEFAULT_TOP_K)
    try:
        k = int(k_param)
    except ValueError:
        return jsonify({"error": "Parameter 'k' must be an integer"}), 400

    if k <= 0:
        return jsonify({"error": "Parameter 'k' must be positive"}), 400
    if k > len(DOC_IDS):
        k = len(DOC_IDS)

    # Read CSV into memory
    try:
        stream = io.StringIO(file.stream.read().decode("utf-8"))
        reader = csv.DictReader(stream)
    except Exception as e:
        return jsonify({"error": f"Failed to read CSV: {e}"}), 400

    if "query_id" not in reader.fieldnames or "query_text" not in reader.fieldnames:
        return jsonify(
            {
                "error": "CSV must contain 'query_id' and 'query_text' columns",
                "fieldnames": reader.fieldnames,
            }
        ), 400

    output_stream = io.StringIO()
    writer = csv.writer(output_stream)
    writer.writerow(["query_id", "rank", "document_id", "score"])

    for row in reader:
        qid = row.get("query_id", "").strip()
        qtext = row.get("query_text", "").strip()

        if not qid or not qtext:
            # skip invalid/blank rows
            continue

        q_vec = VECTORIZER.transform([qtext])
        sims = cosine_similarity(q_vec, DOC_MATRIX)[0]
        ranked_indices = sims.argsort()[::-1][:k]

        for rank, idx in enumerate(ranked_indices, start=1):
            writer.writerow(
                [qid, rank, DOC_IDS[idx], f"{float(sims[idx]):.6f}"]
            )

    csv_data = output_stream.getvalue()
    output_stream.close()

    # Optionally also write to disk for your artifacts
    os.makedirs("data/output", exist_ok=True)
    flask_results_path = os.path.join("data", "output", "results_flask.csv")
    with open(flask_results_path, "w", encoding="utf-8", newline="") as f:
        f.write(csv_data)

    # Return CSV as HTTP response
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=results_flask.csv"},
    )


if __name__ == "__main__":
    # For local testing; in production you'd use a WSGI server.
    app.run(host="127.0.0.1", port=5000, debug=True)
