# ingest.py — Build TF-IDF search index using only pandas
# Run ONCE before starting the app:  python ingest.py
#
# No numpy, no vector DB, no embedding API.
# Uses pandas + pure Python TF-IDF for semantic-style search.

import json
import math
import pickle
import re
from collections import Counter
from pathlib import Path

import pandas as pd

CATALOG_PATH = "catalog.jsonl"
INDEX_PATH   = "search_index.pkl"


# ─────────────────────────────────────────────────────────────
#  TEXT HELPERS
# ─────────────────────────────────────────────────────────────
def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split into tokens."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 1]


def build_document(row: pd.Series) -> str:
    """Combine all product fields into one searchable text blob."""
    tags = " ".join(row.get("tags", []))
    return (
        f"{row['name']} {row['name']} "        # weight name 2x
        f"{row['brand']} "
        f"{row['category']} {row['category']} " # weight category 2x
        f"{row['description']} "
        f"{tags} {tags}"                        # weight tags 2x
    )


# ─────────────────────────────────────────────────────────────
#  TF-IDF  (pure Python / pandas — no sklearn)
# ─────────────────────────────────────────────────────────────
def compute_tf(tokens: list[str]) -> dict[str, float]:
    """Term frequency: count / total tokens."""
    if not tokens:
        return {}
    counts = Counter(tokens)
    total  = len(tokens)
    return {term: count / total for term, count in counts.items()}


def compute_idf(df: pd.DataFrame) -> pd.Series:
    """
    Inverse document frequency for every term in the corpus.
    idf(t) = log( N / df(t) ) + 1    (smooth variant)
    Returns a pandas Series: term → idf_score
    """
    N           = len(df)
    term_doc_counts: dict[str, int] = Counter()

    for tokens in df["tokens"]:
        for term in set(tokens):          # unique per doc
            term_doc_counts[term] += 1

    idf_series = pd.Series(
        {term: math.log(N / count) + 1 for term, count in term_doc_counts.items()},
        name="idf",
    )
    return idf_series


def build_tfidf_matrix(df: pd.DataFrame, idf: pd.Series) -> pd.DataFrame:
    """
    Returns a DataFrame where:
      rows    = products (index matches df.index)
      columns = vocabulary terms
      values  = TF-IDF score
    """
    vocab    = idf.index.tolist()
    rows     = []

    for _, row in df.iterrows():
        tf     = row["tf"]
        scores = {term: tf.get(term, 0.0) * idf.get(term, 0.0) for term in vocab}
        rows.append(scores)

    matrix = pd.DataFrame(rows, index=df.index)
    return matrix


# ─────────────────────────────────────────────────────────────
#  COSINE SIMILARITY  (pandas only)
# ─────────────────────────────────────────────────────────────
def cosine_similarity_query(query_vec: pd.Series, matrix: pd.DataFrame) -> pd.Series:
    """
    Compute cosine similarity between query_vec and every row in matrix.
    sim(q, d) = (q · d) / (||q|| * ||d||)
    Returns a Series: product_index → score
    """
    # Dot product: sum(q_i * d_i) for each document
    dot_products = matrix.mul(query_vec, axis=1).sum(axis=1)

    # Magnitudes
    q_mag = math.sqrt((query_vec ** 2).sum()) or 1e-10
    d_mags = matrix.pow(2).sum(axis=1).pow(0.5).replace(0, 1e-10)

    return dot_products / (q_mag * d_mags)


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 52)
    print("  Wally — Pandas TF-IDF Index Builder")
    print("=" * 52)

    # 1. Load JSONL → DataFrame
    print(f"\n📂 Loading {CATALOG_PATH}...")
    records = []
    with open(CATALOG_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    df = pd.DataFrame(records)
    df = df.set_index("id")
    print(f"   ✓ {len(df)} products loaded")
    print(f"   ✓ Columns: {df.columns.tolist()}")

    # 2. Build document text per product
    print("\n📝 Building document corpus...")
    df["document"] = df.apply(build_document, axis=1)
    df["tokens"]   = df["document"].apply(tokenize)

    token_counts = df["tokens"].apply(len)
    print(f"   ✓ Avg tokens per product: {token_counts.mean():.0f}")
    print(f"   ✓ Total vocabulary size:  {len(set(t for toks in df['tokens'] for t in toks))}")

    # 3. TF per document
    print("\n🔢 Computing TF scores...")
    df["tf"] = df["tokens"].apply(compute_tf)

    # 4. IDF across corpus
    print("🔢 Computing IDF scores...")
    idf = compute_idf(df)
    print(f"   ✓ {len(idf)} unique terms in vocabulary")

    # Top-10 informative terms (highest idf = rarest)
    top_rare = idf.nlargest(10)
    print(f"   ✓ Rarest terms: {', '.join(top_rare.index.tolist())}")

    # 5. TF-IDF matrix
    print("\n📊 Building TF-IDF matrix...")
    matrix = build_tfidf_matrix(df, idf)
    print(f"   ✓ Matrix shape: {matrix.shape}  ({matrix.shape[0]} products × {matrix.shape[1]} terms)")

    # 6. Quick sanity-check search
    print("\n🔍 Sanity check: searching 'allergy nasal spray'...")
    test_tokens = tokenize("allergy nasal spray")
    test_tf     = compute_tf(test_tokens)
    query_vec   = pd.Series(
        {term: test_tf.get(term, 0.0) * idf.get(term, 0.0) for term in matrix.columns}
    )
    scores   = cosine_similarity_query(query_vec, matrix)
    top5_idx = scores.nlargest(5).index.tolist()
    for idx in top5_idx:
        p = df.loc[idx]
        print(f"   • [{idx}] {p['name']} (${p['price']:.2f})  score={scores[idx]:.4f}")

    # 7. Save index
    print(f"\n💾 Saving index to {INDEX_PATH}...")
    index = {
        "df":     df[["name","brand","category","price","description","tags","in_stock"]],
        "idf":    idf,
        "matrix": matrix,
    }
    Path(INDEX_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(INDEX_PATH, "wb") as f:
        pickle.dump(index, f)

    size_kb = Path(INDEX_PATH).stat().st_size / 1024
    print(f"   ✓ Saved  ({size_kb:.0f} KB)")
    print("\n✅  Done!  Now run:  streamlit run app.py")
    print("=" * 52)


if __name__ == "__main__":
    main()
