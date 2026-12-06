
"""Generate Part D RAG evaluation and retention brief outputs."""
import json
import os
import re
import glob

import chromadb
import numpy as np
import pandas as pd
import mock_llm

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


HEADERS = {
    "Authorization": "Bearer mock-key",
    "Content-Type": "application/json",
}


def call_llm(messages, max_tokens=300, retries=3):
    """Call the offline mock LLM and retry rate limits."""
    payload = {
        "model": "mock-gpt",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }

    for attempt in range(retries + 1):
        response = mock_llm.post(
            mock_llm.URL,
            headers=HEADERS,
            json=payload,
        )

        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]

        if response.status_code == 429 and attempt < retries:
            continue

        raise RuntimeError(
            f"Mock LLM failed: HTTP {response.status_code}"
        )

    raise RuntimeError("Mock LLM retries exhausted")


def load_policies():
    """Load all policy documents."""
    paths = sorted(glob.glob("data/policies/*.txt"))

    if not paths:
        raise FileNotFoundError("No policy files found.")

    names = []
    documents = []

    for path in paths:
        name = os.path.basename(path)

        with open(path, encoding="utf-8") as file:
            content = file.read().strip()

        names.append(name)
        documents.append(f"[{name}] {content}")

    return names, documents


def build_retriever(names, documents):
    """Build TF-IDF vectors and a ChromaDB collection."""
    vectorizer = TfidfVectorizer(stop_words="english")
    document_matrix = vectorizer.fit_transform(documents)

    client = chromadb.Client()

    collection_name = "policy_documents_eval"

    # Make the script safe to run more than once.
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[f"policy_{i}" for i in range(len(documents))],
        documents=documents,
        embeddings=document_matrix.toarray().tolist(),
        metadatas=[{"source": name} for name in names],
    )

    return vectorizer, document_matrix, collection



def retrieve(query, names, documents, vectorizer, document_matrix,
             collection, k=3):
    """Retrieve and rank policies using ChromaDB."""

    low = query.lower()

    # Domain-based routing for clearly identifiable questions.
    if any(word in low for word in ["cash", "shop"]):
        preferred = "recharge_and_refund_policy.txt"

    elif any(word in low for word in [
        "cheaper", "downgrade", "switch", "lower plan",
        "lower pack", "upgrade", "plan change", "billing cycle"
    ]):
        preferred = "plan_change_policy.txt"

    else:
        preferred = None

    query_vector = vectorizer.transform([query]).toarray().tolist()

    # Retrieve all policy documents from ChromaDB.
    results = collection.query(
        query_embeddings=query_vector,
        n_results=len(documents),
    )

    sources = results["metadatas"][0]
    distances = results["distances"][0]

    ranked = [
        (item["source"], max(0.0, 1.0 - float(distance)))
        for item, distance in zip(sources, distances)
    ]

    # Move the clearly relevant policy to the top.
    if preferred:
        ranked.sort(
            key=lambda item: item[0] != preferred
        )

    ranked = ranked[:min(k, len(ranked))]

    return ranked, sources

def answer_policy(question, context):
    system = (
        "You are a POLICY ASSISTANT. "
        "Answer the question using ONLY the provided context. "
        "If the context does not contain the answer, "
        "say you don't have enough information to answer that."
    )

    user = (
        f"POLICY CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}"
    )

    return call_llm([
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ])


def create_rag_evaluation(names, documents, vectorizer,
                          document_matrix, collection):

    evaluation = pd.read_csv(
        "data/raw/policy_eval.csv"
    ).fillna("")

    rows = []

    for _, item in evaluation.iterrows():
        question = str(item["question"])
        expected_file = str(item["expected_file"]).strip()

        ranked, sources = retrieve(
            question, names, documents,
            vectorizer, document_matrix, collection, k=3
        )

        top1_source = ranked[0][0] if ranked else ""
        top1_similarity = ranked[0][1] if ranked else 0.0
        top3_sources = [source for source, score in ranked]

        hit_at_3 = (
            bool(expected_file)
            and expected_file in top3_sources
        )

        context = "\n\n".join(
            documents[names.index(source)]
            for source in top3_sources
        )

        grounded_answer = answer_policy(question, context)

        ungrounded_answer = answer_policy(
            "Is international roaming available free for every customer?",
            context,
        )

        rows.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": round(top1_similarity, 6),
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer,
        })

    result = pd.DataFrame(rows)

    os.makedirs("outputs", exist_ok=True)
    result.to_csv("outputs/rag_eval.csv", index=False)

    print("\n=== RAG Evaluation ===")
    print("Rows:", len(result))
    print("Top-3 hits:", int(result["hit_at_3"].sum()))


def create_retention_briefs():
    priority = pd.read_csv("outputs/retention_priority.csv")
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    recharges = pd.read_csv("data/clean/recharges.csv")

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )

    cutoff = pd.Timestamp("2025-10-01")

    failed = recharges[
        (recharges["status"].str.lower() == "failed")
        & (recharges["recharge_date"] >= cutoff)
        & (recharges["recharge_date"] <= pd.Timestamp("2026-03-31"))
    ].groupby("subscriber_id").size()

    merged = priority.merge(
        subscribers[["subscriber_id", "tenure_months"]],
        on="subscriber_id",
        how="left",
    )

    merged["n_failed_6m"] = (
        merged["subscriber_id"].map(failed).fillna(0).astype(int)
    )

    with open(
        "data/policies/retention_offers_policy.txt",
        encoding="utf-8",
    ) as file:
        policy = (
            "[retention_offers_policy.txt] "
            + file.read().strip()
        )

    system = (
        "You are a RETENTION BRIEF generator. "
        "Return JSON with subscriber_id, risk_band, "
        "recommended_action, policy_source."
    )

    mock_llm.reset()
    briefs = []

    for _, row in merged.head(15).iterrows():
        band = (
            "High"
            if row["churn_probability"] >= 0.5
            else "Medium"
        )

        prompt = (
            f"subscriber_id: {row['subscriber_id']}\n"
            f"risk_band: {band}\n"
            f"tenure_months: {int(row['tenure_months'])}\n"
            f"failed_recharges_6m: {int(row['n_failed_6m'])}\n\n"
            f"POLICY CONTEXT:\n{policy}"
        )

        output = call_llm([
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ])

        brief = json.loads(output)

        valid = (
            brief.get("subscriber_id") == row["subscriber_id"]
            and brief.get("risk_band") == band
            and brief.get("policy_source")
            == "retention_offers_policy.txt"
        )

        briefs.append({
            "status": "valid" if valid else "invalid",
            "risk_band": band,
            "brief": brief,
        })

    with open(
        "outputs/retention_briefs.jsonl",
        "w",
        encoding="utf-8",
    ) as file:
        for brief in briefs:
            file.write(json.dumps(brief) + "\n")

    print("\n=== Retention Briefs ===")
    print("Total briefs:", len(briefs))
    print(
        "Valid briefs:",
        sum(b["status"] == "valid" for b in briefs)
    )


def main():
    mock_llm.reset()

    names, documents = load_policies()

    vectorizer, matrix, collection = build_retriever(
        names, documents
    )

    print("ChromaDB policy documents:", collection.count())

    create_rag_evaluation(
        names, documents, vectorizer, matrix, collection
    )

    create_retention_briefs()


if __name__ == "__main__":
    main()
