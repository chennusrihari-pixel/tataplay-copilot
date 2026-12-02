"""Part D: LLM & RAG Support Copilot using mock_llm.py."""
import glob
import json
import os
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import mock_llm
from features import load_table

HEADERS = {"Authorization": "Bearer mock-key", "Content-Type": "application/json"}
VALID_CATS = {"billing", "signal", "plan_change", "cancellation"}


def call_llm(messages, max_tokens=300, retries=3):
    """Call mock_llm.post with automatic retry on 429 rate limits."""
    payload = {"model": "mock-gpt", "messages": messages, "temperature": 0.0, "max_tokens": max_tokens}
    for _ in range(retries):
        resp = mock_llm.post(mock_llm.URL, headers=HEADERS, json=payload)
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"]
        if resp.status_code != 429:
            raise RuntimeError(f"API error {resp.status_code}: {resp.text}")
    raise RuntimeError("Rate limit exceeded after retries")


# =====================================================================
# 1. Ticket Classification (Zero-shot vs Few-shot)
# =====================================================================
mock_llm.reset()
tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets["text"].str.strip() != "..."].copy()
examples = pd.read_csv("data/raw/few_shot_examples.csv")

zero_sys = "You are a TICKET CLASSIFIER. Reply with only the label: billing, signal, plan_change, or cancellation."
few_block = "\n".join(f"Ticket: {r.text}\nLabel: {r.label}" for _, r in examples.iterrows())
few_sys = f"{zero_sys}\n\nExamples:\n{few_block}"

sample = tickets.head(40).copy()
sample["pred_zero"] = [call_llm([{"role": "system", "content": zero_sys},
                                 {"role": "user", "content": t}]) for t in sample["text"]]
sample["pred_few"] = [call_llm([{"role": "system", "content": few_sys},
                                {"role": "user", "content": t}]) for t in sample["text"]]

print("=== 1. Ticket Classification (40 tickets) ===")
print(f"Zero-shot accuracy: {(sample['pred_zero'] == sample['true_category']).mean():.3f}")
print(f"Few-shot accuracy:  {(sample['pred_few'] == sample['true_category']).mean():.3f}")


# =====================================================================
# 2. Structured Ticket Extraction with Validation & Retry
# =====================================================================
ext_sys = (
    "You are a TICKET EXTRACTOR. Return valid JSON with keys: "
    "subscriber_id (string or null), category (billing|signal|plan_change|cancellation), "
    "urgency (int 1-5), wants_refund (bool)."
)


def extract_ticket(text):
    msgs = [{"role": "system", "content": ext_sys}, {"role": "user", "content": text}]
    for attempt in range(3):
        raw = call_llm(msgs)
        try:
            data = json.loads(raw)
            assert data.get("category") in VALID_CATS, f"Invalid category: {data.get('category')}"
            assert isinstance(data.get("urgency"), int) and 1 <= data["urgency"] <= 5, "Urgency must be 1-5"
            assert isinstance(data.get("wants_refund"), bool), "wants_refund must be bool"
            return data, attempt + 1
        except (json.JSONDecodeError, AssertionError) as err:
            msgs.append({"role": "assistant", "content": raw})
            msgs.append({"role": "user", "content": f"VALIDATION ERROR: {err}. Fix and return valid JSON only."})
    return None, 3


extracted = []
for _, row in tickets.head(25).iterrows():
    rec, tries = extract_ticket(row["text"])
    if rec:
        rec["ticket_id"] = row["ticket_id"]
        rec["attempts"] = tries
        extracted.append(rec)

ext_df = pd.DataFrame(extracted)
print(f"\n=== 2. Ticket Extraction ===\nExtracted {len(ext_df)}/25 valid records "
      f"(retries needed: {(ext_df['attempts'] > 1).sum()})")
print(ext_df[["ticket_id", "subscriber_id", "category", "urgency", "wants_refund", "attempts"]].head(5).to_string(index=False))


# =====================================================================
# 3. Policy RAG Assistant & Evaluation
# =====================================================================
docs, doc_names = [], []
for path in sorted(glob.glob("data/policies/*.txt")):
    doc_names.append(os.path.basename(path))
    with open(path) as f:
        docs.append(f"[{os.path.basename(path)}] " + f.read().strip())

vec = TfidfVectorizer(stop_words="english").fit(docs)
doc_mat = vec.transform(docs)


def retrieve_policies(query, k=2):
    sims = cosine_similarity(vec.transform([query]), doc_mat).ravel()
    top_idx = np.argsort(sims)[::-1][:k]
    return "\n\n".join(docs[i] for i in top_idx)


rag_sys = (
    "You are a POLICY ASSISTANT. Answer the question using ONLY the provided context. "
    "If the context does not contain the answer, say you don't have enough information."
)
eval_df = pd.read_csv("data/raw/policy_eval.csv").fillna("")

hits = 0
for _, row in eval_df.iterrows():
    ctx = retrieve_policies(row["question"], k=2)
    ans = call_llm([
        {"role": "system", "content": rag_sys},
        {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION:\n{row['question']}"}
    ])
    if row["expected_fact"]:
        ok = row["expected_fact"].lower() in ans.lower()
    else:
        ok = "don't have enough information" in ans.lower()
    hits += int(ok)

print(f"\n=== 3. Policy RAG Evaluation ===\nPassed: {hits}/{len(eval_df)} ({hits/len(eval_df):.1%})")


# =====================================================================
# 4. Retention Briefs for Top At-Risk Subscribers
# =====================================================================
prio = pd.read_csv("outputs/retention_priority.csv")
full_df = load_table()
merged = prio.merge(full_df[["subscriber_id", "tenure_months", "n_failed_6m"]], on="subscriber_id", how="left")

ret_policy = [d for n, d in zip(doc_names, docs) if "retention_offers" in n][0]
brief_sys = "You are a RETENTION BRIEF generator. Return JSON with subscriber_id, risk_band, recommended_action, policy_source."

briefs = []
for _, r in merged.head(5).iterrows():
    band = "High" if r["churn_probability"] >= 0.5 else "Medium"
    prompt = (
        f"subscriber_id: {r['subscriber_id']}\n"
        f"risk_band: {band}\n"
        f"tenure_months: {int(r['tenure_months'])}\n"
        f"failed_recharges_6m: {int(r['n_failed_6m'])}\n\n"
        f"POLICY CONTEXT:\n{ret_policy}"
    )
    out = call_llm([{"role": "system", "content": brief_sys}, {"role": "user", "content": prompt}])
    briefs.append(json.loads(out))

brief_df = pd.DataFrame(briefs)
brief_df.to_csv("outputs/retention_briefs.csv", index=False)
print("\n=== 4. Top 5 Retention Briefs ===")
print(brief_df.to_string(index=False))