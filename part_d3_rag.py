"""Part D task 4: retrieval evaluation, calibration, grounded vs ungrounded answers, chunk size."""
import os
import re

import numpy as np
import pandas as pd

import mock_llm
import rag
from llm_client import reset_stats

os.makedirs("outputs", exist_ok=True)
ev = pd.read_csv("data/raw/policy_eval.csv").fillna("")
ans_mask = ev["expected_file"] != ""


def squash(s):
    """Collapse stray line breaks so facts can be matched."""
    return " ".join(str(s).split()).lower()


files = rag.load_policies()
counts = {f: len(rag.chunk_text(t, 400, 60)) for f, t in files.items()}
print("(a) chunks per file:", counts, "| total:", sum(counts.values()))

n_chunks = rag.build_collection(400, 60)
print("(b) collection built with", n_chunks, "chunks | embedder:", rag.EMBEDDER_USED["name"])

top = [rag.retrieve(q, k=3) for q in ev["question"]]
ev["top1_source"] = [r[0]["source"] for r in top]
ev["top1_similarity"] = [round(r[0]["similarity"], 4) for r in top]
ev["hit_at_3"] = [e in [c["source"] for c in r] if e else None for e, r in zip(ev["expected_file"], top)]

a = ev[ans_mask]; u = ev[~ans_mask]
print("\n(c) answerable: top-3 file hits", int(a["hit_at_3"].sum()), "of", len(a),
      "| top-1 file correct", int((a["top1_source"] == a["expected_file"]).sum()), "of", len(a))
print("    answerable top-1 similarity: min %.3f max %.3f mean %.3f" % (
    a["top1_similarity"].min(), a["top1_similarity"].max(), a["top1_similarity"].mean()))
print("    unanswerable top-1 similarities:", list(u["top1_similarity"].round(3)))
print("    closest unanswerable:", u.loc[u["top1_similarity"].idxmax(), "question"])


def keyword_pick(question):
    """Keyword baseline: file sharing most non-stop words with the question; ties to alphabetical first."""
    qw = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best, best_n = None, -1
    for fname in sorted(files):
        n = len(qw & (set(re.findall(r"[a-z]+", files[fname].lower())) - mock_llm.STOP))
        if n > best_n:
            best, best_n = fname, n
    return best


kw_ok = sum(keyword_pick(q) == e for q, e in zip(a["question"], a["expected_file"]))
print("    keyword baseline top-1 correct:", kw_ok, "of", len(a))

lo, hi = a["top1_similarity"].min(), u["top1_similarity"].max()
threshold = round((lo + hi) / 2, 3)
rag.set_threshold(threshold)
print(f"\n(d) lowest answerable {lo:.3f}, highest unanswerable {hi:.3f}, window {lo-hi:.3f}, threshold {threshold}")
if lo <= hi:
    print("    WARNING: ranges overlap on this embedding build - a borderline question will flip.")

mock_llm.reset(); reset_stats()
grounded, ungrounded = [], []
for q in ev["question"]:
    grounded.append(rag.answer(q)["answer"])
for q in ev["question"]:
    ungrounded.append(rag.answer_ungrounded(q))
ev["grounded_answer"] = [" ".join(g.split()) for g in grounded]
ev["ungrounded_answer"] = ungrounded

ok_fact = [squash(e) in squash(g) for e, g in zip(ev["expected_fact"], grounded)]
print("    grounded answers containing expected fact:", sum(o for o, m in zip(ok_fact, ans_mask) if m), "of", int(ans_mask.sum()))
print("    unanswerable given the exact fallback sentence:",
      sum(g == rag.FALLBACK for g, m in zip(grounded, ans_mask) if not m), "of", int((~ans_mask).sum()))
print("    distinct ungrounded answers:", len(set(ungrounded)))
ev[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3",
    "grounded_answer", "ungrounded_answer"]].to_csv("outputs/rag_eval.csv", index=False)

n2 = rag.build_collection(200, 30)
rag.set_threshold(threshold)
in_top3 = grounded_ok = 0
mock_llm.reset(); reset_stats()
for r in a.itertuples():
    chunks = rag.retrieve(r.question, k=3)
    in_top3 += squash(r.expected_fact) in squash(" ".join(c["text"] for c in chunks))
    grounded_ok += squash(r.expected_fact) in squash(rag.answer(r.question)["answer"])
print(f"\n(e) size=200/overlap=30: {n2} chunks | fact in top-3 chunks: {in_top3} of 12 | grounded answers with fact: {grounded_ok} of 12")