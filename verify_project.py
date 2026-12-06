"""Read-only self-check of the repository against the brief's checkpoints."""
import glob, json, os, re, subprocess
import pandas as pd

ok_n = bad_n = 0


def check(name, cond, detail=""):
    """Print PASS/FAIL for one check."""
    global ok_n, bad_n
    print(("PASS  " if cond else "FAIL  ") + name + (f"   [{detail}]" if detail else ""))
    ok_n += bool(cond)
    bad_n += (not cond)


def n_rows(path):
    """Row count of a CSV, or None if unreadable."""
    try:
        return len(pd.read_csv(path))
    except Exception:
        return None


def git(*args):
    """Run a git command and return stdout."""
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


need = ["generate_data.py", "mock_llm.py", "requirements.txt", ".gitignore", "README.md",
        "llm_client.py", "copilot.py", "features.py", "sql/queries.sql",
        "data/clean/subscribers.csv", "data/clean/recharges.csv", "data/clean/plans.csv", "data/tataplay.db",
        "outputs/churn_model.joblib", "outputs/test_scores.csv", "outputs/segments.csv",
        "outputs/retention_priority.csv", "outputs/ticket_classification.csv",
        "outputs/ticket_extractions.jsonl", "outputs/rag_eval.csv", "outputs/retention_briefs.jsonl"]
for p in need:
    check(f"exists {p}", os.path.exists(p))

check("branch is main", git("branch", "--show-current") == "main", git("branch", "--show-current"))
check("supplied files unmodified vs last commit",
      git("diff", "HEAD", "--", "generate_data.py", "mock_llm.py") == "")
tracked = git("ls-files").split("\n")
check("outputs are committed", all(p in tracked for p in need if p.startswith("outputs/")))
check(".venv not committed", not any(t.startswith((".venv", ".venv2")) for t in tracked))
check("no images/pdf/pptx committed", not any(re.search(r"\.(png|jpg|jpeg|gif|pdf|pptx|mp4)$", t) for t in tracked))
stale = [p for p in ["part_d.py", "outputs/retention_briefs.csv", "outputs/ticket_extraction.csv"] if p in tracked]
check("old draft files removed", not stale, ", ".join(stale))

check("clean subscribers 2400", n_rows("data/clean/subscribers.csv") == 2400)
check("clean recharges 12985", n_rows("data/clean/recharges.csv") == 12985)
check("test_scores 480", n_rows("outputs/test_scores.csv") == 480)
check("segments 2400", n_rows("outputs/segments.csv") == 2400)
check("retention_priority 15", n_rows("outputs/retention_priority.csv") == 15)

try:
    tc = pd.read_csv("outputs/ticket_classification.csv")
    check("classification 146 rows", len(tc) == 146)
    check("zero-shot correct 123", int((tc.zero_shot == tc.true_category).sum()) == 123)
    check("few-shot correct 142", int((tc.few_shot == tc.true_category).sum()) == 142)
except Exception as e:
    check("classification csv readable", False, str(e))
try:
    ex = [json.loads(l) for l in open("outputs/ticket_extractions.jsonl")]
    first = sum(e["status"] == "valid" and e["attempts"] == 1 for e in ex)
    retry = sum(e["status"] == "valid" and e["attempts"] > 1 for e in ex)
    man = sum(e["status"] == "manual_review" for e in ex)
    check("extractions 150 lines", len(ex) == 150)
    check("118 first / 28 retry / 4 manual_review", (first, retry, man) == (118, 28, 4), f"{first}/{retry}/{man}")
except Exception as e:
    check("extractions jsonl readable", False, str(e))
try:
    rg = pd.read_csv("outputs/rag_eval.csv")
    cols = ["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"]
    check("rag_eval 16 rows", len(rg) == 16)
    check("rag_eval columns", list(rg.columns) == cols)
except Exception as e:
    check("rag_eval readable", False, str(e))
try:
    bf = [json.loads(l) for l in open("outputs/retention_briefs.jsonl")]
    check("briefs 15 lines", len(bf) == 15)
    check("all briefs valid", all(b.get("status") == "valid" for b in bf))
    check("all briefs cite retention_offers_policy.txt",
          all((b.get("brief") or {}).get("policy_source") == "retention_offers_policy.txt" for b in bf))
    print("      risk bands:", pd.Series([b["risk_band"] for b in bf]).value_counts().to_dict())
except Exception as e:
    check("briefs jsonl readable", False, str(e))

try:
    rd = open("README.md", encoding="utf-8").read()
    heads = [h.strip().lower() for h in re.findall(r"^#{1,3}\s+(.+)$", rd, re.M)]
    want = ["overview", "reproduce", "part a", "part b", "part c", "part d", "limitations and next steps"]
    pos = [next((k for k, h in enumerate(heads) if h.startswith(w)), None) for w in want]
    check("README has the 7 sections", None not in pos, str(pos))
    check("README sections in order", None not in pos and pos == sorted(pos))
    links = re.findall(r"https?://\S+", rd)
    check("README has no links", not links, ", ".join(links[:3]))
    check("README has no images", "![" not in rd)
    check("README mentions LLM_MODE", "LLM_MODE" in rd)
    for k in ["2,415", "6,457,573", "514", "225", "123", "142", "118", "13"]:
        check(f"README mentions '{k}'", k in rd)
except Exception as e:
    check("README readable", False, str(e))

try:
    raw = open("requirements.txt", "rb").read()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", "ignore")
    check("requirements.txt is UTF-8 (pip can read it)", raw[:2] not in (b"\xff\xfe", b"\xfe\xff"))
    check("requirements has no streamlit", "streamlit" not in text.lower())
except FileNotFoundError:
    check("requirements.txt readable", False)
leak = [f for f in glob.glob("*.py")
        if re.search(r"(sk-[A-Za-z0-9]{20,}|api[_-]?key\s*=\s*['\"][^'\"]{12,})", open(f, encoding="utf-8", errors="ignore").read())]
check("no API key in code", not leak, ", ".join(leak))
print(f"\nPASS {ok_n}  FAIL {bad_n}")
