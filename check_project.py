"""Self-check of the repo against the brief's checkpoints (read-only)."""
import glob, json, os, re, subprocess
import pandas as pd

ok_n = bad_n = 0
def check(name, cond, detail=""):
    global ok_n, bad_n
    print(("PASS  " if cond else "FAIL  ") + name + (f"   [{detail}]" if detail else ""))
    ok_n += bool(cond); bad_n += (not cond)

def rows(path):
    try: return len(pd.read_csv(path))
    except Exception: return None

# ---- required paths
need = ["generate_data.py", "mock_llm.py", "requirements.txt", ".gitignore", "README.md",
        "llm_client.py", "copilot.py", "features.py", "sql/queries.sql",
        "data/clean/subscribers.csv", "data/clean/recharges.csv", "data/clean/plans.csv", "data/tataplay.db",
        "outputs/churn_model.joblib", "outputs/test_scores.csv", "outputs/segments.csv",
        "outputs/retention_priority.csv", "outputs/ticket_classification.csv",
        "outputs/ticket_extractions.jsonl", "outputs/rag_eval.csv", "outputs/retention_briefs.jsonl"]
for p in need:
    check(f"exists {p}", os.path.exists(p))

# ---- git
br = subprocess.run(["git", "branch", "--show-current"], capture_output=True, text=True).stdout.strip()
check("branch is main", br == "main", br)
d = subprocess.run(["git", "diff", "--stat", "HEAD", "--", "generate_data.py", "mock_llm.py"],
                   capture_output=True, text=True).stdout.strip()
check("supplied files unmodified vs last commit", d == "")
tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.split("\n")
check("outputs are committed", all(p in tracked for p in need if p.startswith("outputs/")))
check(".venv not committed", not any(t.startswith(".venv") for t in tracked))
check("no images/pdf/pptx committed", not any(re.search(r"\.(png|jpg|jpeg|gif|pdf|pptx|mp4)$", t) for t in tracked))

# ---- Part A / B / C / D sizes
check("clean subscribers 2400", rows("data/clean/subscribers.csv") == 2400)
check("clean recharges 12985", rows("data/clean/recharges.csv") == 12985)
check("test_scores 480", rows("outputs/test_scores.csv") == 480)
check("segments 2400", rows("outputs/segments.csv") == 2400)
check("retention_priority 15", rows("outputs/retention_priority.csv") == 15)
tc = None
try:
    tc = pd.read_csv("outputs/ticket_classification.csv")
    check("classification 146 rows", len(tc) == 146)
    check("zero-shot correct 123", int((tc.zero_shot == tc.true_category).sum()) == 123)
    check("few-shot correct 142", int((tc.few_shot == tc.true_category).sum()) == 142)
except Exception as e:
    check("classification csv readable", False, str(e))
try:
    ex = [json.loads(l) for l in open("outputs/ticket_extractions.jsonl")]
    st = pd.Series([(e["status"], e["attempts"]) for e in ex]).value_counts()
    first = sum(e["status"] == "valid" and e["attempts"] == 1 for e in ex)
    retry = sum(e["status"] == "valid" and e["attempts"] > 1 for e in ex)
    man = sum(e["status"] == "manual_review" for e in ex)
    check("extractions 150 lines", len(ex) == 150)
    check("118 first / 28 retry / 4 manual_review", (first, retry, man) == (118, 28, 4), f"{first}/{retry}/{man}")
except Exception as e:
    check("extractions jsonl readable", False, str(e))
try:
    rg = pd.read_csv("outputs/rag_eval.csv")
    check("rag_eval 16 rows", len(rg) == 16)
    cols = ["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"]
    check("rag_eval columns", list(rg.columns) == cols, str(list(rg.columns)))
except Exception as e:
    check("rag_eval readable", False, str(e))
try:
    bf = [json.loads(l) for l in open("outputs/retention_briefs.jsonl")]
    check("briefs 15 lines", len(bf) == 15)
    print("      band counts:", pd.Series([json.dumps(b)[:0] or str(b.get("brief", b).get("risk_band")) for b in bf]).value_counts().to_dict())
    print("      action counts:", pd.Series([b.get("brief", b).get("recommended_action") for b in bf]).value_counts().to_dict())
except Exception as e:
    check("briefs jsonl readable", False, str(e))

# ---- README
try:
    rd = open("README.md", encoding="utf-8").read()
    heads = [h.strip().lower() for h in re.findall(r"^#{1,3}\s+(.+)$", rd, re.M)]
    want = ["overview", "reproduce", "part a", "part b", "part c", "part d", "limitations and next steps"]
    pos = []
    for w in want:
        i = next((k for k, h in enumerate(heads) if h.startswith(w)), None)
        pos.append(i)
    check("README has 7 sections", None not in pos, str(pos))
    check("README sections in order", None not in pos and pos == sorted(pos))
    links = re.findall(r"https?://\S+", rd)
    check("README has no extra links", len(links) == 0, ", ".join(links[:3]))
    check("README has no images", "![" not in rd)
    check("README mentions LLM_MODE=live", "LLM_MODE" in rd)
    check("README mentions requirement versions", "pandas" in rd.lower() and "scikit-learn" in rd.lower())
    for k in ["2,415", "6,457,573", "514", "31", "225", "123", "142", "118", "13 chunks"]:
        check(f"README mentions '{k}'", k in rd)
except Exception as e:
    check("README readable", False, str(e))

# ---- requirements / secrets
req = open("requirements.txt", encoding="utf-16" if open("requirements.txt","rb").read(2) in (b"\xff\xfe", b"\xfe\xff") else "utf-8").read().lower()
check("requirements.txt readable text", "pandas" in req)
check("requirements has no streamlit", "streamlit" not in req)
bad = [f for f in glob.glob("*.py") if re.search(r"(sk-[A-Za-z0-9]{20,}|api[_-]?key\s*=\s*['\"][^'\"]{12,})", open(f, encoding="utf-8", errors="ignore").read())]
check("no API key in code", not bad, ", ".join(bad))

print(f"\nPASS {ok_n}  FAIL {bad_n}")