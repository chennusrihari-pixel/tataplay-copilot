
"""Shared backend for Tata Play Retention & Support Copilot."""

import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import NUM, CAT, build_table, load_table


# ============================================================
# 1. Existing Dashboard Configuration
# ============================================================

MODEL_PATH = "outputs/churn_model.joblib"
THRESHOLD_PATH = "outputs/threshold.json"
DB = "data/tataplay.db"

RETENTION_FILE = "retention_offers_policy.txt"

VALID_FILES = {
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_and_refund_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
}

_cache = {}


def _load_model():
    """Load the existing trained model and threshold."""
    if "model" not in _cache:
        _cache["model"] = joblib.load(MODEL_PATH)

        with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
            config = json.load(file)

        _cache["threshold"] = float(config["threshold"])

    return _cache["model"]


def get_subscribers():
    """Load subscriber records."""
    return load_table()


def predict_churn(subscriber_id):
    """Predict churn probability for one subscriber."""

    df = get_subscribers()
    subscriber = df[
        df["subscriber_id"] == subscriber_id
    ]

    if subscriber.empty:
        return None

    model = _load_model()

    X = subscriber.drop(
        columns=[
            "subscriber_id",
            "churned",
            "closure_request_logged",
            "next_cycle_recharge_inr",
        ],
        errors="ignore",
    )

    probability = float(model.predict_proba(X)[0][1])
    threshold = _cache["threshold"]

    prediction = (
        "Churn Risk"
        if probability >= threshold
        else "Low Churn Risk"
    )

    return {
        "subscriber_id": subscriber_id,
        "churn_probability": round(probability, 4),
        "risk": prediction,
        "threshold": threshold,
    }


def get_dashboard_metrics():
    """Return dashboard summary metrics."""

    df = get_subscribers()

    return {
        "total_subscribers": int(len(df)),
        "churned_subscribers": int(df["churned"].sum()),
        "active_subscribers": int((df["churned"] == 0).sum()),
        "average_monthly_recharge": round(
            float(df["monthly_recharge_inr"].mean()), 2
        ),
        "total_monthly_revenue": round(
            float(df["monthly_recharge_inr"].sum()), 2
        ),
    }


def search_subscriber(subscriber_id):
    """Find one subscriber's information."""

    df = get_subscribers()
    result = df[
        df["subscriber_id"] == subscriber_id
    ]

    if result.empty:
        return None

    return result.iloc[0].to_dict()


# ============================================================
# 2. Customer Segmentation
# ============================================================

def get_customer_segments():
    """Return customer counts for each segment."""

    segments = pd.read_csv("outputs/segments.csv")

    summary = (
        segments.groupby("segment_name")
        .agg(customer_count=("subscriber_id", "count"))
        .reset_index()
    )

    return summary


def get_segment_subscribers(segment_name):
    """Return subscribers in a selected segment."""

    segments = pd.read_csv("outputs/segments.csv")

    return segments[
        segments["segment_name"] == segment_name
    ]


# ============================================================
# 3. Revenue Analysis
# ============================================================

def get_revenue_analysis():
    """Load existing revenue-at-risk results."""

    priority = pd.read_csv(
        "outputs/retention_priority.csv"
    )

    scores = pd.read_csv(
        "outputs/test_scores.csv"
    )

    return {
        "total_priority_subscribers": int(len(priority)),
        "average_churn_probability": round(
            float(scores["churn_probability"].mean()), 4
        ),
        "total_revenue_at_risk": round(
            float(priority["revenue_at_risk_inr"].sum()), 2
        ),
        "average_revenue_at_risk": round(
            float(priority["revenue_at_risk_inr"].mean()), 2
        ),
        "priority_subscribers": priority,
    }


# ============================================================
# 4. Support Ticket Analysis
# ============================================================

def get_support_tickets():
    """Load ticket classification results."""

    return pd.read_csv(
        "outputs/ticket_classification.csv"
    )


def get_ticket_extractions():
    """Load structured ticket extraction results."""

    records = []

    with open(
        "outputs/ticket_extractions.jsonl",
        "r",
        encoding="utf-8",
    ) as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return pd.DataFrame(records)


def get_ticket_summary():
    """Return ticket classification accuracy summary."""

    tickets = get_support_tickets()

    return {
        "total_tickets": int(len(tickets)),
        "zero_shot_correct": int(
            (tickets["zero_shot"] == tickets["true_category"]).sum()
        ),
        "few_shot_correct": int(
            (tickets["few_shot"] == tickets["true_category"]).sum()
        ),
    }


# ============================================================
# 5. Policy Assistant
# ============================================================

def ask_policy_question(question):
    """Answer a policy question using the local mock LLM."""

    import mock_llm

    policy_folder = Path("data/policies")
    policy_texts = []

    for file_path in sorted(policy_folder.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")

        policy_texts.append(
            f"SOURCE: {file_path.name}\n{text}"
        )

    if not policy_texts:
        return "No policy documents found."

    context = "\n\n".join(policy_texts)

    system = (
        "You are a POLICY ASSISTANT. "
        "Answer using ONLY the provided policy context. "
        "If the answer is unavailable, say you don't have "
        "enough information to answer that."
    )

    user = (
        f"POLICY CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}"
    )

    response = mock_llm.post(
        mock_llm.URL,
        headers={
            "Authorization": "Bearer mock-key",
            "Content-Type": "application/json",
        },
        json={
            "model": "mock-model",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
    )

    if response.status_code != 200:
        return "Unable to generate a policy answer."

    return response.json()["choices"][0]["message"]["content"]


# ============================================================
# 6. Existing Retention Brief Output Files
# ============================================================

def get_retention_briefs():
    """Load generated retention briefs."""

    records = []

    with open(
        "outputs/retention_briefs.jsonl",
        "r",
        encoding="utf-8",
    ) as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return pd.DataFrame(records)


def get_retention_summary():
    """Summarize generated retention briefs."""

    briefs = get_retention_briefs()

    if briefs.empty:
        return {
            "total_briefs": 0,
            "valid_briefs": 0,
            "high_risk_briefs": 0,
        }

    return {
        "total_briefs": int(len(briefs)),
        "valid_briefs": int(
            (briefs["status"] == "valid").sum()
        ),
        "high_risk_briefs": int(
            (briefs["risk_band"] == "High").sum()
        ),
    }


# ============================================================
# 7. Advanced Part D Task 5: Retention Copilot
# ============================================================

def _retention_assets():
    """Load the model, scores, segments, database and RAG index."""

    if "retention_model" not in _cache:
        import rag

        _cache["retention_model"] = joblib.load(
            MODEL_PATH
        )

        _cache["retention_scores"] = pd.read_csv(
            "outputs/test_scores.csv"
        ).set_index("subscriber_id")

        _cache["retention_segments"] = pd.read_csv(
            "outputs/segments.csv"
        ).set_index("subscriber_id")

        _cache["retention_con"] = sqlite3.connect(DB)

        rag.build_collection(400, 60)

    return {
        "model": _cache["retention_model"],
        "scores": _cache["retention_scores"],
        "segments": _cache["retention_segments"],
        "con": _cache["retention_con"],
    }


def risk_band(probability):
    """Classify subscriber risk."""

    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


def expected_action(band, tenure, n_failed):
    """Determine the retention offer from the policy rules."""

    if band == "High" and n_failed >= 3:
        return (
            "Offer an auto-renew setup call "
            "and a 7 day grace extension."
        )

    if band == "High" and tenure >= 12:
        return (
            "Offer a loyalty discount of 15 percent "
            "on the next three recharges."
        )

    if band == "High":
        return "Offer a free add-on pack for 2 months."

    return (
        "No retention offer applies; "
        "keep monitoring the account."
    )


def feature_row(subscriber_id, con):
    """Build one subscriber's model feature row."""

    subscribers = pd.read_sql(
        "SELECT * FROM subscribers WHERE subscriber_id = ?",
        con,
        params=[subscriber_id],
    )

    recharges = pd.read_sql(
        "SELECT * FROM recharges WHERE subscriber_id = ?",
        con,
        params=[subscriber_id],
    )

    row = build_table(
        subscribers,
        recharges,
    )[NUM + CAT].replace({None: np.nan})

    row[NUM] = row[NUM].astype(float)

    return row


def check_consistency(brief, facts):
    """Validate the generated retention brief."""

    if brief.subscriber_id != facts["subscriber_id"]:
        raise ValueError("Subscriber ID does not match.")

    if brief.risk_band != facts["risk_band"]:
        raise ValueError("Risk band does not match.")

    if brief.policy_source not in VALID_FILES:
        raise ValueError("Invalid policy source.")


def ask_model(facts, chunks):
    """Generate and validate a retention brief."""

    from langchain_core.exceptions import OutputParserException
    from langchain_core.output_parsers import PydanticOutputParser
    from pydantic import BaseModel
    from typing import Literal

    import rag
    from llm_client import call_llm

    class RetentionBrief(BaseModel):
        subscriber_id: str
        risk_band: Literal["High", "Medium", "Low"]
        recommended_action: str
        policy_source: str

    parser = PydanticOutputParser(
        pydantic_object=RetentionBrief
    )

    system = (
        "RETENTION BRIEF. You write retention briefs for "
        "the retention desk. Reply with one JSON object only, "
        "with the keys subscriber_id, risk_band, "
        "recommended_action and policy_source. "
        "Use only the policy context provided."
    )

    user = (
        f"FACTS:\n"
        f"subscriber_id: {facts['subscriber_id']}\n"
        f"risk_band: {facts['risk_band']}\n"
        f"tenure_months: {facts['tenure_months']}\n"
        f"failed_recharges_6m: {facts['failed_recharges_6m']}\n"
        f"segment: {facts['segment']}\n\n"
        f"POLICY CONTEXT:\n{rag.format_chunks(chunks)}"
    )

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    raw = None
    error = None

    for attempt in (1, 2, 3):

        if error is not None:
            messages.extend([
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        f"VALIDATION ERROR: {error}. "
                        "Return valid JSON only."
                    ),
                },
            ])

        raw = call_llm(messages)

        try:
            brief = parser.parse(raw)
            check_consistency(brief, facts)

            return brief, attempt

        except (OutputParserException, ValueError) as exc:
            error = str(exc)

    return None, 3


def build_brief(subscriber_id):
    """
    Generate one validated retention brief for a subscriber.
    Returns facts, brief, attempts and validation status.
    """

    import rag

    assets = _retention_assets()
    con = assets["con"]

    # Check whether the subscriber exists.
    subscriber_row = con.execute(
        """
        SELECT tenure_months
        FROM subscribers
        WHERE subscriber_id = ?
        """,
        (subscriber_id,),
    ).fetchone()

    if subscriber_row is None:
        return None

    tenure = int(subscriber_row[0])

    # Count failed recharges in the six-month snapshot window.
    n_failed = con.execute(
        """
        SELECT COALESCE(
            SUM(
                CASE
                    WHEN LOWER(status) = 'failed' THEN 1
                    ELSE 0
                END
            ), 0
        )
        FROM recharges
        WHERE subscriber_id = ?
          AND recharge_date >= '2025-10-01'
          AND recharge_date <= '2026-03-31'
        """,
        (subscriber_id,),
    ).fetchone()[0]

    n_failed = int(n_failed)

    # Rebuild the subscriber's model features.
    row = feature_row(subscriber_id, con)

    if int(row["n_failed_6m"].iloc[0]) != n_failed:
        raise ValueError(
            "SQL and feature builder disagree on failed recharges."
        )

    # Check saved model score against a fresh prediction.
    p_file = float(
        assets["scores"].loc[
            subscriber_id,
            "churn_probability",
        ]
    )

    p_model = float(
        assets["model"].predict_proba(row)[0, 1]
    )

    if round(p_file, 4) != round(p_model, 4):
        raise ValueError(
            f"Re-score mismatch: {p_file} vs {p_model}"
        )

    band = risk_band(p_file)

    segment = assets["segments"].loc[
        subscriber_id,
        "segment_name",
    ]

    facts = {
        "subscriber_id": subscriber_id,
        "risk_band": band,
        "tenure_months": tenure,
        "failed_recharges_6m": n_failed,
        "segment": segment,
    }

    query = (
        f"retention offer for a {band} risk subscriber "
        f"with {tenure} months tenure and "
        f"{n_failed} failed recharges"
    )

    # Retrieve relevant policy context.
    chunks = rag.retrieve(query, k=3)

    brief, attempts = ask_model(facts, chunks)

    wanted_action = expected_action(
        band,
        tenure,
        n_failed,
    )

    fallback = False

    # Retry retrieval with a more specific policy query
    # if the generated brief does not match the expected offer.
    if (
        brief is None
        or brief.recommended_action != wanted_action
        or brief.policy_source != RETENTION_FILE
    ):
        retry_query = (
            query
            + " retention offers policy "
            + "auto-renew grace extension loyalty discount "
            + "free add-on pack"
        )

        chunks = rag.retrieve(retry_query, k=5)

        brief, retry_attempts = ask_model(
            facts,
            chunks,
        )

        attempts += retry_attempts

    # Use a deterministic policy-based fallback if validation fails.
    if (
        brief is None
        or brief.recommended_action != wanted_action
        or brief.policy_source != RETENTION_FILE
    ):
        from pydantic import BaseModel
        from typing import Literal

        class FallbackBrief(BaseModel):
            subscriber_id: str
            risk_band: Literal["High", "Medium", "Low"]
            recommended_action: str
            policy_source: str

        brief = FallbackBrief(
            subscriber_id=subscriber_id,
            risk_band=band,
            recommended_action=wanted_action,
            policy_source=RETENTION_FILE,
        )

        fallback = True

    # Final consistency check.
    if brief.subscriber_id != subscriber_id:
        raise ValueError("Final subscriber ID validation failed.")

    if brief.risk_band != band:
        raise ValueError("Final risk band validation failed.")

    if brief.recommended_action != wanted_action:
        raise ValueError("Final retention action validation failed.")

    if brief.policy_source != RETENTION_FILE:
        raise ValueError("Final policy source validation failed.")

    return {
        "subscriber_id": subscriber_id,
        "risk_band": band,
        "churn_probability": round(p_file, 4),
        "tenure_months": tenure,
        "failed_recharges_6m": n_failed,
        "segment": segment,
        "brief": brief.model_dump(),
        "attempts": attempts,
        "fallback_used": fallback,
        "status": "valid",
    }


def build_all_briefs():
    """Generate briefs for all priority subscribers."""

    priority = pd.read_csv(
        "outputs/retention_priority.csv"
    )

    results = []

    for subscriber_id in priority["subscriber_id"]:
        result = build_brief(subscriber_id)

        if result is not None:
            results.append(result)

    return results
