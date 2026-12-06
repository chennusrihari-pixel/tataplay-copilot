
"""mock_llm.py -- deterministic, offline stand-in for a hosted chat-completion API.
No API key, network, or cost required.
"""
import json as _json
import math
import re
import zlib

URL = "https://openrouter.ai/api/v1/chat/completions"
_state = {"calls": 0}


def reset():
    """Restart the call counter."""
    _state["calls"] = 0


class Response:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body
        self.text = _json.dumps(body)

    def json(self):
        return self._body


def est_tokens(text):
    return math.ceil(len((text or "").split()) * 1.3)


LABELS = ["billing", "signal", "plan_change", "cancellation"]

KW = {
    "billing": {"charged", "deducted", "payment", "bill", "refund", "recharge", "money", "amount"},
    "signal": {"signal", "picture", "freezing", "pixelation", "screen", "channels", "box"},
    "plan_change": {"plan", "upgrade", "pack", "switch", "add"},
    "cancellation": {"cancel", "close", "closing", "stop", "disconnect"}
}

STOP = {
    "the", "a", "an", "is", "of", "to", "for", "in", "on", "how",
    "what", "when", "who", "are", "do", "does", "i", "my", "be",
    "can", "after", "from", "it", "or", "and", "at", "by", "which",
    "why", "if", "than", "that", "me", "you", "this", "with", "was",
    "but", "not", "no", "have", "has", "am", "your", "please", "help"
}


def _words(t):
    return set(re.findall(r"[a-z]+", (t or "").lower()))


def _stems(t):
    return {
        w[:5]
        for w in re.findall(r"[a-z]+", (t or "").lower())
        if w not in STOP
    }


def _keyword_label(text):
    w = _words(text)

    for lab in LABELS:
        if KW[lab] & w:
            return lab, sorted(KW[lab] & w)[0]

    return "billing", "the issue"


def _classify(system, user):
    pairs = re.findall(r"Ticket:\s*(.+)\n\s*Label:\s*(\w+)", system)

    uw = _words(user)
    score = {
        lab: float(len(KW[lab] & uw))
        for lab in LABELS
    }

    first_kw = {
        lab: (sorted(KW[lab] & uw) or ["the issue"])[0]
        for lab in LABELS
    }

    if pairs:
        seen = {}

        for t, l in pairs:
            for w in _words(t) - STOP:
                seen.setdefault(w, set()).add(l)

        for w in uw - STOP:
            if w in seen and len(seen[w]) == 1:
                label = next(iter(seen[w]))
                score[label] = score.get(label, 0) + 2.0

    best = max(
        LABELS,
        key=lambda lab: (score[lab], -LABELS.index(lab))
    )

    lab = best if score[best] > 0 else "billing"

    if re.search(r"only the label", system, re.I):
        return lab

    return (
        f"This looks like a {lab.replace('_', ' ')} ticket "
        f"because the customer mentions {first_kw[lab]}."
    )


def _extract(msgs):
    user_msgs = [
        m["content"]
        for m in msgs
        if m["role"] == "user"
    ]

    ticket = user_msgs[0]
    retry = any(
        c.startswith("VALIDATION ERROR")
        for c in user_msgs[1:]
    )

    if ticket.strip() in ("", "..."):
        return "I am unable to extract anything from this ticket."

    sid = re.search(r"TP\d{5}", ticket)
    cat, _ = _keyword_label(ticket)
    low = ticket.lower()

    urgency = (
        5 if re.search(r"urgent|immediately|third time", low)
        else 4 if re.search(r"no signal|freezing|not active|still off", low)
        else 2
    )

    rec = {
        "subscriber_id": sid.group(0) if sid else None,
        "category": cat,
        "urgency": urgency,
        "wants_refund": bool(
            re.search(r"refund|money|deduct|charged twice|extra amount", low)
        )
    }

    g = 99 if retry else zlib.crc32(ticket.encode()) % 12

    if g == 0:
        rec["urgency"] = 7
    elif g == 1:
        rec["category"] = "Billing Issue"
    elif g == 2:
        return (
            "Sure! Here is the extracted record: "
            + _json.dumps(rec).replace('"', "'")
        )

    return _json.dumps(rec)


PARAPHRASE = [
    (r"top-?up|topped up|top up", "recharge"),
    (r"\bmoney\b", "amount"),
    (r"\bdeducted\b", "debited"),
    (r"\bback to back\b", "another"),
    (r"\bget it back\b", "returned"),
    (r"\bcheaper\b", "downgrade"),
    (r"\bextra channel packs\b", "add-on packs"),
    (r"\bat once\b", "at a time"),
    (r"\bkeep\b", "hold"),
    (r"\bcustomers?\b", "subscriber"),
    (r"long-term", "tenure"),
    (r"likely to leave", "High risk"),
    (r"breaking up|freezing", "pixelation"),
    (r"\bpicture\b", "signal")
]


def _paraphrase(question):
    for pat, rep in PARAPHRASE:
        question = re.sub(pat, rep, question, flags=re.I)

    return question


def _policy(system, user):
    """Answer policy questions using the supplied policy context only."""

    grounded = (
        re.search(r"\bonly\b", system, re.I)
        and re.search(r"context", system, re.I)
    )

    m = re.search(
        r"CONTEXT:\s*(.*?)\s*QUESTION:\s*(.*)",
        user,
        re.S | re.I
    )

    context, question = (
        (m.group(1), m.group(2))
        if m else ("", user)
    )

    if not grounded:
        return "I don't have enough information to answer that."

    # Split policy documents into sentences.
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", context)
        if s.strip()
    ]

    question = _paraphrase(question)
    q_words = _words(question) - STOP

    best_sentence = None
    best_score = 0

    for sentence in sentences:
        s_words = _words(sentence) - STOP
        matches = q_words & s_words

        if len(matches) > best_score:
            best_score = len(matches)
            best_sentence = sentence

    if best_sentence is None or best_score < 2:
        return "I don't have enough information to answer that."

    return best_sentence


def _brief(user):
    facts = dict(
        re.findall(
            r"^(\w+):[ \t]*(\S.*)$",
            user.split("POLICY CONTEXT:")[0],
            re.M
        )
    )

    ctx = user.split("POLICY CONTEXT:")[-1]
    blocks = re.split(r"(?=\[[^\]]+\.txt\])", ctx)

    band = facts.get("risk_band", "")
    ten = int(facts.get("tenure_months", "0"))
    nf = int(facts.get("failed_recharges_6m", "0"))

    def find(phrase):
        for b in blocks:
            if phrase in b:
                m = re.match(r"\[([^\]]+\.txt)\]", b.strip())
                return m.group(1) if m else "unknown"

        return None

    if band == "High" and nf >= 3:
        rules = [
            (
                "auto-renew setup call",
                "Offer an auto-renew setup call and a 7 day grace extension."
            )
        ]

    elif band == "High" and ten >= 12:
        rules = [
            (
                "loyalty discount of 15 percent",
                "Offer a loyalty discount of 15 percent on the next three recharges."
            )
        ]

    elif band == "High":
        rules = [
            (
                "free add-on pack for 2 months",
                "Offer a free add-on pack for 2 months."
            )
        ]

    else:
        rules = [
            (
                "made only to subscribers whose churn risk band is High",
                "No retention offer applies; keep monitoring the account."
            )
        ]

    action = "No supporting policy found in the retrieved context."
    src = "none"

    for phrase, text in rules:
        s = find(phrase)

        if s:
            action = text
            src = s

    return _json.dumps({
        "subscriber_id": facts.get("subscriber_id"),
        "risk_band": band,
        "recommended_action": action,
        "policy_source": src
    })


def _generic(msgs):
    last = msgs[-1]["content"]

    if re.search(r"what is my name", last, re.I):
        for m in msgs[:-1]:
            hit = re.search(
                r"my name is (\w+)",
                m["content"],
                re.I
            )

            if hit:
                return f"Your name is {hit.group(1)}."

        return "I do not know your name."

    return (
        "I am a mock assistant. I can classify tickets, "
        "extract ticket fields, answer policy questions "
        "and write retention briefs."
    )


def _behave(msgs):
    system = (
        msgs[0]["content"]
        if msgs[0]["role"] == "system"
        else ""
    )

    user = next(
        (m["content"] for m in reversed(msgs) if m["role"] == "user"),
        ""
    )

    if "TICKET CLASSIFIER" in system:
        return _classify(system, user)

    if "TICKET EXTRACTOR" in system:
        return _extract(msgs)

    if "POLICY ASSISTANT" in system:
        return _policy(system, user)

    if "RETENTION BRIEF" in system:
        return _brief(user)

    return _generic(msgs)


def post(url, headers=None, json=None, timeout=None):
    """Same call shape as requests.post()."""

    _state["calls"] += 1

    if url != URL:
        return Response(404, {"error": {"message": "Not Found"}})

    auth = (headers or {}).get("Authorization", "")

    if (
        not auth.startswith("Bearer ")
        or len(auth) <= len("Bearer ")
    ):
        return Response(
            401,
            {"error": {"message": "Missing or invalid Authorization header"}}
        )

    if (
        not isinstance(json, dict)
        or "model" not in json
        or not json.get("messages")
    ):
        return Response(
            400,
            {"error": {"message": "Request needs 'model' and a non-empty 'messages' list"}}
        )

    if _state["calls"] % 9 == 0:
        return Response(
            429,
            {"error": {"message": "Rate limit exceeded"}}
        )

    content = _behave(json["messages"])

    finish = "stop"
    cap = json.get("max_tokens")

    if cap is not None and est_tokens(content) > cap:
        content = " ".join(
            content.split()[:max(1, int(cap / 1.3))]
        )
        finish = "length"

    return Response(
        200,
        {
            "model": json["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content
                    },
                    "finish_reason": finish
                }
            ],
            "usage": {
                "prompt_tokens": sum(
                    est_tokens(m["content"])
                    for m in json["messages"]
                ),
                "completion_tokens": est_tokens(content)
            }
        }
    )
