"""Part D task 2: weak / zero-shot / few-shot ticket classifier (LangChain pipe)."""
import os
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import call_llm, STATS, reset_stats

os.makedirs("outputs", exist_ok=True)
LABELS = {"billing", "signal", "plan_change", "cancellation"}
ROLE = {"system": "system", "human": "user", "ai": "assistant"}

tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)   # 146 readable
examples = pd.read_csv("data/raw/few_shot_examples.csv")
print("readable tickets:", len(tickets))

WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a customer-support agent for a satellite TV company. "
          "Your task is to classify each support ticket into exactly one of these four labels: "
          "billing, signal, plan_change, cancellation. "
          "Respond with only the label. Do not create new labels.")

FEW = STRONG + """

Classification rules:
1. Cancellation includes requests to cancel, close, disconnect,
   or terminate a subscription or connection.
2. Phrases such as "close my connection from next month"
   must be classified as cancellation.
3. Explicit plan upgrades, downgrades, or plan changes
   must be classified as plan_change.
4. A recharge that completed successfully is not a billing issue.
5. If the customer says they do NOT want to cancel,
   do not classify as cancellation.
6. No signal or signal loss is signal.
7. Focus on the customer's main intention.

Important examples:

Ticket: I want to close my connection from next month.
Label: cancellation

Ticket: Please disconnect my subscription next month.
Label: cancellation

Ticket: My last recharge went through fine, now I want to move to the Premium plan.
Label: plan_change

Ticket: I do not want to cancel, but there is no signal since last night.
Label: signal

Ticket: I want to cancel my subscription because the picture keeps freezing.
Label: cancellation

Original examples:
""" + "\n".join(
    f"Ticket: {r.text}\nLabel: {r.label}" for r in examples.itertuples()
)

def to_llm(prompt_value):
    """Convert a LangChain prompt value to API messages, call the model, return its text."""
    msgs = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return call_llm(msgs)


def build_chain(system_text):
    """prompt | function | StrOutputParser, as the brief requires."""
    safe = system_text.replace("{", "{{").replace("}", "}}")     # literal braces, not variables
    prompt = ChatPromptTemplate.from_messages([("system", safe), ("human", "{ticket}")])
    return prompt | to_llm | StrOutputParser()


def run(name, system_text):
    """Classify all 146 tickets with one prompt; reset the mock first."""
    mock_llm.reset(); reset_stats()
    chain = build_chain(system_text)
    out = [chain.invoke({"ticket": t}).strip() for t in tickets["text"]]
    valid = sum(o in LABELS for o in out)
    correct = sum(o == t for o, t in zip(out, tickets["true_category"]))
    print(f"{name:10s} valid labels: {valid}/146 | correct: {correct} "
          f"({correct/146*100:.2f}%) | rate limits recovered: {STATS['rate_limited']}")
    return out


weak = run("weak", WEAK)
zero = run("zero-shot", STRONG)
few = run("few-shot", FEW)

res = pd.DataFrame({"ticket_id": tickets["ticket_id"], "true_category": tickets["true_category"],
                    "zero_shot": zero, "few_shot": few})
res.to_csv("outputs/ticket_classification.csv", index=False)

wrong = res[res["few_shot"] != res["true_category"]].merge(
    tickets[["ticket_id", "text"]], on="ticket_id")
print("\nTickets few-shot still gets wrong:")
for r in wrong.itertuples():
    print(f"  {r.ticket_id} | true={r.true_category} | predicted={r.few_shot}\n    {r.text}")