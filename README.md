# Tata Play Subscriber Retention & Support Copilot

## Overview

An internal Copilot for the retention and support desks, built on fully synthetic and fictional data
(nothing here is real Tata Play data, policy or pricing). All amounts are in INR. It has four connected parts:

- **Part A** turns messy exports into a trusted SQLite database.
- **Part B** predicts which subscribers will cancel next month, avoiding leakage and choosing the alert threshold by cost.
- **Part C** groups subscribers into segments, predicts next-cycle spend and ranks revenue at risk.
- **Part D** builds the language-model side on the offline `mock_llm.py`: a ticket classifier, validated extraction,
  a retrieval-augmented policy assistant and a retention-brief writer.

Repository map: `generate_data.py` and `mock_llm.py` (supplied, unmodified); `part_a.py`, `run_queries.py`, `sql/queries.sql`;
`features.py`, `part_b1.py`, `part_b2.py`; `part_c.py`; `llm_client.py`, `demo_client.py`, `part_d1_classify.py`,
`part_d2_outputs.py`, `rag.py`, `part_d3_rag.py`, `copilot.py`; `verify_project.py` (self-check); results in `data/` and `outputs/`.

## Reproduce

Python 3.12, library versions pinned in `requirements.txt`. Run every command from the repository root, in this order.

1. Create and activate a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Generate the data (the last line printed is `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`).

```bash
python generate_data.py
```

4. Part A.

```bash
python part_a.py
python run_queries.py
```

5. Part B.

```bash
python part_b1.py
python part_b2.py
```

6. Part C (needs `outputs/test_scores.csv` from step 5).

```bash
python part_c.py
```

7. Part D (the briefs need the outputs of steps 5 and 6).

```bash
python demo_client.py
python part_d1_classify.py
python  part_d2_outputs.py
python part_d3_rag.py
python copilot.py
```

8. Optional self-check.

```bash
python verify_project.py
```

Notes. The first run of `part_d3_rag.py` downloads the all-MiniLM-L6-v2 model once (about 80 MB, no key or account).
PyTorch 2.6 or newer could not be installed on my machine, so I used Chroma's built-in `ONNXMiniLM_L6_V2`, which runs the same model.
Every language-model call goes through the offline `mock_llm.py`. To use a real endpoint, set the environment variable `LLM_MODE=live`
and put the key in `LLM_API_KEY`; the key is read only from the environment and never stored in code. No live call is made by any script.

## Part A

All Part A work is in `part_a.py`. **No missing value was filled in Part A**: statistics such as a median computed on all rows would let
test rows influence training (leakage), so imputation is done in Part B inside the pipeline, after the split.

**Audit of the raw tables.** `subscribers.csv` has shape (2415, 17): `age` float64, `next_cycle_recharge_inr` float64, the integer columns
(`tenure_months`, `add_on_count`, `monthly_recharge_inr`, `channels_watched`, `support_calls_90d`, `churned`) int64, the hours columns float64, and the rest text.
`recharges.csv` has shape (13055, 6), all columns text. Missing values: subscribers `age` 99 (4.10%), `payment_mode` 116 (4.80%),
`next_cycle_recharge_inr` 516 (21.37%), every other column 0 (0.00%); recharges has no missing values.

| Check | Value |
|---|---|
| Subscribers rows / exact duplicate rows / distinct subscriber_id | 2,415 / 15 / 2,400 |
| Blank age / age outside 10-100 / blank payment_mode | 99 / 6 / 116 |
| Distinct raw city spellings / raw auto_renew spellings | 22 / 6 |
| Blank next_cycle_recharge_inr | 516 |
| Recharges rows / exact duplicate rows / distinct recharge_id | 13,055 / 60 / 12,995 |
| amount_inr not plain numbers / raw status spellings | 366 / 6 |
| Recharge rows with an unknown subscriber_id | 10 |

**Cleaning rules and what each changed.**

| Rule | Changed |
|---|---|
| Remove exact duplicate subscriber rows | 15 rows (2,400 remain) |
| city: trim, ignore case, map Bangalore, Bombay, Madras, Calcutta, New Delhi, Hyd | 22 spellings to 7 cities |
| auto_renew mapped to Yes / No | 6 spellings to 2 |
| age outside 10-100 set to missing | 6 values |
| Remove exact duplicate recharge rows | 60 rows |
| Remove recharge rows whose subscriber does not exist | 10 rows (12,985 remain) |
| status lower-cased | 6 spellings to 3 |
| amount_inr text (such as INR 498) rebuilt as the subscriber's monthly_recharge_inr | 364 values |
| recharge_date parsed as a date | all rows |

After cleaning: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; auto_renew No 1,355 / Yes 1,045;
104 missing age and 114 missing payment_mode remain; 514 churned subscribers (21.42%); recharge status success 11,442, failed 1,422, pending 121;
total successful recharge amount INR 6,457,573. The clean tables are in `data/clean/` and the database is `data/tataplay.db`.

**SQL results** (`sql/queries.sql`, run by `run_queries.py`; successful recharges only).

Q1, revenue by plan (INNER JOIN of recharges, subscribers, plans):

| Plan | Revenue | Average | Distinct subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas groupby gives identical figures for every plan.

Q2, never successfully recharged (LEFT JOIN, recharge key IS NULL): 76 subscribers, 68 of them with tenure_months = 0.
An INNER JOIN keeps only rows that match on both sides, so subscribers with no successful recharge would not appear in the result.
These 76 would therefore disappear silently, with no error, and the report would look complete.

Q3, ranking within a city. Subscribers with RANK() = 1: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4;
ROW_NUMBER() = 1 is exactly one per city. Kolkata's first four rows:

| Subscriber | Total | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" I would use ROW_NUMBER(), because it always returns exactly one row per city;
RANK and DENSE_RANK give every tied subscriber rank 1 and return more than one "top" subscriber (10 in Bengaluru).

Q4, running total for TP00010: 5 successful recharges of 498 each, the running total ends at 2,490.

## Part B

**Framing.**

| Question | Answer |
|---|---|
| Decision the prediction drives | Which subscribers receive a retention offer before they cancel in April 2026 |
| Who acts and what changes | The retention desk contacts predicted churners with an offer instead of waiting |
| Target column | `churned` |
| Target type | Category (binary: 0 stays, 1 cancels) |
| Cost of a wrong prediction | Missed churner INR 1,200 (lost revenue); needless offer to a subscriber who would stay INR 300 |

Class balance: 514 of 2,400 subscribers churned (21.42%).

**Modelling table and split.** Features from the clean recharges as of 2026-03-31: `n_success_6m`, `n_failed_6m`, `recency_days`
(missing for 76 subscribers with no successful recharge). Twelve numeric and four categorical features, built by the shared `features.py`.
`train_test_split` with `stratify` and `random_state=42`: first 20% test, then 25% of the rest as validation.
Sizes 1,440 / 480 / 480 rows with 308 / 103 / 103 churners. The training set is for fitting models and preprocessing, the validation set for choosing
models and the threshold, and the test set may be used only once, at the very end, after every choice is made.

**Leakage.** `closure_request_logged` (recorded while a subscriber is leaving) and `next_cycle_recharge_inr` (known only after the next cycle)
do not exist at prediction time and are excluded from every model. Random forest (100 trees, seed 42) on the validation set:

| Features | Accuracy | Churn F1 |
|---|---:|---:|
| With the two leaky columns | 0.983 | 0.961 |
| Without | 0.823 | 0.514 |

The leaky score is not a model I could ship because those two columns are not available when we must decide, so the model would be reading the answer
instead of predicting it. In production they would be empty, and performance would fall back to roughly the 0.82 / 0.51 level.

**Preprocessing.** One ColumnTransformer: numeric median imputer then StandardScaler; categorical most-frequent imputer then OneHotEncoder(handle_unknown="ignore");
fitted on training rows only, and every model is a Pipeline containing it. Output columns: 31. Learned median age: 38.0.
No missing value remains after the transform (checked in code: 0). Scaler mean of tenure_months 22.65 (training rows) versus 22.46 (all rows): they differ because
the scaler saw only the training rows, as it must.

**Baseline, simple models, overfitting** (validation set).

| Model | Accuracy | Precision | Recall | F1 | Train accuracy |
|---|---:|---:|---:|---:|---:|
| Majority class ("stays") | 0.785 | 0.000 | 0.000 | 0.000 | 0.786 |
| Logistic regression | 0.833 | 0.646 | 0.495 | 0.560 | 0.833 |
| Decision tree (unrestricted) | 0.750 | 0.429 | 0.495 | 0.459 | 1.000 |
| Random forest (100 trees) | 0.823 | 0.625 | 0.437 | 0.514 | 1.000 |

Decision-tree depth sweep:

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| Validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | 0.545 | 0.488 | 0.489 | 0.468 | 0.440 |

Validation F1 peaks at depth 6 (0.545) while training accuracy keeps rising, so the widening gap shows the tree memorising noise instead of learning patterns.
A greedy tree picks the best split at each node with no view of the future, so with enough depth it carves out tiny groups that fit individual training rows.

**Tuning** (StratifiedKFold 5 splits, shuffle, seed 42; GridSearchCV scoring F1; training rows only).

| Model | Combinations | Model fits | Best parameters | CV F1 mean | CV F1 std |
|---|---:|---:|---|---:|---:|
| Logistic regression | 5 | 25 | C = 100 | 0.507 | 0.035 |
| Random forest | 45 | 225 | max_depth 8, max_features 5, n_estimators 100 | 0.439 | 0.061 |

Logistic regression CV F1 per C: 0.01 gives 0.415, 0.1 gives 0.500, 1 gives 0.503, 10 gives 0.505, 100 gives 0.507.
Logistic regression is more consistent across folds (std 0.035 versus 0.061). That matters because a small spread means the cross-validated score is a more
reliable estimate of how the model will behave on new subscribers.

**Threshold by cost, then test.** Thresholds 0.10 to 0.90 step 0.05 on the validation set; cost = 1,200 x missed churners + 300 x needless offers.

| Model | Cheapest validation threshold | Validation cost |
|---|---:|---:|
| Random forest | 0.30 | INR 53,100 |
| Logistic regression | 0.20 | INR 56,400 |

Test set, used once. Reference policies: no action INR 123,600 (1,200 x 103 churners); offer everybody INR 113,100 (300 x 377).

| Model | TN | FP | FN | TP | Precision | Recall | F1 | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random forest @ 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | INR 54,900 |
| Logistic regression @ 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | INR 51,000 |

**Selected model: random forest.** It had the lowest validation cost (INR 53,100 against 56,400), and the choice was made on validation, not on the test result.
Logistic regression is easier to explain to the retention desk because every coefficient has a sign and a business meaning, and it was slightly cheaper on the test set,
but picking it for that reason would let the test set decide. The forest captures non-linear effects and still meets every bar:
cost INR 54,900 is 44% of the no-action cost (limit 60%, INR 74,160), recall 0.718 (at least 0.55) and F1 0.607 (at least 0.50).

**Explanation.** Top five random-forest importances: `support_calls_90d` 0.196, `recency_days` 0.091, `tenure_months` 0.082, `n_success_6m` 0.079, `hd_hours_per_week` 0.067.
Logistic regression coefficients (standardised): `support_calls_90d` +1.075 (frequent callers are frustrated and leave), `tenure_months` -0.511 (long-standing subscribers are loyal),
`n_failed_6m` +0.211 (failed recharges signal payment friction), `recency_days` +0.273 (a longer gap since the last successful recharge means higher risk).

**Persistence and isolation.** The selected pipeline is saved with `joblib.dump` to `outputs/churn_model.joblib`; reloading it reproduces the original test predictions exactly (checked: True).
`outputs/test_scores.csv` has 480 rows with `subscriber_id`, `churn_probability`, `churned`. No imputer, scaler, encoder or threshold search saw test rows.
Order of use: (1) training rows: preprocessing fit and cross-validated tuning; (2) validation rows: threshold search and model selection; (3) test rows: one final evaluation.

## Part C

**K-means** on tenure_months, hours_watched_per_week and monthly_recharge_inr of all 2,400 subscribers, standardised (`n_init=10`, seed 42).

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Inertia | 3728.2 | 2813.0 | 2193.9 | 1781.1 | 1502.5 | 1292.8 | 1191.4 |
| Silhouette | 0.420 | 0.346 | 0.340 | 0.343 | 0.344 | 0.364 | 0.336 |

Inertia always falls as K grows, because more centroids can sit closer to the points (K=8 beats K=2 by construction), so a low inertia alone proves nothing.
K=2 has the best silhouette because it separates the two broad groups (new versus long-standing subscribers), but two segments are too coarse to act on.
I chose **K=4**: the elbow flattens after it, silhouette is similar to K=3 and K=5, and four segments are interpretable.

**Segments** (labels such as 0-3 are arbitrary and carry no order).

| Segment | Size | Mean tenure | Mean weekly hours | Mean monthly recharge | Churn | Recommended action |
|---|---:|---:|---:|---:|---:|---|
| At-Risk | 784 | 6.3 | 14.9 | INR 514 | 32.8% | Early onboarding calls and auto-renew setup in the first months |
| Budget Steady | 593 | 23.6 | 7.1 | INR 301 | 22.4% | Low-cost plan, bundle an add-on offer |
| Engaged Family | 543 | 34.2 | 22.2 | INR 560 | 13.4% | Upsell HD and regional packs |
| Premium | 480 | 34.2 | 33.6 | INR 942 | 10.6% | Protect with priority support and loyalty perks |

The churn label was used only to describe segments, never to build them. `outputs/segments.csv` has 2,400 rows.

**New subscriber by hand** (tenure 4 months, 15 hours per week, monthly recharge INR 520). Scaled with the fitted scaler: (-1.206, -0.323, -0.143).
Euclidean distances to the centroids: At-Risk 0.153, Budget Steady 1.708, Engaged Family 2.094, Premium 3.117. The nearest is At-Risk, and `kmeans.predict` agrees.

**Collinearity.** Pairs with absolute correlation above 0.9: hours-HD 0.979, hours-sports 0.947, hours-channels 0.938, HD-sports 0.927, HD-channels 0.921.

**Spend model** (subscribers with churned = 0; 1,508 train rows, 378 test rows; StandardScaler then model; alpha chosen by 5-fold GridSearchCV on R2).

| Model | Best alpha | CV R2 | Test R2 | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear regression | - | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso sets exactly three coefficients to zero: `tenure_months`, `hours_watched_per_week`, `channels_watched`.
When features are strongly correlated and redundant, the L1 penalty keeps whichever of them predicts best and shrinks the others to zero, because
one of the group carries almost the same information; the dropped feature is not useless, it is replaceable.

**Stability experiment** (five 80% subsamples, seeds 0 to 4; population standard deviation, ddof=0, of the `hours_watched_per_week` coefficient on standardised data).
Linear regression 1.945, Ridge(alpha=30) 0.896 (sample standard deviation: 2.175 and 1.001). With correlated features the coefficient of any single feature swings
from sample to sample, so individual coefficients should not be read as the effect of that feature; Ridge is clearly steadier.

**Revenue at risk.** For the 480 test subscribers, `revenue_at_risk_inr = churn_probability x predicted_next_recharge_inr` (Ridge predictions for everyone).
The 15 highest are in `outputs/retention_priority.csv`. Sum of their revenue at risk: INR 8,716.53; actually churned: 12 of 15.
This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

## Part D

**Task 1, client** (`llm_client.py`, demonstrations in `demo_client.py`; `mock_llm.reset()` before each).
`call_llm(messages, temperature=0.0, max_tokens=300)` builds the headers and payload (model `openai/gpt-4o-mini`), calls `mock_llm.post`, returns text only on status 200,
retries only on 429 (at most 3 retries, waiting 0.05 x 2**n seconds before retry n), raises a clear error without retrying on 400, 401 and 404, and notes `finish_reason == "length"`.
With `LLM_MODE=live` the same function uses `requests.post` against the real URL with the key read from `LLM_API_KEY`; no key is in the code and no live call is made.

| Demonstration | Result |
|---|---|
| (a) no Authorization header / wrong URL | 401 / 404 |
| (b) `max_tokens=3` | finish_reason `length` |
| (c) no memory | alone: "I do not know your name."; with the earlier turn: "Your name is Asha." |
| (d) 30 simple calls after a reset | 3 rate-limited responses recovered, 33 calls to post in total |

**Task 2, classifier** (146 readable tickets; `ChatPromptTemplate | function | StrOutputParser`; reset before each run).

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---:|---:|---:|---:|
| Weak | 0 / 146 | 0 | 0.00% | 18 |
| Strong zero-shot | 146 / 146 | 123 | 84.25% | 18 |
| Few-shot (13 examples) | 146 / 146 | 142 | 97.26% | 18 |

Weak gets 0 valid labels because it never asks for only the label, so the model answers in a sentence. Output: `outputs/ticket_classification.csv`.
The four tickets few-shot still gets wrong are T0041, T0094, T0110 and T0136. Each mentions two intents (a recharge and a plan change; cancelling and a freezing picture;
"I do not want to cancel, but there is no signal"), and the model follows the secondary topic's keywords. Fix: add a prompt rule to label the customer's main request
(usually the action asked for) and add a few mixed-intent examples; alternatively return a primary and a secondary label.
Chain-of-thought is worth its extra tokens when an answer needs several reasoning steps (arithmetic, policy rules with exceptions);
it is not needed here because labelling a short ticket is one step and few-shot already reaches 97%.

**Task 3, extraction** (Pydantic `TicketRecord`, `PydanticOutputParser`, all 150 tickets, up to 2 retries with a `VALIDATION ERROR:` message).
Pydantic demonstrations: urgency `"3"` becomes the integer 3; `urgency=9` raises ValidationError (field `urgency`, type `less_than_equal`);
`category="refund"` raises ValidationError (field `category`, type `literal_error`).

| Outcome | Tickets |
|---|---:|
| Valid on the first attempt | 118 |
| Valid after one retry | 28 |
| manual_review | 4 (the four "..." tickets) |

32 first-attempt failures: 16 not valid JSON (12 wrapped in chatty prose and 4 unreadable tickets) and 16 valid JSON breaking the schema (6 with urgency 7, 10 with a category outside the list).
23 rate-limited responses were recovered. Among the 146 valid records, 31 have `wants_refund` true and 75 have a null `subscriber_id`.
A ticket that still fails after the retries is recorded with status `manual_review` and the run continues. In production these go to a human review queue for the support desk
together with the raw text and the last validation error, so no ticket is lost or silently dropped. Output: `outputs/ticket_extractions.jsonl`.

**Task 4, retrieval-augmented policy assistant** (`rag.py`, `part_d3_rag.py`; embedding: Chroma `ONNXMiniLM_L6_V2`, cosine distance, similarity = 1 - distance).
`chunk_text(size=400, overlap=60)` gives 13 chunks: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2.

| Retrieval on the 16 questions | Result |
|---|---|
| Answerable questions: correct file in the top 3 / top 1 | 12 of 12 / 12 of 12 |
| Answerable top-1 similarity | 0.334 to 0.637 (mean 0.514) |
| Unanswerable top-1 similarity | 0.069, -0.047, 0.295, 0.304 |
| Keyword baseline top-1 | 9 of 12 |
| Threshold (midpoint of 0.334 and 0.304) | 0.319 |
| Grounded answers containing the expected fact | 12 of 12 |
| Unanswerable questions given the exact fallback sentence | 4 of 4 |
| Ungrounded prompt | the same confident invented answer for every question |

Meaning-based search wins because the questions are worded differently from the policies ("top-up" for recharge, "cheaper pack" for a downgrade, "engineer" for technician),
so exact word overlap misses them. The unanswerable question closest to being accepted is "Is international roaming available on the mobile app?" (0.304):
it mentions an app and availability, which overlaps with the technical support policy's lines on app buffering.
The window between the lowest answerable (0.334) and the highest unanswerable (0.304) is only 0.030 wide, so the threshold has little margin and another embedding build could flip a borderline question; none flipped here.
Chunk size 200 / overlap 30: 25 chunks; the expected fact is in the top-3 chunks for 11 of 12 questions (400/60: 12 of 12) and 8 of 12 grounded answers contain it (400/60: 12 of 12).
Smaller chunks lost information because a 200-character chunk often holds only part of a sentence, so the sentence carrying the answer is split across chunks and neither matches well.
Output: `outputs/rag_eval.csv`.

**Task 5, Retention Copilot** (`copilot.py`). For each of the 15 subscribers in `outputs/retention_priority.csv`: tenure and failed recharges are read from SQLite with SQL,
the feature row is built with the shared `features.build_table` (SQL NULLs converted to NaN), the probability from `test_scores.csv` is checked against a re-score with
`outputs/churn_model.joblib` (equal to 4 decimals, asserted), the risk band is High at 0.40 or more, Medium at 0.20 or more, otherwise Low, the segment comes from `segments.csv`,
the top 3 policy chunks are retrieved, and the reply is validated by the Pydantic model `RetentionBrief` plus consistency checks (same subscriber_id and risk_band, real policy file), with the same parse-and-retry as Task 3.
If the unfiltered top 3 results do not contain the required retention policy information, the system performs a second retrieval restricted to `retention_offers_policy.txt` and records the `retrieval_fallback` status.Output: `outputs/retention_briefs.jsonl`.

Valid briefs: 15 of 15. Per risk band: High 11, Medium 4, Low 0.

Per recommended action:
- Auto-renew setup call and 7-day grace extension: 4
- Loyalty discount of 15 percent: 2
- Free add-on pack for 2 months: 5
- No retention offer: 4

Every brief carries `retention_offers_policy.txt` as its source.

| Rule (from the policy text) | Offer |
|---|---|
| High risk and 3 or more failed recharges | Auto-renew setup call and 7 day grace extension |
| Otherwise High risk with tenure of 12 months or more | Loyalty discount of 15 percent on the next three recharges |
| Otherwise High risk | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer applies |

## Limitations and Next Steps

1. **Synthetic data.** The relationships were generated by a script, so real subscribers will be messier and the numbers here will not transfer.
2. **A single time window.** One observation window (October 2025 to March 2026) and one churn month (April 2026); seasonality and drift are untested.
3. **A deterministic mock instead of a real model.** `mock_llm.py` follows prompt rules perfectly and makes the same slips on the same tickets, so the classifier, extraction and brief results show the pipeline works, not how a real model behaves.
4. **The priority list uses test-set subscribers.** Their outcomes are already known, so the list illustrates the method and is not a forward-looking evaluation.
5. **Thin retrieval-threshold margin.** The answerable and unanswerable similarity ranges are only 0.030 apart, so a different embedding build could change which questions are refused.
6. **Cost-curve flatness.** The validation cost curve is nearly flat around the optimum, so the chosen thresholds (0.30 and 0.20) are not sharply determined.
7. **Next steps.** Validate on a later month, calibrate the probabilities, test a real hosted model through `LLM_MODE=live`, enlarge the policy set and re-tune the retrieval threshold, and track offer acceptance to measure the real saving.