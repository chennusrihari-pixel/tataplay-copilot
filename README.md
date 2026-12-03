# Tata Play Retention & Support Copilot

## Project Overview

This is an AI/ML-based customer retention and support capstone project for Tata Play, built using synthetic data.

The project analyzes subscriber data, predicts customer churn risk, identifies customer segments, analyzes recharge revenue, classifies support tickets, and retrieves relevant information from policy documents.

## Project Modules

### Part A – Data Foundation
- Generate synthetic subscriber, recharge, ticket, and policy data.
- Clean and prepare datasets.
- Store structured data in SQLite.

### Part B1 – Churn Prediction
- Build a machine learning churn prediction model.
- Evaluate model performance.
- Identify customers at risk of churn.

### Part B2 – Customer Segmentation
- Segment customers.
- Analyze revenue at risk.
- Generate retention priority outputs.

### Part C – SQL Analysis

Four SQL analyses:
1. Revenue by plan.
2. Subscribers who never recharged.
3. City-wise customer ranking.
4. Recharge running total.

SQL revenue results were cross-checked using Pandas.

### Part D – Support Copilot
- Zero-shot and few-shot ticket classification.
- Structured ticket extraction with validation and retries.
- Policy document retrieval using ChromaDB and TF-IDF vectors.
- Policy retrieval evaluation.
- Retention recommendation briefs.

**Verified results:**
- Zero-shot classification accuracy: 82.5%.
- Few-shot classification accuracy: 97.5%.
- Ticket extraction: 25/25 valid records.
- Policy retrieval evaluation: 16/16 passed (100%).

### Part D1 – Classification Experiment

Compared weak, zero-shot, and few-shot prompting strategies on 146 evaluation tickets.

| Strategy | Correct predictions | Result |
|---|---:|---:|
| Weak Prompt | 0/146 | 0.00% |
| Zero-Shot | 123/146 | 84.25% |
| Few-Shot | 146/146 | 100.00% |

These results apply to the evaluation dataset and do not guarantee general performance.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- SQLite
- SQL
- ChromaDB
- TF-IDF
- Mock LLM

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/chennusrihari-pixel/tataplay-copilot.git
cd tataplay-copilot
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate synthetic data

```bash
python generate_data.py
```

### 5. Run the project modules

```bash
python part_a.py
python part_b1.py
python part_b2.py
python part_c.py
python part_d.py
```

### 6. Run SQL analysis

```bash
python run_queries.py
```

### 7. Run the classification experiment

```bash
python part_d1_classify.py
```

## Project Outputs

Generated results are stored in the `outputs/` folder, including:

- Churn prediction model.
- Customer segments.
- Retention priorities.
- Ticket classifications.
- Ticket extraction results.
- Retention briefs.

## Disclaimer

This is an educational capstone project using synthetic data. It is not an official Tata Play system.