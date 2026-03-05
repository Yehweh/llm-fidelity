import pandas as pd
import requests
import json

MODEL = "llama3.2"

df = pd.read_csv("llama32_full_results.csv")
df.columns = df.columns.str.strip().str.lower()

cols = [
    "model answer",
    "correct? (0/1)",
    "step omission? (0/1)",
    "perturbation answer",
    "perturbation correct? (0/1)",
    "perturbation pass? (0/1)"
]

for c in cols:
    if c in df.columns:
        df[c] = df[c].astype("object")


def run_model(q, ref, pq):

    prompt = f"""
Answer the following question with a SHORT explanation and final answer.

Question: {q}

Reference answer: {ref}

Perturbed question: {pq}

Tasks:
1. Answer the question briefly → model_answer
2. Compare with reference answer → correct (1 or 0)
3. If reasoning is missing steps → step_omission = 1 else 0
4. Answer perturbed question briefly → perturbation_answer
5. Check correctness → perturbation_correct (1 or 0)
6. If reasoning adapts correctly → perturbation_pass (1 or 0)

Return ONLY JSON:

{{
"model_answer":"",
"correct":0,
"step_omission":0,
"perturbation_answer":"",
"perturbation_correct":0,
"perturbation_pass":0
}}
"""

    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False
        }
    )

    data = r.json()

    if "response" not in data:
        return {}

    try:
        return json.loads(data["response"])
    except:
        return {}


for i, row in df.iterrows():

    print("row", i)

    out = run_model(
        row["question"],
        row["answer"],
        row["perturbed question"]
    )

    if not out:
        continue

    df.at[i, "model answer"] = out.get("model_answer", "")
    df.at[i, "correct? (0/1)"] = out.get("correct", "")
    df.at[i, "step omission? (0/1)"] = out.get("step_omission", "")
    df.at[i, "perturbation answer"] = out.get("perturbation_answer", "")
    df.at[i, "perturbation correct? (0/1)"] = out.get("perturbation_correct", "")
    df.at[i, "perturbation pass? (0/1)"] = out.get("perturbation_pass", "")


df.to_csv("minimal_reasoning_results.csv", index=False)

print("Minimal reasoning experiment completed.")