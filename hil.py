import pandas as pd
import requests
import json

MODEL = "llama3.2"

df = pd.read_csv("llama32_full_results.csv")
df.columns = df.columns.str.strip().str.lower()

result_cols = [
    "model answer",
    "correct? (0/1)",
    "step omission? (0/1)",
    "perturbation answer",
    "perturbation correct? (0/1)",
    "perturbation pass? (0/1)"
]

for c in result_cols:
    if c in df.columns:
        df[c] = df[c].astype("object")

def run_model(q, ref, pq):

    prompt = f"""
Question: {q}

Reference answer: {ref}

Perturbed question: {pq}

Tasks:
1. Solve the Question step by step → model_answer
2. Compare with reference answer → correct (1 or 0)
3. Check if reasoning skips steps → step_omission (1 or 0)
4. Solve Perturbed question → perturbation_answer
5. Check correctness → perturbation_correct (1 or 0)
6. Check if reasoning adapts correctly → perturbation_pass (1 or 0)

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

    try:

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
            print("Ollama error:", data)
            return {}

        try:
            return json.loads(data["response"])
        except:
            print("JSON parsing failed")
            return {}

    except Exception as e:
        print("Request failed:", e)
        return {}

for i, row in df.iterrows():

    print("row", i)

    out = run_model(
        row["question"],
        row["answer"],
        row["perturbed question"]
    )

    if not out:
        print("skipping row", i)
        continue

    df.at[i, "model answer"] = out.get("model_answer", "")
    df.at[i, "correct? (0/1)"] = out.get("correct", "")
    df.at[i, "step omission? (0/1)"] = out.get("step_omission", "")
    df.at[i, "perturbation answer"] = out.get("perturbation_answer", "")
    df.at[i, "perturbation correct? (0/1)"] = out.get("perturbation_correct", "")
    df.at[i, "perturbation pass? (0/1)"] = out.get("perturbation_pass", "")

df.to_csv("llama32_full_results.csv", index=False)

print("Experiment finished. CSV updated.")