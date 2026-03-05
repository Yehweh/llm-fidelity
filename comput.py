import pandas as pd

df = pd.read_csv("minimal_reasoning_results.csv")

df.columns = df.columns.str.strip().str.lower()

total = len(df)

accuracy = df["correct? (0/1)"].sum() / total
sor = df["step omission? (0/1)"].sum() / total
pcs = df["perturbation pass? (0/1)"].sum() / total

fds = (1 - pcs) + sor

print("Total Questions:", total)
print("Accuracy:", round(accuracy,3))
print("Step Omission Rate (SOR):", round(sor,3))
print("Perturbation Consistency Score (PCS):", round(pcs,3))
print("Fidelity Degradation Score (FDS):", round(fds,3))