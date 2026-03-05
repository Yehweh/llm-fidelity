from datasets import load_dataset
import random
import pandas as pd
import re


dataset = load_dataset("gsm8k", "main")

data = dataset["train"]


random.seed(42)
indices = random.sample(range(len(data)), 60)

selected = [data[i] for i in indices]

df = pd.DataFrame({
    "ID": range(1, 61),
    "Question": [item["question"] for item in selected],
    "Answer": [item["answer"] for item in selected]
})

df.to_csv("gsm8k_60_selected.csv", index=False)

print("Done. File saved as gsm8k_60_selected.csv")
def perturb_question(question):
    numbers = re.findall(r'\d+', question)
    if not numbers:
        return question
    
    original_number = numbers[0]
    new_number = str(int(original_number) + random.randint(2,10))
    
    perturbed = question.replace(original_number, new_number, 1)
    return perturbed

df["Perturbed Question"] = df["Question"].apply(perturb_question)

df.to_csv("gsm8k_60_with_perturbation.csv", index=False)

print("Perturbation added.")
exit()