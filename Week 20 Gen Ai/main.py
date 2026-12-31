
# Step 1: Import required libraries

import os
import json
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types


# Step 2: Load API key from .env

base_path = Path(__file__).parent

load_dotenv(base_path / ".env")

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

if not api_key:
    raise ValueError("Gemini API key not found")

client = genai.Client(api_key=api_key)

print("Gemini API key loaded successfully")


# Step 3: Load existing golden set

with open(
    base_path / "golden_set.json",
    "r",
    encoding="utf-8-sig"
) as file:
    golden_set = json.load(file)

print("Total questions:", len(golden_set))


# Step 4: Zero-shot prompting

def zero_shot(question):
    return f"""
    Answer the following question accurately
    in 1-3 sentences.

    Question: {question}
    """


# Step 5: Few-shot prompting

def few_shot(question):
    return f"""
    Answer the following question accurately
    in 1-3 sentences.

    Example 1:

    Question: What is supervised learning?

    Answer: Supervised learning is a machine
    learning method that uses labelled data.

    Example 2:

    Question: What is overfitting?

    Answer: Overfitting occurs when a model
    performs well on training data but poorly
    on unseen data.

    Question: {question}

    Answer:
    """


# Step 6: Role prompting

def role_prompt(question):
    return f"""
    You are an expert in Generative AI
    and Large Language Models.

    Answer the following question accurately
    in 1-3 sentences.

    Question: {question}
    """


# Step 7: Generate Gemini response

def generate_answer(prompt):

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0
        )
    )

    if not response.text:
        raise RuntimeError("Gemini returned no text")

    return response.text.strip()


# Step 8: Calculate keyword coverage

def keyword_score(answer, keywords):

    answer = answer.lower()

    matched = sum(
        1 for keyword in keywords
        if keyword.lower() in answer
    )

    return (matched / len(keywords)) * 100


# Step 9: Define prompting techniques

techniques = {
    "Zero-shot": zero_shot,
    "Few-shot": few_shot,
    "Role prompting": role_prompt
}

results = []
detailed_results = []


# Step 10: Evaluate all techniques

for name, prompt_function in techniques.items():

    scores = []

    print("\nEvaluating:", name)

    for item in golden_set:

        question = item["question"]
        expected = item["expected_answer"]
        keywords = item["keywords"]

        prompt = prompt_function(question)

        answer = generate_answer(prompt)

        score = keyword_score(answer, keywords)

        scores.append(score)

        detailed_results.append({
            "Technique": name,
            "Question ID": item["id"],
            "Question": question,
            "Expected Answer": expected,
            "Generated Answer": answer,
            "Keyword Score (%)": round(score, 2)
        })

        print(
            item["id"],
            "Score:",
            round(score, 2)
        )

    average_score = sum(scores) / len(scores)

    results.append({
        "Technique": name,
        "Total Questions": len(golden_set),
        "Full Keyword Matches": sum(
            score == 100 for score in scores
        ),
        "Average Score (%)": round(average_score, 2)
    })


# Step 11: Display comparison table

df = pd.DataFrame(results)

print("\nPERFORMANCE COMPARISON")

print(df.to_string(index=False))


# Step 12: Save CSV results

df.to_csv(
    base_path / "prompt_comparison_summary.csv",
    index=False
)

pd.DataFrame(detailed_results).to_csv(
    base_path / "prompt_evaluation_results.csv",
    index=False
)


# Step 13: Visualize performance

plt.figure(figsize=(8, 5))

plt.bar(
    df["Technique"],
    df["Average Score (%)"],
    color=["royalblue", "seagreen", "mediumpurple"]
)

plt.xlabel("Prompting Techniques")
plt.ylabel("Average Keyword Score (%)")

plt.title("Gemini Prompting Techniques Comparison")

plt.ylim(0, 110)

for i, score in enumerate(df["Average Score (%)"]):
    plt.text(i, score, f"{score:.2f}%", ha="center")

plt.savefig(
    base_path / "prompt_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nEvaluation completed successfully.")
