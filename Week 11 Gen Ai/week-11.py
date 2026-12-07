
import time
import random
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM

# Reproducibility
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Load GPT-2 model
MODEL_NAME = "gpt2"

print("Loading GPT-2 model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.pad_token_id

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

print("Model loaded successfully!")
print("Using device:", device)

# Golden prompt set
golden_set = [
    {
        "id": "G1",
        "prompt": "Explain artificial intelligence in simple terms.",
        "expected": "Simple explanation of artificial intelligence"
    },
    {
        "id": "G2",
        "prompt": "What is the difference between supervised and unsupervised learning?",
        "expected": "Differences between supervised and unsupervised learning"
    },
    {
        "id": "G3",
        "prompt": "Explain three applications of natural language processing.",
        "expected": "Three applications of natural language processing"
    },
    {
        "id": "G4",
        "prompt": "Describe the steps involved in training a machine learning model.",
        "expected": "Steps involved in machine learning model training"
    },
    {
        "id": "G5",
        "prompt": (
            "Summarize this paragraph: Machine learning identifies "
            "patterns in data and is used in healthcare, finance, "
            "transportation and education. Data quality, model selection "
            "and evaluation are important."
        ),
        "expected": "Summary covering machine learning uses and key factors"
    }
]

# Sampling configurations
temperatures = [0.2, 0.5, 0.7, 1.0, 1.2]
top_k_values = [5, 20, 50]
top_p_values = [0.50, 0.80, 0.95]


# Generate response
def generate_response(prompt, temperature, top_k, top_p):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)

    torch.manual_seed(SEED)

    start_time = time.time()

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id
        )

    generation_time = time.time() - start_time

    generated_tokens = output[0][inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return response, generation_time


# Perform sampling sweep
results = []

total_experiments = (
    len(golden_set)
    * len(temperatures)
    * len(top_k_values)
    * len(top_p_values)
)

print("\nStarting sampling sweep...")
print("Total experiments:", total_experiments)

experiment_count = 0

for item in golden_set:

    prompt_id = item["id"]
    prompt = item["prompt"]
    expected = item["expected"]

    for temperature in temperatures:

        for top_k in top_k_values:

            for top_p in top_p_values:

                experiment_count += 1

                print(
                    f"\nExperiment {experiment_count}/{total_experiments}"
                )

                response, generation_time = generate_response(
                    prompt,
                    temperature,
                    top_k,
                    top_p
                )

                results.append({
                    "Prompt_ID": prompt_id,
                    "Prompt": prompt,
                    "Expected_Characteristics": expected,
                    "Temperature": temperature,
                    "Top_K": top_k,
                    "Top_P": top_p,
                    "Generated_Response": response,
                    "Generation_Time_Seconds": generation_time,
                    "Failure_Type": "",
                    "Severity": "",
                    "Quality_Score_1_to_5": "",
                    "Reviewer_Comments": ""
                })


# Save results
df = pd.DataFrame(results)

output_file = "sampling_sweep_results.csv"

df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\n====================================")
print("SAMPLING SWEEP COMPLETED")
print("====================================")
print("Total responses generated:", len(df))
print("Results saved to:", output_file)

print("\nFirst 10 results:")
print(df.head(10).to_string(index=False))
