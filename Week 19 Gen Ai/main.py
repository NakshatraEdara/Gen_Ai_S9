
from pathlib import Path

# Step 1: Create prompt registry
registry = Path("prompt_registry")

(registry / "system").mkdir(parents=True, exist_ok=True)
(registry / "user").mkdir(parents=True, exist_ok=True)

# Step 2: Define system prompt versions
system_v1 = """
You are a Python programming teacher.
Explain concepts in simple language.
"""

system_v2 = """
You are an expert Python programming teacher.
Provide a definition, real-world example,
Python code, output and interview questions.
"""

# Step 3: Store system prompts
(registry / "system/v1.txt").write_text(system_v1)
(registry / "system/v2.txt").write_text(system_v2)

# Step 4: Define user prompt versions
user_v1 = "Explain {topic}."

user_v2 = """
Explain {topic} for a beginner
with a practical example.
"""

# Step 5: Store user prompts
(registry / "user/v1.txt").write_text(user_v1)
(registry / "user/v2.txt").write_text(user_v2)

# Step 6: Define prompt loader
def load_prompt(prompt_type, version):
    file_path = registry / prompt_type / f"{version}.txt"
    return file_path.read_text()

# Step 7: Accept user inputs
topic = input("Enter topic: ")
sv = input("Enter system version (v1/v2): ")
uv = input("Enter user version (v1/v2): ")

# Step 8: Load selected prompts
system_prompt = load_prompt("system", sv)

user_prompt = load_prompt("user", uv)
user_prompt = user_prompt.format(topic=topic)

# Step 9: Display final prompts
print("\nSYSTEM PROMPT:")
print(system_prompt)

print("\nUSER PROMPT:")
print(user_prompt)

print("\nSelected system version:", sv)
print("Selected user version:", uv)
