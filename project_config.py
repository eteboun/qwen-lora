"""Configuration shared by the project entry points."""

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MBPP_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"

SYSTEM_PROMPT = """You are a Python programming assistant.
Write correct, executable Python code that solves the given task.
Return only Python source code.
Do not include Markdown code fences, explanations, tests, example calls, or print statements."""
