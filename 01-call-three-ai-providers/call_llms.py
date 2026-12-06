"""Goal: get an answer from three AI providers (OpenAI, Google, Groq) with one script.

Same calls as the notebook llm_apis.ipynb, in one go, so you can see all three answers in the terminal.
Run:  uv run python call_llms.py
"""
import os
from dotenv import load_dotenv

load_dotenv("../.env")  # the course .env, one folder up


def has(key):
    if os.getenv(key):
        return True
    print(f"   skipped: {key} is empty in the course .env file\n")
    return False


print("1. OpenAI (gpt-5-nano)")
if has("OPENAI_API_KEY"):
    import openai
    response = openai.chat.completions.create(
        model="gpt-5-nano",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "can you print 10 random words?"}
        ],
        reasoning_effort="minimal"
    )
    print("  ", response.choices[0].message.content.replace("\n", " "))
    u = response.usage
    print(f"   tokens: {u.prompt_tokens} in, {u.completion_tokens} out\n")

print("2. Google (gemini-3.5-flash-lite)")
if has("GOOGLE_API_KEY"):
    from google import genai
    gemini_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=["You are a helpful assistant", "can you print 15 random words?"]
    )
    print("  ", response.text.replace("\n", " "), "\n")

print("3. Groq (llama-3.3-70b-versatile)")
if has("GROQ_API_KEY"):
    from groq import Groq
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "can you print 20 random words?"}
        ],
        model="llama-3.3-70b-versatile",
    )
    print("  ", chat_completion.choices[0].message.content.replace("\n", " "), "\n")
