import os
import streamlit as st
from groq import Groq

MODEL_NAME = "qwen/qwen3.8-27b"
MAX_TOKENS = 2048


def _get_api_key():
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY")
        except Exception:
            key = None
    return key


def query_llm(system_prompt: str, user_prompt: str) -> str:
    api_key = _get_api_key()
    if not api_key:
        return "⚠️ GROQ_API_KEY is missing. Add it in Streamlit Cloud → App settings → Secrets."

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt[:8000]},
                {"role": "user", "content": user_prompt[:8000]},
            ],
            temperature=0.2,
            max_tokens=MAX_TOKENS,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ Groq API error: {e}"
