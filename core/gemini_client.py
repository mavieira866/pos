import os

from dotenv import load_dotenv
from google import genai


def create_client() -> genai.Client:
    """Cria o cliente Gemini usando variável de ambiente ou Streamlit Secrets."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        try:
            import streamlit as st

            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY não encontrada. Configure a variável de ambiente "
            "ou o arquivo .env."
        )

    return genai.Client(api_key=api_key)
