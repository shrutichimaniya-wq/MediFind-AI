
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env", override=True)

API_KEY = os.getenv("GOOGLE_API_KEY")

client = genai.Client(api_key=API_KEY) if API_KEY else None

MODEL_NAME = "gemini-3.8-flash"


def is_quota_error(error):
    error_text = str(error).upper()
    return (
        "429" in error_text
        or "RESOURCE_EXHAUSTED" in error_text
        or "QUOTA" in error_text
    )


def demo_chat_answer(question, context):
    return (
        "DEMO MODE — Sample Response\n\n"
        "MediFind AI Demo: Your question was received successfully.\n\n"
        "The uploaded document contains the information that should "
        "be reviewed to answer this question accurately. Please check "
        "the relevant document section and consult a qualified "
        "healthcare professional for medical guidance.\n\n"
        "Note: This is a simulated demonstration response, "
        "not a live AI-generated medical answer."
    )


def demo_symptom_guidance(symptoms):
    return (
        "DEMO MODE — Sample Symptom Guidance\n\n"
        "Thank you for describing your symptoms.\n\n"
        "This demonstration does not diagnose medical conditions "
        "or recommend medicines. Symptoms can have different causes. "
        "Please consult a qualified healthcare professional for "
        "personalized advice.\n\n"
        "If symptoms are severe or you feel seriously unwell, "
        "seek urgent medical care.\n\n"
        "Note: This is a simulated response, not a live AI-generated answer."
    )


def generate_answer(question, context):

    if client is None:
        return demo_chat_answer(question, context)

    prompt = f"""
You are MediFind AI, a medicine information assistant.

Use ONLY the provided document context.
Do not invent medical facts.
Do not diagnose or prescribe medicines.
If information is missing, say so.
Always answer in English.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}
"""

    try:
        start_time = time.time()
        print("Gemini document request started")

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=600
            )
        )

        print(
            "Gemini document response time:",
            round(time.time() - start_time, 2),
            "seconds"
        )

        if not response.text:
            raise RuntimeError("Empty Gemini response")

        return response.text

    except Exception as e:
        if is_quota_error(e):
            print("Gemini quota exceeded. Using Demo Mode.")
            return demo_chat_answer(question, context)

        raise RuntimeError(f"Gemini API failed: {str(e)}")


def generate_symptom_guidance(symptoms):

    if client is None:
        return demo_symptom_guidance(symptoms)

    prompt = f"""
You are MediFind AI, a health information assistant.

The user has described these symptoms:
{symptoms}

Do not diagnose or prescribe medicines or dosages.
Provide general health information only.
Mention urgent warning signs when appropriate.
Encourage consultation with a qualified healthcare professional.
Always answer in English.

This is general health information, not a medical diagnosis.
"""

    try:
        start_time = time.time()
        print("Gemini symptom request started")

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=250
            )
        )

        print(
            "Gemini symptom response time:",
            round(time.time() - start_time, 2),
            "seconds"
        )

        if not response.text:
            raise RuntimeError("Empty Gemini response")

        return response.text

    except Exception as e:
        if is_quota_error(e):
            print("Gemini quota exceeded. Using Demo Mode.")
            return demo_symptom_guidance(symptoms)

        raise RuntimeError(
            f"Gemini Symptom Assistant failed: {str(e)}"
        )
