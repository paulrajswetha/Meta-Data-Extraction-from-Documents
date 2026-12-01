import os
import json
import time
import hashlib
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import APIError

load_dotenv(override=True)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
THROTTLE_SECONDS = float(os.getenv("GEMINI_THROTTLE_SECONDS", "6"))
MAX_RETRIES = 5
CACHE_DIR = "cache"

_CONVENTION_MEMORY = {}


class AgreementMetadata(BaseModel):
    date_reasoning: Optional[str] = Field(
        default=None,
        description="Brief working: which dates and durations the document gives, and how the start and end dates follow from them."
    )
    agreement_value: Optional[int] = Field(default=None, description="The monetary value or rent amount.")
    agreement_start_date: Optional[str] = Field(default=None, description="The start date in DD.MM.YYYY format.")
    agreement_end_date: Optional[str] = Field(
        default=None,
        description="The end date in DD.MM.YYYY format. Derive it exactly as the labelled examples do."
    )
    renewal_notice_days: Optional[int] = Field(default=None, description="The number of days of notice required.")
    party_one: Optional[str] = Field(
        default=None,
        description="The Lessor/Landlord/Owner, written in exactly the same form as the party names in the labelled examples."
    )
    party_two: Optional[str] = Field(
        default=None,
        description="The Lessee/Tenant/Resident, written in exactly the same form as the party names in the labelled examples."
    )


class PartyNames(BaseModel):
    party_one: Optional[str] = None
    party_two: Optional[str] = None


try:
    client = genai.Client(http_options=types.HttpOptions(api_version="v1beta"))
except Exception as e:
    print(f"Client Error: {e}")
    client = None


def _generate(prompt: str, schema=None, temperature: float = 0.0):
    config_kwargs = {"temperature": temperature, "seed": 42}
    if schema is not None:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = schema

    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            time.sleep(THROTTLE_SECONDS)
            return response
        except APIError as e:
            if e.code in (429, 500, 503) and attempt < MAX_RETRIES - 1:
                wait = 15 * (attempt + 1)
                print(f"Gemini API {e.code}; retrying in {wait}s...")
                time.sleep(wait)
                continue
            print(f"Gemini API Error: {e.code} - {e.message}")
            return None
        except Exception as e:
            print(f"Unexpected error during generation: {e}")
            return None
    return None


def _examples_block(examples: list) -> str:
    parts = []
    for i, ex in enumerate(examples, 1):
        parts.append(
            f"### Example {i}\n"
            f"Document Text:\n{ex['text']}\n\n"
            f"Expected Output:\n{json.dumps(ex['labels'], ensure_ascii=False)}\n"
        )
    return "\n".join(parts)


# Part of the cache key: editing it invalidates old cached guides.
INDUCTION_INSTRUCTIONS = """
You are analysing a labelled dataset. Below are documents and the expected annotated output for each.

For EVERY field in the expected output, find where its value comes from in the document text and compare
the exact surface form of the expected value with the text as written: what was kept, what was dropped,
which characters or punctuation were preserved or removed, how dates were derived or computed from the
text, how the notice period was derived, which amount was chosen when several appear,
which fields are sometimes not written in the text and must be computed (and how),
whether the expected party is a person or the organisation when both appear,
and exactly which leading and trailing characters of a name are kept or removed.

Write a concise numbered guide of the annotation conventions, per field, grounded ONLY in the differences
you actually observe between the document text and the expected output. Support each convention with
concrete before -> after pairs taken from the examples.
"""


def induce_conventions(examples: list) -> str:
    """Model-written guide of the annotation conventions, cached by a hash of instructions + examples."""
    if client is None or not examples:
        return ""

    block = _examples_block(examples)
    key = hashlib.sha256((INDUCTION_INSTRUCTIONS + block).encode("utf-8")).hexdigest()[:16]

    if key in _CONVENTION_MEMORY:
        return _CONVENTION_MEMORY[key]

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"conventions_{key}.txt")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            _CONVENTION_MEMORY[key] = f.read()
        return _CONVENTION_MEMORY[key]

    response = _generate(f"{INDUCTION_INSTRUCTIONS}\n{block}", schema=None, temperature=0.0)
    conventions = (response.text or "").strip() if response else ""

    if conventions:
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(conventions)
    _CONVENTION_MEMORY[key] = conventions
    return conventions


def _run_extraction(prompt: str) -> dict:
    response = _generate(prompt, schema=AgreementMetadata, temperature=0.0)
    if response is None:
        return {}
    try:
        data = response.parsed.model_dump() if response.parsed else json.loads(response.text)
    except Exception as e:
        print(f"Could not parse model output: {e}")
        return {}
    data.pop("date_reasoning", None)
    return data


def _remove_titles(data: dict) -> dict:
    """
    Semantic cleanup done by the model (no regex, no title list in code):
    it removes honorific/courtesy titles from the front of the two party names.
    """
    names = {"party_one": data.get("party_one"), "party_two": data.get("party_two")}
    if not any(names.values()):
        return data

    prompt = f"""
Below are two party names extracted from a rental agreement:
{json.dumps(names, ensure_ascii=False)}

Return the same two names with any honorific or courtesy title removed from the front of each name.
Keep every other character of the name exactly as given, including initials and punctuation.
Do not change which person or organisation is named. If a name has no such title, return it unchanged.
"""
    response = _generate(prompt, schema=PartyNames, temperature=0.0)
    if response is None:
        return data
    try:
        cleaned = response.parsed.model_dump() if response.parsed else json.loads(response.text)
    except Exception:
        return data

    for key in ("party_one", "party_two"):
        if cleaned.get(key):
            data[key] = cleaned[key].strip()
    return data


def extract_metadata(document_text: str, few_shot_examples: list = None, conventions: str = None) -> dict:
    if client is None or not document_text.strip():
        return {}

    if conventions is None and few_shot_examples:
        conventions = induce_conventions(few_shot_examples)

    conventions_text = ""
    if conventions:
        conventions_text = (
            "\n--- ANNOTATION CONVENTIONS (derived from the labelled examples) ---\n"
            f"{conventions}\n"
            "-----------------------------------------------------------------\n"
        )

    examples_text = ""
    if few_shot_examples:
        examples_text = (
            "\n--- LABELLED EXAMPLES ---\n"
            + _examples_block(few_shot_examples)
            + "-------------------------\n"
        )

    prompt = f"""
You are an expert legal data annotator. Extract the metadata from the document text provided below.

Your output must follow the same conventions, formatting, punctuation, and calculation patterns that are
demonstrated by the conventions and labelled examples. Where the conventions and examples disagree with how
the text is written in the new document, follow the examples.

Some values are not written explicitly and must be derived from other information in the document.
Derive them exactly as the labelled examples do. Return null only if the value cannot be determined.
{conventions_text}
{examples_text}

Document Text to Extract:
---
{document_text}
---
"""

    data = _run_extraction(prompt)
    if not data:
        return {}
    return _remove_titles(data)