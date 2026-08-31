"""
utils/llm_client.py

Singleton Gemini client using the new google-genai SDK.
All LLM calls in this project go through here.

SDK: google-genai (new) -- NOT google-generativeai (deprecated)
Docs: https://googleapis.github.io/python-genai/

Usage:
    from utils.llm_client import get_llm
    llm = get_llm()
    result = llm.generate_json("Your prompt here")
    text   = llm.generate_text("Your prompt here")
"""

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

log = logging.getLogger("llm_client")

SYSTEM_INSTRUCTION = (
    "You are a world-class cybersecurity researcher and payment fraud expert "
    "with deep knowledge of GenAI capabilities, payment rails (UPI, card, SWIFT, "
    "ACH, BNPL), and financial crime typologies. You produce precise, "
    "technically accurate, and actionable analysis. When asked for JSON, return "
    "ONLY valid JSON with no markdown fences, no explanations."
)


class GeminiClient:
    """
    Thread-safe Gemini API wrapper using the new google-genai SDK.
    Implements retry logic, JSON extraction, and rate-limit back-off.
    """

    _instance = None  # Singleton

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY not found in environment.\n"
                "Make sure .env has: GEMINI_API_KEY=your-key"
            )

        try:
            from google import genai
            from google.genai import types
        except ImportError:
            raise ImportError(
                "google-genai not installed.\n"
                "Run: pip install google-genai"
            )

        self._genai = genai
        self._types = types
        self._client = genai.Client(api_key=api_key)
        self._model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")
        self._initialized = True

        log.info(f"Gemini client ready -- model: {self._model_name}")

    # -- JSON generation -------------------------------------------------------

    def generate_json(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_retries: int = 4,
        retry_delay: float = 5.0,
    ) -> Any:
        """
        Send a prompt and return parsed JSON.
        Uses Gemini's JSON response mode for guaranteed valid JSON.

        Returns:
            Parsed Python object (dict or list)

        Raises:
            RuntimeError: If all retries are exhausted
        """
        config = self._types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            system_instruction=SYSTEM_INSTRUCTION,
        )

        for attempt in range(1, max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model_name,
                    contents=prompt,
                    config=config,
                )
                raw = response.text.strip()
                return json.loads(raw)

            except json.JSONDecodeError:
                log.warning(f"JSON decode failed attempt {attempt}, trying extraction...")
                extracted = self._extract_json_from_text(response.text)
                if extracted is not None:
                    return extracted
                if attempt == max_retries:
                    raise RuntimeError(f"JSON extraction failed after {max_retries} attempts")

            except Exception as exc:
                err_str = str(exc).lower()
                if any(k in err_str for k in ("quota", "rate", "429", "resource_exhausted")):
                    wait = retry_delay * (2 ** (attempt - 1))
                    log.warning(f"Rate limit hit, waiting {wait:.0f}s... (attempt {attempt})")
                    time.sleep(wait)
                elif attempt < max_retries:
                    log.warning(f"LLM error attempt {attempt}/{max_retries}: {exc}")
                    time.sleep(retry_delay)
                else:
                    raise RuntimeError(f"LLM call failed after {max_retries} attempts: {exc}")

        raise RuntimeError("generate_json: exhausted all retries")

    # -- Text generation -------------------------------------------------------

    def generate_text(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_retries: int = 3,
        retry_delay: float = 5.0,
    ) -> str:
        """Send a prompt and return plain text response."""
        config = self._types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=SYSTEM_INSTRUCTION,
        )

        for attempt in range(1, max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model_name,
                    contents=prompt,
                    config=config,
                )
                return response.text.strip()

            except Exception as exc:
                err_str = str(exc).lower()
                if any(k in err_str for k in ("quota", "rate", "429", "resource_exhausted")):
                    wait = retry_delay * (2 ** (attempt - 1))
                    log.warning(f"Rate limit, waiting {wait:.0f}s...")
                    time.sleep(wait)
                elif attempt < max_retries:
                    log.warning(f"LLM error attempt {attempt}: {exc}")
                    time.sleep(retry_delay)
                else:
                    raise RuntimeError(f"LLM text call failed: {exc}")

        raise RuntimeError("generate_text: exhausted all retries")

    # -- JSON extraction fallback ----------------------------------------------

    @staticmethod
    def _extract_json_from_text(text: str) -> Any:
        """Extract JSON from markdown-fenced or embedded response."""
        # Try markdown code fence
        fence_match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\}|\[[\s\S]*?\])\s*```", text)
        if fence_match:
            try:
                return json.loads(fence_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try finding the first { or [
        for start_char, end_char in [("{", "}"), ("[", "]")]:
            start = text.find(start_char)
            end = text.rfind(end_char)
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    pass

        return None


# -- Convenience function ------------------------------------------------------

def get_llm() -> GeminiClient:
    """Get the singleton Gemini client."""
    return GeminiClient()


# -- Quick test ----------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    llm = get_llm()

    print("Testing text generation...")
    txt = llm.generate_text("Say hello in one sentence.")
    print(f"Text: {txt}\n")

    print("Testing JSON generation...")
    data = llm.generate_json(
        'Return a JSON object with key "status" = "ok" and "model" = the model name you are.'
    )
    print(f"JSON: {json.dumps(data, indent=2)}")
    print("\nGemini client working correctly! (HTTP 200 OK)")

