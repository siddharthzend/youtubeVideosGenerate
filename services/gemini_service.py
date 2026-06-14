import logging
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from google.genai import Client

logger = logging.getLogger(__name__)


class GeminiService:
    """Service wrapper for calling Gemini through the Google GenAI SDK."""

    def __init__(self, env_path: Optional[str] = None, model: Optional[str] = None) -> None:
        env_file = Path(env_path or ".env")
        if env_file.exists():
            load_dotenv(env_file)
            logger.info("Loaded environment variables from %s", env_file)

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please add it to your .env file or environment."
            )

        self.client = Client(api_key=api_key)
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        logger.info("Using Gemini model %s", self.model)

    def invoke(self, prompt: str) -> str:
        """Invoke Gemini with a prompt and return the model text response."""
        logger.info("Invoking Gemini model %s", self.model)
        chat = self.client.chats.create(model=self.model)
        response = chat.send_message(prompt)

        raw_text = getattr(response, "text", None)
        if raw_text is None:
            raw_text = str(response)

        logger.info("Received Gemini response; length=%d", len(raw_text))
        logger.info("Raw Gemini response: %s", raw_text)
        logger.debug("Raw Gemini response (debug): %s", raw_text)
        return raw_text
