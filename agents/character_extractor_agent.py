import json
import logging
import re
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field, ValidationError
from graph.models import (
    CharacterDescriptor,
    CharacterExtractorInputModel,
    CharacterExtractorOutputModel,
)
from agents.base import BaseAgent
from services.gemini_service import GeminiService

logger = logging.getLogger(__name__)


class CharacterExtractorCharacter(BaseModel):
    name: str
    role: str
    importance: str
    first_appearance_chapter: int
    relationships: List[str] = Field(default_factory=list)


class CharacterExtractorResponse(BaseModel):
    characters: List[CharacterExtractorCharacter]


class CharacterExtractorAgent(BaseAgent):
    """CharacterExtractorAgent extracts character information from the story."""

    input_model = CharacterExtractorInputModel
    output_model = CharacterExtractorOutputModel

    def __init__(self, output_directory: str = "outputs") -> None:
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.debug_directory = self.output_directory / "debug"
        self.debug_directory.mkdir(parents=True, exist_ok=True)
        self.gemini = GeminiService()

    def run(self, input_data: CharacterExtractorInputModel) -> CharacterExtractorOutputModel:
        story_text = input_data.story_text
        story_memory = input_data.story_memory or {}

        raw_path = self.debug_directory / "character_extractor_raw.txt"
        prompt = self._build_prompt(story_text=story_text, story_memory=story_memory)
        raw_response = self.gemini.invoke(prompt)
        raw_path.write_text(raw_response, encoding="utf-8")

        parsed = self._parse_response(raw_response)
        characters = [
            CharacterDescriptor(
                name=character.name,
                role=character.role,
                importance=character.importance,
                first_appearance_chapter=character.first_appearance_chapter,
                relationships=character.relationships,
            )
            for character in parsed.characters
        ]

        logger.info("CharacterExtractorAgent extracted %d characters", len(characters))
        return CharacterExtractorOutputModel(characters=characters)

    def _build_prompt(self, story_text: str, story_memory: dict) -> str:
        memory_json = json.dumps(story_memory, indent=2)
        return (
            "Produce strict JSON only with the following schema:\n"
            "{\n"
            "  \"characters\": [\n"
            "    {\n"
            "      \"name\": \"\",\n"
            "      \"role\": \"\",\n"
            "      \"importance\": \"main|supporting|minor\",\n"
            "      \"first_appearance_chapter\": 1,\n"
            "      \"relationships\": []\n"
            "    }\n"
            "  ]\n"
            "}\n"
            "Extract every meaningful character from the story. Deduplicate names and merge aliases into a single character entry. "
            "Infer role and importance for each character. "
            "Use the story memory to preserve long-term consistency.\n"
            "Story memory:\n"
            f"{memory_json}\n"
            "Story text:\n"
            f"{story_text}\n"
            "Return valid JSON only, with no markdown fences or extra commentary."
        )

    def _parse_response(self, raw_text: str) -> CharacterExtractorResponse:
        last_error: Optional[Exception] = None
        attempts = [
            lambda text: self._strip_code_fence(text),
            lambda text: self._extract_json_object(text),
            lambda text: self._repair_json(text),
            lambda text: self._repair_json(self._extract_json_object(text)),
        ]
        for attempt_index, attempt_fn in enumerate(attempts, start=1):
            try:
                payload = attempt_fn(raw_text)
                parsed = json.loads(payload)
                return CharacterExtractorResponse.parse_obj(parsed)
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                logger.warning("CharacterExtractorAgent parse attempt %d failed: %s", attempt_index, exc)
        raise ValueError("Unable to parse Gemini character extractor response as valid JSON.") from last_error