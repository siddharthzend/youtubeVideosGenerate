import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError
from agents.base import BaseAgent
from graph.models import StoryQAInputModel, StoryQAOutputModel
from services.gemini_service import GeminiService

logger = logging.getLogger(__name__)


class StoryQAResponse(BaseModel):
    score: int = Field(..., ge=0, le=100)
    issues: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


class StoryQAAgent(BaseAgent):
    """StoryQAAgent validates story quality and consistency using Gemini."""

    input_model = StoryQAInputModel
    output_model = StoryQAOutputModel

    def __init__(self, output_directory: str = "outputs") -> None:
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.debug_directory = self.output_directory / "debug"
        self.debug_directory.mkdir(parents=True, exist_ok=True)
        self.gemini = GeminiService()

    def run(self, input_data: StoryQAInputModel) -> StoryQAOutputModel:
        prompt = self._build_prompt(
            story_text=input_data.story_text,
            story_memory=input_data.story_memory or {},
            character_bible=input_data.character_bible or [],
        )
        raw_response = self.gemini.invoke(prompt)

        raw_path = self.debug_directory / "story_qa_raw.txt"
        raw_path.write_text(raw_response, encoding="utf-8")

        qa_output = self._parse_response(raw_response)

        output_path = self.output_directory / "story_qa.json"
        output_path.write_text(json.dumps(qa_output.dict(), indent=2), encoding="utf-8")
        logger.info("Saved StoryQA output to %s", output_path)

        return StoryQAOutputModel(
            score=qa_output.score,
            issues=qa_output.issues,
            warnings=qa_output.warnings,
            recommendations=qa_output.recommendations,
        )

    def _build_prompt(
        self,
        story_text: str,
        story_memory: Dict[str, Any],
        character_bible: List[Dict[str, Any]],
    ) -> str:
        memory_json = json.dumps(story_memory, indent=2)
        character_bible_json = json.dumps(character_bible, indent=2)
        return (
            "Produce strict JSON only with the following schema:\n"
            "{\n"
            "  \"score\": 0,\n"
            "  \"issues\": [],\n"
            "  \"warnings\": [],\n"
            "  \"recommendations\": []\n"
            "}\n"
            "Review the story for the following categories:\n"
            "1. Character consistency\n"
            "2. Plot holes\n"
            "3. Unresolved plot threads\n"
            "4. Timeline issues\n"
            "5. Character resurrection errors\n"
            "6. Location continuity\n"
            "Use the story memory and character bible to verify long-term consistency. "
            "Provide a score from 0 to 100, a list of issues, warnings, and concrete recommendations. "
            "Return only valid JSON with the exact fields shown. Do not add markdown fences or commentary.\n"
            "Story memory:\n"
            f"{memory_json}\n"
            "Character bible:\n"
            f"{character_bible_json}\n"
            "Story text:\n"
            f"{story_text}\n"
        )

    def _parse_response(self, raw_text: str) -> StoryQAResponse:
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
                return StoryQAResponse.parse_obj(parsed)
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                logger.warning("StoryQAAgent parse attempt %d failed: %s", attempt_index, exc)
        raise ValueError("Unable to parse Gemini StoryQA response as valid JSON.") from last_error
