import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, ValidationError, field_validator
from agents.base import BaseAgent
from graph.models import ChapterPlannerInputModel, ChapterPlanOutputModel
from services.gemini_service import GeminiService

logger = logging.getLogger(__name__)


class StoryArc(BaseModel):
    beginning: str
    middle: str
    ending: str


class ChapterBlueprint(BaseModel):
    chapter_number: int
    title: str
    objective: str
    summary: str
    key_characters: List[str]
    locations: List[str]
    plot_threads_started: List[str]
    plot_threads_resolved: List[str]
    continuity_notes: List[str] = Field(default_factory=list)

    @field_validator("continuity_notes", mode="before")
    def normalize_continuity_notes(cls, value: Union[List[str], str, None]) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return value
        raise ValueError("continuity_notes must be a list or string")


class ChapterPlannerResponse(BaseModel):
    story_arc: StoryArc
    chapters: List[ChapterBlueprint]


class ChapterPlannerAgent(BaseAgent):
    """ChapterPlannerAgent converts an outline into a Gemini-backed story blueprint."""

    input_model = ChapterPlannerInputModel
    output_model = ChapterPlanOutputModel

    def __init__(self, output_directory: str = "outputs") -> None:
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.debug_directory = self.output_directory / "debug"
        self.debug_directory.mkdir(parents=True, exist_ok=True)
        self.gemini = GeminiService()

    def run(self, input_data: ChapterPlannerInputModel) -> ChapterPlanOutputModel:
        prompt = self._build_prompt(input_data.outline)
        raw_response = self.gemini.invoke(prompt)

        raw_path = self.debug_directory / "chapter_planner_raw.txt"
        raw_path.write_text(raw_response, encoding="utf-8")
        logger.info("Saved raw Gemini chapter planner response to %s", raw_path)

        parsed_response = self._parse_response(raw_response)

        parsed_path = self.output_directory / "chapter_plan.json"
        parsed_path.write_text(json.dumps(parsed_response.dict(), indent=2), encoding="utf-8")
        logger.info("Saved parsed chapter plan output to %s", parsed_path)

        chapter_plan = [chapter.dict() for chapter in parsed_response.chapters]
        logger.info("ChapterPlannerAgent created %d chapters", len(chapter_plan))
        return ChapterPlanOutputModel(
            story_arc=parsed_response.story_arc.dict(),
            chapter_plan=chapter_plan,
        )

    def _build_prompt(self, outline: str) -> str:
        return (
            "Produce valid JSON only with the following schema:\n"
            "{\n"
            "  \"story_arc\": {\n"
            "    \"beginning\": \"\",\n"
            "    \"middle\": \"\",\n"
            "    \"ending\": \"\"\n"
            "  },\n"
            "  \"chapters\": [\n"
            "    {\n"
            "      \"chapter_number\": 1,\n"
            "      \"title\": \"\",\n"
            "      \"objective\": \"\",\n"
            "      \"summary\": \"\",\n"
            "      \"key_characters\": [],\n"
            "      \"locations\": [],\n"
            "      \"plot_threads_started\": [],\n"
            "      \"plot_threads_resolved\": [],\n"
            "      \"continuity_notes\": []\n"
            "    }\n"
            "  ]\n"
            "}\n"
            f"Generate a 20-chapter story blueprint from this outline:\n{outline}\n"
            "Rules:\n"
            "1. Generate exactly 20 chapters.\n"
            "2. Every chapter must advance the plot.\n"
            "3. Character arcs must be distributed across chapters.\n"
            "4. Major conflicts must escalate gradually.\n"
            "5. Ending chapters must resolve all major plot threads.\n"
            "Return strict JSON only without markdown fences or extra commentary."
        )

    def _parse_response(self, raw_text: str) -> ChapterPlannerResponse:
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
                parsed_response = ChapterPlannerResponse.parse_obj(parsed)
                if len(parsed_response.chapters) != 20:
                    raise ValueError(f"Expected 20 chapters, got {len(parsed_response.chapters)}")
                return parsed_response
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                logger.warning("ChapterPlannerAgent parse attempt %d failed: %s", attempt_index, exc)
        raise ValueError("Unable to parse Gemini chapter planner response as valid JSON.") from last_error