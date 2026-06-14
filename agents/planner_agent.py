import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError
from agents.base import BaseAgent
from graph.models import PlannerInputModel, PlannerOutputModel
from services.gemini_service import GeminiService

logger = logging.getLogger(__name__)


class GeminiPlannerResponse(BaseModel):
    genre: str
    theme: str
    tone: str
    target_story_lines: int = Field(..., alias="target_story_lines")
    target_chapters: int
    main_characters_count: int
    outline: str
    story_world: str
    core_conflict: str


class PlannerAgent(BaseAgent):
    """PlannerAgent analyzes the story title and generates a Gemini-backed plan.

    Responsibilities:
    - Analyze title
    - Determine genre
    - Determine theme
    - Determine target story size
    - Generate high-level outline
    """

    input_model = PlannerInputModel
    output_model = PlannerOutputModel

    def __init__(self, output_directory: str = "outputs") -> None:
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.debug_directory = self.output_directory / "debug"
        self.debug_directory.mkdir(parents=True, exist_ok=True)
        self.gemini = GeminiService()

    def run(self, input_data: PlannerInputModel) -> PlannerOutputModel:
        prompt = self._build_prompt(input_data.title)
        raw_response = self.gemini.invoke(prompt)

        raw_path = self.debug_directory / "planner_raw.txt"
        raw_path.write_text(raw_response, encoding="utf-8")
        logger.info("Saved raw Gemini response to %s", raw_path)

        parsed_response = self._parse_response(raw_response)

        parsed_path = self.output_directory / "planner_output.json"
        parsed_path.write_text(parsed_response.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Saved parsed Gemini planner output to %s", parsed_path)

        return PlannerOutputModel(
            outline=parsed_response.outline,
            tone=parsed_response.tone,
            story_world=parsed_response.story_world,
            core_conflict=parsed_response.core_conflict,
            genre=parsed_response.genre,
            theme=parsed_response.theme,
            target_story_lines=parsed_response.target_story_lines,
            target_chapters=parsed_response.target_chapters,
            main_characters_count=parsed_response.main_characters_count,
            structured_outline=[],
        )

    def _build_prompt(self, title: str) -> str:
        return (
            "Produce valid JSON only with the following schema:\n"
            "{\n"
            "  \"genre\": \"\",\n"
            "  \"theme\": \"\",\n"
            "  \"tone\": \"\",\n"
            "  \"target_story_lines\": 500,\n"
            "  \"target_chapters\": 20,\n"
            "  \"main_characters_count\": 5,\n"
            "  \"outline\": \"\",\n"
            "  \"story_world\": \"\",\n"
            "  \"core_conflict\": \"\"\n"
            "}\n"
            f"Generate a story plan for the title: \"{title}\". "
            "Return only valid JSON with the exact fields shown. Do not add markdown, commentary, or extra keys."
        )

    def _parse_response(self, raw_text: str) -> GeminiPlannerResponse:
        last_error: Optional[Exception] = None
        attempts = [
            lambda text: self._strip_code_fence(text),
            lambda text: self._extract_json_object(text),
            lambda text: self._repair_json(text),
            lambda text: self._repair_json(self._extract_json_object(text)),
        ]
        for attempt_index, attempt_fn in enumerate(attempts, start=1):
            try:
                json_text = attempt_fn(raw_text)
                parsed_obj = json.loads(json_text)
                return GeminiPlannerResponse.parse_obj(parsed_obj)
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                logger.warning("Gemini parse attempt %d failed: %s", attempt_index, exc)
        raise ValueError("Unable to parse Gemini planner response as valid JSON.") from last_error
