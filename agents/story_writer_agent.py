import json
import logging
import re
from pathlib import Path
from typing import List, Optional

from memory.story_memory import StoryMemory
from pydantic import BaseModel, Field, ValidationError
from agents.base import BaseAgent
from graph.models import StoryWriterInputModel, StoryWriterOutputModel
from services.gemini_service import GeminiService

logger = logging.getLogger(__name__)


class StoryChapterResponse(BaseModel):
    chapter: int
    chapter_title: str
    chapter_text: str
    summary: str
    key_characters: List[str] = Field(default_factory=list)
    locations: List[str] = Field(default_factory=list)
    plot_threads_started: List[str] = Field(default_factory=list)
    plot_threads_resolved: List[str] = Field(default_factory=list)


class StoryWriterAgent(BaseAgent):
    """StoryWriterAgent generates the story chapter by chapter using Gemini.

    Responsibilities:
    - Generate story chapter by chapter
    - Maintain continuity
    - Produce large stories
    """

    input_model = StoryWriterInputModel
    output_model = StoryWriterOutputModel

    def __init__(self, output_directory: str = "outputs") -> None:
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.debug_directory = self.output_directory / "debug"
        self.debug_directory.mkdir(parents=True, exist_ok=True)
        self.gemini = GeminiService()

    def run(self, input_data: StoryWriterInputModel) -> StoryWriterOutputModel:
        outline = input_data.outline
        chapter_plan = input_data.chapter_plan
        previous_summaries: List[str] = []
        generated_chapters: List[dict] = []
        full_story_parts: List[str] = []

        memory = StoryMemory.load_latest(self.output_directory)
        raw_path = self.debug_directory / "story_writer_raw.txt"
        with raw_path.open("w", encoding="utf-8") as raw_file:
            for chapter_index, chapter in enumerate(chapter_plan, start=1):
                prompt = self._build_prompt(
                    outline=outline,
                    chapter_plan=chapter_plan,
                    current_chapter=chapter,
                    previous_summaries=previous_summaries,
                    memory=memory,
                )
                raw_response = self.gemini.invoke(prompt)
                raw_file.write(f"--- Chapter {chapter_index} Raw Response ---\n")
                raw_file.write(raw_response)
                raw_file.write("\n\n")

                parsed = self._parse_response(raw_response)
                generated_chapters.append(parsed.dict())
                chapter_label = chapter.get("chapter", chapter.get("chapter_number", chapter_index))
                full_story_parts.append(
                    f"Chapter {chapter_label}: {parsed.chapter_title}\n{parsed.chapter_text}"
                )
                previous_summaries.append(parsed.summary)

                memory.update_with_chapter(chapter_index, parsed.dict())
                memory.save_snapshot(self.output_directory, chapter_index)

        story_output_path = self.output_directory / "story_writer_output.json"
        story_output_path.write_text(json.dumps(generated_chapters, indent=2), encoding="utf-8")
        logger.info("Saved parsed story writer output to %s", story_output_path)

        full_story = "\n\n".join(full_story_parts)
        logger.info("StoryWriterAgent produced story text with %d chapters", len(generated_chapters))
        return StoryWriterOutputModel(full_story=full_story)

    def _build_prompt(
        self,
        outline: str,
        chapter_plan: List[dict],
        current_chapter: dict,
        previous_summaries: List[str],
        memory: StoryMemory,
    ) -> str:
        plan_json = json.dumps(chapter_plan, indent=2)
        previous_text = "\n".join(
            [f"Chapter {i + 1} summary: {summary}" for i, summary in enumerate(previous_summaries)]
        )
        memory_json = memory.memory.model_dump_json(indent=2)
        return (
            "Produce valid JSON only with the following schema:\n"
            "{\n"
            "  \"chapter\": 1,\n"
            "  \"chapter_title\": \"\",\n"
            "  \"chapter_text\": \"\",\n"
            "  \"summary\": \"\",\n"
            "  \"key_characters\": [],\n"
            "  \"locations\": [],\n"
            "  \"plot_threads_started\": [],\n"
            "  \"plot_threads_resolved\": []\n"
            "}\n"
            "Write exactly one chapter based on the following outline and chapter plan. "
            "Use prior chapter summaries and story memory to maintain long-term continuity. "
            "Identify key characters and locations in the chapter, and note any plot threads started or resolved. "
            "Write 25-30 lines for this chapter.\n"
            "Story outline:\n"
            f"{outline}\n"
            "Chapter plan:\n"
            f"{plan_json}\n"
            "Current chapter objective:\n"
            f"{current_chapter['objective']}\n"
            "Story memory:\n"
            f"{memory_json}\n"
            "Previous chapter summaries:\n"
            f"{previous_text}\n"
            "Return exactly valid JSON without markdown fences or extra commentary."
        )

    def _parse_response(self, raw_text: str) -> StoryChapterResponse:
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
                return StoryChapterResponse.parse_obj(parsed)
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                logger.warning("StoryWriterAgent parse attempt %d failed: %s", attempt_index, exc)
        raise ValueError("Unable to parse Gemini story writer response as valid JSON.") from last_error

    def _repair_json(self, text: str) -> str:
        cleaned = self._strip_code_fence(text).strip()
        lines = cleaned.splitlines()
        repaired_lines: List[str] = []
        for i, line in enumerate(lines):
            stripped = line.rstrip()
            next_line = None
            for j in range(i + 1, len(lines)):
                candidate = lines[j].lstrip()
                if candidate:
                    next_line = candidate
                    break
            if (
                next_line
                and not stripped.endswith(",")
                and not stripped.endswith("{")
                and not stripped.endswith("[")
                and re.match(r'^"[A-Za-z0-9_]+":', next_line)
                and not stripped.endswith(":")
            ):
                stripped += ","
            repaired_lines.append(stripped)
        return "\n".join(repaired_lines)
