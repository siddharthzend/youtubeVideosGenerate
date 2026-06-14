import json
import logging
from pathlib import Path
from typing import Any, Dict

from graph.models import StorageInputModel, StorageOutputModel
from agents.base import BaseAgent

logger = logging.getLogger(__name__)


class StorageAgent(BaseAgent):
    """StorageAgent saves workflow outputs and metadata to disk.

    Responsibilities:
    - Save outputs
    - Save story
    - Save characters
    - Save metadata
    """

    input_model = StorageInputModel
    output_model = StorageOutputModel

    def __init__(self, output_directory: str = "outputs"):
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)

    def run(self, input_data: StorageInputModel) -> StorageOutputModel:
        """Persist placeholder artifacts to the outputs directory."""
        saved_paths: Dict[str, str] = {}

        files = {
            "outline.json": json.dumps({"outline": input_data.outline}, indent=2),
            "chapter_plan.json": json.dumps(input_data.chapter_plan, indent=2),
            "story.json": json.dumps({"story": input_data.full_story}, indent=2),
            "reviewed_story.json": json.dumps({"reviewed_story": input_data.reviewed_story}, indent=2),
            "characters.json": json.dumps(input_data.characters, indent=2),
            "character_bible.json": json.dumps(input_data.character_bible, indent=2),
            "metadata.json": json.dumps(input_data.metadata, indent=2),
        }

        for filename, content in files.items():
            path = self.output_directory / filename
            path.write_text(content, encoding="utf-8")
            saved_paths[filename] = str(path.resolve())
        logger.info("StorageAgent saved %d files to %s", len(saved_paths), self.output_directory)

        return StorageOutputModel(saved_paths=saved_paths)
