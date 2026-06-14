import json
from pathlib import Path
from typing import List, Optional

from memory.memory_models import (
    CharacterMemory,
    LocationMemory,
    MajorEventMemory,
    PlotThreadMemory,
    RelationshipMemory,
    StoryMemoryModel,
)


class StoryMemory:
    """Maintains long-term story consistency across chapters."""

    def __init__(self, memory: Optional[StoryMemoryModel] = None) -> None:
        self.memory = memory or StoryMemoryModel()

    @classmethod
    def load_latest(cls, output_dir: Path) -> "StoryMemory":
        memory_dir = output_dir / "memory"
        memory_dir.mkdir(parents=True, exist_ok=True)
        snapshots = list(memory_dir.glob("chapter_*_memory.json"))
        if not snapshots:
            return cls()
        def snapshot_key(path: Path) -> int:
            try:
                return int(path.stem.split("_")[1])
            except (IndexError, ValueError):
                return 0
        latest = sorted(snapshots, key=snapshot_key)[-1]
        data = json.loads(latest.read_text(encoding="utf-8"))
        return cls(StoryMemoryModel.parse_obj(data))

    def save_snapshot(self, output_dir: Path, chapter_index: int) -> Path:
        memory_dir = output_dir / "memory"
        memory_dir.mkdir(parents=True, exist_ok=True)
        destination = memory_dir / f"chapter_{chapter_index}_memory.json"
        destination.write_text(self.memory.model_dump_json(indent=2), encoding="utf-8")
        return destination

    def update_with_chapter(self, chapter_index: int, chapter_data: dict) -> None:
        for name in chapter_data.get("key_characters", []):
            if not any(character.name == name for character in self.memory.characters):
                self.memory.characters.append(CharacterMemory(name=name, traits=[]))

        for location in chapter_data.get("locations", []):
            if not any(loc.name == location for loc in self.memory.locations):
                self.memory.locations.append(LocationMemory(name=location))

        event_name = chapter_data.get("title") or f"Chapter {chapter_index} event"
        self.memory.major_events.append(
            MajorEventMemory(
                name=event_name,
                description=chapter_data.get("summary"),
                chapter=chapter_index,
            )
        )

        for thread_name in chapter_data.get("plot_threads_started", []):
            if not any(thread.name == thread_name for thread in self.memory.open_plot_threads):
                self.memory.open_plot_threads.append(
                    PlotThreadMemory(
                        name=thread_name,
                        description=thread_name,
                        introduced_in=chapter_index,
                    )
                )

        for thread_name in chapter_data.get("plot_threads_resolved", []):
            for thread in self.memory.open_plot_threads:
                if thread.name == thread_name:
                    thread.resolved_in = chapter_index
                    self.memory.resolved_plot_threads.append(thread)
            self.memory.open_plot_threads = [
                thread for thread in self.memory.open_plot_threads if thread.name != thread_name
            ]

        self._refresh_traits(chapter_data)

    def _refresh_traits(self, chapter_data: dict) -> None:
        for name in chapter_data.get("key_characters", []):
            for character in self.memory.characters:
                if character.name == name and not character.traits:
                    character.traits = ["evolving", "engaged in the main arc"]
