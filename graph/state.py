from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LangGraphState:
    """State container for the Phase 1 story generation workflow.

    This object stores intermediate outputs and metadata as the workflow
    progresses through Planner, Chapter Planner, Writer, Reviewer,
    Character Extractor, Character Bible, and Storage agents.
    """

    title: str = ""
    genre: Optional[str] = None
    theme: Optional[str] = None
    target_size: Optional[str] = None
    target_story_lines: Optional[int] = None
    outline: Optional[str] = None
    chapter_plan: List[Dict[str, Any]] = field(default_factory=list)
    full_story: Optional[str] = None
    reviewed_story: Optional[str] = None
    characters: List[Dict[str, Any]] = field(default_factory=list)
    character_bible: List[Dict[str, Any]] = field(default_factory=list)
    image_prompts: List[Dict[str, Any]] = field(default_factory=list)
    story_qa: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def update(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
