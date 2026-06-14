from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class PlannerInputModel:
    title: str


@dataclass
class PlannerOutputModel:
    outline: str
    tone: Optional[str] = None
    story_world: Optional[str] = None
    core_conflict: Optional[str] = None
    genre: Optional[str] = None
    theme: Optional[str] = None
    target_story_lines: Optional[int] = None
    target_chapters: Optional[int] = None
    main_characters_count: Optional[int] = None
    structured_outline: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ChapterPlannerInputModel:
    outline: str


@dataclass
class ChapterPlanOutputModel:
    story_arc: Dict[str, str] = field(default_factory=dict)
    chapter_plan: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class StoryWriterInputModel:
    chapter_plan: List[Dict[str, str]]
    outline: str


@dataclass
class StoryWriterOutputModel:
    full_story: str


@dataclass
class StoryReviewerInputModel:
    full_story: str
    chapter_plan: List[Dict[str, str]]


@dataclass
class StoryReviewerOutputModel:
    reviewed_story: str


@dataclass
class CharacterExtractorInputModel:
    story_text: str
    story_memory: Optional[Dict[str, Any]] = None


@dataclass
class CharacterDescriptor:
    name: str
    role: str
    importance: Optional[str] = None
    first_appearance_chapter: Optional[int] = None
    relationships: List[str] = field(default_factory=list)


@dataclass
class CharacterExtractorOutputModel:
    characters: List[CharacterDescriptor] = field(default_factory=list)


@dataclass
class CharacterBibleInputModel:
    characters: List[CharacterDescriptor]
    story_text: str
    story_memory: Optional[Dict[str, Any]] = None


@dataclass
class CharacterProfile:
    name: str
    character_id: Optional[str] = None
    age: Optional[str] = None
    gender: Optional[str] = None
    height: Optional[str] = None
    body_type: Optional[str] = None
    skin_tone: Optional[str] = None
    hair_color: Optional[str] = None
    hair_style: Optional[str] = None
    eye_color: Optional[str] = None
    face_shape: Optional[str] = None
    distinctive_features: List[str] = field(default_factory=list)
    primary_outfit: Optional[str] = None
    secondary_outfit: Optional[str] = None
    animation_style: str = "Pixar 3D"
    appearance: Optional[str] = None
    personality: Optional[str] = None
    clothing: Optional[str] = None
    hair: Optional[str] = None
    eyes: Optional[str] = None
    special_traits: List[str] = field(default_factory=list)
    relationships: List[str] = field(default_factory=list)
    image_generation_prompt: Optional[str] = None


@dataclass
class CharacterBibleOutputModel:
    character_bible: List[CharacterProfile] = field(default_factory=list)


@dataclass
class StoryQAInputModel:
    story_text: str
    story_memory: Optional[Dict[str, Any]] = None
    character_bible: Optional[List[Dict[str, Any]]] = None


@dataclass
class StoryQAOutputModel:
    score: int
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)


@dataclass
class StorageInputModel:
    title: str
    outline: str
    chapter_plan: List[Dict[str, str]]
    full_story: str
    reviewed_story: str
    characters: List[Dict[str, Any]]
    character_bible: List[Dict[str, Any]]
    metadata: Dict[str, Any]


@dataclass
class StorageOutputModel:
    saved_paths: Dict[str, str] = field(default_factory=dict)
