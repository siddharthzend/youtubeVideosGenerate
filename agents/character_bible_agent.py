import json
import logging
import re
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field, ValidationError
from graph.models import (
    CharacterBibleInputModel,
    CharacterBibleOutputModel,
    CharacterProfile,
)
from agents.base import BaseAgent
from services.gemini_service import GeminiService

logger = logging.getLogger(__name__)


class CharacterBibleCharacter(BaseModel):
    name: str
    character_id: Optional[str] = None
    age: str
    gender: str
    height: Optional[str] = None
    body_type: Optional[str] = None
    skin_tone: Optional[str] = None
    hair_color: Optional[str] = None
    hair_style: Optional[str] = None
    eye_color: Optional[str] = None
    face_shape: Optional[str] = None
    distinctive_features: List[str] = Field(default_factory=list)
    primary_outfit: Optional[str] = None
    secondary_outfit: Optional[str] = None
    animation_style: Optional[str] = None
    appearance: str
    personality: str
    clothing: str
    hair: str
    eyes: str
    special_traits: List[str] = Field(default_factory=list)
    relationships: List[str] = Field(default_factory=list)
    image_generation_prompt: str


class CharacterBibleResponse(BaseModel):
    characters: List[CharacterBibleCharacter]


class CharacterBibleAgent(BaseAgent):
    """CharacterBibleAgent creates permanent character profiles."""

    input_model = CharacterBibleInputModel
    output_model = CharacterBibleOutputModel

    def __init__(self, output_directory: str = "outputs") -> None:
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.debug_directory = self.output_directory / "debug"
        self.debug_directory.mkdir(parents=True, exist_ok=True)
        self.gemini = GeminiService()

    def run(self, input_data: CharacterBibleInputModel) -> CharacterBibleOutputModel:
        characters_input = [character.__dict__ for character in input_data.characters]
        story_text = input_data.story_text
        story_memory = input_data.story_memory or {}

        raw_path = self.debug_directory / "character_bible_raw.txt"
        prompt = self._build_prompt(
            characters=characters_input,
            story_text=story_text,
            story_memory=story_memory,
        )
        raw_response = self.gemini.invoke(prompt)
        raw_path.write_text(raw_response, encoding="utf-8")

        parsed = self._parse_response(raw_response)
        profiles = [self._build_profile(character) for character in parsed.characters]

        logger.info("CharacterBibleAgent built profiles for %d characters", len(profiles))
        return CharacterBibleOutputModel(character_bible=profiles)

    def _build_profile(self, character: CharacterBibleCharacter) -> CharacterProfile:
        profile = CharacterProfile(
            name=character.name,
            character_id=self._generate_character_id(character.name),
            age=character.age,
            gender=character.gender,
            height=getattr(character, "height", None),
            body_type=getattr(character, "body_type", None),
            skin_tone=getattr(character, "skin_tone", None),
            hair_color=getattr(character, "hair_color", None),
            hair_style=getattr(character, "hair_style", None),
            eye_color=getattr(character, "eye_color", None),
            face_shape=getattr(character, "face_shape", None),
            distinctive_features=getattr(character, "distinctive_features", []),
            primary_outfit=getattr(character, "primary_outfit", None),
            secondary_outfit=getattr(character, "secondary_outfit", None),
            animation_style=getattr(character, "animation_style", "Pixar 3D"),
            appearance=character.appearance,
            personality=character.personality,
            clothing=character.clothing,
            hair=character.hair,
            eyes=character.eyes,
            special_traits=character.special_traits,
            relationships=character.relationships,
            image_generation_prompt=character.image_generation_prompt,
        )
        return self._ensure_visual_defaults(profile)

    def _generate_character_id(self, name: str) -> str:
        normalized = name.strip().lower().replace(" ", "_")
        return f"char_{normalized}"

    def _ensure_visual_defaults(self, profile: CharacterProfile) -> CharacterProfile:
        if not profile.character_id:
            profile.character_id = self._generate_character_id(profile.name)
        if not profile.height:
            profile.height = "average height (5'8'' / 173 cm)"
        if not profile.body_type:
            profile.body_type = "average, athletic"
        if not profile.skin_tone:
            profile.skin_tone = "medium"
        if not profile.hair_color:
            profile.hair_color = "brown"
        if not profile.hair_style:
            profile.hair_style = "medium length, naturally styled"
        if not profile.eye_color:
            profile.eye_color = "brown"
        if not profile.face_shape:
            profile.face_shape = "oval"
        if profile.distinctive_features is None:
            profile.distinctive_features = []
        if not profile.primary_outfit:
            profile.primary_outfit = "practical, story-appropriate outfit"
        if not profile.secondary_outfit:
            profile.secondary_outfit = "alternate outfit suitable for daily wear"
        if not profile.animation_style:
            profile.animation_style = "Pixar 3D"
        return profile

    def _build_prompt(self, characters: List[dict], story_text: str, story_memory: dict) -> str:
        characters_json = json.dumps(characters, indent=2)
        memory_json = json.dumps(story_memory, indent=2)
        return (
            "Produce strict JSON only with the following schema:\n"
            "{\n"
            "  \"characters\": [\n"
            "    {\n"
            "      \"name\": \"\",\n"
            "      \"character_id\": \"\",\n"
            "      \"age\": \"\",\n"
            "      \"gender\": \"\",\n"
            "      \"height\": \"\",\n"
            "      \"body_type\": \"\",\n"
            "      \"skin_tone\": \"\",\n"
            "      \"hair_color\": \"\",\n"
            "      \"hair_style\": \"\",\n"
            "      \"eye_color\": \"\",\n"
            "      \"face_shape\": \"\",\n"
            "      \"distinctive_features\": [],\n"
            "      \"primary_outfit\": \"\",\n"
            "      \"secondary_outfit\": \"\",\n"
            "      \"animation_style\": \"Pixar 3D\",\n"
            "      \"appearance\": \"\",\n"
            "      \"personality\": \"\",\n"
            "      \"clothing\": \"\",\n"
            "      \"hair\": \"\",\n"
            "      \"eyes\": \"\",\n"
            "      \"special_traits\": [],\n"
            "      \"relationships\": [],\n"
            "      \"image_generation_prompt\": \"\"\n"
            "    }\n"
            "  ]\n"
            "}\n"
            "Create a complete visual character bible for every major character. "
            "Infer missing visual details from story context and story memory. "
            "Never leave visual fields ambiguous. "
            "Use deterministic, stable character IDs and visual descriptions so future image generations remain consistent. "
            "Maintain personality and relationships exactly as described.\n"
            "Characters:\n"
            f"{characters_json}\n"
            "Story memory:\n"
            f"{memory_json}\n"
            "Story text:\n"
            f"{story_text}\n"
            "Return valid JSON only, with no markdown fences or extra commentary."
        )

    def _parse_response(self, raw_text: str) -> CharacterBibleResponse:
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
                return CharacterBibleResponse.parse_obj(parsed)
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                logger.warning("CharacterBibleAgent parse attempt %d failed: %s", attempt_index, exc)
        raise ValueError("Unable to parse Gemini character bible response as valid JSON.") from last_error