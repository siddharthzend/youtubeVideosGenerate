from pydantic import BaseModel
from typing import List, Optional


from pydantic import Field


class CharacterMemory(BaseModel):
    name: str
    traits: List[str] = Field(default_factory=list)


class RelationshipMemory(BaseModel):
    source: str
    target: str
    description: Optional[str] = None


class LocationMemory(BaseModel):
    name: str
    description: Optional[str] = None


class MajorEventMemory(BaseModel):
    name: str
    description: Optional[str] = None
    chapter: int


class PlotThreadMemory(BaseModel):
    name: str
    description: Optional[str] = None
    introduced_in: Optional[int] = None
    resolved_in: Optional[int] = None


class StoryMemoryModel(BaseModel):
    characters: List[CharacterMemory] = Field(default_factory=list)
    relationships: List[RelationshipMemory] = Field(default_factory=list)
    locations: List[LocationMemory] = Field(default_factory=list)
    major_events: List[MajorEventMemory] = Field(default_factory=list)
    open_plot_threads: List[PlotThreadMemory] = Field(default_factory=list)
    resolved_plot_threads: List[PlotThreadMemory] = Field(default_factory=list)
