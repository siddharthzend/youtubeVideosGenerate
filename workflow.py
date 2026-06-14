import logging
from pathlib import Path
from typing import List, Optional

from memory.story_memory import StoryMemory
from graph.models import (
    ChapterPlannerInputModel,
    ChapterPlanOutputModel,
    CharacterBibleInputModel,
    CharacterDescriptor,
    CharacterExtractorInputModel,
    CharacterImagePromptInputModel,
    CharacterImagePromptOutputModel,
    PlannerInputModel,
    PlannerOutputModel,
    StoryQAInputModel,
    StoryQAOutputModel,
    StoryReviewerInputModel,
    StoryReviewerOutputModel,
    StoryWriterInputModel,
    StoryWriterOutputModel,
)
from graph.state import LangGraphState
from agents.chapter_planner_agent import ChapterPlannerAgent
from agents.character_bible_agent import CharacterBibleAgent
from agents.character_extractor_agent import CharacterExtractorAgent
from agents.character_image_prompt_agent import CharacterImagePromptAgent
from agents.planner_agent import PlannerAgent
from agents.story_qa_agent import StoryQAAgent
from agents.story_reviewer_agent import StoryReviewerAgent
from agents.story_writer_agent import StoryWriterAgent
from agents.storage_agent import StorageAgent
from graph.models import StorageInputModel

logger = logging.getLogger(__name__)

try:
    from langgraph import Graph, Node
except ImportError:  # pragma: no cover
    class Node:
        def __init__(self, name: str, handler: callable) -> None:
            self.name = name
            self.handler = handler

        def execute(self, *args, **kwargs):
            return self.handler(*args, **kwargs)


    class Graph:
        def __init__(self, nodes: List[Node]) -> None:
            self.nodes = nodes

        def run(self, *args, **kwargs):
            results = {}
            for node in self.nodes:
                results[node.name] = node.execute(*args, **kwargs)
            return results


class StoryGenerationWorkflow:
    """Workflow container for the Phase 1 story generation pipeline."""

    def __init__(self, output_directory: str = "outputs"):
        self.output_directory = output_directory
        self.state = LangGraphState()
        self.planner = PlannerAgent(output_directory=output_directory)
        self.chapter_planner = ChapterPlannerAgent(output_directory=output_directory)
        self.story_writer = StoryWriterAgent(output_directory=output_directory)
        self.story_reviewer = StoryReviewerAgent()
        self.character_extractor = CharacterExtractorAgent(output_directory=output_directory)
        self.character_bible = CharacterBibleAgent(output_directory=output_directory)
        self.character_image_prompt = CharacterImagePromptAgent(output_directory=output_directory)
        self.story_qa = StoryQAAgent(output_directory=output_directory)
        self.storage = StorageAgent(output_directory=output_directory)
        self.graph = self._build_graph()

    def _build_graph(self) -> Graph:
        """Builds a placeholder LangGraph graph with all workflow nodes."""
        return Graph(
            nodes=[
                Node("PlannerAgent", self.execute_planner),
                Node("ChapterPlannerAgent", self.execute_chapter_planner),
                Node("StoryWriterAgent", self.execute_story_writer),
                Node("StoryReviewerAgent", self.execute_story_reviewer),
                Node("CharacterExtractorAgent", self.execute_character_extractor),
                Node("CharacterBibleAgent", self.execute_character_bible),
                Node("CharacterImagePromptAgent", self.execute_character_image_prompt),
                Node("StoryQAAgent", self.execute_story_qa),
                Node("StorageAgent", self.execute_storage),
            ]
        )

    def execute_planner(self, title: str) -> PlannerOutputModel:
        self.state.title = title
        planner_output = self.planner.run(PlannerInputModel(title=title))
        self.state.outline = planner_output.outline
        self.state.genre = planner_output.genre
        self.state.theme = planner_output.theme
        self.state.target_size = None
        self.state.target_story_lines = planner_output.target_story_lines
        logger.info("Workflow PlannerAgent completed")
        return planner_output

    def execute_chapter_planner(self, title: str) -> ChapterPlanOutputModel:
        chapter_plan = self.chapter_planner.run(
            ChapterPlannerInputModel(outline=self.state.outline or "")
        )
        self.state.chapter_plan = chapter_plan.chapter_plan
        logger.info("Workflow ChapterPlannerAgent completed")
        return chapter_plan

    def execute_story_writer(self, title: str) -> StoryWriterOutputModel:
        story_output = self.story_writer.run(
            StoryWriterInputModel(
                chapter_plan=self.state.chapter_plan,
                outline=self.state.outline or "",
            )
        )
        self.state.full_story = story_output.full_story
        logger.info("Workflow StoryWriterAgent completed")
        return story_output

    def execute_story_reviewer(self, title: str) -> StoryReviewerOutputModel:
        review_output = self.story_reviewer.run(
            StoryReviewerInputModel(
                full_story=self.state.full_story or "",
                chapter_plan=self.state.chapter_plan,
            )
        )
        self.state.reviewed_story = review_output.reviewed_story
        logger.info("Workflow StoryReviewerAgent completed")
        return review_output

    def execute_character_extractor(self, title: str):
        extractor_output = self.character_extractor.run(
            CharacterExtractorInputModel(
                story_text=self.state.reviewed_story or "",
                story_memory=StoryMemory.load_latest(Path(self.output_directory)).memory.model_dump(),
            )
        )
        self.state.characters = [
            c.__dict__ for c in extractor_output.characters
        ]
        logger.info("Workflow CharacterExtractorAgent completed")
        return extractor_output

    def execute_character_bible(self, title: str):
        bible_output = self.character_bible.run(
            CharacterBibleInputModel(
                characters=[
                    CharacterDescriptor(**character)
                    for character in self.state.characters
                ],
                story_text=self.state.reviewed_story or "",
                story_memory=StoryMemory.load_latest(Path(self.output_directory)).memory.model_dump(),
            )
        )
        self.state.character_bible = [
            profile.__dict__ for profile in bible_output.character_bible
        ]
        logger.info("Workflow CharacterBibleAgent completed")
        return bible_output

    def execute_character_image_prompt(self, title: str) -> CharacterImagePromptOutputModel:
        prompt_output = self.character_image_prompt.run(
            CharacterImagePromptInputModel(
                character_bible=self.state.character_bible,
            )
        )
        self.state.image_prompts = prompt_output.image_prompts
        logger.info("Workflow CharacterImagePromptAgent completed")
        return prompt_output

    def execute_story_qa(self, title: str) -> StoryQAOutputModel:
        qa_output = self.story_qa.run(
            StoryQAInputModel(
                story_text=self.state.reviewed_story or "",
                story_memory=StoryMemory.load_latest(Path(self.output_directory)).memory.model_dump(),
                character_bible=self.state.character_bible,
            )
        )
        self.state.story_qa = {
            "score": qa_output.score,
            "issues": qa_output.issues,
            "warnings": qa_output.warnings,
            "recommendations": qa_output.recommendations,
        }
        logger.info("Workflow StoryQAAgent completed")
        return qa_output

    def execute_storage(self, title: str):
        storage_output = self.storage.run(
            StorageInputModel(
                title=self.state.title,
                outline=self.state.outline or "",
                chapter_plan=self.state.chapter_plan,
                full_story=self.state.full_story or "",
                reviewed_story=self.state.reviewed_story or "",
                characters=self.state.characters,
                character_bible=self.state.character_bible,
                metadata={
                    "genre": self.state.genre,
                    "theme": self.state.theme,
                    "target_size": self.state.target_size,
                },
            )
        )
        logger.info("Workflow StorageAgent completed")
        return storage_output

    def run(self, title: str) -> LangGraphState:
        """Execute the full workflow from title to persisted outputs."""
        self.execute_planner(title)
        self.execute_chapter_planner(title)
        self.execute_story_writer(title)
        self.execute_story_reviewer(title)
        self.execute_character_extractor(title)
        self.execute_character_bible(title)
        self.execute_story_qa(title)
        self.execute_storage(title)
        logger.info("Workflow run completed for title '%s'", title)
        return self.state
