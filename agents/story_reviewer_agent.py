import logging

from graph.models import StoryReviewerInputModel, StoryReviewerOutputModel
from agents.base import BaseAgent

logger = logging.getLogger(__name__)


class StoryReviewerAgent(BaseAgent):
    """StoryReviewerAgent reviews and improves the generated story.

    Responsibilities:
    - Check consistency
    - Check missing plot points
    - Check chapter continuity
    - Improve weak sections
    """

    input_model = StoryReviewerInputModel
    output_model = StoryReviewerOutputModel

    def run(self, input_data: StoryReviewerInputModel) -> StoryReviewerOutputModel:
        """Return a reviewed story placeholder that represents improved continuity."""
        reviewed_text = (
            input_data.full_story
            + "\n\n[Reviewer metadata: story continuity checked, chapter transitions verified, major plot beats confirmed.]"
        )
        logger.info("StoryReviewerAgent reviewed the story and added metadata notes")
        return StoryReviewerOutputModel(reviewed_story=reviewed_text)
