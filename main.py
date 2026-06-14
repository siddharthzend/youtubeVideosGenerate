import argparse
import json
import logging
from pathlib import Path

from workflow import StoryGenerationWorkflow

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 story workflow with mock data.")
    parser.add_argument("--title", required=True, help="Story title to generate.")
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory to save generated outputs.",
    )
    args = parser.parse_args()

    configure_logging()
    logger.info("Starting Phase 1 workflow for title: %s", args.title)

    workflow = StoryGenerationWorkflow(output_directory=args.output_dir)
    state = workflow.run(args.title)

    saved_files = [str(Path(args.output_dir).resolve() / filename) for filename in [
        "outline.json",
        "chapter_plan.json",
        "story.json",
        "reviewed_story.json",
        "characters.json",
        "character_bible.json",
        "metadata.json",
    ]]

    print("\nWorkflow complete. Summary:")
    print(f"- Outline generated: {state.outline}")
    print(f"- Chapters generated: {len(state.chapter_plan)}")
    story_preview = state.full_story[:200].replace('\n', ' ') + ("..." if len(state.full_story or "") > 200 else "")
    print(f"- Story generated: {story_preview}")
    print(f"- Characters extracted: {[c['name'] for c in state.characters]}")
    print(f"- Files saved:")
    for path in saved_files:
        print(f"  - {path}")
    print("\nRun completed successfully.")


if __name__ == "__main__":
    main()
