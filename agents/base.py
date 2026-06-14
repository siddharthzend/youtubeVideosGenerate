import re

from abc import ABC, abstractmethod
from typing import Any


class BaseAgent(ABC):
    """Base class for all story generation agents.

    Each agent should define an input model, an output model, and a
    `run` method that accepts validated input and returns structured output.
    """

    input_model: Any
    output_model: Any

    @abstractmethod
    def run(self, input_data: Any) -> Any:
        """Execute the agent with the provided input.

        Args:
            input_data: Structured input matching the agent's input model.

        Returns:
            Structured output matching the agent's output model.
        """
        raise NotImplementedError

    @staticmethod
    def _strip_code_fence(text: str) -> str:
        stripped = text.strip()
        if stripped.startswith("```"):
            inner = stripped[3:]
            idx = 0
            while idx < len(inner) and inner[idx].isalpha():
                idx += 1
            inner = inner[idx:]
            if inner.startswith("\r\n"):
                inner = inner[2:]
            elif inner.startswith("\n"):
                inner = inner[1:]
            elif inner.startswith(" "):
                inner = inner.lstrip(" ")
            stripped = inner.strip()
        if stripped.endswith("```"):
            stripped = stripped[: stripped.rfind("```")].strip()
        return stripped

    @staticmethod
    def _extract_json_object(text: str) -> str:
        cleaned = BaseAgent._strip_code_fence(text)
        start = cleaned.find("{")
        if start == -1:
            raise ValueError("Could not find JSON object start in Gemini response.")

        in_string = False
        escape = False
        brace_count = 0
        for index, char in enumerate(cleaned[start:], start=start):
            if escape:
                escape = False
                continue
            if char == "\\":
                escape = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char == "{":
                brace_count += 1
            elif char == "}":
                brace_count -= 1
                if brace_count == 0:
                    return cleaned[start : index + 1]
        raise ValueError("Could not extract JSON object from Gemini response.")

    @staticmethod
    def _repair_json(text: str) -> str:
        cleaned = BaseAgent._strip_code_fence(text).strip()
        lines = cleaned.splitlines()
        repaired_lines: list[str] = []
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
