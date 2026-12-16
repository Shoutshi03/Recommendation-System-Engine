"""Unit tests for prompt engineering templates."""

import unittest

from src.prompt_engineering.prompts import (
    build_demographic_prompt,
    build_structured_prompt,
)


class TestPrompts(unittest.TestCase):
    """Tests for structured and demographic-aware prompt builders."""

    def test_build_structured_prompt(self) -> None:
        prompt = build_structured_prompt()
        self.assertEqual(set(prompt.input_variables), {"context", "question"})
        rendered = prompt.format(context="Movie A", question="Suggest a comedy")
        self.assertIn("suggest three movies", rendered)
        self.assertIn("Movie A", rendered)
        self.assertIn("Suggest a comedy", rendered)

    def test_build_demographic_prompt(self) -> None:
        prompt = build_demographic_prompt(age=18, gender="female")
        self.assertEqual(set(prompt.input_variables), {"context", "question"})
        rendered = prompt.format(context="Movie B", question="Suggest an action movie")
        self.assertIn("Age: 18", rendered)
        self.assertIn("Gender: female", rendered)
        self.assertIn("Movie B", rendered)


if __name__ == "__main__":
    unittest.main()
