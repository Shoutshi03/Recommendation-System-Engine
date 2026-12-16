"""Unit tests for content-based user profile recommendations."""

import unittest

from src.content_based.user_recommender import (
    build_user_profile_dataframe,
    build_user_profile_prompt,
    format_watched_movies,
)


class TestContentBased(unittest.TestCase):
    """Tests for user profile formatting and personalized prompt construction."""

    def test_build_user_profile_dataframe(self) -> None:
        df = build_user_profile_dataframe()
        self.assertEqual(list(df["username"]), ["Alice", "Bob"])
        self.assertIsInstance(df.loc[0, "movies"], dict)
        self.assertEqual(df.loc[0, "movies"]["Transformers: The Last Knight"], 7)

    def test_format_watched_movies(self) -> None:
        formatted = format_watched_movies({"Inception": 9, "Shrek": 8})
        self.assertIn("Movie: Inception, Rating: 9", formatted)
        self.assertIn("Movie: Shrek, Rating: 8", formatted)

    def test_build_user_profile_prompt_valid_user(self) -> None:
        df = build_user_profile_dataframe()
        prompt = build_user_profile_prompt(df, "Alice")
        rendered = prompt.format(context="Sample context", question="Action movies?")
        self.assertIn("Age: 25", rendered)
        self.assertIn("Gender: F", rendered)
        self.assertIn("Transformers: The Last Knight", rendered)

    def test_build_user_profile_prompt_unknown_user(self) -> None:
        df = build_user_profile_dataframe()
        with self.assertRaises(ValueError):
            build_user_profile_prompt(df, "UnknownUser")


if __name__ == "__main__":
    unittest.main()
