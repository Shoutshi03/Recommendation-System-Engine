"""Unit tests for data preprocessing."""

import unittest

import pandas as pd

from src.data_preprocessing.preprocessor import (
    build_combined_info,
    calculate_weighted_rate,
    parse_genres,
    preprocess_movies,
)


class TestPreprocessor(unittest.TestCase):
    """Tests for IMDb weighted rating, genre parsing, and DataFrame cleaning."""

    def test_calculate_weighted_rate_formula(self) -> None:
        rate = calculate_weighted_rate(vote_average=8.0, vote_count=90.0, min_vote_count=10.0)
        self.assertAlmostEqual(rate, 7.7, places=5)

    def test_calculate_weighted_rate_zero_total(self) -> None:
        rate = calculate_weighted_rate(vote_average=8.0, vote_count=0.0, min_vote_count=0.0)
        self.assertEqual(rate, 5.0)

    def test_parse_genres_string(self) -> None:
        raw = "[{'id': 16, 'name': 'Animation'}, {'id': 35, 'name': 'Comedy'}]"
        self.assertEqual(parse_genres(raw), ["Animation", "Comedy"])

    def test_parse_genres_list_and_nan(self) -> None:
        self.assertEqual(parse_genres([{"name": "Action"}]), ["Action"])
        self.assertEqual(parse_genres(None), [])

    def test_preprocess_movies_pipeline(self) -> None:
        df = pd.DataFrame(
            {
                "title": ["Toy Story", "Missing Overview"],
                "overview": ["A cowboy doll is jealous.", None],
                "genres": ["[{'id': 16, 'name': 'Animation'}]", "[{'id': 18, 'name': 'Drama'}]"],
                "vote_average": [7.7, 6.0],
                "vote_count": [5415, 100],
            }
        )
        processed = preprocess_movies(df)
        self.assertEqual(len(processed), 1)
        self.assertEqual(processed.loc[0, "title"], "Toy Story")
        self.assertEqual(processed.loc[0, "genres"], ["Animation"])
        self.assertIn("Title: Toy Story.", processed.loc[0, "combined_info"])

    def test_build_combined_info(self) -> None:
        row = pd.Series(
            {
                "title": "Inception",
                "overview": "Dream heist.",
                "genres": ["Action", "Sci-Fi"],
                "weighted_rate": 8.5,
            }
        )
        text = build_combined_info(row)
        self.assertEqual(
            text,
            "Title: Inception. Overview: Dream heist. Genres: Action, Sci-Fi. Rating: 8.5",
        )


if __name__ == "__main__":
    unittest.main()
