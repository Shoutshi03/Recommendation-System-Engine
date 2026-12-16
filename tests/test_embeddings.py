"""Unit tests for embeddings token filtering and generation."""

import unittest
from unittest.mock import MagicMock

import pandas as pd

from src.embeddings.embedder import count_tokens, filter_by_token_limit, generate_embeddings


class TestEmbeddings(unittest.TestCase):
    """Tests for tiktoken filtering and mocked OpenAI embedding generation."""

    def test_count_tokens(self) -> None:
        tokens = count_tokens("Hello world")
        self.assertGreater(tokens, 0)

    def test_filter_by_token_limit(self) -> None:
        df = pd.DataFrame(
            {
                "combined_info": ["short text", "word " * 100],
                "overview": ["short", "long"],
            }
        )
        filtered = filter_by_token_limit(df, max_tokens=10)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered.loc[0, "combined_info"], "short text")

    def test_generate_embeddings_with_mock_client(self) -> None:
        mock_client = MagicMock()
        mock_embedding_item = MagicMock()
        mock_embedding_item.embedding = [0.1, 0.2, 0.3]
        mock_response = MagicMock()
        mock_response.data = [mock_embedding_item]
        mock_client.embeddings.create.return_value = mock_response

        df = pd.DataFrame(
            {
                "genres": [["Action"]],
                "title": ["Test Movie"],
                "overview": ["An action-packed test."],
                "weighted_rate": [7.5],
                "combined_info": ["Title: Test Movie. Overview: An action-packed test."],
            }
        )

        embedded = generate_embeddings(df, client=mock_client)
        self.assertIn("vector", embedded.columns)
        self.assertIn("text", embedded.columns)
        self.assertNotIn("combined_info", embedded.columns)
        self.assertEqual(embedded.loc[0, "vector"], [0.1, 0.2, 0.3])


if __name__ == "__main__":
    unittest.main()
