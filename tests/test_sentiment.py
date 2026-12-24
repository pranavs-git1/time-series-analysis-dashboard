import unittest
from unittest.mock import patch

from sentiment import _build_sentiment_example_figure, _create_sentiment_analyzer


class SentimentExampleFigureTests(unittest.TestCase):
    def test_shows_stacked_components_and_signed_compound_scores(self):
        headlines = ["Positive example headline", "Negative example headline"]
        scores = [
            {"neg": 0.0, "neu": 0.3, "pos": 0.7, "compound": 0.8},
            {"neg": 0.7, "neu": 0.3, "pos": 0.0, "compound": -0.8},
        ]

        figure = _build_sentiment_example_figure(headlines, scores)

        self.assertEqual(
            [trace.name for trace in figure.data],
            ["Negative", "Neutral", "Positive", "Compound"],
        )
        self.assertEqual(list(figure.data[-1].x), [0.8, -0.8])
        self.assertEqual(list(figure.layout.xaxis.range), [0, 1])
        self.assertEqual(list(figure.layout.xaxis2.range), [-1, 1])


class CreateSentimentAnalyzerTests(unittest.TestCase):
    def test_downloads_missing_vader_lexicon_and_retries(self):
        analyzer = object()
        with patch(
            "sentiment.SentimentIntensityAnalyzer",
            side_effect=[LookupError("missing lexicon"), analyzer],
        ) as analyzer_factory:
            with patch("sentiment.nltk.download", return_value=True) as download:
                result = _create_sentiment_analyzer()

        self.assertIs(result, analyzer)
        self.assertEqual(analyzer_factory.call_count, 2)
        download.assert_called_once_with("vader_lexicon", quiet=True)

    def test_reports_failed_lexicon_download(self):
        with patch(
            "sentiment.SentimentIntensityAnalyzer",
            side_effect=LookupError("missing lexicon"),
        ):
            with patch("sentiment.nltk.download", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "could not be downloaded"):
                    _create_sentiment_analyzer()


if __name__ == "__main__":
    unittest.main()
