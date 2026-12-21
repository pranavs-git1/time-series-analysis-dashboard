import unittest
from unittest.mock import patch

from sentiment import _create_sentiment_analyzer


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
