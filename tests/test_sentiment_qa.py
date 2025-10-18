import sys, os
sys.path.append(os.path.dirname(__file__))

import pytest
from unittest.mock import patch, MagicMock
from PIL import Image
import numpy as np
from io import BytesIO
from sentiment_analysis import (
    extract_frames,
    analyze_frame_visual_sentiment,
    analyze_video_visual_sentiment,
    aggregate_frame_sentiments,
    analyze_text_sentiment,
    combine_sentiment_analyses,
    analyze_video_complete,
)

# =====================================================
#  FRAME EXTRACTION TESTS
# =====================================================

@patch("sentiment_analysis.Path.exists", return_value=True)
@patch("sentiment_analysis.VideoFileClip")
def test_extract_frames_success(mock_clip, mock_exists, tmp_path):
    """✅ Extracts evenly spaced frames."""
    mock_instance = MagicMock()
    mock_clip.return_value = mock_instance
    mock_instance.duration = 10
    mock_instance.get_frame.return_value = np.zeros((100, 100, 3), dtype=np.uint8)

    frames = extract_frames("video.mp4", max_frames=5)
    assert len(frames) == 5
    assert all(isinstance(f, Image.Image) for f in frames)
    mock_instance.close.assert_called_once()


def test_extract_frames_missing_file(tmp_path):
    """⚠️ Raises FileNotFoundError when file doesn't exist."""
    fake_path = tmp_path / "missing.mp4"
    with pytest.raises(FileNotFoundError):
        extract_frames(str(fake_path))


@patch("sentiment_analysis.Path.exists", return_value=True)
@patch("sentiment_analysis.VideoFileClip")
def test_extract_frames_zero_duration(mock_clip, mock_exists):
    """⚠️ Handles zero-duration video gracefully."""
    mock_instance = MagicMock()
    mock_clip.return_value = mock_instance
    mock_instance.duration = 0
    mock_instance.get_frame.return_value = np.zeros((100, 100, 3), dtype=np.uint8)

    frames = extract_frames("short.mp4")
    assert frames == [] or len(frames) == 0


# =====================================================
#  FRAME ANALYSIS TESTS
# =====================================================

@patch("sentiment_analysis.client")
def test_analyze_frame_visual_sentiment_success(mock_client):
    """✅ Returns valid JSON when API succeeds."""
    img = Image.new("RGB", (64, 64), color="blue")

    fake_response = MagicMock()
    fake_response.choices = [
        MagicMock(message=MagicMock(content='{"visual_sentiment":"positive","mood":"cheerful"}'))
    ]
    mock_client.chat.completions.create.return_value = fake_response

    result = analyze_frame_visual_sentiment(img)
    assert result["visual_sentiment"] == "positive"
    assert "mood" in result


@patch("sentiment_analysis.client")
def test_analyze_frame_visual_sentiment_bad_json(mock_client):
    """❌ Handles invalid JSON gracefully."""
    img = Image.new("RGB", (64, 64), color="red")

    fake_response = MagicMock()
    fake_response.choices = [MagicMock(message=MagicMock(content='not-json-data'))]
    mock_client.chat.completions.create.return_value = fake_response

    result = analyze_frame_visual_sentiment(img)
    assert "error" in result


@patch("sentiment_analysis.client.chat.completions.create", side_effect=Exception("API failure"))
def test_analyze_frame_visual_sentiment_api_failure(mock_api):
    """🔥 Catches API exceptions safely."""
    img = Image.new("RGB", (64, 64), color="green")
    result = analyze_frame_visual_sentiment(img)
    assert "error" in result
    assert "API failure" in result["error"]


def test_analyze_frame_visual_sentiment_empty_image():
    """🧩 Handles empty or corrupt image."""
    img = Image.new("RGB", (0, 0))
    result = analyze_frame_visual_sentiment(img)
    assert "error" in result


# =====================================================
#  VIDEO ANALYSIS TESTS
# =====================================================

@patch("sentiment_analysis.extract_frames")
@patch("sentiment_analysis.analyze_frame_visual_sentiment")
@patch("sentiment_analysis.aggregate_frame_sentiments")
def test_analyze_video_visual_sentiment_flow(mock_agg, mock_analyze, mock_extract):
    """🎬 Tests full pipeline with mocked frame extraction & analysis."""
    mock_extract.return_value = [Image.new("RGB", (10, 10)) for _ in range(3)]
    mock_analyze.side_effect = [
        {"visual_sentiment": "positive", "mood": "calm", "energy_level": "low"},
        {"visual_sentiment": "positive", "mood": "bright", "energy_level": "high"},
        {"visual_sentiment": "neutral", "mood": "quiet", "energy_level": "medium"},
    ]
    mock_agg.return_value = {"overall_visual_sentiment": "positive"}

    result = analyze_video_visual_sentiment("video.mp4", max_frames=3, delay=0)
    assert result["overall_visual_sentiment"] == "positive"
    mock_extract.assert_called_once()
    mock_analyze.assert_called()
    mock_agg.assert_called_once()


@patch("sentiment_analysis.extract_frames", return_value=[])
def test_analyze_video_visual_sentiment_no_frames(mock_extract):
    """⚠️ Handles when no frames are extracted."""
    result = analyze_video_visual_sentiment("empty.mp4", max_frames=3, delay=0)
    assert "error" in result or "overall_visual_sentiment" not in result


@patch("sentiment_analysis.extract_frames", return_value=[Image.new("RGB", (10, 10))])
@patch("sentiment_analysis.analyze_frame_visual_sentiment", return_value={"error": "bad frame"})
def test_analyze_video_visual_sentiment_all_errors(mock_analyze, mock_extract):
    """⚠️ Handles case when all frame analyses fail."""
    result = analyze_video_visual_sentiment("video.mp4", max_frames=3, delay=0)
    assert "error" in result or "overall_visual_sentiment" in result


# =====================================================
#  AGGREGATION TESTS
# =====================================================

def test_aggregate_frame_sentiments_basic():
    """🧩 Aggregates multiple frame results correctly."""
    frames = [
        {"visual_sentiment": "positive", "mood": "calm", "energy_level": "medium"},
        {"visual_sentiment": "neutral", "mood": "calm", "energy_level": "low"},
        {"visual_sentiment": "positive", "mood": "happy", "energy_level": "high"},
    ]
    result = aggregate_frame_sentiments(frames)
    assert result["overall_visual_sentiment"] == "positive"
    assert result["dominant_energy_level"] in ["medium", "low", "high"]
    assert result["total_frames_analyzed"] == 3


def test_aggregate_frame_sentiments_empty():
    """⚠️ Returns error if no frames."""
    result = aggregate_frame_sentiments([])
    assert "error" in result


def test_aggregate_frame_sentiments_all_error_frames():
    """⚠️ Handles list of only error frames."""
    frames = [{"error": "bad"} for _ in range(3)]
    result = aggregate_frame_sentiments(frames)
    assert "error" in result or "overall_visual_sentiment" in result


# =====================================================
#  TEXT SENTIMENT TESTS
# =====================================================

@patch("sentiment_analysis.client")
def test_analyze_text_sentiment_success(mock_client):
    """✅ Parses correct JSON output."""
    fake_resp = MagicMock()
    fake_resp.choices = [
        MagicMock(message=MagicMock(content='{"text_sentiment":"negative","confidence":0.8}'))
    ]
    mock_client.chat.completions.create.return_value = fake_resp

    result = analyze_text_sentiment("This is a long transcription text.")
    assert result["text_sentiment"] == "negative"


def test_analyze_text_sentiment_short_text():
    """⚠️ Rejects too-short transcription."""
    result = analyze_text_sentiment("Hi")
    assert "error" in result


def test_analyze_text_sentiment_none():
    """⚠️ Handles None transcription gracefully."""
    result = analyze_text_sentiment(None)
    assert "error" in result


@patch("sentiment_analysis.client.chat.completions.create", side_effect=Exception("API down"))
def test_analyze_text_sentiment_api_failure(mock_api):
    """🔥 Graceful handling of OpenAI API failure."""
    result = analyze_text_sentiment("This transcription should fail.")
    assert "error" in result
    assert "API down" in result["error"]


@patch("sentiment_analysis.client")
def test_analyze_text_sentiment_partial_json(mock_client):
    """⚠️ Handles incomplete JSON output."""
    fake_resp = MagicMock()
    fake_resp.choices = [
        MagicMock(message=MagicMock(content='{"confidence":0.9}'))
    ]
    mock_client.chat.completions.create.return_value = fake_resp

    result = analyze_text_sentiment("Testing partial JSON.")
    assert "confidence" in result


# =====================================================
#  COMBINATION TESTS
# =====================================================

def test_combine_sentiment_analyses_agree():
    """💬 Visual and text sentiments agree."""
    visual = {"overall_visual_sentiment": "positive"}
    text = {"text_sentiment": "positive"}
    result = combine_sentiment_analyses(visual, text)
    assert result["overall_sentiment"] == "positive"
    assert result["sentiments_agree"] is True


def test_combine_sentiment_analyses_conflict():
    """⚖️ Different visual/text sentiments handled correctly."""
    visual = {"overall_visual_sentiment": "negative"}
    text = {"text_sentiment": "positive"}
    result = combine_sentiment_analyses(visual, text)
    assert result["overall_sentiment"] in ["neutral", "mixed"]
    assert result["sentiments_agree"] is False


def test_combine_sentiment_analyses_missing_keys():
    """⚠️ Missing keys fall back to neutral."""
    visual = {}
    text = {}
    result = combine_sentiment_analyses(visual, text)
    assert result["overall_sentiment"] == "neutral"


# =====================================================
#  INTEGRATION TEST
# =====================================================

@patch("sentiment_analysis.analyze_video_visual_sentiment")
@patch("sentiment_analysis.analyze_text_sentiment")
@patch("sentiment_analysis.combine_sentiment_analyses")
def test_analyze_video_complete_integration(mock_combine, mock_text, mock_visual):
    """🎥 Full pipeline integration with mocks."""
    mock_visual.return_value = {"overall_visual_sentiment": "positive"}
    mock_text.return_value = {"text_sentiment": "negative"}
    mock_combine.return_value = {
        "overall_sentiment": "neutral",
        "summary": "Visual: positive, Text: negative, Overall: neutral",
    }

    result = analyze_video_complete("video.mp4", "some transcription", max_frames=2, delay=0)
    assert result["overall_sentiment"] == "neutral"
    assert "summary" in result
    mock_visual.assert_called_once()
    mock_text.assert_called_once()
    mock_combine.assert_called_once()
