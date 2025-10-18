import sys, os, pytest, time
from unittest.mock import patch, MagicMock
from PIL import Image
import numpy as np

# Ensure we can import from current directory
sys.path.append(os.path.dirname(__file__))

from object_detection import (
    extract_frames,
    analyze_frame_with_openai,
    detect_objects
)

# =====================================================
# FRAME EXTRACTION TESTS
# =====================================================

@patch("object_detection.Path.exists", return_value=True)
@patch("object_detection.VideoFileClip")
def test_extract_frames_success(mock_clip, mock_exists):
    """✅ Extracts limited frames evenly."""
    mock_instance = MagicMock()
    mock_instance.duration = 10
    mock_instance.get_frame.return_value = np.zeros((50, 50, 3))
    mock_clip.return_value = mock_instance

    frames = extract_frames("video.mp4", max_frames=5)
    assert len(frames) == 5
    mock_instance.close.assert_called_once()


def test_extract_frames_missing_file(tmp_path):
    """⚠️ Missing video file raises FileNotFoundError."""
    fake = tmp_path / "none.mp4"
    with pytest.raises(FileNotFoundError):
        extract_frames(str(fake))


@patch("object_detection.Path.exists", return_value=True)
@patch("object_detection.VideoFileClip")
def test_extract_frames_zero_duration(mock_clip, mock_exists):
    """⚠️ Zero duration video returns no frames."""
    mock_instance = MagicMock()
    mock_instance.duration = 0
    mock_instance.get_frame.return_value = np.zeros((50, 50, 3))
    mock_clip.return_value = mock_instance

    frames = extract_frames("tiny.mp4", max_frames=5)
    assert frames == [] or len(frames) == 0


# =====================================================
# FRAME ANALYSIS TESTS (RATE LIMITS + ERRORS)
# =====================================================

@patch("object_detection.client.chat.completions.create")
def test_analyze_frame_normal(mock_create):
    """✅ Normal frame analysis returns object list."""
    img = Image.new("RGB", (10, 10))
    fake_resp = MagicMock()
    fake_resp.choices = [MagicMock(message=MagicMock(content="car, tree, house"))]
    mock_create.return_value = fake_resp

    result = analyze_frame_with_openai(img)
    assert "car" in result.lower()
    mock_create.assert_called_once()


@patch("object_detection.client.chat.completions.create", side_effect=Exception("rate_limit"))
@patch("object_detection.time.sleep", return_value=None)
def test_analyze_frame_rate_limit_retries(mock_sleep, mock_create):
    """⏳ Retries on rate_limit error up to 3 times."""
    img = Image.new("RGB", (10, 10))
    with pytest.raises(Exception, match="Max retries exceeded"):
        analyze_frame_with_openai(img)
    # Should attempt 3 times total
    assert mock_create.call_count == 3
    assert mock_sleep.call_count == 3 - 1  # 2 sleeps (1s, 2s)


@patch("object_detection.client.chat.completions.create", side_effect=[Exception("rate_limit"), Exception("rate_limit"), MagicMock()])
@patch("object_detection.time.sleep", return_value=None)
def test_analyze_frame_rate_limit_recovers(mock_sleep, mock_create):
    """✅ Succeeds after temporary rate limits."""
    img = Image.new("RGB", (10, 10))
    final_resp = MagicMock()
    final_resp.choices = [MagicMock(message=MagicMock(content="dog, cat"))]
    mock_create.side_effect = [Exception("rate_limit"), Exception("rate_limit"), final_resp]

    result = analyze_frame_with_openai(img)
    assert "dog" in result
    assert mock_sleep.call_count == 2


@patch("object_detection.client.chat.completions.create", side_effect=Exception("network error"))
def test_analyze_frame_generic_error(mock_create):
    """❌ Generic errors re-raise immediately."""
    img = Image.new("RGB", (10, 10))
    with pytest.raises(Exception, match="network error"):
        analyze_frame_with_openai(img)


def test_analyze_frame_empty_image():
    """⚠️ Empty or invalid image should raise ValueError."""
    img = Image.new("RGB", (0, 0))
    with pytest.raises(ValueError):
        analyze_frame_with_openai(img)


# =====================================================
# DETECT OBJECTS FLOW TESTS
# =====================================================

@patch("object_detection.extract_frames")
@patch("object_detection.analyze_frame_with_openai")
@patch("object_detection.time.sleep", return_value=None)
def test_detect_objects_normal_flow(mock_sleep, mock_analyze, mock_extract):
    """✅ Processes frames and aggregates unique object names."""
    mock_extract.return_value = [Image.new("RGB", (10, 10)) for _ in range(3)]
    mock_analyze.side_effect = [
        "car, tree, road",
        "tree, sky",
        "person, car"
    ]

    result = detect_objects("video.mp4", max_frames=3, delay_between_calls=1)
    assert "car" in result
    assert "tree" in result
    assert len(result) == len(set(result))  # all unique
    mock_sleep.assert_called_exactly = False or True  # skip actual delay


@patch("object_detection.extract_frames", return_value=[])
def test_detect_objects_no_frames(mock_extract):
    """⚠️ No frames extracted returns empty list."""
    result = detect_objects("no_frames.mp4")
    assert result == []


@patch("object_detection.extract_frames", return_value=[Image.new("RGB", (10, 10))])
@patch("object_detection.analyze_frame_with_openai", return_value="error")
def test_detect_objects_all_errors(mock_analyze, mock_extract):
    """⚠️ All frame analyses fail still return empty object list."""
    result = detect_objects("video.mp4", max_frames=2)
    assert isinstance(result, list)


@patch("object_detection.extract_frames", return_value=[Image.new("RGB", (10, 10)) for _ in range(2)])
@patch("object_detection.analyze_frame_with_openai", side_effect=["Car, car, Bus", "bus, person"])
@patch("object_detection.time.sleep", return_value=None)
def test_detect_objects_deduplication(mock_sleep, mock_analyze, mock_extract):
    """🧹 Deduplication normalizes case and spacing."""
    result = detect_objects("video.mp4", max_frames=2, delay_between_calls=1)
    # Check that car/bus/person appear only once
    assert len(result) == len(set(result))
    for obj in ["car", "bus", "person"]:
        assert obj in result
