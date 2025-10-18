import pytest
from unittest.mock import patch, MagicMock
from transcription import transcribe_video


# ---------------------------------------------------------------------
# SUCCESS CASES
# ---------------------------------------------------------------------

@patch("transcription.VideoFileClip")
@patch("transcription.client")
def test_transcribe_video_success(mock_client, mock_clip, tmp_path):
    """✅ Test normal transcription flow."""
    mock_clip_instance = MagicMock()
    mock_clip.return_value = mock_clip_instance
    mock_clip_instance.audio.write_audiofile.return_value = None

    mock_transcription = MagicMock()
    mock_transcription.text = "This is the transcription result."
    mock_client.audio.transcriptions.create.return_value = mock_transcription

    # Execute function
    result = transcribe_video("fake_video.mp4")

    # Validate behavior
    mock_clip.assert_called_once_with("fake_video.mp4")
    mock_clip_instance.audio.write_audiofile.assert_called_once()
    mock_clip_instance.close.assert_called_once()
    mock_client.audio.transcriptions.create.assert_called_once()
    assert result == "This is the transcription result."


# ---------------------------------------------------------------------
# EDGE CASES
# ---------------------------------------------------------------------

def test_transcribe_video_missing_file(tmp_path):
    """⚠️ Test handling when video file does not exist."""
    fake_path = tmp_path / "nonexistent.mp4"
    with pytest.raises(FileNotFoundError):
        transcribe_video(str(fake_path))


@patch("transcription.VideoFileClip", side_effect=OSError("Corrupted video file"))
def test_transcribe_video_corrupted_file(mock_clip):
    """🚫 Test corrupted or unreadable video file."""
    with pytest.raises(OSError):
        transcribe_video("corrupted.mp4")


@patch("transcription.VideoFileClip")
@patch("transcription.client")
def test_transcribe_video_api_failure(mock_client, mock_clip):
    """🔥 Test when OpenAI API call fails."""
    # Mock clip extraction successfully
    mock_clip_instance = MagicMock()
    mock_clip.return_value = mock_clip_instance
    mock_clip_instance.audio.write_audiofile.return_value = None

    # Simulate OpenAI API failure
    mock_client.audio.transcriptions.create.side_effect = Exception("API down")

    with pytest.raises(Exception) as exc_info:
        transcribe_video("video.mp4")

    assert "API down" in str(exc_info.value)


@patch("transcription.VideoFileClip")
@patch("transcription.client")
def test_transcribe_video_empty_transcription(mock_client, mock_clip):
    """🧩 Test case where transcription text is empty or whitespace."""
    mock_clip_instance = MagicMock()
    mock_clip.return_value = mock_clip_instance
    mock_clip_instance.audio.write_audiofile.return_value = None

    mock_transcription = MagicMock()
    mock_transcription.text = "   "
    mock_client.audio.transcriptions.create.return_value = mock_transcription

    result = transcribe_video("video.mp4")
    # Function still returns empty string (strip removes spaces)
    assert result == ""


@patch("transcription.VideoFileClip")
@patch("transcription.client")
def test_transcribe_video_resource_cleanup(mock_client, mock_clip):
    """🧹 Ensure video clip is closed even if an error occurs."""
    mock_clip_instance = MagicMock()
    mock_clip.return_value = mock_clip_instance
    mock_clip_instance.audio.write_audiofile.side_effect = Exception("Write failed")

    with pytest.raises(Exception):
        transcribe_video("broken.mp4")

    # Confirm clip was closed properly despite failure
    mock_clip_instance.close.assert_called_once()
