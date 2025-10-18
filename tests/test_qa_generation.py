import pytest
import json
from unittest.mock import patch, MagicMock
from qa_generation import generate_qa_pairs, validate_qa_pairs


# ---------------------------------------------------------------------
# SUCCESS CASES
# ---------------------------------------------------------------------

@patch("qa_generation.client")
def test_generate_qa_pairs_success(mock_client):
    """✅ Normal case where API returns valid JSON."""
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(message=MagicMock(content=json.dumps({
            "qa_pairs": [
                {"question": "Q1", "answer": "A1", "difficulty": "easy"},
                {"question": "Q2", "answer": "A2", "difficulty": "medium"}
            ]
        })))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    transcription = "This is a long enough transcription text for testing purposes."
    result = generate_qa_pairs(transcription, num_pairs=2)

    assert isinstance(result, list)
    assert len(result) == 2
    assert all("question" in q and "answer" in q for q in result)


# ---------------------------------------------------------------------
# EDGE CASES: INPUT VALIDATION
# ---------------------------------------------------------------------

def test_transcription_too_short():
    """⚠️ Should handle short or empty transcription gracefully."""
    result = generate_qa_pairs("short text", num_pairs=3)
    assert result == []  # returns empty list, no crash


def test_transcription_none():
    """⚠️ None transcription should return empty list."""
    result = generate_qa_pairs(None, num_pairs=5)
    assert result == []


def test_zero_pairs_request(monkeypatch):
    """🧩 Asking for 0 pairs still triggers model request."""
    transcription = "This is a sufficiently long transcription text."
    with patch("qa_generation.client") as mock_client:
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content=json.dumps({"qa_pairs": []})))
        ]
        mock_client.chat.completions.create.return_value = mock_response

        result = generate_qa_pairs(transcription, num_pairs=0)
        assert isinstance(result, list)
        assert len(result) == 0


# ---------------------------------------------------------------------
# EDGE CASES: MALFORMED API RESPONSE
# ---------------------------------------------------------------------

@patch("qa_generation.client")
def test_generate_qa_pairs_invalid_json(mock_client):
    """🚫 API returns malformed JSON -> should handle JSONDecodeError."""
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content="not a json"))]
    mock_client.chat.completions.create.return_value = mock_response

    result = generate_qa_pairs("valid transcription long enough", num_pairs=3)
    assert result == []


@patch("qa_generation.client")
def test_generate_qa_pairs_missing_qa_pairs_key(mock_client):
    """⚠️ API returns JSON without qa_pairs key -> should return empty list."""
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(message=MagicMock(content=json.dumps({"something_else": []})))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    result = generate_qa_pairs("long transcription text", num_pairs=3)
    assert result == []


@patch("qa_generation.client")
def test_generate_qa_pairs_exception(mock_client):
    """🔥 API call raises unexpected error."""
    mock_client.chat.completions.create.side_effect = Exception("API failure")
    result = generate_qa_pairs("long transcription text", num_pairs=3)
    assert result == []  # gracefully handled


# ---------------------------------------------------------------------
# VALIDATION FUNCTION TESTS
# ---------------------------------------------------------------------

def test_validate_qa_pairs_valid_list():
    """✅ Proper QA list passes validation."""
    qa_pairs = [
        {"question": "What?", "answer": "Something", "difficulty": "easy"},
        {"question": "Why?", "answer": "Because", "difficulty": "medium"}
    ]
    assert validate_qa_pairs(qa_pairs) is True


def test_validate_qa_pairs_empty_list():
    """⚠️ Empty list should fail validation."""
    assert validate_qa_pairs([]) is False


def test_validate_qa_pairs_not_a_list():
    """🚫 Non-list inputs should fail validation."""
    assert validate_qa_pairs("not a list") is False


def test_validate_qa_pairs_missing_keys():
    """⚠️ Missing required fields should fail."""
    bad_list = [{"question": "Only question"}, {"answer": "Only answer"}]
    assert validate_qa_pairs(bad_list) is False


def test_validate_qa_pairs_wrong_types():
    """🚫 Non-string values in QA pairs should fail."""
    bad_list = [{"question": 123, "answer": 456}]
    assert validate_qa_pairs(bad_list) is False


def test_validate_qa_pairs_empty_fields():
    """⚠️ Empty string fields should fail."""
    bad_list = [{"question": "", "answer": ""}]
    assert validate_qa_pairs(bad_list) is False
