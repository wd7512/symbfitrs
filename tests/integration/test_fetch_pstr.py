"""Fetch resilience and integrity checks, with no external connection."""

import io
import urllib.error
from email.message import Message
from unittest.mock import Mock

import pytest

from bench import fetch_pstr


def test_transient_errors_retry_with_limit(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(fetch_pstr.time, "sleep", sleep)
    request = Mock(side_effect=[TimeoutError(), io.BytesIO(b"ok")])
    monkeypatch.setattr(fetch_pstr.urllib.request, "urlopen", request)
    assert fetch_pstr.download() == b"ok"
    sleep.assert_called_once_with(2)
    request.reset_mock()
    request.side_effect = TimeoutError()
    with pytest.raises(RuntimeError, match="PSTR input unavailable"):
        fetch_pstr.download()
    assert request.call_count == 3


def test_permanent_failure_and_wrong_digest_stop_immediately(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_pstr, "ROOT", tmp_path)
    request = Mock(
        side_effect=urllib.error.HTTPError(fetch_pstr.URL, 403, "Forbidden", Message(), None)
    )
    monkeypatch.setattr(fetch_pstr.urllib.request, "urlopen", request)
    with pytest.raises(urllib.error.HTTPError):
        fetch_pstr.main()
    request.assert_called_once()
    request.reset_mock()
    request.side_effect = [io.BytesIO(b"wrong content")]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch_pstr.main()
    request.assert_called_once()
    assert not list(tmp_path.iterdir())
