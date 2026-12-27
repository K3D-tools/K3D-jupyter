from http.client import IncompleteRead
from unittest import mock

import pytest

from k3d.helpers import download


def test_failed_read_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    response = mock.MagicMock()
    response.__enter__.return_value.read.side_effect = IncompleteRead(b"solid", 995)

    with mock.patch("k3d.helpers.urlopen", return_value=response), pytest.raises(IncompleteRead):
        download("https://example.invalid/model.stl")

    assert not (tmp_path / "model.stl").exists()
