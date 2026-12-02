"""Tests for the dump choice in download.py: the newest finished dump, or a pinned date."""

import json

import pytest

import download

INDEX = '<a href="20261001/">20261001/</a> <a href="20261101/">20261101/</a> <a href="20261201/">20261201/</a>'
FILES = {"part.xml-p1p10.bz2": {"size": 1, "sha1": "x", "url": "/u"}}


def status(state: str) -> bytes:
    return json.dumps({"jobs": {"articlesdump": {"status": state, "files": FILES}}}).encode()


@pytest.fixture
def dumps(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wiki whose 20261201 dump is still running and whose two older ones are done."""
    pages = {
        f"{download.DUMPS}/xxwiki/": INDEX.encode(),
        f"{download.DUMPS}/xxwiki/20261201/dumpstatus.json": status("in-progress"),
        f"{download.DUMPS}/xxwiki/20261101/dumpstatus.json": status("done"),
        f"{download.DUMPS}/xxwiki/20261001/dumpstatus.json": status("done"),
    }
    monkeypatch.setattr(download, "get", pages.__getitem__)


@pytest.mark.usefixtures("dumps")
def test_newest_finished_dump_by_default() -> None:
    assert download.newest_done("xxwiki")[0] == "20261101"


@pytest.mark.usefixtures("dumps")
def test_a_pinned_date_is_taken_even_when_newer_ones_exist() -> None:
    assert download.newest_done("xxwiki", "20261001") == ("20261001", FILES)


@pytest.mark.usefixtures("dumps")
def test_a_pinned_date_must_be_finished() -> None:
    with pytest.raises(SystemExit, match="dated 20261201"):
        download.newest_done("xxwiki", "20261201")


@pytest.mark.usefixtures("dumps")
def test_a_pinned_date_must_exist() -> None:
    with pytest.raises(SystemExit, match="no dump dated 20260901"):
        download.newest_done("xxwiki", "20260901")
