"""Runs the model helper (tools/model-helper/continuo_model_helper.py) as a process of its own, with Hugging Face's
stand-in at http://127.0.0.1:<port> in place of the network (tests/backend/model_helper_harness.py HubServer), for the
tests that kill the helper in the middle of a transfer, send it Ctrl+C, or run it with a low limit of open files.

    python tests/backend/model_helper_launch.py <stand-in port> <source list JSON file> <hard links: 1 or 0> serve ...
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.backend.model_helper_harness import load_helper  # noqa: E402

PORT, SOURCES, HARD_LINKS, *ARGV = sys.argv[1:]
if os.environ.get("CMH_TEST_OPEN_FILES"):  # a low limit of open files, as a desktop has (tests/backend/test_model_helper_load.py)
    import resource
    resource.setrlimit(resource.RLIMIT_NOFILE, (int(os.environ["CMH_TEST_OPEN_FILES"]),) * 2)


class Answer:
    """The stand-in's answer, under the pinned address's file host (fetch() takes only Hugging Face's hosts)."""

    def __init__(self, response, url: str) -> None:  # noqa: ANN001 - http.client's response
        self.response, self.url, self.status, self.headers = response, url, response.status, response.headers

    def read1(self, size: int = -1) -> bytes:
        return self.response.read1(size)

    def read(self, size: int = -1) -> bytes:
        return self.response.read(size)

    def __enter__(self):  # noqa: ANN204
        return self

    def __exit__(self, *exc) -> bool:
        self.response.close()
        return False


class Forward:
    def open(self, request: urllib.request.Request, timeout: float | None = None) -> Answer:
        path = urllib.parse.urlsplit(request.full_url).path
        local = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", headers=dict(request.header_items()))
        response = urllib.request.build_opener(urllib.request.ProxyHandler({})).open(local, timeout=timeout)
        return Answer(response, request.full_url.replace("huggingface.co", "cas-bridge.xethub.hf.co"))


def refused(*_args, **_kwargs) -> None:
    raise OSError(1, "Operation not permitted")


helper = load_helper("continuo_model_helper_launched")
fetch = helper.load_fetch()
fetch.opener = Forward
if HARD_LINKS == "0":
    fetch.os.link = refused
catalog = json.loads(Path(SOURCES).read_text(encoding="utf-8"))
helper.load_fetch = lambda *_args: fetch
helper.load_catalog = lambda *_args: catalog
sys.exit(helper.main(ARGV))
