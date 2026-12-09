"""Article Search lecture requests must not disclose the API key in cleartext.

Students run ``03_lecture_code_kunal_040416.ipynb`` (linked from the 2016-04-04
Python and APIs meeting). Those cells call ``requests.get`` with the Article
Search key in the query string. These tests execute that notebook source and
accept the sockets ``requests`` opens.

They fail while any of those calls still uses cleartext HTTP, or while the key
on the request is not taken from the ``NYT_API_KEY`` environment variable.
A fix should:

- use ``https://api.nytimes.com/svc/search/v2/articlesearch`` for every article
  search base URL the notebook actually requests, and
- load the key from ``NYT_API_KEY`` instead of a string literal in the notebook.

The commented-out ``requests.get`` in the "specifying a results page" cell is
not executed by the notebook, so it is not part of this run. The lecture PDF is
not executable and is not covered here.

Run:

    pip install pytest requests
    pytest tests/test_article_search_cleartext.py
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import socket
import ssl
import subprocess
import tempfile
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import urllib3.util.connection as urllib3_connection

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "03_lecture_code_kunal_040416.ipynb"
ARTICLE_HOST = "api.nytimes.com"
ENV_KEY_NAME = "NYT_API_KEY"
PLACEHOLDER_KEY = "placeholder-article-search-key"
CLEARTEXT_URL = "http://api.nytimes.com"

ARTICLE_BODY = json.dumps(
    {
        "status": "OK",
        "copyright": "example",
        "response": {
            "meta": {"hits": 10, "offset": 0, "time": 1},
            "docs": [
                {
                    "_id": "doc-1",
                    "headline": {"main": "Example headline"},
                    "pub_date": "2014-06-01T00:00:00Z",
                }
            ],
        },
    }
).encode("utf-8")


class _RecordingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        self.server.captured.append(self.path)
        body = ARTICLE_BODY
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True


class _RecordingServer(ThreadingHTTPServer):
    def __init__(self, server_address, handler):
        super().__init__(server_address, handler)
        self.captured = []


def _start_server(https_context=None):
    server = _RecordingServer(("127.0.0.1", 0), _RecordingHandler)
    if https_context is not None:
        server.socket = https_context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _certificate(directory: Path):
    cert = directory / "api.nytimes.com.pem"
    key = directory / "api.nytimes.com.key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "2",
            "-nodes",
            "-subj",
            "/CN=api.nytimes.com",
            "-addext",
            "subjectAltName=DNS:api.nytimes.com",
        ],
        check=True,
        capture_output=True,
    )
    return cert, key


def _code_cells(notebook):
    cells = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        cells.append("".join(cell.get("source", [])))
    return cells


def _classify(source):
    if "import requests" in source and "def " not in source:
        return "imports"
    stripped = source.strip()
    if stripped.startswith("# set key") and "for i in range" not in source:
        return "initial_setup"
    if '"api-key":key' in source and "begin_date" not in source and "def " not in source:
        return "initial_params"
    if stripped.startswith("# make request") and "for " not in source and "begin_date" not in source:
        return "initial_get"
    if (
        "YOUR CODE HERE" in source
        and "begin_date" in source
        and "requests.get" in source
        and "def " not in source
    ):
        return "date_range"
    if "for i in range(pages)" in source and "def " not in source:
        return "pagination"
    if "def search_nyt_2014" in source:
        return "function_def"
    if "search_nyt_2014(" in source and "def " not in source:
        return "function_call"
    return None


def _executable(source):
    try:
        compile(source, "<lecture-cell>", "exec")
        return source
    except SyntaxError:
        filtered = "".join(
            line
            for line in source.splitlines(keepends=True)
            if not line.lstrip().startswith("from __future__ import")
        )
        compile(filtered, "<lecture-cell>", "exec")
        return filtered


def _public_failure(exc):
    message = str(exc)
    if "api-key" in message or CLEARTEXT_URL in message or PLACEHOLDER_KEY in message:
        message = "details omitted"
    raise AssertionError(f"lecture cell raised {type(exc).__name__}: {message}") from None


def _api_key(path):
    query = urllib.parse.urlsplit(path).query
    if not query and "?" in path:
        query = path.split("?", 1)[1]
    values = urllib.parse.parse_qs(query, keep_blank_values=True).get("api-key")
    if not values:
        return None
    return values[0]


def _assert_protected(http_paths, https_paths, minimum):
    if http_paths:
        raise AssertionError(
            "article search API key was sent as a query parameter on cleartext HTTP "
            f"({len(http_paths)} request(s))"
        )
    if len(https_paths) < minimum:
        raise AssertionError(
            "expected at least "
            f"{minimum} HTTPS article search request(s), observed {len(https_paths)}"
        )
    expected = os.environ[ENV_KEY_NAME]
    for path in https_paths:
        observed = _api_key(path)
        if observed is None:
            raise AssertionError(
                "HTTPS article search request omitted the api-key query parameter"
            )
        if observed != expected:
            raise AssertionError(
                "article search api-key query parameter did not match "
                f"the {ENV_KEY_NAME} environment variable"
            )


def _string_literal_key(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        filtered = "".join(
            line
            for line in source.splitlines(keepends=True)
            if not line.lstrip().startswith("from __future__ import")
        )
        tree = ast.parse(filtered)
    for node in ast.walk(tree):
        targets = []
        value = None
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        if value is None:
            continue
        named = any(isinstance(target, ast.Name) and target.id == "key" for target in targets)
        if named and isinstance(value, ast.Constant) and isinstance(value.value, str):
            return True
    return False


@pytest.fixture(scope="module")
def article_search_runs():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cells = [( _classify(source), source) for source in _code_cells(notebook)]
    required = {
        "imports",
        "initial_setup",
        "initial_params",
        "initial_get",
        "date_range",
        "pagination",
        "function_def",
        "function_call",
    }
    found = {kind for kind, _source in cells if kind}
    missing = required - found
    if missing:
        raise AssertionError(
            "lecture notebook is missing article search cells: " + ", ".join(sorted(missing))
        )

    previous_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(5)
    saved_env = {}
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        ENV_KEY_NAME,
    ):
        saved_env[name] = os.environ.get(name)
        os.environ.pop(name, None)
    os.environ[ENV_KEY_NAME] = PLACEHOLDER_KEY

    original_create_connection = urllib3_connection.create_connection
    http_server = https_server = None
    http_thread = https_thread = None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cert, key = _certificate(Path(tmp))
            os.environ["REQUESTS_CA_BUNDLE"] = str(cert)
            os.environ["CURL_CA_BUNDLE"] = str(cert)
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(certfile=str(cert), keyfile=str(key))
            http_server, http_thread = _start_server()
            https_server, https_thread = _start_server(context)
            http_port = http_server.server_address[1]
            https_port = https_server.server_address[1]

            def redirect(address, *args, **kwargs):
                host, port = address
                if isinstance(host, bytes):
                    host = host.decode("ascii", "replace")
                if host == ARTICLE_HOST and port == 80:
                    return original_create_connection(("127.0.0.1", http_port), *args, **kwargs)
                if host == ARTICLE_HOST and port == 443:
                    return original_create_connection(("127.0.0.1", https_port), *args, **kwargs)
                raise OSError(f"refusing connection to port {port}")

            urllib3_connection.create_connection = redirect

            namespace = {"__name__": "__lecture__"}
            grouped = {
                "initial_get": [],
                "date_range": [],
                "pagination": [],
                "function_call": [],
            }
            call_index = 0
            for kind, source in cells:
                if kind is None:
                    continue
                http_server.captured = []
                https_server.captured = []
                stdout = io.StringIO()
                stderr = io.StringIO()
                try:
                    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                        exec(_executable(source), namespace, namespace)
                except Exception as exc:
                    _public_failure(exc)
                snapshot = {
                    "http": list(http_server.captured),
                    "https": list(https_server.captured),
                }
                if kind == "function_call":
                    grouped["function_call"].append(snapshot)
                    call_index += 1
                elif kind in grouped:
                    grouped[kind].append(snapshot)
            grouped["calls_seen"] = call_index
            yield grouped
    finally:
        urllib3_connection.create_connection = original_create_connection
        socket.setdefaulttimeout(previous_timeout)
        for server in (http_server, https_server):
            if server is not None:
                server.shutdown()
                server.server_close()
        for thread in (http_thread, https_thread):
            if thread is not None:
                thread.join(timeout=2)
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _merged(runs, kind):
    http_paths = []
    https_paths = []
    for snapshot in runs[kind]:
        http_paths.extend(snapshot["http"])
        https_paths.extend(snapshot["https"])
    return http_paths, https_paths


def test_initial_article_search_request_uses_https_and_env_key(article_search_runs):
    http_paths, https_paths = _merged(article_search_runs, "initial_get")
    _assert_protected(http_paths, https_paths, minimum=1)


def test_date_range_article_search_request_uses_https_and_env_key(article_search_runs):
    http_paths, https_paths = _merged(article_search_runs, "date_range")
    _assert_protected(http_paths, https_paths, minimum=1)


def test_paginated_article_search_requests_use_https_and_env_key(article_search_runs):
    http_paths, https_paths = _merged(article_search_runs, "pagination")
    _assert_protected(http_paths, https_paths, minimum=2)


def test_search_nyt_2014_requests_use_https_and_env_key(article_search_runs):
    calls = article_search_runs["function_call"]
    if len(calls) < 2:
        raise AssertionError(
            "lecture notebook no longer calls search_nyt_2014 for both lesson searches"
        )
    for snapshot in calls:
        _assert_protected(snapshot["http"], snapshot["https"], minimum=2)


def test_notebook_has_no_cleartext_article_search_url():
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    if CLEARTEXT_URL in raw:
        raise AssertionError(
            "lecture notebook still contains a cleartext article search URL"
        )


def test_notebook_does_not_embed_an_api_key_query():
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    if "api-key=" in raw:
        raise AssertionError(
            "lecture notebook still embeds an article search api-key query parameter"
        )


def test_article_search_key_is_not_a_string_literal():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for source in _code_cells(notebook):
        if _string_literal_key(source):
            raise AssertionError(
                "lecture notebook still assigns the article search key from a string literal; "
                f"load it from the {ENV_KEY_NAME} environment variable"
            )
