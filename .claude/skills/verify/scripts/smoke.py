"""Walk the main user journey over HTTP and print what the server answered.

Run it against a server from ``stack.sh start``, which has an empty database:
the first registered user becomes the admin, so a second run needs a restart.
Uses only the standard library. Exits 1 if any check fails.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar

BASE = f"http://127.0.0.1:{os.environ.get('PORT', '7860')}"
PASSWORD = "verify-only-password"
FACT = "The zorblax protocol rotates quokka beacons every nine minutes."
failures: list[str] = []


class Client:
    """One browser-like session with its own cookies."""

    def __init__(self) -> None:
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPCookieProcessor(CookieJar()),
        )

    def send(self, method: str, path: str, body=None, form=None, file=None):
        headers, data = {}, None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode()
        elif form is not None:
            data = urllib.parse.urlencode(form).encode()
        elif file is not None:
            name, text = file
            headers["Content-Type"] = "multipart/form-data; boundary=verify"
            data = (
                "--verify\r\nContent-Disposition: form-data; "
                f'name="files"; filename="{name}"\r\n\r\n{text}\r\n--verify--\r\n'
            ).encode()
        request = urllib.request.Request(BASE + path, data, headers, method=method)
        try:
            with self._opener.open(request, timeout=60) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as error:
            status, raw = error.code, error.read()
        try:
            return status, json.loads(raw) if raw else None
        except ValueError:
            return status, raw.decode(errors="replace")


def check(label: str, passed: bool, status: int, answer) -> None:
    text = answer if isinstance(answer, str) else json.dumps(answer)
    print(f"{'PASS' if passed else 'FAIL'}  {label}\n      {status} {text[:220]}")
    if not passed:
        failures.append(label)


def titles(answer) -> list[str]:
    return [d["title"] for d in answer["documents"]] if isinstance(answer, dict) else []


def upload(client: Client, name: str, text: str):
    """Upload one file to the demo dataset and wait for its background job."""
    path = "/api/datasets/demo/documents"
    status, answer = client.send("POST", path, file=(name, text))
    if status != 202:
        return status, answer
    for _ in range(50):
        status, answer = client.send("GET", f"{path}/batch/{answer['batch']}")
        if status != 200 or answer["done"]:
            break
        time.sleep(0.2)
    return status, answer


def main() -> int:
    visitor, admin, member = Client(), Client(), Client()

    status, answer = visitor.send("GET", "/ready")
    check("store and retrieval are ready", status == 200, status, answer)

    status, answer = visitor.send("POST", "/api/agent", {"query": "what is FAISS?"})
    check(
        "a question is answered from the test corpus",
        status == 200 and "Dense Retrieval with FAISS" in titles(answer),
        status,
        titles(answer) or answer,
    )

    for client, email, role in (
        (admin, "admin@example.com", "admin"),
        (member, "member@example.com", "basic"),
    ):
        account = {"email": email, "password": PASSWORD}
        status, answer = client.send("POST", "/auth/register", account)
        if status == 200:
            login = {"username": email, "password": PASSWORD}
            status, answer = client.send("POST", "/auth/login", form=login)
        check(
            f"{email} registers and signs in as {role}",
            status == 200 and answer["role"] == role,
            status,
            answer,
        )

    question = {"query": "how often do zorblax quokka beacons rotate?"}
    status, answer = visitor.send("POST", "/api/agent", question)
    check(
        "the new fact is unknown before the import",
        status == 200 and "Zorblax Protocol" not in titles(answer),
        status,
        titles(answer) or answer,
    )

    status, answer = admin.send("POST", "/api/datasets/demo/import")
    check(
        "the admin imports the 20-document test corpus",
        status == 200 and answer["docs"] == 20 and answer["managed"],
        status,
        answer,
    )

    row = {"id": "verify_1", "title": "Zorblax Protocol", "contents": FACT}
    status, answer = upload(admin, "zorblax.jsonl", json.dumps(row) + "\n")
    check(
        "the admin uploads a document",
        status == 200 and answer["files"][0]["status"] == "completed",
        status,
        answer,
    )

    status, answer = visitor.send("POST", "/api/agent", question)
    check(
        "the new fact is found without a restart",
        status == 200 and titles(answer)[:1] == ["Zorblax Protocol"],
        status,
        titles(answer) or answer,
    )

    print("\nExpected failures")
    status, answer = visitor.send("POST", "/api/agent", {"query": "   "})
    check("a blank question is rejected", status == 422, status, answer)

    status, answer = visitor.send("POST", "/api/agent", {"query": "zzqx flarn"})
    check(
        "an unanswerable question returns no sources",
        status == 200 and answer["documents"] == [],
        status,
        answer["answer"] if status == 200 else answer,
    )

    wrong = {"username": "admin@example.com", "password": "wrong"}
    status, answer = Client().send("POST", "/auth/login", form=wrong)
    check("a wrong password is rejected", status == 400, status, answer)

    status, answer = visitor.send("GET", "/api/datasets")
    check("a signed-out visitor cannot manage data", status == 401, status, answer)

    status, answer = member.send("GET", "/api/datasets")
    check("a basic user cannot manage data", status == 403, status, answer)

    status, answer = upload(admin, "broken.jsonl", "this is not JSON\n")
    check(
        "a malformed file is reported and stores nothing",
        status == 200
        and answer["files"][0]["status"] == "error"
        and answer["files"][0]["document_count"] == 0,
        status,
        answer,
    )

    status, answer = admin.send("GET", "/api/datasets/demo")
    check(
        "the dataset holds the corpus plus one document",
        status == 200 and answer["docs"] == 21,
        status,
        answer,
    )

    print(f"\n{len(failures)} failed" if failures else "\nAll checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except urllib.error.URLError as error:
        sys.exit(f"No answer from {BASE} ({error.reason}). Run stack.sh start first.")
