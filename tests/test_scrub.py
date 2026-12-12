"""The scrubber: known shapes, assignments, headers, and scrub-before-truncate.
Every secret-looking value is built at test time; none is committed."""

import secrets
import string
import time

import pytest

from model_ladder.scrub import MASK, scrub, scrub_and_clip


def rand(n, alphabet=string.ascii_letters + string.digits):
    return "".join(secrets.choice(alphabet) for _ in range(n))


def mixed(n):
    # a random token that is sure to hold upper, lower and digits
    return "Ab3" + rand(n - 3)


@pytest.mark.parametrize("make", [
    lambda: "sk-" + rand(40),
    lambda: "sk-ant-api03-" + rand(30),
    lambda: "ghp_" + rand(36),
    lambda: "github_pat_" + rand(40),
    lambda: "xoxb-" + rand(20, string.digits) + "-" + rand(12),
    lambda: "AKIA" + rand(16, string.ascii_uppercase + string.digits),
    lambda: "AIza" + rand(35),
    lambda: "glpat-" + rand(20),
    lambda: "hf_" + rand(34),
    lambda: "eyJ" + rand(20) + "." + rand(30) + "." + rand(20),
])
def test_known_token_shapes_are_masked(make):
    token = make()
    out = scrub(f"here is the value {token} in a sentence")
    assert token not in out and MASK in out and out.startswith("here is the value")


@pytest.mark.parametrize("template", [
    "password=%s",
    "db_password: %s",
    '{"api_key": "%s"}',
    "export SERVICE_TOKEN=%s",
    "client_secret = '%s'",
    "Authorization: Basic %s",
    "Cookie: sid=%s; theme=dark",
    "curl -H 'Authorization: Bearer %s'",
    "postgres://app:%s@db.example.test:5432/main",
])
def test_assignments_headers_and_urls_lose_their_value(template):
    value = rand(10)
    out = scrub(template % value)
    assert value not in out and MASK in out


def test_private_key_blocks_go_even_when_cut_off():
    body = "\n".join(rand(64) for _ in range(4))
    full = f"-----BEGIN RSA PRIVATE KEY-----\n{body}\n-----END RSA PRIVATE KEY-----\nafter"
    cut = f"before\n-----BEGIN OPENSSH PRIVATE KEY-----\n{body[:100]}"
    assert scrub(full) == MASK + "\nafter"
    assert scrub(cut) == "before\n" + MASK


def test_random_blobs_go_but_hashes_and_uuids_stay():
    blob = mixed(40)
    sha = rand(40, "0123456789abcdef")
    uuid = "123e4567-e89b-12d3-a456-426614174000"
    out = scrub(f"blob {blob} commit {sha} id {uuid}")
    assert blob not in out and sha in out and uuid in out


def test_emails_and_home_directories():
    out = scrub("mail alice@example.test, file /home/alice/notes and C:\\Users\\bob\\x.txt")
    assert "alice@" not in out and "[email]" in out
    assert "/home/[user]/notes" in out and "C:\\Users\\[user]\\x.txt" in out
    assert scrub("see https://example.test/home/about") == "see https://example.test/home/about"


def test_ordinary_text_is_left_alone():
    text = "The author: Bob. Monkey: banana. Score = 0.93 and keywords: fast, cheap."
    assert scrub(text) == text


def test_extra_patterns():
    assert scrub("ticket INT-4521 opened", extra=[r"INT-\d+"]) == f"ticket {MASK} opened"


def test_scrub_runs_before_truncation():
    token = "ghp_" + rand(36)
    text = "x" * 29 + " " + token + " tail"
    # Cut first, the token would be sliced to a stub too short to match its shape.
    naive = text[:40]
    assert naive[30:] in token and scrub(naive) == naive
    clipped, truncated = scrub_and_clip(text, 40)
    assert truncated and token[:10] not in clipped and clipped == "x" * 29 + " " + MASK


def test_clip_reports_when_nothing_was_cut():
    assert scrub_and_clip("short", 100) == ("short", False)


def test_hostile_input_stays_fast():
    started = time.monotonic()
    scrub("token" * 20_000 + " " + "a.a-" * 20_000 + " =" * 10_000 + "@" * 10_000
          + "secret_" * 10_000 + ":")
    assert time.monotonic() - started < 3
