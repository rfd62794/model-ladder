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


@pytest.mark.parametrize("template", [
    'password: "%s horse battery staple"',
    '{"password": "x, %s; y"}',
    "secret = 'one %s two'",
    '{"api_key": "a\\"b %s"}',
])
def test_a_quoted_value_is_masked_whole_even_with_spaces(template):
    value = rand(10)
    out = scrub(template % value)
    assert value not in out and "horse" not in out and MASK in out
    assert out.count('"') == template.count('"') - template.count('\\"')


@pytest.mark.parametrize("template", [
    'headers = {"Authorization": "Basic %s"}',
    "{'authorization': 'token %s'}",
    '{"Cookie":"sid=%s; theme=dark"}',
    "authorization=Basic %s",
])
def test_headers_written_as_json_or_dict_keys(template):
    value = rand(12)
    out = scrub(template % value)
    assert value not in out and MASK in out


@pytest.mark.parametrize("template", [
    "gh auth login --with-token %s",
    "mysql --password %s -u root",
    'tool --api-key "%s" --verbose',
    "tool -session-id %s",
])
def test_secret_command_line_flags(template):
    value = rand(12)
    out = scrub(template % value)
    assert value not in out and MASK in out


def test_a_flag_followed_by_another_flag_keeps_it():
    assert scrub("tool --no-auth --verbose") == "tool --no-auth --verbose"


def test_short_stripe_and_slack_app_tokens():
    for token in ("sk_live_" + rand(22), "rk_test_" + rand(12), "xapp-1-A0" + rand(12)):
        assert scrub(f"use {token} here") == f"use {MASK} here"


@pytest.mark.parametrize("path", [
    "https://example.test/SomeOrg/SomeRepo2/blob/main/src/File.py",
    "repos/MyOrg/project-v2/src/utils/helpers",
    "/srv/data/Build2024/Release3/artifacts/linux",
])
def test_file_and_url_paths_are_not_mistaken_for_secrets(path):
    assert scrub(f"see {path} now") == f"see {path} now"


def test_a_random_secret_with_slashes_is_still_masked():
    # base64 with / in it, the shape of a cloud secret access key
    secret = "Ab3" + rand(12) + "/" + rand(8) + "/QX" + rand(15)
    assert scrub(f"key {secret}") == f"key {MASK}"


def test_scrubbing_twice_changes_nothing_more():
    text = ('password: "a b c" Authorization: Basic xyz /home/alice/x '
            f'mail bob@example.test {mixed(40)} --token {rand(10)}')
    once = scrub(text)
    assert scrub(once) == once


def test_unclosed_quotes_and_escapes_stay_fast():
    started = time.monotonic()
    scrub(('token="' + "a" * 600) * 300 + ('"Authorization": "' + "b" * 600 + "\n") * 300
          + ("--secret '" + "c" * 600) * 300 + 'password="' + "\\a" * 100_000)
    assert time.monotonic() - started < 3
