"""A small, conservative secret scrubber for attempt records.

Prompts and answers end up in a file that may later become training data,
so anything that looks like a credential is masked before it is written.
This is best-effort pattern matching, not a guarantee: it errs toward
masking too much, and you can pass your own extra patterns. Every pattern
is bounded so a long or hostile input cannot make it run for minutes.

What it masks:
- PEM private key blocks, including ones cut off before their END line
- well-known token shapes (sk-..., sk_live_..., ghp_..., github_pat_...,
  xox?-..., xapp-..., AKIA/ASIA ids, AIza..., glpat-..., hf_..., JWTs)
- Authorization / Cookie / API-key header values (also written as JSON or
  dict keys) and Bearer tokens
- the password in scheme://user:password@host
- values assigned to secret-sounding names (password=..., "api_key": "...",
  a whole quoted value even with spaces in it) and given to secret-sounding
  command line flags (--password ..., --with-token ...)
- long random-looking tokens (32+ chars mixing upper, lower and digits),
  except ones that read like a file path or URL path (a/b/SomeDir2/c)
- email addresses, and the user name in home-directory paths
"""

from __future__ import annotations

import re
from collections.abc import Iterable

MASK = "[redacted]"

_PEM = re.compile(
    r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY[A-Z0-9 ]{0,20}-----.*?"
    r"(?:-----END [A-Z0-9 ]{0,40}PRIVATE KEY[A-Z0-9 ]{0,20}-----|\Z)",
    re.DOTALL,
)

_EDGE = r"(?<![A-Za-z0-9_-])"
_SHAPES = tuple(re.compile(_EDGE + p) for p in (
    r"sk-(?:ant|proj|svcacct|admin)-[A-Za-z0-9_-]{8,}",
    r"sk-[A-Za-z0-9_-]{16,}",
    r"gh[pousr]_[A-Za-z0-9]{16,}",
    r"github_pat_[A-Za-z0-9_]{16,}",
    r"glpat-[A-Za-z0-9_-]{16,}",
    r"xox[abposr]-[A-Za-z0-9-]{8,}",
    r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{10,}",
    r"xapp-[0-9]+-[A-Za-z0-9-]{8,}",
    r"(?:AKIA|ASIA)[A-Z0-9]{16}",
    r"AIza[A-Za-z0-9_-]{30,}",
    r"hf_[A-Za-z0-9]{20,}",
    r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*",
))

# A quoted value, backslash escapes allowed, at most 512 chars, no newline.
# Possessive (`{0,512}+`) so an unclosed quote fails at once instead of
# backtracking through every shorter length.
_QUOTED = r"\"(?:\\.|[^\"\\\r\n]){0,512}+\"|'(?:\\.|[^'\\\r\n]){0,512}+'"
_BARE = r"[^\s\"',;\[\]{}()]+"


def _keep_quotes(prefix: str, value: str) -> str:
    """`prefix` + the masked value, keeping the value's quotes if it had any."""
    q = value[:1] if value[:1] in "\"'" else ""
    closed = q if len(value) > 1 and value.endswith(q) else ""
    return prefix + q + MASK + closed


# A header name, an optional closing quote (JSON or dict keys), : or =, then
# either a quoted value or the rest of the line.
_HEADER = re.compile(
    r"(?im)(?<![A-Za-z0-9_-])((?:proxy-)?authorization|set-cookie|cookie|x-api-key|api-key)"
    r"([\"']?[ \t]*[:=][ \t]*)(" + _QUOTED + r"|[^\r\n]*)")

_BEARER = re.compile(r"(?i)\b(bearer[ \t]+)[A-Za-z0-9._~+/=-]{8,}")

_USERINFO = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]{0,30}://[^\s/:@]{1,256}:)[^\s/@]{1,256}(@)")

# A name holding a hint word, then : or =, then a value. The name parts are
# bounded (64 chars each side of the hint) so a long run of name characters
# stays linear; the lookbehind makes a match start only at a run's start.
_NAME = r"[A-Za-z0-9_.-]"
_HINT = (r"(?:passw(?:or)?d|pwd|secret|token|credential|session|cookie|auth(?!or)"
         r"|(?:api|access|private|client|signing|encryption|master)[_.-]?key)")
_ASSIGN = re.compile(
    r"(?i)(?<!" + _NAME + r")(" + _NAME + r"{0,64}?" + _HINT + _NAME + r"{0,64}"
    r"[\"']?[ \t]*[:=][ \t]*)(" + _QUOTED + r"|[\"']?" + _BARE + r")")

# The same hint words as a command line flag followed by a space and a value
# (`--password hunter2`, `--with-token "..."`). The value may not start with
# a dash, so `--no-auth --verbose` keeps its next flag.
_FLAG = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])(--?[A-Za-z0-9_-]{0,64}?" + _HINT + r"[A-Za-z0-9_-]{0,64}[ \t]+)"
    r"(" + _QUOTED + r"|(?!-)" + _BARE + r")")

_BLOB = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{32,}={0,2}")
_PATH_PART = re.compile(r"[A-Za-z0-9_-]+")
_CAPS = re.compile(r"[A-Z]{2}|[A-Z]$")

_EMAIL = re.compile(
    r"(?<![\w.+-])[\w.+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){1,8}\b")

_HOME = re.compile(r"((?<![\w.-])/home/|(?<![\w.-])/Users/|\b[A-Za-z]:[\\/]Users[\\/])"
                   r"([^/\\\s]+)")


def _looks_like_path(token: str) -> bool:
    """True for `repos/MyOrg/tool-v2/src`: two or more parts split by /, each
    made of word characters with no two capitals in a row and no trailing
    capital, the way directory and file names are written. Random base64
    almost never fits (it has + or runs of capitals in some part), so a
    secret holding a / is still masked."""
    parts = [p for p in token.split("/") if p]
    return len(parts) >= 2 and all(
        _PATH_PART.fullmatch(p) and not _CAPS.search(p) for p in parts)


def _blob(m: re.Match[str]) -> str:
    token = m.group(0)
    mixed = (any(c.isupper() for c in token) and any(c.islower() for c in token)
             and any(c.isdigit() for c in token))
    return MASK if mixed and not _looks_like_path(token) else token


def scrub(text: str | None, extra: Iterable[str | re.Pattern[str]] = ()) -> str:
    """`text` with secrets masked. `extra` adds your own patterns (each
    whole match is masked)."""
    out = "" if text is None else str(text)
    out = _PEM.sub(MASK, out)
    for rx in _SHAPES:
        out = rx.sub(MASK, out)
    out = _HEADER.sub(lambda m: _keep_quotes(m.group(1) + m.group(2), m.group(3)), out)
    out = _BEARER.sub(lambda m: m.group(1) + MASK, out)
    out = _USERINFO.sub(lambda m: m.group(1) + MASK + m.group(2), out)
    out = _ASSIGN.sub(lambda m: _keep_quotes(m.group(1), m.group(2)), out)
    out = _FLAG.sub(lambda m: _keep_quotes(m.group(1), m.group(2)), out)
    out = _BLOB.sub(_blob, out)
    out = _EMAIL.sub("[email]", out)
    out = _HOME.sub(lambda m: m.group(1) + "[user]", out)
    for pattern in extra:
        out = re.compile(pattern).sub(MASK, out) if isinstance(pattern, str) \
            else pattern.sub(MASK, out)
    return out


def scrub_and_clip(text: str | None, limit: int,
                   extra: Iterable[str | re.Pattern[str]] = ()) -> tuple[str, bool]:
    """Scrub first, then cut to `limit` chars. The order matters: cutting
    first could slice a token in half so its shape no longer matches, and the
    surviving half would be written in the clear. Returns (text, truncated)."""
    clean = scrub(text, extra)
    if len(clean) <= limit:
        return clean, False
    return clean[:limit], True
