"""A small, conservative secret scrubber for attempt records.

Prompts and answers end up in a file that may later become training data,
so anything that looks like a credential is masked before it is written.
This is best-effort pattern matching, not a guarantee: it errs toward
masking too much, and you can pass your own extra patterns. Every pattern
is bounded so a long or hostile input cannot make it run for minutes.

What it masks:
- PEM private key blocks, including ones cut off before their END line
- well-known token shapes (sk-..., ghp_..., github_pat_..., xox?-...,
  AKIA/ASIA ids, AIza..., glpat-..., hf_..., JWTs)
- Authorization / Cookie / API-key header values and Bearer tokens
- the password in scheme://user:password@host
- values assigned to secret-sounding names (password=..., "api_key": "...")
- long random-looking tokens (32+ chars mixing upper, lower and digits)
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
    r"(?:AKIA|ASIA)[A-Z0-9]{16}",
    r"AIza[A-Za-z0-9_-]{30,}",
    r"hf_[A-Za-z0-9]{20,}",
    r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*",
))

_HEADER = re.compile(
    r"(?im)(?<![A-Za-z0-9_-])((?:proxy-)?authorization|set-cookie|cookie|x-api-key|api-key)"
    r"([ \t]*:[ \t]*)[^\r\n]*")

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
    r"[\"']?[ \t]*[:=][ \t]*[\"']?)([^\s\"',;\[\]{}()]+)")

_BLOB = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{32,}={0,2}")

_EMAIL = re.compile(
    r"(?<![\w.+-])[\w.+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){1,8}\b")

_HOME = re.compile(r"((?<![\w.-])/home/|(?<![\w.-])/Users/|\b[A-Za-z]:[\\/]Users[\\/])"
                   r"([^/\\\s]+)")


def _blob(m: re.Match[str]) -> str:
    token = m.group(0)
    mixed = (any(c.isupper() for c in token) and any(c.islower() for c in token)
             and any(c.isdigit() for c in token))
    return MASK if mixed else token


def scrub(text: str | None, extra: Iterable[str | re.Pattern[str]] = ()) -> str:
    """`text` with secrets masked. `extra` adds your own patterns (each
    whole match is masked)."""
    out = "" if text is None else str(text)
    out = _PEM.sub(MASK, out)
    for rx in _SHAPES:
        out = rx.sub(MASK, out)
    out = _HEADER.sub(lambda m: m.group(1) + m.group(2) + MASK, out)
    out = _BEARER.sub(lambda m: m.group(1) + MASK, out)
    out = _USERINFO.sub(lambda m: m.group(1) + MASK + m.group(2), out)
    out = _ASSIGN.sub(lambda m: m.group(1) + MASK, out)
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
