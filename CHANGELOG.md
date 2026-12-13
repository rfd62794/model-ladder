# Changelog

All notable changes to this project are written down here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-12

### Added

- `Rung` and `Ladder`: tiers must strictly climb free < cheap < strong,
  rungs on the same model collapse, and strong-tier rungs need
  `allow_strong=True`.
- `run()`: cheapest rung first, step up on a broken contract, an exception,
  a timeout or a non-text answer; optional budget check before each step
  up; `GuardRefusal` stops the climb; one-rung ladders behave like a plain
  call (decided by how many rungs you passed, not how many survived
  filtering, so the exception type never depends on `allow_strong`).
- Contracts: `json_contract` (required keys, types, allowed values,
  optional grade), duck-typed `pydantic_contract`, and `non_empty`.
- `Recorder`: one scrubbed JSONL row per attempt, scrub before truncate,
  single `O_APPEND` write per row (under a file lock on Windows), files kept
  owner-only on POSIX (0600 when new, looser bits dropped when they already
  existed), can be turned off.
- Scrubber: whole quoted values, headers as JSON or dict keys, secret
  command line flags, file and URL paths left alone.
- `summary()`, `job_summary()` and `export()` to chat fine-tuning JSONL;
  export scrubs again and takes extra patterns.
- CLI: `model-ladder summary`, `model-ladder export` (with
  `--scrub-pattern`), `model-ladder demo`.
