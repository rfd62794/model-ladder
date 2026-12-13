# model-ladder

model-ladder runs each AI task on the cheapest model first and steps up to a
stronger one only when the answer breaks its output contract, raises an
error, or times out. Every attempt is written to a small, scrubbed JSONL
file, so after a while the records tell you which jobs can stay on the cheap
model, and the passing attempts become a ready-made training set for
fine-tuning small per-job models. It is provider-agnostic: a rung is just a
function from prompt to text plus a little metadata, so it works with any
SDK, HTTP API or command line tool. Zero runtime dependencies.

## The problem

Most AI calls in a pipeline are routine: classify this, extract that, write
a commit message. A small model handles many of them fine, but not all, and
you only find out which by trying. The usual answers are "always use the big
model" (slow and costly) or "use the small one and hope" (silent bad output).

A ladder gives you a third option: try small, check the answer with a
contract you write, and only pay for the bigger model when the small one
visibly failed. Because every attempt is recorded, you get the evidence to
move a job down a tier for good, and the examples to train a model that
does just that job.

## Install

From git for now (not on PyPI yet):

```bash
pip install "git+https://github.com/rfd62794/model-ladder"
# or, working on it locally
git clone https://github.com/rfd62794/model-ladder && cd model-ladder && uv sync
```

Python 3.11 or newer.

## 60-second quickstart

```python
import json
from model_ladder import Recorder, Rung, json_contract, run

def small(prompt):   # wrap any SDK or CLI here
    return "I think it is spam?"            # forgot the format

def medium(prompt):
    return json.dumps({"label": "spam", "confidence": 0.92})

rungs = [Rung("small", "free", "small-model-v1", small, timeout=30),
         Rung("medium", "cheap", "medium-model-v1", medium, timeout=60)]
contract = json_contract({"label": str, "confidence": float},
                         enums={"label": {"spam", "ham"}},
                         grade=lambda obj: obj["confidence"])

result = run("Is this spam? 'You won a prize'", rungs, contract,
             job="spam-check", recorder=Recorder("attempts.jsonl"))
print(result.answer)        # {"label": "spam", "confidence": 0.92}
print(result.rung.name)     # medium
print(result.failures)      # ["small (small-model-v1): not JSON: Expecting value at char 0"]
```

`run()` only returns when some rung passed. When every rung fails (or a
budget or guard stops the climb) it raises `LadderFailed`, and the attempts
are on the exception:

```python
from model_ladder import LadderFailed

try:
    result = run("Is this spam? 'Free money'", rungs, contract, job="spam-check")
except LadderFailed as exc:
    print(exc.result.stopped_by)        # "exhausted", "budget" or "guard"
    print(exc.result.failures)          # one line per failed rung
    best = exc.result.best_failure      # highest-graded failed answer, or None
```

Then look at what happened and pull out training data:

```bash
model-ladder summary attempts.jsonl
model-ladder export attempts.jsonl --job spam-check --min-grade 0.8 --out spam.jsonl
model-ladder demo     # a fake two-rung ladder, no network, prints a summary
```

There is a slightly longer runnable script in `examples/quickstart.py`.

## How it works

### Rungs and the ladder

A `Rung` is `name`, `tier`, `model`, `call(prompt) -> str`, and optionally
`timeout` (seconds) and `cost_hint` (free-form, for your own budget check).

Tiers are `free < cheap < strong`, and a ladder must strictly climb: no
repeats, no going down. A bad order is an error rather than something that
gets sorted for you, because a typo should not quietly change which model
does the work. Two more rules are applied when the ladder is built, and
each dropped rung is listed in `Ladder.skipped` with the reason:

- two rungs on the same model id collapse into the cheaper one (climbing
  would only ask the same model again);
- strong-tier rungs are dropped unless you pass `allow_strong=True`, so a
  default ladder never reaches the most expensive model by accident.

### Running

`run(task, rungs, contract=None, budget=None, *, job, recorder, allow_strong)`

1. Call the cheapest rung with the prompt (in a worker thread when it has a
   timeout).
2. Check the answer with the contract. Pass: return a `Result`.
3. Fail (contract broken, exception, timeout, non-text answer): ask the
   `budget(next_rung, attempts)` check, if you gave one, and step up.
   The budget may return `True`/`None` to go on, or `False`/a reason string
   to stop.
4. A rung that raises `GuardRefusal` stops the climb at once. Use it when a
   provider, or your own privacy guard, refuses the prompt on policy
   grounds: that is not a sign the model was too weak, so asking a stronger
   model the same thing is the wrong move.

`Result` holds `answer`, the `rung` that served it, every `Attempt`
(rung, tier, model, ok, reason, grade, latency, error class), the
`failures` as readable strings, and `best_failure` (the highest-graded
failed answer).

Failure never comes back as a return value. When everything fails, a
ladder built from two or more rungs raises `LadderFailed`; its `.result`
has all the attempts, `ok=False`, `stopped_by` (`"exhausted"`, `"budget"`
or `"guard"`) and the best failure. That holds even when filtering (no
`allow_strong`, two rungs on one model) left only one rung to run, so the
exception you catch does not change with your settings.

A ladder built from exactly one rung behaves like a plain call: you get the
rung's own exception unchanged, or `ContractError(reason)` for a broken
contract. That makes it safe to drop a ladder in front of existing code
that already handles those errors.

A budget check that itself raises is not caught: the exception comes
straight out of `run()` and nothing more is tried.

### Contracts

A contract is any callable `contract(answer) -> (ok, reason, grade)`. A
2-tuple or a plain bool also works, and a contract that raises counts as a
failed check. `grade` is an optional number, higher is better, on whatever
scale you pick per job.

- `json_contract(required, enums=..., grade=...)`: one JSON object with
  required keys of given Python types, optional allowed values, and an
  optional grader. Tolerates a ```json fence around the answer.
- `pydantic_contract(Model)`: uses `model_validate_json` (or `parse_raw`)
  by duck typing. pydantic is not a dependency.
- `non_empty`: the default.

### Attempt records

`Recorder(path, enabled=True, max_chars=20000, extra_patterns=())` writes
one JSON line per attempt:

```json
{"id": "...", "ts": "2026-01-01T12:00:00.000+00:00", "run": "...", "step": 0,
 "job": "spam-check", "rung": "small", "tier": "free", "model": "small-model-v1",
 "prompt": "...", "answer": "...", "ok": false, "reason": "not JSON: ...",
 "grade": null, "latency": 0.412, "error": null, "truncated": false}
```

`run` groups the attempts of one call to `run()`, `step` is the position on
the ladder (0 is the first rung tried), `error` is the exception class name
if one was raised, and `truncated` says whether the prompt or answer was cut.

Trust model, in short: the record file is local data that holds prompts, so
it is treated like a secret-adjacent log.

- Text fields are scrubbed **before** they are truncated. Cutting first
  could slice a token in half so it no longer matches its pattern, and the
  surviving half would be written in the clear.
- The scrubber masks private key blocks (also when cut off), well-known
  token shapes, auth and cookie headers (also as JSON or dict keys), Bearer
  tokens, URL passwords, values of secret-sounding keys (a quoted value is
  masked whole, spaces and all), values of secret-sounding command line
  flags (`--password x`, `--with-token x`), long random-looking strings,
  email addresses and home-directory user names. It is pattern matching and
  errs toward masking too much (`max_tokens=1024` loses its number). Add
  your own patterns with `extra_patterns`.
- Long mixed-case strings that read like a file or URL path
  (`repos/MyOrg/tool-v2/src`) are left alone, so paths in prompts survive.
  The price: a random secret that contains a `/` slips through about 0.3%
  of the time at 32 characters and about 0.05% at 40.
- Each row is one `os.write` on a file opened with `O_APPEND`, so several
  processes on one machine can share one file without interleaved lines.
  On Windows, where appends are not atomic, writers take a file lock first.
  NFS makes no such promise.
- The records file is kept owner-only: created with mode 0600, and if it
  already existed with group or other permissions, those are dropped on the
  next write (only for a regular file you own). The export file is treated
  the same way. This is POSIX only: on Windows the files get whatever
  permissions their folder gives them.
- A recorder failure (full disk, bad path) never fails the run.
- Only the file is scrubbed. In memory, `Result.attempts`, `best_failure`
  and the message of `LadderFailed` hold the raw text, as your own call
  would have.
- Nothing is sent anywhere. Export is a separate, deliberate step, and it
  scrubs prompt and answer again on the way out (see below).

### Summary and export

`summary(rows)` gives, per job, rung and model: attempts, pass rate,
fallback rate (share of attempts that happened after a cheaper rung
failed), grade distribution, mean latency and the training pool (passing,
untruncated attempts). `job_summary(rows)` gives, per job, how many runs
were served by the first rung tried, which is the number that says "this
job can stay cheap".

`export(rows, out, job=None, min_grade=None, system=None, extra_patterns=())`
writes passing attempts as chat fine-tuning JSONL
(`{"messages": [system?, user, assistant]}`), skipping truncated rows and
exact duplicates. It runs the scrubber again on every prompt and answer, so
rows that never went through a `Recorder`, or were recorded before you
added a pattern, cannot carry raw secrets into the file you upload. The CLI
wraps all three; `model-ladder export --scrub-pattern REGEX` (repeatable)
adds patterns on export.

## How it compares

These are good tools that solve neighbouring problems. This is a short,
honest sketch as of late 2026, not a feature matrix.

- **RouteLLM** trains a router that predicts up front whether a prompt
  needs the strong model. model-ladder does not predict; it tries and
  checks. RouteLLM has not seen much maintenance lately.
- **LiteLLM fallbacks**, **pydantic-ai `FallbackModel`** and
  **Instructor retries** retry or fall back on errors or validation
  failures for a single API call. They do that part well and integrate
  with their own client stacks. They do not keep a per-attempt ledger meant
  for deciding which jobs can stay cheap or for building a training set.
- **TensorZero** recorded inferences and feedback for later fine-tuning,
  which is the closest idea to the records here. Its repository was
  archived in June 2026.
- **OpenPipe** captured request logs for fine-tuning small models; its open
  source version has been paused.

model-ladder is deliberately smaller than all of these: no gateway, no
proxy, no client library, just a loop, a contract check and an append-only
file.

## Limits and non-goals

- One prompt for every rung. If different models need different prompts,
  build the prompt inside each rung's `call`.
- At most one rung per tier (free, cheap, strong). That keeps the order
  question simple; put a provider's own fallback inside a single rung if
  you need more.
- A timed-out call keeps running in a daemon thread, because Python cannot
  kill a thread. Its late answer is thrown away, but whatever it costs is
  still spent, and the next rung may run while it is still going (mind SDK
  clients that are not thread-safe). Prefer client-side timeouts in your
  SDK when it has them, and use the rung timeout as a backstop. The worker
  thread gets a copy of your context variables.
- Synchronous only for now.
- The scrubber is a safety net, not a guarantee. It cannot see a secret
  written in plain prose ("my password is ...") or an unquoted value with
  spaces after a secret-sounding key, and it leaves lower-case hex alone
  (it cannot tell an API key from a commit hash). Do not record prompts
  you would not be comfortable storing locally.
- No training, no hosting, no network calls. Export writes a file; what you
  do with it is up to you.

## Development

```bash
uv sync
uv run pytest -q
uv run ruff check .
```

## License

MIT. Copyright (c) 2026 Robert Floyd Dugger (RFD IT Services). See `LICENSE`.
