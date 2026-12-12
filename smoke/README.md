# The smoke harness

This is not part of `cargo test`. It takes the release binary, points it at a real
backend and a real database, and asks whether the product a user installs does what the
documentation says it does. Only the run that certifies rebuilds that binary; `--smoke-1`
runs whatever is already in `target/release`, so build first, or a stale binary will fail
assertions that have nothing to do with your change.

The autotests of the harness itself are a separate thing and run on their own:

```bash
python -m unittest discover -s smoke/tests -t .
```

The unit suite answers a different question, and answers it well: does each piece honour
its own contract? What it cannot see is the defect where no piece violates anything and
the trouble only shows up with all of them running together, in release, against a
backend that can refuse.

Four kinds of defect are invisible from inside the suite. Every one has cost this
project a release or a day:

- **artifact and platform**, a binary that will not start on another distribution;
- **a real backend**, because a mock always answers, and answers correctly;
- **the build profile**, where a `debug_assert!` release removes takes a guard with it;
- **published documentation**, because nothing executes prose.

## What it is not

It does not replace the suite, and it does not repeat the suite outside cargo. What goes
in here is what the suite *cannot* see.

It is also not a design gate. Judgement about architecture belongs to the review gate,
not to a program. And it is deliberately a handful of properties rather than an
exhaustive battery: a harness that grows without limit stops being run, and a gate nobody
runs protects nothing.

## Exit codes

| Code | Meaning |
|------|---------|
| 0 | every scenario passed |
| 1 | a scenario did not pass |
| 2 | the preflight cut before anything ran |
| 3 | **the harness itself failed** |

That last one is why the codes are separate. A bug in the harness must never read as a
verdict on magi-rs, so an exception originating here, a failed reconciliation between
what was registered and what reported, and an invalid `smoke.toml` all exit 3. An
exception raised while interpreting the *product's* output is a different event, and it
becomes a `FAIL`.

## Outcomes

Four, not two.

| Outcome | Meaning | Blocks the gate |
|---------|---------|-----------------|
| `PASS` | the assertion held | no |
| `FAIL` | it did not | yes |
| `CANNOT_TEST` | it was promised, and the environment refused to let it run | yes |
| `OUT_OF_SCOPE` | it was never promised | no |

`CANNOT_TEST` exists because without it everything that could not be checked disguises
itself as green. A scenario that could not run is reported as not run.

## Setting up

```bash
cp smoke/smoke.toml.example smoke/smoke.toml   # then fill it in
python -m smoke --init-env
```

`smoke/smoke.toml` holds the passphrase to the harness's own throwaway vault, so the
preflight refuses to start if anyone else can read the file. It is gitignored. The
example beside it is tracked and carries no real values.

You also need the backend credential exported under whatever name `smoke.toml` gives in
`[backend].key_env`, which is `OPENAI_API_KEY` by default. Against a local Ollama daemon
any non-empty value works, since the daemon ignores it. If it does not resolve the
preflight cuts at step 3, before a single backend run has been paid for.

`smoke/env/` is the persistent environment: a real `.magi/` with a real database that
accumulates history across runs. The persistence is the point, not an optimisation. What
a user actually hits is a database that already has data in it, and an environment
rebuilt every run only ever exercises the first launch, which is the one case that never
breaks. Two scenarios say so out loud. Over an empty environment they report
`CANNOT_TEST`, never `PASS`.

`--reset-env` destroys and rebuilds it when a scenario has corrupted it.

## Running it

Three invocations, and they are not interchangeable.

```bash
python -m smoke --smoke-1                              # after the TDD cycle, before the review gate
python -m smoke --smoke-2 --profile smoke/smoke.toml   # iterating after the gate
python -m smoke --smoke-2                              # the run that certifies
```

Smoke 1 runs when the implementation is finished and before the review gate opens.
Spending a gate that costs several model invocations to find out the code does not work
is pure waste. A design review should not be the thing that tells you it is broken.

Smoke 2 runs after the gate closes, because the gate *edits the code*. A change made to
satisfy a reviewer can break what already worked, and without a second pass that
regression reaches the release under a verdict that no longer covers it.

Only the third form emits a certificate: `--smoke-2`, no `--profile`, nothing failed and
nothing left untested. A cheap-profile run never certifies, however green it comes out.

### The certificate

A certifying run writes `docs/test/smoke-certificate.md`. The name is fixed and each new
certificate replaces the last, so the history is the file's history in git
(`git show v<X.Y.Z>:docs/test/smoke-certificate.md`). The release version is written inside,
along with how many rounds it took to get a green run and which part of the contract it
covers. Read that last part: a green certificate with a short scope is not full coverage.

It is valid for one artifact only. Touch the code after the run and the certificate no
longer describes what ships, so the certifying run has to be repeated. It does not travel
in the package: `smoke/` and `docs/test/` are excluded in `Cargo.toml`, and the exclusion is
checked with `cargo package --list`, never by reading the pattern. Apart from the
certificate, everything the harness generates is ignored by git and cleaned up, so a run
cannot dirty the working tree.

## Operational traps

- **The environment has a working window.** R6 has a 60 s budget and fails auth fast; once
  the environment holds more than about 170 active memories it times out. S9 needs
  accumulated history and fails right after a reset. If both fail at once, suspect drift in
  the environment, not a regression.
- **Park the repository's own `.magi/` first.** A `.magi/` at the repository root turns
  every `magi init` the scenarios run under `smoke/scratch/` into a refused nested
  workspace, and about twenty scenarios cascade into `FAIL` or `CANNOT_TEST` (S2, S11, S13,
  S14, S15, S25 among them). Move it aside for the run (`mv .magi ../magi-gate-parked-magi`)
  and put it back before anything else uses it.
- **Keep the harness's secrets toy-sized.** Every key the scenarios plant is a made-up value
  that is worth nothing, and the source lines that hold one carry `# allow-secret-scan` so
  the repository's own secret scan leaves them alone. Do not paste a real credential into a
  scenario or a fixture.
- **`env/` and `scratch/` protect themselves.** Each carries a `.gitignore` of `*` plus
  `!.gitignore`, so the directory exists in a fresh clone, nothing inside it can be
  committed, and the rule cannot be ignored away. A `.gitkeep` would make the directory
  exist without stopping anyone from committing the database that grows inside it.

## Antipatterns

Each of these has been done here once.

- **Certifying only small inputs.** If the typical user scenario involves a large input,
  the harness needs one; a smoke test that feeds only small payloads certifies what never
  fails.
- **Reading a scenario that could not run as a pass.** `CANNOT_TEST` blocks the gate and
  is reported as not run. Nothing downstream may turn it into green.
- **Writing into the working tree.** Anything the harness generates stays ignored and is
  cleaned up. The one exception is the certificate.
- **Catching a scenario's own exception and calling it `FAIL`.** An exception raised by
  the scenario is a defect of the harness and ends in exit 3. Only a failure in
  interpreting the product's output is a `FAIL`.

## The cheap profile

`[profile.cheap]` in `smoke.toml.example` is a candidate list. It is not a declaration.

No model has been measured against magi-rs's own prompts yet, so this repository has
never run with `--profile`, and every number below was taken with the product's own
defaults. The rule the project holds itself to is that no cheap model gets declared
without being measured. The honest state of that work is: not done.

The list inherited from MAGI-Core covers verdict-shaped properties only. The main
agent's tool-calling axis, which S5 needs, was never exercised there, so treat the
exclusions below as a starting point:

| Model | Why it was excluded |
|-------|---------------------|
| `gemma4:cloud` | never reasons |
| `gpt-oss:20b-cloud` | ignores `think:false` |
| `nemotron-3-nano:30b-cloud` | truncates its verdict JSON about one run in three |
| `mistral-large-3:675b-cloud` | invalid JSON, and never reasons |

`[profile.cheap]` may also carry `decision = "<one model>"`, the System One model `magi decide`
runs. The harness writes it into `[decision].model` and deletes every
`[[decision.fallback]]` block: the product refuses a chain that repeats a model, and one model is
not a chain. Without the key the section stays as `magi init` wrote it. No expected reds are
declared for it yet; when a run produces a deterministic one, its cause goes in this section.

When a profile is finally declared, its expected reds belong here with the written cause
of each. A deterministic red with a reason beside it can be audited. An intermittent one
gets rationalised until somebody deletes the assertion.

## What it costs

Measured on 2026-08-26 against a local Ollama daemon, product defaults, on a green
run: **558 seconds end to end** for the preflight, eight product runs and nineteen
scenarios. Two individual numbers were taken directly, because they are the ones that
decide the total:

| Run | What it does | Wall clock |
|-----|--------------|-----------:|
| R4 | consult, 250 kB payload, structured verdicts | 103 s |
| R6 | query against a backend that answers 401 | 18 s |

The other six are short queries and consults; nothing measures them individually, and a
table of invented per-run numbers would be worse than none.

**PM-S-5 re-measured every trio-touching run against the 0.21.0 defaults** (the
65 536-token cap, the `kimi-k2.6:cloud` Balthasar seat) before SMOKE #1, since the old
numbers above were taken under the 16 384-token cap and the previous trio:

| Run | What it does | Wall clock (0.21.0 defaults) |
|-----|--------------|-----------:|
| R4 | consult, 250 kB payload, structured verdicts, `--timeout 16820` | 283 s |
| R5 | query with `--consult --auto` | 170 s |
| R8 | consult, small payload | 67 s |

Measured 2026-09-27, 08:48:48-09:09:47 UTC, against `http://localhost:11434/v1` (local
daemon, `:cloud` models), release binary of `03f81f4`
(`planning/milestones/MS2-smoke-measure.md`). Each run's harness timeout carries at
least double its own measurement, because the cloud endpoint's pace varies by time of
day (PM-S-8) and a single overnight sample is not a guarantee for a morning one.

**R4 no longer reproduces failure #4, and that is a deliberate trade.** The spec picks
S7 as the direct reproduction of a `--timeout`-driven ceiling collapse, and 300 was the
value that collapsed it. At 16820 the arithmetic assertions still check the derived
relation, but `ceiling_floored` is false and the collapse itself is out of reach outside
a hang. What was bought is a run that can complete at all; what was sold is the
reproduction. A cheap standalone assertion on a low-`--timeout` run would buy it back
without a trio invocation, and it is not written yet.

R4 dominates, and its budget is the number worth understanding before you touch it. The
product divides `--timeout` across two attempts of each of three models per mage, so a
healthy run spends a small fraction of what a fully rotating one is allowed. At
`--timeout 300` the derived budget came to 24 seconds per attempt, the 250 kB consult
abandoned after 82 seconds, and eight assertions across four scenarios went red from that
one number. At 1800 the same payload against the same backend finished in 103 seconds
with three real verdicts.

**v0.21.0 (PM-S-5) moved the number again.** The shipped output cap grew to 65 536
tokens and Balthasar's default seat became `kimi-k2.6:cloud`, a reasoning model that
needs up to 700 seconds per request to use it. `--timeout 1800` derives only 74 seconds
per request, so at the shipped defaults R4 would certify the pool's fallbacks
recovering the seats rather than the titular trio that actually ships. `--timeout
16820` derives 700 seconds per request (2335 seconds per mage, the same clock `docs/`
recommends for a MAGI gate) and was measured against `http://localhost:11434/v1` with
the release binary of `03f81f4`: R4 finished in 283 seconds with three titular
verdicts, no HTTP 400 and no context-window rejection. A run that genuinely hangs can
take up to the harness's own ceiling, 20 184 seconds, 20 % above the product's -- the
harness never kills the abandonment R4 exists to observe.

**Four rounds were needed to reach the first green**, and what the three red ones found is
worth more than the green: two guardians that could never have passed, one control that
carried a different prompt from the run it controlled, one detector reading another
scenario's fixtures, and a defect in the product itself. None of them would have turned up
by reading the code.

**S25 adds one trio consult per run (v0.20.0, REQ-EE-3).** It is standalone rather than
piggybacking on R4, because its property has to hold on the trio the operator actually
configured, not on a payload this harness invented. Its clock is R4's own measured one
(`--timeout 16820`, harness ceiling 20184 s), so a seat that runs long abandons typed
rather than being killed by the harness. Its own wall clock is not estimated here: it is
measured on the first SMOKE #1 run of this milestone and recorded, with its date, once
that number exists.

### The decide scenarios (v0.23.0)

D1 to D10 add 26 assertions, and S13 gains two (the documented `decide` flags exist; the
`[decision]` example in `docs/magi.toml.example` parses). The second half of the feature
adds D11 to D13 (seven assertions) and two more to S13. The harness now promises 39
scenarios and 118 assertions.

| Id | What it measures |
|---|---|
| D11 | an agent call to `decide` at the default tier (no `--auto`) is approved. `CANNOT_TEST` when the main model did not call the tool: reaching for it is the model's behaviour |
| D12 | a consult whose decision endpoint is dead still completes, the run log holds exactly one mode fallback entry with its cause, and neither stdout nor stderr names it |
| D13 | in the `tool_calls[]` record of an agent `decide` call the state is `<omitted>`, the questions and the result stay, and a unique state marker is in neither the record nor the `magi_rs::decision` log lines. `CANNOT_TEST` when the model did not call the tool |
| S13 (+2) | the four `/decide` forms and the `decide` tool are named in the published guides and still defined in the sources (existence, not behaviour: the TUI cannot be driven here); and no `--help` screen of the release binary, root and every nested subcommand, shows a development id or raw Markdown |

D11 and D13 run `magi query` against the persistent environment and D12 runs `magi consult`
in a scratch workspace; D12 costs one trio consult. The smoke runner has no subset flag, so
a dry run of these means a whole `--smoke-1` run.

**Keys.** D2 and D4 call OpenRouter and read the key from `DECISION_API_KEY` in the harness's own
environment, at run time. Nothing is read from a file in the repository, and the value is declared
as planted so the archive scrubs it. Without a key they report `CANNOT_TEST`, never `PASS`; D5 and
D7 need the network only to reach the host and report `CANNOT_TEST` when it is unreachable. Every
other invocation blanks `DECISION_API_KEY`, so an exported key never travels to a local daemon.

**What they run on.** D1 uses the persistent environment's own `magi.toml`, the file the preflight
normalised, so it is the scenario that proves the cheap profile left a loadable `[decision]`. D3,
D4, D5, D7, D8 and D10 seed a scratch workspace with `magi init` and rewrite only its `[decision]`
section. D3 puts a model that cannot exist (`ABSENT_DECISION_MODEL`) in front of the real one; the
preflight never asks for it because it reads the environment's toml, not the scratch one.

**The slow endpoint (D10).** The `--timeout` assertion points `[decision].base_url` at a listener
the harness runs that accepts a connection and never answers. It is not a model mock: it says
nothing. The toml says 120 seconds, the flag says one, and the attempt has to end as a `timeout`
inside ten.

| Id | What it protects |
|----|------------------|
| D1 | one question of each type against local Ollama, Magi's confidence, model and usage named |
| D2 | the same against OpenRouter, with a numeric cost and a legend for every score level |
| D3 | an absent primary rotates to the declared fallback and is recorded as `model_not_found` |
| D4 | an account-policy refusal rotates, is named `account_policy`, and repeats no provider text |
| D5 | a hosted endpoint without a key is `missing_key`, exit 2, and `vault ls` still runs |
| D6 | a v0.22.0 `magi.toml` and an empty one are refused with the way out named |
| D7 | a dead endpoint is `decision_unavailable` with no answers; a missing API prefix names the URL tried |
| D8 | a threshold nothing reaches ends the chain, every hop reported as `low_confidence` |
| D9 | a planted credential reaches no stdout, no stderr and no run log |
| D10 | `-q` conflicts, `-o`, `--timeout` and an explicit `model` behave |

**Observations without a verdict**, to record from the archived runs and not to assert: D1's
latency per model (a fixed floor of about two seconds against `localhost` is the IPv6 signature of
assumption A4), the time `decide` takes without `--no-memory` and with a passphrase (Argon2 per
invocation), and the body OpenRouter returns for an unknown model, which belongs in the product's
404 markers if it is new.

### The adoption scenario (v0.24.0)

D14 adds two assertions: the scaffold names its decision model (`clef:cloud` since v0.26.0,
`clef-flash` before) with its threshold active, and
`magi decide` answers the three-type example request with it. As of v0.24.0 the harness
promised 43 scenarios and 127 assertions; the current totals are the two constants in
`smoke/registry.py`.

| Id | Invariant | Without its environment |
|---|---|---|
| D14 | in a workspace scaffolded by `magi init`, the parsed `[decision]` section has `model = "clef:cloud"`, an active `min_confidence = 0.85` and `nimble` as first fallback with the same active threshold; and `magi decide` run there with the example request exits 0 with `clef:cloud` as the answering model | `CANNOT_TEST` with no reachable local Ollama (the runner's backend rule), and for the second assertion when the first hop fails because the model is missing, unreachable, timed out or answered with a server error (`http_5xx`), because the daemon is signed out (`unauthorized`, fix: `ollama signin`) or because the cloud quota is spent (`rate_limited`); never `FAIL` for those |

D14 certifies the default decision path only on a daemon that is signed in (`ollama signin`)
and has cloud quota left. Signed out, or with the quota spent, its second assertion reports
`CANNOT_TEST`, never `PASS`, and a run with any `CANNOT_TEST` emits no certificate, so the
default path is never certified by a run that could not reach it. The cause strings come from
the product: a 401 or 403 is `unauthorized`, a 429 is `rate_limited`, and a 5xx is `http_5xx` (`src/decision/error.rs`).
Three other endings of the first hop stay `FAIL` in the harness, even though the product itself
moves on to the next model: `rejected` (an HTTP 400), `invalid_response` (an answer that does not
validate) and `low_confidence` (an answer under the 0.85 threshold, which `nimble` then answers). D14
names no cause for them; any first hop outside the `CANNOT_TEST` causes above that leaves another
model answering fails the exit-0-with-`clef:cloud` check. The certifying environment runs Ollama
0.40.5 or later, which serves `clef:cloud`, so a rejected, invalid or under-threshold cloud head
there means the shipped default does not answer the example request. On an older daemon the `FAIL`
for `rejected` is the intended outcome, and a loud one.

The threshold is read from the parsed file, so a commented-out line does not count. D14 seeds
its own scratch workspace and keeps the text `init` wrote, so it judges what a new user gets,
not the persistent environment's profile. The first assertion fails if `SCAFFOLD_DECISION_MODEL`
in `src/defaults.rs` changes.

### The per-section key scenarios (v0.24.0)

K1 to K3 add seven assertions (2 + 3 + 2). As of v0.24.0 the harness promised 42 scenarios and
125 assertions, and the adoption scenario D14 raised that to 43 and 127. The current
totals are the two constants in `smoke/registry.py`.

| Id | Invariant | Without its environment |
|---|---|---|
| K1 | with the principal on `localhost` and the trio declared on `127.0.0.1`, the run log holds exactly one entry naming `MAGI_API_KEY` and the trio's origin, and neither `stdout` nor `stderr` shows the withheld-key notice | `CANNOT_TEST` with no reachable local Ollama (the runner's backend rule); the screen half is `CANNOT_TEST` when the log entry is missing, because a quiet screen would prove nothing |
| K2 | a `MAGI_API_KEY` shaped `sk-ant-` under `kind = "openai-compat"`, and one shaped `sk-or-` under `kind = "anthropic"`, each warn on `stderr` naming `MAGI_API_KEY` and `[magi].kind` without the value; a `sk-or-` key under `openai-compat` does not | none needed: the principal points at a closed port and the warning is written before any request. The third assertion is `CANNOT_TEST` unless one of the first two showed the warning |
| K3 | against OpenRouter as the trio, `MAGI_API_KEY` makes a consult answer, and without it (the principal's toy key is sent instead) the consult fails naming `MAGI_API_KEY` | `CANNOT_TEST` without a key in `DECISION_API_KEY` (same variable as D2 and D4), and for both assertions when the trio does not answer with the key: a stale key and a dead network look alike, so the second assertion is judged only once the first showed the endpoint working |

Every key these scenarios plant is a toy value (`sk-ant-toy-0001`, `sk-or-toy-0001`) and is
declared as planted so the archive scrubs it. K1 and K2 run `magi query --no-memory` in a scratch
workspace seeded with `magi init`, with every other key variable blanked so the harness's own
environment cannot leak in. K3 runs `magi consult` and costs two trio consults on three low-cost hosted
models (`HOSTED_SEATS` in `smoke/scenarios/keys.py`), each under 1 USD per million tokens.
They were measured on 2026-10-13: with a valid key a consult answered in 55 to 71 s. Free-tier
models were rejected after the same measurement, because the ones OpenRouter listed that day
answered 429 or 404 and would have made the scenario intermittent.

**The interactive window is not driven.** The withheld-key notice is routed by the same function in
every surface, so K1 runs headless, where the screen is `stdout` plus `stderr`. A terminal
route that differed would be a unit-test property of that function, not something this harness can
see without a pseudo-terminal.

**Mutations.** Removing the shape warning from `SectionKeys::startup_notices` must turn K2 red;
sending the withheld-key entry to the screen must turn K1 red.

**Cheap profile.** K1 uses the scaffold's own models and sends one trivial prompt; K2 sends a
prompt to a closed port. Neither has an expected red.

### The envelope `system` field scenarios (v0.25.0)

S44 to S46 add ten assertions (4 + 3 + 3), taking the harness to 46 scenarios and 137
assertions.

| Id | Invariant | Without its environment |
|---|---|---|
| S44 | `query` fed an envelope with a `system` field and no override flag exits 0, writes the ignored-field warning to `stderr` even at `--log-level error`, and reports `applied_caps.system_ignored: true` and `system_override_applied: false` | `CANNOT_TEST` with no reachable backend (the runner's backend rule); the exit assertion is `CANNOT_TEST` when the run fails with a `provider` or `timeout` error, as in S45 |
| S45 | `consult --allow-system-override` fed the same envelope reports `system_override_applied: true` and `system_ignored: false`. Both flags are read from any JSON document the run wrote, error envelopes included, since they record what was installed before the mages were called. Only the first assertion needs a healthy trio | the first assertion is `CANNOT_TEST` on a provider or timeout error; the other two are `CANNOT_TEST` only when the run left no capture, and `FAIL` when stdout carries no `applied_caps` |
| S46 | a `system` one byte over the default `max_system_bytes` (16 384) exits 2, names `max_system_bytes` on `stderr` and writes no `response` or `consult` output to `stdout` | none: the refusal comes before any model is reached |

**Cost.** R9 is one short `query` with `--no-memory`. R11 never reaches a model. R10 is a complete
`consult` of the trio on a small payload, the same kind of run as R8, with the same 300 s
harness timeout. Its wall clock has not been measured yet: `TRIO_RUNS_MEASURED_S["R10"]` carries
R8's 67 s provisionally. It is measured twice, once with the cheap profile on the first
real-backend run and once with the product defaults on the run that certifies, and both
figures are written here when they exist.

### The code-review scenarios (v0.25.0)

S47 to S51 add sixteen assertions (5 + 2 + 3 + 3 + 3). The harness now promises 51 scenarios and 153
assertions. S47 had a sixth, "every discarded finding carries its cause", until 2026-11-05: whether
anything is discarded depends on the trio inventing a location, so it was `CANNOT_TEST` on every honest
run and no certificate could be issued. The discards are now an observation without a verdict, printed
under `observations (no verdict):` in the report, and the cause property is held by the unit suite
(`src/review/validate.rs`, `src/review/pipeline.rs`).

| Id | Invariant | Without its environment |
|---|---|---|
| S47 | `code-review gen` over a generated tree that plans at least three batches exits 0, prints a JSON document with `code_review.batches_planned` of at least 3 with `batches_completed` equal to it and an empty `failed_batches`, and one `consult.consensus` (an object with a non-empty label and verdict, under a key no object of the document repeats), and keeps every located main finding inside the generated files (with `\` read as `/`; a finding with a line but no file is `FAIL`). The parse assertion also requires a `code_review.discarded` list (missing or not a list is `FAIL`: whether the product writes it does not depend on the trio); what that list holds is reported as an observation on it (how many, and how many carry no cause), with no verdict | `CANNOT_TEST` with no reachable backend. One or two batches is `CANNOT_TEST` when every model of the pool measured a window (the input is sized for the 32 768-token default of an unmeasured model), else `FAIL`; zero or a negative count is always `FAIL`, because the generated files are not empty. Fewer batches completed than planned is `CANNOT_TEST` when `failed_batches` lists exactly the missing ones (distinct 1-based batch numbers no larger than the plan, one per missing batch, none whose metrics in `batches` show tokens, and a `clock expired` run that is the tail of the list and names every batch from the one the clock cut to the last) and each failed for a reason the backend gave (its text starts with `http error`, `network error`, `timeout`, `auth error`, `retry abandoned`, `endpoint down`, `external provider error`, `insufficient agents` or `clock expired`), else `FAIL`; a run that planned one or two batches over an unmeasured window is still `FAIL` then, because the planned count is judged whether or not every batch ran; equal counts beside a non-empty `failed_batches` are `FAIL`. When no batch completed and every planned one is listed that way, the product exits non-zero (`no batch completed`) and writes no consensus, so the exit and consensus assertions are `CANNOT_TEST` too, never `FAIL`. No located finding is `CANNOT_TEST`: a real trio cannot be forced to report one. A missing `findings` key is `FAIL`, never an empty list that passes |
| S48 | a path outside the workspace exits 2 and `stderr` says so | none: the refusal comes before any model is reached |
| S49 | a directory holding only a binary and a file named after a key-shaped toy secret exits 2 and `stderr` says there is nothing to review, leaving out exactly those two files, the binary as `binary` and the secret as `secret` (a missing, extra or swapped entry is `FAIL`), and the toy secret's value appears in none of stdout, stderr or the run log (the failure names where, never the value; RV22 covers every byte that leaves the process, not only what reaches a model) | none. A log file that could not be read whole, with the secret nowhere else, is `CANNOT_TEST` for the third assertion; no log directory is a `PASS`, since a refusal may stop before logging |
| S50 | `--timeout 20 --log-level error` over the S47 tree exits 2, `stderr` names the batches (at least one: a pool that measured a larger window plans fewer than three over the same tree, and the refusal fires at any count), the per-batch ceiling, the 15 s floor and a minimum `--timeout` above the 20 s asked for (20 s is below the 24 s one batch needs at the floor even with no rotation and no retry), and the review workspace's run log holds a line with this run's id and that same text. The numbers must agree with each other under any `[magi]` config: the wall clock per batch is 20 s divided by the batches, a batch needs at least 24 s, the ceiling shown is the raw one of that wall clock (below the floor and not above the wall clock), and the minimum is exactly batches times need. The count is printed as `N batches` at every N, one included. S50 checks that the numbers agree, not that the count is the plan's: how many batches the tree makes depends on the pool's window, which the harness does not read, so a product printing a wrong but self-consistent count passes here; the count itself is pinned in Rust (`pre_budget` in `src/review/clock.rs` and its tests) | none. A run that published no run id, or a missing log directory, is `FAIL` for the log half: the run is deterministic and RV-S7 requires the log. The product prints `run: <id>` outside the logging layer, so `--log-level error` does not hide it (`test_the_stderr_run_id_is_printed_whatever_the_log_level` pins that). A log file the executor could not open, with no readable line carrying the refusal, is `CANNOT_TEST` for the log half (`RunResult.review_log_unreadable`). The log is the copy the executor captured right after R15 (`RunResult.review_log`), never the live directory, which the next review run rebuilds |
| S51 | `--timeout 20 .` over the review workspace's root, which holds its `.magi` and `.git` beside R14's binary and secret, exits 2 and `stderr` says there is nothing to review, and one of the `.magi/` files git listed in the workspace before the run is named among the omissions as `ignored`, while no `.magi/` or `.git/` path, nor a `.magi-rs-memory.db*` file, carries any other cause. Those names are read as the product reads them: any component, ASCII-case-insensitive, trailing dots and spaces trimmed, and the paths git listed are compared with `\` read as `/` like the omission list. A protected file taken for review would make the input reviewable and end at the budget refusal instead; one opened and classified would carry `binary`, `secret` or `not utf-8`. S51 reads the product's report, not its file accesses: a product that opened a protected file and still reported it as `ignored` would pass here. That nothing protected is read is held in Rust (`src/review/filter.rs` leaves a protected path out by its name before any read), and the harness adds no instrumentation to the release binary. The omission list is parsed entry by entry, each anchored on one of the product's causes, so a path may hold commas, semicolons or spaces; a list that is missing, empty (the product writes the marker only before an entry) or does not parse to the end is `FAIL`, never an empty pass | `CANNOT_TEST` for the third assertion when git lists no `.magi/` file in the workspace (a global ignore rule, for one, hides it from the product too), or only SQLite `-wal`/`-shm` side files (which come and go with the store, so none has to be named), so the exclusion had nothing stable to exclude, and when one of the `.magi/` names git lists holds ` (<cause>), ` or ends in ` (<cause>)`: the list reads such a name as two entries, so it cannot say what the product did with it; and when the refusal cut its list with `, and N more` (the product names at most 20 omissions) without naming every listed `.magi/` file as `ignored`, because the unnamed ones may be in the cut tail, read and classified. A refusal whose uncut list names no `.magi/` file while git listed some is `FAIL` |

**A hung refusal is `FAIL`.** Everywhere else a run that outlives its timeout is `CANNOT_TEST`,
because a slow provider is not a product defect. R11 and R13 to R16 reach no provider: the product
refuses them before any model call, so a timeout there is a hang in envelope parsing, path
validation, git handling or filtering, or a model call that should never have happened. S46 and
S48 to S51 therefore declare `inspects_timeouts` and report every assertion of a timed-out run as
`FAIL`, without judging the exit code 0 the executor gives a run it had to kill.

**That no model was reached is measured.** A refusal's exit code and `stderr` read the same whether
or not the product paid for a model first, so R13 to R16 declare `forbids_model_calls`. The
executor serves a loopback counter that answers every request with 503, points every active
`base_url` of the review workspace's `magi.toml` at it (adding a root one when there is none,
since the built-in default is a real local daemon) and `OPENAI_BASE_URL` too, and records each
request's method and path. Every request except the capability probe (`/api/show`, `/api/tags`,
which sizes the batches before the budget refusal and costs no completion) lands in
`RunResult.model_requests`, and the runner answers every scenario reading such a run with one
`FAIL` naming them, before the scenario sees the capture. Measured against the release binary:
R13 sends nothing, R14 to R16 send three `/api/show` probes each. With the probe unanswered the
pool's window counts as unmeasured, so S50 sees the batch count of the default window.
Since a silent counter proves nothing if the product never reached it, and R13 sends nothing at
all, the rewritten `magi.toml` is parsed back before the run: a `base_url` anywhere that is not the
counter (a quoted key, an inline table), or a `provider`/`kind` of `anthropic` (whose seats post to
a fixed URL), stops the harness with exit 3, and `MAGI_PROVIDER` is blanked for the run. The run
also drops `HTTP_PROXY`, `HTTPS_PROXY` and `ALL_PROXY` in either case and sets `NO_PROXY` to
`127.0.0.1,localhost,::1`: the product's HTTP client honours the system proxy and does not exempt
`127.0.0.1`, so an inherited proxy would carry the requests past the counter and leave it empty.
Only refusal runs lose the proxy; the others keep the shell's environment, because some reach a
real backend off loopback that an operator behind a proxy needs it for. Every product invocation,
refusal or not, gets loopback added to whatever `NO_PROXY` it inherits, so R6's error backend and
the decide and memory scenarios' loopback stand-ins are reached directly on a proxied host too; R6
also records how many requests its backend answered, and when it saw none S10 reports a clean
search as `CANNOT_TEST` (the product's error path the scenario searches was never walked); a
credential it does find there is still a `FAIL`. The probe
paths are pinned to magi-core's `OllamaProvider` requests by `tests/test_rust_sync.py`.

**What they copy from the product.** S50 and S51 read refusals, and a refusal writes no JSON, so
`stderr` is the only place their numbers and omission lists appear. The scenarios parse it with
patterns tied to the product's wording, and R12's input is sized with copies of the batch constants.
`smoke/tests/test_rust_sync.py` reads the Rust source (the batch constants in `src/review/window.rs`,
the refusal texts and causes in `src/review/error.rs` and `src/review/filter.rs`, the floor and the
attempt arithmetic in `src/magi/mod.rs`, the integer split and the raw refusal ceiling S50 checks in
`src/review/clock.rs`, the JSON keys S47 reads in `src/review/report.rs`, `src/tools/code_review.rs`
and `src/tools/consult.rs`, and the git view the executor checks visibility with: `GIT_VISIBLE_QUERY`
against the product's `LS_FILES_ALL` in `src/review/input.rs` and `HARNESS_GIT_CONFIG` against
`NEUTRAL_GIT_CONFIG` in `src/system/review_git.rs`, and `PRODUCT_GIT_VARIABLES` against the `GIT_*`
variables the product's git runs carry (`TOOL_ENV_ALLOWLIST` in `src/tools/proc_group.rs` and the
scrubbed spawn in `src/system/review_git.rs`), none of which changes what that query lists, and the never-reviewed names with their spelling rule
(`NEVER_REVIEWED`, `MEMORY_DB_PREFIX` and the trailing-`.`/space trim and ASCII case fold of
`is_never_reviewed` in `src/review/source.rs`, which `same_product_name` copies), among others) and fails when a copy or a pattern no
longer matches, so a wording or constant change in the product shows up in the harness's own tests, not
as an unexplained `FAIL` at SMOKE time. Every presence check goes through `smoke/tests/rust_source.py`,
which reads only code lines (a line starting with `//` is skipped) and requires exactly one match, so
an old value left in a `///` comment above a changed constant cannot answer for it, and a second
definition fails the test instead of passing unnoticed.

**How the input exists.** A review reads files from disk, and the product leaves out whatever
`.gitignore` excludes when it reviews a directory inside a git repository. The environment's own
`.gitignore` is `*`, so the review runs do not execute there. R12 to R16 name a separate workspace,
`smoke/scratch/review-ws`, which the executor rebuilds from nothing before each of them: it copies
the environment's `.magi`, runs `git init` so git's top level is the workspace itself and no outer
rule applies, and writes the files the run declares (`RunDefinition.files`). Nothing is committed.
Before the product is invoked the harness runs `git ls-files --others --exclude-standard` in the
workspace and checks that every declared file is listed. If one is not, the harness stops with its
own error (exit 3), because an input the product could not see says nothing about the product.
R12 and R15 share one deterministic tree (`gen/a.rs`, `gen/b.rs`, `gen/c.rs`, about 288 kB).
`review_input_files()` raises a harness error if that tree is smaller than three batches of 60 % of
the 32 768-token default window at four bytes per token. R14 writes `skipped/pixel.png` (NUL bytes)
and a file named after a toy `sk-ant-` key (holding the same key), so its "nothing to review" comes
from both files being skipped, as binary and as secret, and not from their being invisible. The key
is in the name on purpose: since T3.7 a key in a file's content is masked and the file reviewed, which
would reach a model; only a key in the path still leaves a file out unread (the product prints it as
`<path redacted: anthropic-key>`). The product excludes `.magi/`
and `.git/` from the review on its own, and the harness does nothing to help it. R16 is what tests
that: it reviews the workspace root and writes R14's two files so that nothing else there is
reviewable. The workspace is a git repository, so the product lists it with `git ls-files`. Git
names `.magi/`, which the product leaves out and lists among its omissions, but never names its
own `.git/`: only the `.magi/` half of S51 exercises the product's exclusion, and the `.git/` half
only checks that nothing the product reports names it. Right before the product starts, the executor lists the workspace again with the same query and records the paths it sees with a `.magi` component at any depth, as the product reads them (`RunResult.protected_visible`), which is how S51 tells an exercised exclusion from one that had no candidate. The executor refuses to build the
workspace (exit 3) unless its path resolves strictly under the scratch area, checked before anything
is created or deleted. It also refuses (exit 3) when any component of the workspace path below the
repository root is a symlink or a junction, `smoke/`, the scratch area and the workspace itself
included, and when the environment's `.magi` holds one: a linked parent resolves on both sides of the
containment check, so deleting through it would empty the tree it names, and copying would follow a
link the environment never needs. A hard-linked file in `.magi` is refused too: it is a regular file
to every link test, yet may be a file outside the environment. The copy itself is not
`shutil.copytree`: it walks and copies in one pass with the log capture's machinery, listing each
directory only while it is still the one checked and copying each file from the descriptor it
opened, so a link or hard link swapped in after the check is refused by the copy, never followed.
Junctions are
detected with `os.path.isjunction` from Python 3.12 and, on the 3.11 floor, from the reparse tag
`os.lstat` reports on Windows, so a junction is refused on every supported version. A directory under
`.magi` that cannot be listed, or a link check that fails, stops the run with exit 3: a link inside
it could not be ruled out. A component swapped for a link between that check and the deletion is not
guarded: the scratch area is inside the repository, under the environment's lock,
and whoever can swap a directory there already controls the harness's own code. A link INSIDE the old workspace is not refused: `shutil.rmtree` unlinks a symlink or a junction it meets without descending into it (on Windows since Python 3.8, so on the 3.11 floor too), and `test_rebuilding_the_workspace_never_deletes_through_a_junction_inside_it` pins that with a real junction. The run log is captured without following links: the chain from the repository root down to `.magi/logs` is tested again after the product exits (the product runs in the workspace and could swap it, or a component above it, for a link), a link anywhere on it leaves the capture empty and is named, and a link under the workspace's `.magi/logs` is never read and is named in `RunResult.review_log_unreadable`, and so is an entry that is not a regular file (a fifo, socket or device) and a file over the capture caps (`MAX_REVIEW_LOG_FILE_BYTES`, 16 MiB per file, and `MAX_REVIEW_LOG_TOTAL_BYTES`, 64 MiB per run; each file is read in chunks and no further than one byte past what the caps still allow, so a file that grew after its size was read is dropped without being held whole), so a faulty product's huge log is named instead of exhausting the harness, and a scenario that finds nothing in what was read reports `CANNOT_TEST`. Every other read of a log directory the product writes (`smoke.logs.scan`, and the decide, keys and vault scenarios' log searches) goes through the same walk and open, never through a link or a hard link, with `MAX_ENVIRONMENT_LOG_FILE_BYTES` (64 MiB) per file and `MAX_ENVIRONMENT_LOG_TOTAL_BYTES` (256 MiB) per read, far above what the environment writes; a file left out is named, never skipped in silence. A listed file is opened
only if it is still the file the walk listed: its device and file number are recorded when it is
listed and compared with the opened handle's (`os.fstat`; on Windows the volume serial and file
index), and POSIX opens it with `O_NOFOLLOW` and `O_NONBLOCK`, so a file swapped afterwards for a
link, a hard link or a fifo is named `changed after it was listed, not read` (or by the open's
error) instead of being read through. The chain is tested again after the read, so a directory on
it swapped for a link during the capture drops the whole capture and is named. What is left is a
directory swapped for a link and back again between those two tests: the product would have to
race the harness twice inside one capture. The `.magi` and `logs` names are compared as the product compares them: ASCII case folded, trailing dots and spaces trimmed. A run definition that declares files without the review workspace in its argv is a harness error, because nothing would write them. Every review run starts the product with the workspace as its working directory, so a relative input (`gen`, `.`, `../smoke-hostile-target`) names the same path whether the product joins it to `-w` or to its working directory.

**Cost.** R13, R14, R15 and R16 never reach a model. R12 is a review of at least three batches by the
real trio plus the gate. The tree is about 240 000 tokens and the product fills a batch to 50 % of
the smallest window in the pool, which since 0.27.2 is measured for every fallback: 131 072 tokens
for `gpt-oss:120b-cloud` (65 536 per batch), so it plans four batches. Through 0.27.1 the tree was
72 000 tokens, sized for the 32 768-token window the unmeasured fallbacks were credited with. Its harness
timeout is 3 000 s and `TRIO_RUNS_MEASURED_S["R12"]` carries 1 500 s provisionally: five of R4's
283 s plus the gate. It has not been measured yet; the figure is written here when it is.

### The review context scenario (v0.25.0)

S52 added two assertions (52 scenarios and 155 assertions when it was added) and a third in MAGI §6 MS3 loop 3, the `trimmed` declaration; the current totals are in the latest section.

| Id | Invariant | Without its environment |
|---|---|---|
| S52 | `code-review ctx` over one small file, with the review workspace's `[embedding]` pointed at a loopback endpoint that answers every request with an HTTP error at once, exits 0 and prints a JSON document whose `code_review.without_embedder` is `true` and whose `code_review.trimmed` names `index unavailable` or `the embedder did not answer`: the review runs without documentation and history and says so, cause included (RV07). A missing key, any value other than `true`, a `trimmed` entry without a string `label`, or a `trimmed` that names neither cause is `FAIL` | `CANNOT_TEST` with no reachable backend; a timed-out R17 is `CANNOT_TEST` too |

R17 rewrites only the `[embedding]` table of the copied `magi.toml` (`embedder_pointed_away`, over
`point_embedding_at`), to an error backend served for the run; the trio and the gate keep the real
backend. A served error, never a guessed port: port 9 is the discard service where it runs (Windows
ships it), which accepts a request and never answers, and a freed port can be dropped instead of
refused; either way the run would hang. A run that declares this rewrite without the review workspace in
its argv is a harness error.

**Cost.** R17 is one batch by the real trio plus the gate, over a four-line file. Its harness timeout
is 900 s and `TRIO_RUNS_MEASURED_S["R17"]` carries 300 s provisionally; it has not been measured yet.

### The content-masking scenarios (v0.25.0, REQ-RV22)

S53 and S54 add seven assertions (4 + 3; 54 scenarios and 162 assertions when they were added).
S49 covers a secret in a file's NAME; these cover its CONTENT.

| Id | Invariant | Without its environment |
|---|---|---|
| S53 | `code-review rv22keyed` over one Rust file whose content holds a single-line toy key exits 0 and prints JSON in which `code_review.masked` is exactly `[{path: rv22keyed/keyed.rs, cause: secret, pattern: anthropic-key}]` with `masked_unlisted` 0, `code_review.skipped` is empty with `skipped_unlisted` 0 (the file was reviewed, not left out), and the raw key, whole or any fragment of at least 6 bytes of its random body (`MIN_LEAK_FRAGMENT`; shorter ones occur in ordinary text and prove nothing), appears in neither stdout, stderr, the run log nor any request (target, headers or body) the recording relay forwarded (a response body is the backend's output, not egress), and a trio prompt carries the file's code with `<redacted: anthropic-key>` | `CANNOT_TEST` with no reachable backend; a timed-out R18 is `CANNOT_TEST` too |
| S54 | `code-review rv22pem` over a directory holding only a toy PEM private-key block exits 2, stderr says nothing to review and its omission list is exactly `rv22pem/server.pem (secret)`, and no line of the block, its `BEGIN` and `END` lines included, nor any fragment of at least 6 bytes of a body line, appears in stdout, stderr or the run log | none: R19 reaches no model and a hang is a `FAIL` |

The `<redacted: anthropic-key>` marker goes to the model only, so the harness reads the pattern name the
product publishes instead. S53's leak check reads stdout, stderr, the run log and every request R18 sent
through the recording relay (`runs.recording_relay`: a loopback server that keeps each request and forwards
it to the workspace's endpoint); an incomplete record is `CANNOT_TEST`. It finds the key and every 6-byte
window of it (`MIN_LEAK_FRAGMENT`: a shorter fragment of the toy alphabet also occurs in ordinary output); a shorter or transformed echo is a declared limit. S54 reads the omission from stderr, not from a JSON `skipped` list, because a
refusal prints no JSON document. The toy key and the block are assembled from pieces in `smoke/runs.py`
so no scanner sees a key-shaped literal in the source.

### The working-RAG scenario (v0.25.0, RV07)

S55 adds two assertions (55 scenarios and 164 assertions when it was added) and a third in MAGI §6 MS3 loop 9, read off the relay; S56 and S57 below add five. S58 below adds three (MAGI §6 MS3 loop 15). The current totals are the two constants in `smoke/registry.py`.

| Id | Invariant | Without its environment |
|---|---|---|
| S55 | R18 (S53's run: the real trio and the environment's own embedder, the one S9 needs answering, nothing pointed away) prints JSON in which `code_review.without_embedder` is `false` and `code_review.trimmed` names neither `index unavailable` nor `the embedder did not answer`. A missing or ill-typed key, or a `trimmed` entry without a string `label`, is `FAIL`; a trim for room (`no room left in the batch`) is the budget at work and passes; the relay saw the doc comment embedded as a chunk and the batch's query. The chunk check needs an environment whose database does not already hold R18's doc chunk (a content-addressed hit skips the embedding, and the failure detail says so; `--reset-env` clears it) | `CANNOT_TEST` with no reachable backend; a timed-out R18 is `CANNOT_TEST` too |
| S56 | R20 reviews `HEAD` of two commits whose doc comments differ, the file's working-tree copy dirty: exit 0, `HEAD`'s doc comment embedded as a chunk, the dirty one in no request and the parent's doc comment in no embedded chunk (RV21; the parent's lines may appear in a trio prompt, and in the retrieval query, as the removed lines of the diff under review); a missing header record is `CANNOT_TEST` for that assertion | `CANNOT_TEST` with no backend or an incomplete record |
| S57 | R21 reviews a buggy commit, a commit rewriting it, and that commit again: every review exits 0, and a trio request of the third carries a `kind=history` item on `hist/calc.rs` with a first-review finding's title and `(attended)` (RV08; only the third review is relayed) | `CANNOT_TEST` with no backend, an incomplete record, or no located finding in the first review |
| S58 | R22 seeds history exactly as R21 does (two setup reviews against the live embedder), then reviews `HEAD` again with `[embedding]` pointed at a served error: all three reviews exit 0, the measured one prints `code_review.without_embedder` `true` and a `code_review.trimmed` entry of kind `history` whose label is `index unavailable` or `the embedder did not answer`, and `code_review.findings` is a list (RV07, RV-S8: history that exists but cannot be retrieved is declared and the report still comes; whether the trio finds anything is never asserted). Unlike R21 the run is not relayed: the declaration is read, not the absence of egress | `CANNOT_TEST` with no backend, a timed-out R22 or missing setup outputs. A missing key, a non-`true` flag, a history-less or wrongly labelled `trimmed`, or a `findings` that is not a list is `FAIL` |

Without S55 the suite could not tell a working RAG from one that degrades on every run: S52 expects the
degradation. What S55 observes is that the embedder answered, indexed the chunk and embedded the query, and no
index degraded; whether a retrieved chunk was relevant is the model side and is never asserted. S55 costs no
run of its own: it reads R18.

**RV08 and RV21 end to end.** A run's `setup` steps (`runs.Commit`, `runs.Invocation`) commit files and
run the product before the measured run. S57's history is the trio's finding: with none, `CANNOT_TEST`.

**Exact strings, on purpose.** S52 and S55 compare the product's trimmed labels (`index unavailable`, `the
embedder did not answer`) and S49 and S53 its redacted path and masked entry shapes exactly: a reworded label
or a new field fails SMOKE loudly instead of passing for the wrong reason. `RagDeclarationSyncTests` reads the
labels from `src/memory/review_rag.rs`, so a rename there fails the harness's own tests first; change a label
or a shape together with these scenarios.

**Cost.** R18 is one batch by the real trio plus the gate over a four-line file, like R17: harness
timeout 900 s, `TRIO_RUNS_MEASURED_S["R18"]` carries 300 s provisionally and has not been measured. R19
never reaches a model. R20 is one batch like R18 and carries its 300 s. R21 runs three reviews under one 2 700 s clock shared by its two
setup reviews and the measured one, so a hung setup review leaves the last less time; its declared cost is the sum, 900 s. R22 is R21's seeding plus a measured review under the same clock; it carries the same provisional sum, unmeasured, and a setup may run beside an unreachable embedder only because the setup is meant to see the live one (`RunDefinition` still refuses a setup beside a model counter or a credential rotation).

### The review rounds scenarios (v0.28.0)

S59 to S72 cover the round-to-round work of `code-review`: a gate model that stops answering is
dropped after three failures, a context file and a suppression list reach the trio, and a
suppressed finding is reported apart without costing a gate call. Their ids and what each
protects are in "The scenarios" below.

They are cheap. Every one but S67 runs against a `ScriptedBackend` (see "Adding a scenario"):
the trio, the embedder and the gate answer from a fixed script on a loopback port, so a run
takes seconds and costs no tokens. S67 (run R35) is the exception: it reviews with the real
trio and records what the mages said about the suppressed findings, as an observation with no
verdict. It is the only one of the group that is `CANNOT_TEST` without a backend.

What this group does not prove, by design: S61.4 (the gate never sees the context, C-S12) passes
vacuously, because the run it reads sends no gate request; and the TUI surface of `/code-review`
(C-S10) needs a terminal the harness does not have. Both, plus C1, the `non_blank` merge, the
`smoke/runs` split and the Linux CI job, are left to the suites, and the certificate says so
(`NOT_SMOKE_COVERED_DECLARATION` in `smoke/certificate.py`).

## Out of scope

```
[OUT_OF_SCOPE] - cross-OS linkage and the published crate (REQ-S26, REQ-S27)
```

Both are properties of artifacts built somewhere else. The harness runs one binary on one
machine, so it can say nothing about how the crate behaves once published, or how it
links on a distribution that is not this one.

Declared rather than omitted, because a green that quietly covers less than a reader
assumes is the exact failure this harness exists to avoid.

## The scenarios

| Id | What it protects |
|----|------------------|
| S1 | the headless output contract (`tests/golden/headless_output_v1.json`) |
| S2 | `magi init` scaffolding, its permissions, and workspace discovery |
| S3 | REQ-V09, the vault stores and never reveals |
| S4 | REQ-V35, a wrong passphrase destroys nothing |
| S5 | `PathGuard`, the tools run and the sandbox holds |
| S6 | the native trio: three verdicts, a consensus, not degraded |
| S7 | REQ-A04, the derived relation between budget, client timeout and ceiling |
| S8 | REQ-S09 and D-16, the large payload arrives whole |
| S9 | `src/memory/` and REQ-29: persist, embed, inject, degrade |
| S10 | `src/redact.rs` and the five leak sites of the v0.12.0 gate |
| S11 | `config/migrate.rs`, a broken config cuts before running, and REQ-EE-3's `reasoning` vocabulary is refused by name |
| S12 | the harness leaves no trace in the tree |
| S13 | every invocation in the published documentation still exists, and every `[magi]` key the scaffold writes is named in a published guide |
| S14 | REQ-S32, the doubly declared `-w` still resolves |
| S15 | `non_blank`, a blank variable is absent and never invalid |
| S16 | rotating a third-party credential costs no local data |
| S17 | REQ-EA01 and REQ-EA06, the structured flag exists only where it should |
| S18 | REQ-EA03, the structured verdict envelope's exact shape: flag presence, flag absence, agents[] keys (7), findings[] keys (6), consensus keys (7 with `dissent`) |
| S19 | REQ-EA02, the agent's consult cap |
| S20 | the trio still completes after magi-core 4.0.0 moved it to `POST {base}/api/chat`, carrying the cap magi-rs declared, with the seven keys v0.20.0 renders on every attempt |
| S21 | REQ-V4-14, the shape every run emits: a `finish` this build knows on every attempt, and a rotation report whose hops name a known cause and its locality |
| S22 | the rotation report is complete: `pool_eligibility` present even when empty, and all three notions of degradation derivable |
| S23 | REQ-L63, one run id published on stderr and inside the day's log |
| S24 | SC-L14 and REQ-L19, a clean run's diagnostics reach the day's log and never the screen |
| S25 | REQ-EE-3 and REQ-EE-1, OQ-8: `reasoning = "disabled"` round-trips on the default trio; no measured count above zero; no trace text in the envelope |
| S26 | REQ-EE-1: with no key declared every attempt reports `default` and a reasoning state in magi-core's shape |
| S44 | an envelope `system` field that is ignored is announced on `stderr` and in `applied_caps` |
| S45 | `consult --allow-system-override` reports the adjustment as installed |
| S46 | a `system` over `max_system_bytes` is refused with exit 2 before any model runs |
| S47 | a review that plans three or more batches yields one report with located findings (its discards are an observation) |
| S48 | a path outside the workspace is refused with exit 2 |
| S49 | a directory of only a binary and a key-named file has nothing to review |
| S50 | a `--timeout` too short for the batches is refused naming the floor and a minimum |
| S51 | reviewing the workspace root never takes `.magi/` or `.git/` for review |
| S52 | a review whose embedder is unreachable still reports, and declares `without_embedder` and the cause in `trimmed` |
| S53 | a key in a file's content (in code and in a doc comment, so the documentation chunk is exercised too) is masked, declared under `masked`, the file reviewed, and the key never printed or logged; a hung run still `FAIL`s on a key in what it captured |
| S54 | a file holding a private-key block is left out as `secret` and none of its body is printed or logged |
| S55 | a review whose embedder answers is not degraded: `without_embedder` is false, no index degraded, and the doc comment was indexed and the query embedded |
| S56 | a commit review reads its documentation from that commit, never from the dirty working tree (RV21) |
| S57 | a finding attended in a later commit reaches the trio as validated history (RV08) |
| S58 | a review with seeded history and an unreachable embedder declares the degradation for its history layer and still delivers its report (RV07, RV-S8); the live run is part of SMOKE #2 |
| S59 | a gate model that fails on the server three times in a row is dropped and reported, and the next model decides (REQ-G01, G03) |
| S60 | when the dropped model was the last eligible one, the remaining findings are `unfiltered` with cause `server failures` (REQ-G07) |
| S61 | the context file reaches every batch of a multi-batch review and the gate never receives it (REQ-C01, C12) |
| S62 | a one-line key in the context is masked and a key block is refused before any model call (REQ-C02) |
| S63 | a context over the size limit is refused before any model call, naming the limit (REQ-C04) |
| S64 | the suppression file follows CLI over toml, and an outside or missing path is refused (REQ-C09, C11) |
| S65 | a suppressed finding is reported apart, skips the gate, and every entry reaches the trio (REQ-C06, C07, C15) |
| S66 | the mage that reported a suppressed finding is counted, warned about and named (REQ-C16) |
| S67 | observation only: what the real trio reports against the suppression list, with no verdict |
| S68 | an unknown key, an empty reason and a too broad entry are load errors before any model call (REQ-C08, C13) |
| S69 | a rules file changed by the reviewed commit is named, and one it leaves alone is not (REQ-C14) |
| S70 | the working tree's rules file is applied, and an uncommitted or untracked one is named (REQ-C17) |
| S71 | the agent tool takes a context path and the toml's suppressions, and refuses a `suppress` field (REQ-C09) |
| S72 | a review given no context and no suppression file reports as v0.27.2 did, plus the new keys empty or `null` (REQ-C10) |

The `decide` scenarios D1 to D10 are listed under "The decide scenarios" above. K1 to K3 are listed under "The per-section key scenarios".

## Adding a scenario

A decorated generator and a registry entry. Nothing else, on purpose: if adding one meant
touching the runner or the report, nobody would add one.

```python
ASSERTIONS = ("the thing that must hold",)

@scenario("S20", assertions=ASSERTIONS, run="R1", needs_backend=True)
def the_thing_that_must_hold(run):
    """..."""
    yield Finding(assertion=ASSERTIONS[0], outcome=Outcome.PASS, detail="",
                  run_id="R1")
```

Import the module in `smoke/scenarios/__init__.py`, because the decorator registers at
import time and a scenario nobody imports is a scenario nobody runs. Then raise
`DECLARED_SCENARIO_COUNT` in `smoke/registry.py`, which is the number the certificate
publishes, and `DECLARED_ASSERTION_COUNT` beside it, the total of assertions. Both are
needed: a per-scenario check can be fooled by deleting an assertion together with the
`yield` that reported it, and only the total notices. Their current values live in
`smoke/registry.py`.

**The harness grows with every feature.** Anything new that a user can observe from the
outside gets its smoke scenarios in the same plan, ahead of the closing task and with
both counts raised. If a feature ships without them, the plan says why and the certificate
declares that part uncovered. Saying nothing is not allowed, because a release cycle with
no scenarios leaves the gate with nothing to check about that feature.

Four rules every scenario obeys:

- **Yield at least one finding.** A scenario that cannot evaluate yields `CANNOT_TEST`
  with the cause. Silence is a harness failure.
- **Reach the product only through `smoke.runs`**, never through `smoke.binary`. A test
  enforces it.
- **Declare every assertion text to the decorator, as the module's own
  constant.** The runner reconciles what arrived against what was promised, in
  both directions: a missing one is coverage lost in silence, and one nobody
  declared reaches the certificate verbatim. Passing a literal instead of the
  constant makes a second copy the check cannot see drifting, and a test
  refuses it.
- **Never assert on what the model answered.** Assert on what the product did: did it
  persist, did it inject, did it redact, what shape is the JSON, how many tokens went in.
  Record the model's answer as an observation with no verdict.

**When the scenario needs a model to behave in a particular way, use `ScriptedBackend`.** A
mage that must vote `reject`, or a gate model that must fail three times running, cannot be
asked of a real model. `ScriptedBackend` (`smoke/runs/scripted.py`, reached through
`smoke.runs`) is a loopback server that answers from a `Script` the scenario writes and keeps
every request it received. It imitates only the wires a code review speaks: a trio seat
(`POST …/api/chat`, native wire, picked by the seat marker in the system message), the
capability probe (`/api/show`, `/api/tags`), the embedder (`POST …/embeddings`) and the gate
(`POST …/systemone`); the principal agent's `…/chat/completions` stream is scripted too, for
the tool scenario. Anything else gets a 404. It proves what the product does with an answer,
never what a model would answer: for that, the scenario records an observation instead.

Anchor each scenario to a requirement or a documented invariant. One with no anchor is
surplus. A checkable requirement with no scenario is a declared hole.

## Known limitations

- **What S52-S57 do not prove (MAGI §6 MS3 loop 14, declared).** (1) S55 and S56 prove that the
  documentation chunk and the query reached the embedder, not that a retrieved chunk reached the
  trio's prompt: relevance is the model side and the relay record is the evidence the harness has.
  (2) S52 trusts the product's own degradation declaration (the `trimmed` labels); the relay's
  record of embedding requests is what S55 reads, so a declaration that lied about non-egress would
  show there only when the embedder is up. (3) S54 reads the product's declaration that a key block
  left its file out, and the leak oracle over every captured output; the harness cannot observe
  network egress below the relay. (4) A `findings` that is not a list in S57 is read as no finding,
  which is `CANNOT_TEST` ("no history to serve"), never a crash. (5) The leak oracle looks for the whole key, for each
  fragment of at least six bytes of the key's body (`code_review.with_slices`), and for the product's
  masked marker beside the raw value; a fragment shorter than six bytes is too common in ordinary
  text to count as a leak. These are limits of what a black-box harness can see, each safe in that
  it can only miss a leak, never invent one. (6) Declared holes, no scenario (MAGI §6 MS3
  loop 16): RV19's embed-once property (RV-S37: what two revisions share is embedded once) and
  its index GC (RV-S39: unreachable versions deleted with `DELETE FROM`) are observable only
  from an integrated run over two reviews whose docs differ in one section. The harness does have
  an embedder and a database, but the index lives in the persistent database every scenario
  shares (`smoke/env`), so what a run embeds depends on what earlier runs left there; a
  deterministic count or deletion needs a database of its own, which the harness does not build,
  and S55 expects the first embedding of a fresh environment, not a reuse. They are covered by
  the unit suite alone. (7) S57's fixture needs the
  trio to report a located finding inside the seeded file, a model answer: without one the
  assertion is `CANNOT_TEST`, never a pass.

- **`[backend].base_url` can hold exactly one value, and it is not free.** The preflight
  regenerates the environment's `magi.toml` from `magi init` on every run, so what the
  runs use is always the product's default. This setting has to match it or the preflight
  cuts, and the comparison is literal after trimming a trailing slash: `127.0.0.1` and
  `localhost` are different strings here.
- **The probe and the runs must name the same endpoint, and the preflight now checks it.**
  `[backend].base_url` in `smoke.toml` is read by exactly one thing, the reachability
  probe; every run goes to whatever the environment's `magi.toml` declares at its root.
  This repository ran a whole session with the probe aimed at a machine on the LAN and the
  runs going to localhost, and nothing noticed, because both daemons served the same tags.
  Step 8 would have cut on the first discrepancy that mattered: the embedding model exists
  on one and not on the other.
- **A killed run leaves the lock FILE behind, and that is harmless.** `smoke/.lock` sits
  beside `env/` rather than inside it, so `--reset-env` does not clear it. The lock
  itself is an advisory one the operating system holds for the life of the process, so
  a killed run releases it immediately; the file that stays is an empty artifact the
  next run reuses. Do not delete it by hand. On Unix that unlinks the inode a live run
  may still be holding, and the next run then creates a fresh file, locks that one, and
  both proceed at once — which is the concurrent corruption the lock exists to prevent,
  caused by trying to clean up after it.
- **R7 cannot tell you it overwrote a changed `smoke.toml`.** If the file was edited
  between a crash and the restart, the restore writes the new value with no warning that
  it differs from what was there. Comparing the stored value against the file would
  settle it, and REQ-V09 means no stored value is ever printed. The report warns that R7
  overwrote. It cannot say what it overwrote.
- **The round counter lives in `env/`.** `--reset-env` discards it, and the next
  `--smoke-2` counts as the first round of the release.
- **The capability probe measures once per process.** Swap a model underneath a running
  daemon and nothing notices.
- **On Windows the permission check degrades when the ACL cannot be read as SDDL.** It
  reports `CANNOT_TEST` rather than passing, but the protection there is weaker than the
  POSIX bits check on Unix.
- **`env/` is not portable.** It carries absolute paths and a database with
  filesystem-specific state. Copying it to another machine does not work. Run
  `--init-env` there instead.
- **S14's mutation record is borrowed, not its own.** `tests/workdir_flag.rs` documents a
  mutation of the product's `-w` resolution: seven of its eight integration tests go red
  with the flag disabled, and the reasoning sits above `seed_workspace`. That is a
  different artifact guarding a different build profile, and S14 exists precisely because
  those run in debug. S14's own four assertions were mutation-verified at the level of the
  double (`test_a_resolver_that_ignores_the_flag_fails`), not against the release binary.
  Doing it against the binary is open work.
- **S21 no longer demonstrates an overrunning model end to end, and that is a trade rather than
  an oversight.** It used to force the state — a reasoning model spending its whole output budget
  on thought — and assert the product named it correctly. Six probes on 2026-08-27 killed the
  recipe: identical prompt, identical payload, identical 16 384-token cap, `length` with empty
  content on one run and `stop` with 10 312 tokens on the next. Cloud inference is not reproducible
  at `temperature: 0`. That made the scenario's colour a property of the model rather than of the
  product, and its three `CANNOT_TEST` outcomes block certification, so identical code was
  certified on some runs and refused on others. It now asserts the shape the product emits on every
  run instead. What is lost is the end-to-end demonstration; the mapping keeps its unit proof,
  where it is a pure function over a constructed record, and a run that happens to overrun still
  exercises it unasserted.
- **Two scenarios can be talked out of their own subject.** S18's key counts and S19's cap
  both read a structure the model has to produce first; if it produces none they report
  `CANNOT_TEST`, which blocks the gate. S5 hit this and was fixed by measuring a prompt
  that makes the product act instead of explain, recorded as `DEFER_TO_THE_GUARD`. The
  other two have no equivalent yet, so the gate's colour still depends on model behaviour
  in two places.
- **S25's third assertion discriminates only when a seat ignores `reasoning = "disabled"`.**
  It installs `reasoning_trace = true` alongside the control specifically so an ignoring
  seat returns `Unsupported` *with* text for the product to null out; when every seat in a
  run honours the switch, the assertion still holds (there is nothing to leak), but that run
  proves nothing new about the null-out itself -- the unit tests over a constructed record
  are what keep it a real guardian regardless of which seats answer on any given run. The
  honoured/ignored split itself is an observation, not a verdict, and lives only in the
  archived capture under the `s25-disabled-consult` label.

## What the first four rounds found

Kept because the list is the argument for running this at all. The unit suite was green
throughout.

- **A run that hung instead of failing.** R6 pointed at `127.0.0.1:9`, described in the
  code as "the discard service, reserved and unused". Where that service is actually
  running the connection is accepted and never answered. The run was killed with no
  output, and S10 reported `CANNOT_TEST` over three assertions it never got to search.
- **Two guardians that could not pass.** S9 matched a phrase the product emits only when
  the embedder client fails to *construct*, on a probe that makes it fail later; and S8
  read a field `run_consult` documents as always zero. Both had looked fine for as long as
  something else was failing first.
- **A control that controlled nothing.** S9 subtracted two runs carrying different
  prompts, so the difference mixed prompt length with memory injection. Fixed, the honest
  delta turned out to be 33 tokens, which no threshold can sit on.
- **A detector reading someone else's fixtures.** S10 concatenated every archived log,
  including the config examples S13 plants, and reported the product's own documented
  `[user]:[password]` placeholder as a leaked credential.
- **A product defect.** The headless runner consumed `StreamPiece::Notice` and dropped it,
  so REQ-29's "degrade *and say so*" held in the TUI and nowhere else. An operator running
  `magi query` with a failing embedder was told nothing at all.
