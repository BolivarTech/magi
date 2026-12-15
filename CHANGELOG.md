# Changelog

All notable changes to **Magi Agent** (`magi-rs`) are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the version is `0.x`, the **minor** position signals significant or breaking
changes and the **patch** position signals backward-compatible fixes.

## [0.28.1] - 2026-12-15

### Fixed

- **A rules file you name works even when `.gitignore` excludes it.** In 0.28.0, `--context`, `--suppress`, `context_file` and `suppress_file` refused a path `.gitignore` excludes, so notes meant for one round had to go under version control. Now they load. If you want them versioned, take them out of `.gitignore` and commit them. Such a file is listed under `rules_files_uncommitted`, like an untracked one. Two refusals stay: a path the review never sends (`.git`, `.magi`, the memory database) on every surface, and, in the agent tool, a `context` path that `.gitignore` excludes, because there the model picks the path. Nothing changes for the files being reviewed.

## [0.28.0] - 2026-12-12

**Upgrading from 0.27:** the `code-review` JSON report only gains keys: `gate_dropped`, `context_file`, `suppress_file`, `suppressed`, `suppressions_unused`, `suppressed_reported_by`, `verdict_may_rest_on_suppressed`, `rules_files_in_change` and `rules_files_uncommitted`. No existing key changes or goes away. Without a context file or a suppression file, the report and the prompts are those of 0.27.2, and the new keys are empty or `null`. **For users of the `magi_rs` library:** `review::pipeline::plan_review` takes a new last argument, `options: &ReviewOptions`, and `ReviewRequest` has a new public field, `options`. Pass `ReviewOptions::default()` (from `review::rules`) to keep the 0.27.2 behavior. Code that calls `plan_review` or builds `ReviewRequest` with a struct literal stops compiling until it adds them, a breaking change that semver allows in a 0.x minor release.

### Added

- **A review can carry what earlier rounds settled.** A context file is free Markdown with the decisions you ratified and the false positives you dismissed; it goes to the trio with every batch. A suppression file lists findings that should stay out of the main list. Both are optional. Name them with `--context <file>` and `--suppress <file>`, on `magi code-review` and on `/code-review` in the TUI, or set `context_file` and `suppress_file` in `[code_review]` of `.magi/magi.toml` (paths relative to the workspace root). An option replaces the key for that run: CLI first, then the toml, then nothing. `magi init` and `docs/magi.toml.example` show both keys commented out. [`docs/code-review.md`](docs/code-review.md) describes the full contract.
- **The suppression file format.** It is TOML with one `[[suppress]]` table per entry, at most 100 entries (`MAX_SUPPRESSION_ENTRIES`). Each entry needs `file` and a non-empty `reason`, plus at least one of `line`, `lines = [a, b]`, `category` and `title`. `title` is a glob (`*` and `?`), never a regular expression. An entry with only `file` and `reason` is refused as too broad. An unknown key, an unknown category, an inverted range or `line` together with `lines` is a load error that names the entry; invalid TOML fails the load too.
- **The context file** is UTF-8 text of at most 8 192 bytes (`MAX_CONTEXT_FILE_BYTES`); a larger one is refused with an error that names the limit. One-line secrets in it are masked like any other text sent to the trio. A multi-line private-key block refuses the whole file. An empty or whitespace-only file counts as no context.
- **Rules files get the same secret masking as reviewed code.** The context and every suppression value are masked when loaded, a token split by a zero-width space, a tab, a lone carriage return or U+FFFD included. A file holding a private-key block is refused (`holds a private-key block`), as is one that still holds a secret after masking (`holds a secret that cannot be masked`).
- **A "Suppressed" list.** A finding that matches an entry leaves the main list before the gate, so it costs no gate call, and it is never deleted: the text lists it under `## Suppressed` and the JSON under `suppressed`, with its reason, the entry's number, the suppression file and the mages that reported it. An entry that suppressed nothing is listed too (`suppressions_unused`), so a stale entry does not go quiet.
- **A check that the trio honored the list.** The suppressions are sent to the mages with every batch, as findings already settled. A mage that reports one anyway is named (`<mage> reported N suppressed findings despite the suppression list`, and `suppressed_reported_by` in the JSON). When that mage's verdict does not approve, the report warns that the verdict may rest on suppressed findings and lists them (`verdict_may_rest_on_suppressed`). Verdicts and consensus are never recomputed or hidden.
- **Warnings about the rules files themselves.** The report says when the context or suppression file in use is part of the reviewed change (`rules_files_in_change`), and when it has uncommitted changes or is untracked (`rules_files_uncommitted`). Neither warning stops the review.
- **The `code-review` agent tool takes an optional `context` path.** Its suppressions come only from `suppress_file` in the toml, so the agent cannot choose what is suppressed in its own code; a `suppress` field in its input is refused as unknown.

### Changed

- **The gate stops asking a model that keeps failing on the server side.** After 3 failures in a row from one gate model (`SERVER_FAILURE_LIMIT`: an HTTP 5xx, a failed connection or a call that times out), the gate skips it for the rest of that review and the next model in the chain decides. This reverses the earlier rule that a 5xx was never remembered. A single failure does not drop a model: any answer from it starts the count over. A 429, a 404 and the cut of the review's own `--timeout` neither count nor reset the count, and a 400 still skips the model at once with `rejected`. The next review tries the model again. A dropped model gets one line in `## Review` (`gate dropped: <model> (<n> server failures: <causes>)`), an entry in `gate_dropped` and one warning in the run log. If no model is left to ask, the remaining findings pass `unfiltered` with the cause `server failures`. On a machine where `clef-flash` cannot load, this caps its cost at about 3 failures per review instead of one per finding; `clef-flash` stays in the chain `magi init` writes, and the known issue in [`docs/code-review.md`](docs/code-review.md) still applies.
- **The context and the suppressions count against every batch.** Both are part of each batch's prompt, so a review that carries them can need more batches. When they leave no room for a file a batch must hold alone, the review fails before anything is sent.
- **The rules files are read from the working tree** in every kind of review, a commit or a range included, so you can edit them between rounds without committing. An approved review is bound to their content: if either file changes between the approval and the run, the run is refused before anything is sent, as it already is when the reviewed content changes.
- **A rules file path is checked like any other path.** It must name a readable regular file inside the workspace. A path the review never sends (under `.git/` or `.magi/`, or the memory database) and a path `.gitignore` excludes are refused too, with an error that names the key or option, before the file is read.
- **CI now runs on Linux as well.** A blocking `ubuntu-latest` job runs clippy, `cargo nextest run` and the smoke harness self-tests, and the release workflow requires it before building or publishing.
- **The review's file cache no longer copies a file on every hit.** On the workload of the earlier allocation audit (a review of `v0.25.0..v0.26.0` with `--no-memory`), total allocation fell by 99.8 MB, with output byte-identical.

### Fixed

- **The test suite and clippy are clean on Linux.** Two `tools::bash` sandbox tests used Windows paths, and a Windows-only test fixture raised a `dead_code` warning on Unix.

## [0.27.2] - 2026-12-08

### Security

- **`serde_json` is updated to 1.0.157**, closing RUSTSEC-2026-0649 (a `RawValue` read from a map skipped JSON validation) and RUSTSEC-2026-0650 (parsing a `Value` from untrusted input could overflow the stack).

### Fixed

- **`code-review` no longer caps its batches at about 16 000 tokens when the pool declares fallbacks.** With a capability cache, which every `.magi/` workspace has, no fallback was measured at startup: the cache measures a candidate only when rotation reaches it, and the review never read the cache. The review therefore treated each fallback as an unmeasured 32 768-token window, so the batch limit (half the smallest window in the pool) fell to about 16 000 tokens, however large the real windows were. A surface that offers the review (`magi code-review`, `magi query` and the TUI) now measures every fallback at startup, in the same concurrent batch as the trio. A model the probe misses takes the window the cache last recorded for it. `consult` keeps measuring its pool lazily.

### Changed

- **The window probe waits up to 12 seconds per request, up from 5.** On 2026-12-07 `/api/show` answered within 2.2 seconds for every default model, and the new ceiling leaves room for a loaded daemon or a remote endpoint. Probes still run concurrently and still fail open, so startup waits for one ceiling at most, and only against an endpoint that accepts the connection and never answers.

## [0.27.1] - 2026-12-07

### Changed

- **`magi init` now writes `mistral-large-4:cloud` (lineage `mistral`) in the rotation pool, in place of `mistral-large-3:675b-cloud`.** It keeps the same slot, fourth of five, and the same lineage, and like its predecessor it has not been measured against this product's prompts. Existing `magi.toml` files keep whatever pool they declare; only what `magi init` writes changes. Run `ollama pull mistral-large-4:cloud` once (manifest only) before relying on the new entry.

## [0.27.0] - 2026-12-06

**Upgrading from 0.26:** `code-review` now reads test files that the reviewed range does not touch, at the conventional test paths of each changed code file, and sends them to the trio as context, under the same filter, masking and withholding rules as any other context. In a file, directory or `--uncommitted` review a git-ignored candidate is never read, whether git tracks it or not. `--no-memory` does not stop this, because a test is not memory. Read [`docs/code-review.md`](docs/code-review.md), section "Tests beside the code", before pointing a review at a hosted trio.

### Added

- **A changed unit is reviewed together with its tests.** The planner pairs each changed unit with the changed tests that exercise it and puts them in the same batch when they fit. The pairing is textual and deterministic, with no model call: by path (`tests/foo.rs` with `src/foo.rs`), by a compound prefix confirmed by an import, by import or include, and by a call to the unit's name. A test that is paired with several units is reviewed once, with the first, and enters the other batches as context.
- **Tests that did not change reach the batch as context.** They get a quota of their own, at most 3 per unit and 12 per batch, ahead of documentation and history, and a test, or any other caller in a test file, is no longer counted as a caller. The batch is packed with them already counted, so they arrive whole.
- **Fixed notes in the prompt** say what the search found: where the other half of a pair is reviewed, that no test was found, that tests were left out for space or by the count limit, that the tests hold no assertion or are all marked skipped, and an instruction to judge whether the associated tests exercise the unit. Each states an association, never coverage, and the code-review guide lists them. Only diff reviews carry them, and only for units a hunk touches: an untracked file in an `--uncommitted` review carries none.
- **What a test is, per language.** Rust, Python, Go, Java, JavaScript and TypeScript, and C and C++ each declare their test files, test units, assertion marks and skip marks (`#[ignore]`, `@pytest.mark.skip`, `@Disabled`, `it.skip`, the Catch2 `[.]` tag and the rest). Rust assertion macros are read as a family (any macro whose name starts with `assert`, `debug_assert` or `prop_assert`), and a unittest method such as `testPay` or `test1` counts as a test. A test that holds no assertion, or that is marked skipped, does not count as covering a unit.
- **Class-like units answer to their methods.** A Python, Java, JavaScript or C++ class, and a Rust `impl` or trait, are found by their own name and by the names of their methods, so a test that calls `obj.method(` pairs with the class. A method name pairs only when the same test file also names the class or type in code: an import, a construction, a `Type::` path or a type annotation. A comment or a string does not count, so a generic call such as `.get(` in an unrelated test file pairs with nothing. A C or C++ `struct` and a Java `enum` answer only to their own name; that is a declared limit.

### Changed

- **`ContextKind` is `#[non_exhaustive]` and has a `test` variant.** In the JSON report, the `kind` of an entry in the left-out context can now be `"test"`; no key or structure changes. **For integrators:** the full list of values is `unit`, `definition`, `caller`, `test`, `documentation` and `history`, it can grow again, and a consumer should tolerate an unknown value instead of rejecting the report. An exhaustive `match` on `ContextKind` outside the crate stops compiling; that is intended. `ReviewMaterial`, a public struct, gained two public fields, `tests` and `plan_limit`, so code outside the crate that builds it with a struct literal no longer compiles. `rag::Assembled` gained the public field `trimmed_tests` (the tests trimmed for space, which feeds the "left out for space" line); external `RagSource` implementers construct it with an empty `Vec`. To serve tests, a bound context source needs a few more items, and the library now makes them public: the `review::test_assoc` module with `TestAssociation` (`units_placed_on`, `reserved_tests`, `units_of_batch`, `select_for_items`), `AssociatedTest`, `BatchTests` and an opaque `UnitKey`; `batching::alone_tokens`, `BatchItem::file` and `rag::lines_text`; and eight `LanguageExtractor` methods with defaults (`test_path_role`, `test_base_name`, `candidate_test_paths`, `is_test_unit`, `has_assertion`, `imported_modules`, `is_skipped_test`, `skipped_scopes`), plus `TestPathRole`, which is `#[non_exhaustive]`. `GitCommand` gained `query_paths` and `query_paths_without_repository`, with defaults that fail: a runner that does not override them reads no candidate test in a file, directory or `--uncommitted` review, and those units get no note. `review::filter::ignored_candidates`, the ignore check the pipeline runs on candidate paths, is public too.
- **A finding is discarded per batch.** A finding that a batch emits on a file it showed only as context, of any kind, is dropped as `context only`, even if another batch reviewed that file. Before, only a file that no batch had reviewed was dropped. So a defect in a file is reported by the batch that reviews it, not by the one that merely showed it. This holds for a defect seen only across files too: a finding on a file a batch showed as context (a caller of the changed unit, say) is dropped even when another batch reviews that file without the change in view. If that batch does not complete, a defect seen only by a context batch never reaches the verdict (`context only` in every batch), and the only trace is `batches: N of M`. This is deliberate.
- **The prompt changed.** The fixed notes and the judging instruction are new text sent to the mages, so the findings of a review can differ from those of 0.26 on the same range.
- **A review can use more batches and more tokens.** The tests are counted when the batch is packed. On one real range the batch count stayed the same and the input tokens rose by 10.6 %. A diff review that can write a fixed note also keeps 581 tokens of each batch free for the notes, so a range with no pair of code and test keeps its items in the same order but can need more batches. A review that cannot write any note (a whole file or directory, no context source, or no changed unit in a state other than undetermined) plans with the 0.26.0 limit. An item that fits only without the notes' room is reviewed alone in its batch, which then carries no note, instead of being refused.
- **JavaScript and TypeScript extraction.** A top-level call of one line whose argument is a function (`it('x', () => { ... });`, with or without the final `;`, or an arrow with an expression body) is now a unit of its own, as its multi-line form already was, whether or not it is a test. It shows in any JS or TS file that is split into units.
- **Anonymous constructs are labelled `<anonymous>`.** An anonymous construct (an anonymous namespace, a default export) is now labelled `<anonymous>` instead of `unnamed`, in note lines, the `too_large_for_batch` message and the report, so a function or method really named `unnamed` is searched by its name.
- **Limits.** A unit gets no "No test associated" note, and no other note, when the search could not be complete. This happens when every name the unit answers to is too common to pair on (a Rust trait or `impl`, or a class whose method names are all common, often ends here), when reading the candidate paths hit `MAX_CANDIDATE_READS` or `MAX_CANDIDATE_BYTES`, when a candidate was excluded or could not be read, when a candidate at the conventional path is test infrastructure (`support/`, `fixtures/`), which is never read as a test, when a reviewed file under a test folder's `support/` or `fixtures/` holds a test that calls the unit (such a file is never paired; in Python and JavaScript / TypeScript only a file named like a test counts, as a test runner collects it, not `helpers.py` or `conftest.py`), when the ignore check of the candidates failed, when an associated test was withheld by the secret check, and when the unit has no test of its own but another unit of the same file and side has associated tests. In that last case a helper that is exercised through the public API is not reported as untested. A test is found only at a conventional path or in the reviewed range; a test with a free name elsewhere in the repository is not.
- **Limits on reading a test file.** A test file's text is untrusted, so five bounds limit what is read from it. Rust `use` braces and Python parenthesized imports expand at most 32 levels deep (`MAX_IMPORT_GROUP_DEPTH`), and an import nested deeper is ignored. The imports of one test file are read until four times the file's size in module paths has been built (`IMPORT_OUTPUT_BYTES_PER_INPUT_BYTE`), never more than 16 MiB (`MAX_IMPORT_OUTPUT_BYTES`), repeated paths included, and the rest are dropped. Of a Python `pytestmark` value, only the first 64 lines are read (`MAX_PYTESTMARK_VALUE_LINES`); a skip mark past them is ignored. Python test classes are read down to eight levels of nesting (`MAX_NESTED_TEST_CLASS_DEPTH`) and a class header over at most 64 lines (`MAX_CLASS_HEADER_LINES`).

### Security

- **The review's git finds excludes that the operator's git environment sets.** Every git call of a review now carries `XDG_CONFIG_HOME`, `GIT_CONFIG_GLOBAL`, `GIT_CONFIG_SYSTEM`, `GIT_CONFIG_NOSYSTEM`, `GIT_CONFIG_PARAMETERS` and `GIT_CONFIG_COUNT`, with the `GIT_CONFIG_KEY_<n>`/`GIT_CONFIG_VALUE_<n>` pairs the count declares, up to 64 (`MAX_OPERATOR_GIT_CONFIG_ENTRIES`). A larger count makes the review's git calls fail instead of skipping an entry. The `bash` tool's children still get none of these variables, and the review's own `-c` settings and filter overrides still win over values set through them. Until now each of those calls dropped all of them, so git skipped a `core.excludesFile` set through `GIT_CONFIG_GLOBAL`, a custom `GIT_CONFIG_SYSTEM` file or the environment, or an ignore file under a custom `XDG_CONFIG_HOME`. In 0.26 and earlier, a file, directory or `--uncommitted` review could therefore list an untracked file that only those excludes ignored, then review it and send it, masked, to the trio. Excludes in `~/.gitconfig` and in the default `~/.config/git/ignore` were always applied.

## [0.26.0] - 2026-11-26

**Upgrading from 0.25:** the default decision model now runs in Ollama's cloud, so decision states, including the two internal ones, go to ollama.com with their secrets masked first. To keep decisions on the machine, set `model = "clef-flash"` in `[decision]` and run `ollama pull clef-flash`. The 0.85 threshold `magi init` now writes was calibrated for `clef:cloud`; after the swap, set `min_confidence` back to 0.75, the value calibrated for `clef-flash`, or measure it again. This is why the release is a minor version and not a patch.

### Changed

- **`clef:cloud` is now the primary decision model**, both in the file `magi init` writes and in the built-in defaults used when there is no `magi.toml`; `nimble` stays as the fallback. `clef-flash` stopped loading under Ollama 0.40.18 on machines with a small GPU: Ollama tried to reserve about 18 GB on the device and every call ended in HTTP 500. `clef:cloud` runs in Ollama's cloud. It needs Ollama 0.40.5 or later and `ollama signin`, and it spends the Ollama account's quota. Every decision state goes to ollama.com, including the two internal decisions that used to stay on the machine (the mode of a consult and whether a new memory contradicts an older one); the secrets the detector recognizes in a state are masked first (see Security). The scaffold now writes `min_confidence = 0.85`, up from 0.75. It was measured for `clef:cloud` on 2026-11-26 with the sets used to calibrate `clef-flash`: with `nimble` as the fallback, 0.75 fell short on contradiction accuracy (61 of 99 against the 63 required) and 0.85 met every criterion (440 of 500 modes, 63 of 99 contradictions, 17 false "yes" of 61), and 95 % of calls took about 1 s or less. `max_state_bytes = 61000` stays. It is no longer Ollama's body cap, since `clef:cloud` accepted states of 131 087 bytes. The 0.85 threshold was calibrated on consults of up to 54 742 bytes; 61 000 keeps the earlier limit and bounds what goes to ollama.com. To keep decisions local, set `model = "clef-flash"` in `[decision]` and `ollama pull clef-flash`. A daemon without `ollama signin` refuses `clef:cloud` with HTTP 401 or 403; the chain now moves on to `nimble`, which the same daemon serves locally. When the last model tried is refused the same way, the call fails with `missing_key`. Its message says to run `ollama signin` whenever a `:cloud` model of the chain was refused, and so does the message of a chain that moved past a refused `:cloud` model and then failed for another reason. On any other model a 401 or 403 still stops the chain.

### Fixed

- **A range with several hunks inside one function is reviewed instead of refused.** The check that runs before a review spends anything charged each containing unit once for every hunk inside it, so a function edited in two places cost twice. A batch the planner had sized within the limit was then refused with `too_large_for_batch`, and on a branch with many such edits the whole review stopped. Each distinct unit now counts once, as the planner and the prompt already count it. A unit read from the old side of a file and its new-side version are still two units, and a batch that really does not fit still ends the review before any model call.
- **`too_large_for_batch` names the units behind it.** The message lists up to three of the batch's containing units, costliest first. Each comes with its file, ` (old side)` when it was read from removed lines, and its tokens, and the list says how many more there are: `batch 2 with its containing units process of app.py (900 tokens), process of app.py (old side) (850 tokens) does not fit in one batch (…)`. A unit label longer than 80 characters is cut to its first 80, with `...` after it, so one generated name cannot flood the line; a label that still holds a secret after masking is written as `<redacted: unit label>`. Batches are numbered from 1, as in the rest of the report; the error used to number them from 0. The error code and the `does not fit in one batch ({tokens} tokens, limit {limit})` ending are unchanged.
- **The code-review gate goes on past a refused `clef:cloud`.** A daemon without `ollama signin` answers HTTP 401 or 403 for its cloud models only, yet the gate stopped for the whole review at the first one, and its default chain starts with `clef:cloud`. That model is now left out for the rest of the review and `clef-flash` judges; a 401 or 403 on any other model, or when no later model is left to ask, still stops the gate, and the run log notes each refused `:cloud` model, the one that stops the gate included.

### Security

- **Secrets in a decision state are masked before it is sent**, as far as the detector recognizes them. Every string value of the state of `magi decide`, `/decide`, the `decide` tool and the two internal decisions goes through the same secret detector as a code review, down to 128 levels of nesting (a deeper state is refused), before the request is built; object keys are left as they are, so two entries never merge into one. A state that held an API key, a token or a password in a URL used to leave as written, which mattered once the default decision model moved to ollama.com. `max_state_bytes` is now measured on the masked state. Mode inference measures the raw consult against that limit before masking: a consult over it skips `decide` and goes to the main model, even when masking would have brought it under. Some requests are refused instead of masked, with an `invalid_input` error that quotes none of the text: a state with a private-key block anywhere in it, keys included, or with a block's header in one string and its body in another; a state that still holds a secret after masking, such as one in an object key or a token split by a zero-width character; questions whose name, instructions or criteria text match a secret pattern or hold a key block, since questions are never masked; and an input whose top-level field names, or whose explicit `model`, match a secret pattern. For the questions, a field name or the explicit `model`, the message says to rename or remove the text; for a state it only says the state is never sent, and a state nested past 128 levels gets its own message naming the depth. Right before the first attempt, every model the call may try, however it was set, and a `keep_alive` text are checked as well: one that matches a secret pattern refuses the call with `invalid_input` before anything is sent or logged. A model name in the `[decision]` section of `magi.toml`, primary or fallback, that matches a secret pattern is a load error, `a [decision] model name matches a secret pattern; rename it`, which quotes none of the name, and the same holds for `[code_review]` (`a [code_review] model name matches a secret pattern; rename it`); so is a `keep_alive` text that matches one, `[decision].keep_alive matches a secret pattern; replace it with a duration`. These checks run before any error message that would quote the input is built. When an internal decision's state is refused, that decision falls back to the main model with one run-log entry, as for any other refusal. That fallback prompt used to carry the consult or the memories as written. Now, whenever an internal decision falls back to the main model, for this reason or any other, the same detector masks them first, and a text that holds a private-key block is replaced whole by `<redacted: private-key-block>`, as is a text whose masking still leaves a secret (`<redacted: masking failed>`). When the memories of one prompt hold a key block between them, in any order, every memory of that prompt is replaced too, since any of them may carry the block's body. A consult replaced whole is no longer sent to the main model to infer its mode, and the run log records that the inference was skipped. The memory distiller's preference prompt is masked the same way. A placeholder is never judged: a memory pair with either text replaced whole is kept without asking the main model, and a preference prompt whose memories were all replaced is not sent; each skip writes one run-log entry, with no content. The code review's gate now applies the same check to what it sends, so a token hidden behind a zero-width character no longer leaves with a finding.
- **`url` 2.5.9.** The lockfile moves `url` from 2.5.8 to 2.5.9 for RUSTSEC-2026-0592, a stack overflow in `Url::origin()` on nested `blob:` URLs. Its companion `form_urlencoded` moves from 1.2.2 to 1.2.3 with it.

## [0.25.0] - 2026-11-18

### Added

- **`magi-rs code-review`, `/code-review` and the `code-review` tool.** A code reviewer built on the MAGI trio. It reviews a file, a directory, a commit (the last one by default), a range of commits, what a branch added since it left its base, or the uncommitted changes. Large inputs are split into batches, one `consult` in `code-review` mode each, run one after another. Findings that point outside the reviewed code are discarded with their cause, a decision model judges each remaining finding, and everything is merged into one magi-core report, in text or inside the `consult` JSON envelope with a `code_review` summary. Binary files, text that is not UTF-8 and ignored files are never sent; a file whose content holds a one-line secret is sent with each match masked, and a file whose path matches a secret pattern or that holds a private-key block is left out. `--timeout` is optional and, when given, is the total for the review; a value too small for the batches is refused before any model call. In the TUI the command shows the batches and the worst-case time, always, with the cap of a smaller `--timeout` added after it, and runs only after confirmation, which pins the review's content: a tree that changes before the run fails before any trio call. Once started, the review cannot be cancelled, and a tool approval that arrives while the confirmation waits is queued behind it. The agent's tool asks for approval by default and needs `--auto` or `--full-auto` in `magi query`, where the review gets what is left of the run's wall clock: its `--timeout` or, without one, the tier's default. No git hook, external diff, textconv or filter driver runs during a review, from any configuration scope; the review asks git which filter drivers it sees and overrides each one, and fails rather than run with one active when it cannot ask (git 2.26 or later) or when the overrides would pass 8 KiB. Every string of the report and of an error is passed through the secret detector before it leaves the process, on every surface. See the README for what leaves the machine and the limits.
- **The `[code_review]` section and `CODE_REVIEW_API_KEY`.** The section configures the false-positive gate: its endpoint, its model chain with a required `min_confidence` per model, `timeout_secs`, `max_state_bytes` and `auto_approve`. It is optional; the built-in chain and the one `magi init` writes are `clef:cloud` (0.40), `clef-flash` (0.32) and `nimble` (0.80). `clef:cloud` runs in Ollama's cloud: it needs Ollama 0.40.5 or later and `ollama signin`, spends the Ollama account's quota and sends each judged finding with 40 lines of code on each side to ollama.com. The local `clef` model and an OpenRouter chain are documented as commented alternatives. A finding the trio reported as `critical` is filtered only when the gate answers `false_positive` with confidence of at least 0.75; below that it stays in the main list as `low_confidence` (`critical never filtered`). The 0.75 is a round number declared after the fact, and its risk to real `critical` defects was not measured. A one-line secret in a gate state is masked before the state is sent, the whole serialized state alike (the code excerpt and the finding's own title and detail); a state that holds a private-key block is never sent, and the finding passes as `unfiltered` with the cause `secret`. This cause is new, and it follows from the review's egress rule: nothing matching a secret pattern leaves the process. The key comes from the environment or the vault, is cleared from the environment at startup, and falls back to `OPENAI_API_KEY` only on the root endpoint's origin.
- **What a review reads and leaves out.** A working-tree file with more than one hard link is left out as `hard link` (refused with `<path> is not reviewable: hard link` if you name it) on Windows as on Unix. A commit, a range and a branch pair read `.gitattributes` from the reviewed commit, not from the working tree (git 2.46 or later; an older git reads the working tree's). A file with a NUL byte anywhere is `binary`, not only in its first 8 000 bytes. The secret detector also catches the AWS secret access key under its other common names (`AWS_SECRET_KEY`, `SecretAccessKey` as in the JSON output of `aws sts`), with a quoted name or after `=>`, or quoted next to its name as a function argument or a collection item (`f(aws_secret_key, "…")`), token prefixes in any case (`SK-ANT-…`, `GHP_…`), and PEM private-key headers with up to four type words (`SSH2 ENCRYPTED`, `RSA ENCRYPTED`) along with the SSH2 armor, encrypted or not (`---- BEGIN SSH2 PRIVATE KEY ----`). `.jsx` and `.tsx` files are reviewed as text with no extractor, by hunks and without a containing unit, because the JavaScript and TypeScript rules have no JSX text mode. The unit scanner keeps Rust `mod` blocks, Go grouped `type ( … )` members, multi-line C and C++ signatures with function-pointer parameters, continued `#define`s, C functions that return a `struct` or `enum`, `enum class`, JavaScript generator methods and Python module assignments as the units they are. On a diff line whose number names both a deleted line and a live one, the gate cannot filter the finding: a false-positive answer leaves it `low_confidence` with the cause `ambiguous diff side`. When no batch completes, or consolidation fails, the text report and the stderr error line name each batch that did not complete with its cause, not only the JSON. A directory review inside a repository lists a submodule among the files left out as `not a regular file`, and a diff entry with nothing to read on either side is left out the same way instead of being kept empty. When nothing else is left to review, the `nothing to review` message also names dangling links, as `not a regular file`. A name git lists whose metadata cannot be read now fails the review with its path and cause instead of vanishing. A path handed over as a file that is a link to a directory is refused as `not reviewable (directory)`, and a dangling link as `not reviewable (missing)`. A C++ `template <...>` header on its own line just above, or on the same line, now belongs to the class or function it declares, and a C or C++ declaration list wrapped after a comma is one unit; a template header split over several lines is still not attached. The text output, on stdout and in a text `-o` file, removes the control characters a model's text carries (ESC and ANSI sequences, BEL, C1 controls, `
`), keeping newlines and tabs, and both the text and the JSON output drop the Unicode format characters that reorder or hide text (bidi overrides, zero-width characters); JSON escapes the control characters itself. With `--timeout`, a batch that has no time left when its turn comes never starts: it is reported as `clock expired`, its trio is not built and nothing is sent. A content change between the TUI's confirmation and the run is logged as `content_changed`, apart from `plan_changed`, which now means only a change in the batch count. A review that never reaches the gate reports `judged_fraction` 1.0. A password in a URL counts as a placeholder only when the whole password is one of the placeholder forms (`{password}`, `{}`, `${db.password}`, `$PASSWORD` in upper case, `[password]`, `%s`, `***`; `<password>` is never read as a password, since `<` ends the user part): one that merely starts like one, such as `$ecret` or `{actual`, is a secret, a password holding `'`, `(` or `)` is found as well, and a later `@` with no host after it no longer hides the credential before it. Anything under a directory whose name starts with `.magi-rs-memory.db` is never reviewed, like the database files themselves. An SSH2 private key masked in the report is masked to its own `---- END` line, no longer to the end of the text; an error message that holds any private-key block, a header spelled without its spaces included, is replaced whole by `<redacted: private-key-block>`. A one-line secret split by a zero-width or other format character, a control character, a tab or U+FFFD is masked like any other, in the reviewed file, in error messages and in paths; its file is reviewed masked, no longer left out. A file git marks as binary that cannot be read is left out under its own cause (`unreadable`, `too large`, ...) instead of `binary`, and passing the review's total size cap still fails the review. A file removed between the check and the open is left out as `disappeared`, never as `unreadable`.
- **Git, inputs, units and the text report in a review.** Git runs from the first `git` in an absolute `PATH` entry outside the reviewed workspace and the repository that holds it; a relative or empty entry, or one inside the workspace or its repository, never supplies it, and with no other `git` within reach the review fails with `cannot find git in an absolute PATH entry outside the workspace and its repository`. With a git older than 2.46, `$GIT_DIR/info/attributes` still applies; attributes only decide whether a diff section is shown as binary and never change the bytes reviewed. A directory outside a repository is walked up to 64 MiB of names, and past that the review fails with an error that names the path. A dangling link you name as a file or a directory is reported as `missing`, not as outside the workspace. A file you name that `.gitignore` excludes is refused as `ignored`, never left out in silence. An uncommitted review keeps a path with an unresolved merge conflict and reviews its working-tree file, conflict markers included. The secret detector catches the AWS secret access key assigned with `:=` (Go, Make), and a mask that overlaps another match, such as a token glued to the header of a PEM block, covers the whole block. A C++ constructor with an initializer list and a signature with a trailing `requires`, `noexcept` or `-> decltype` clause are one function with its body, operator overloads with an `=` (`operator=`, `operator==`, `operator<<=`) are functions with their own name, a Rust `union` is a type unit like a `struct`, and `.cjs` and `.cts` files get the JavaScript and TypeScript extractors; a unit that cannot be split and does not fit a batch ends the review with `too_large_for_batch` before anything is spent. In the text report, a line break a model puts in a title, in a discarded finding's file or title, in a failed batch's cause or in the cause that stopped the gate is written as an escape, so it never opens a line of its own; the paths of skipped files are escaped too, and magi-core's dissent, conditions and recommendations keep their line breaks with every following line indented. The JSON output is unchanged. On Linux and macOS a `\` in a path a model reports is part of the name, so it never matches a file under a `/` path; on Windows it is still a separator. A `critical` finding on an ambiguous diff line that the gate judges a false positive with confidence under 0.75 carries both `critical never filtered` and `ambiguous diff side`; at 0.75 or more it carries `ambiguous diff side` alone. A finding without a file never reaches the gate: it passes as `unfiltered` with `no location`. Agreement counts every mage whose finding was merged into a group, also past magi-core's cap on findings, so a finding two mages reported is never lowered as `single_mage`. A diff whose rename or copy names a source outside the workspace fails as outside the workspace before anything is read. A Rust attribute spread over several lines goes with the item it controls, in the same unit, and the `]` of a macro call is not taken for one. In Java, JavaScript and TypeScript an annotation on the same line as its declaration (`@Override public void run() {`) no longer hides the method or class, and a class too large for a batch is split at those methods too. In a finding merged from several claims, a claim over `max_state_bytes` or holding a private-key block is held back while the others are still judged; the finding names the held-back claim's cause beside `not every claim judged` and is never `filtered`, and it passes as `unfiltered` only when every claim is held back. In the text report, model names and the keys of every count are escaped like a model's text, so a name holding a line break cannot forge a report line; the JSON is unchanged. The secret detector also catches the AWS secret access key compared with its name (`==`, `!=`, `===`, `!==`), not only assigned to it; an unquoted key passed as a function argument, or a key with no name before it, is still not detected. In the JSON summary, the model names used as object keys (`per_model`, `rejected_skips`) are masked like every string, and two names that mask to the same text keep both counts, the later one with a ` (2)` suffix. In the text report, the first line of a model's prose field that starts with `#` is indented, so it cannot open a section. A comment ending in a comma between two signatures no longer joins two functions into one unit.
- **Files a review cannot read, and how units are cut.** A file a directory, `--uncommitted` or commit review listed but cannot read (on Windows, one another process holds locked) is left out as `unreadable`, and one that vanishes between the listing and the read as `disappeared`; neither stops the review, and a file you name still fails it. A file left out is not charged to the 256 MiB a review reads in total, so large binaries in the repository no longer end a review with `input_too_large`. A declaration group (`#define`s, constants, imports, Python module assignments) larger than a batch no longer fails a whole-file review with `too_large_for_batch`: it is split at its declarations, each with its doc comments, and only a single declaration that does not fit is refused. A Java, JavaScript or TypeScript annotation spread over several lines (`@SuppressWarnings(` ... `)`, `@Component({` ... `})`) stays with the member it governs, as multi-line Rust attributes already did. A one-line construct that starts with an annotation or a `template<...>` header (`@Override public String toString() { ... }`) is no longer repeated inside the unit of the function after it. The opening brace of a signature is looked for over at most 1 024 lines: a longer parameter list is read as a signature without a body and its lines are reviewed in the units that follow, apart from the signature; this bounds the preparation, which runs outside the clock, on a file that leaves parentheses open. The text report shows `judged:` with one decimal, cut rather than rounded, so 299 of 300 no longer reads `100 %`; in the JSON a `judged_fraction` that is not finite is written as 0.
- **What a review sends to the embedder, and the models for heavy use.** With `[embedding]` available, a review sends documentation chunks to its embedder: the root `README.md` and `CLAUDE.md`, `docs/`, `adr/`, and the doc comments of Rust and Python code, cut by section and already passed through the secret detector, and each batch's code, masked like everything else, as the query that finds the closest chunks. The detector does not make arbitrary text safe: whatever an operator writes in that documentation leaves the process. Without an embedder the review runs without documentation and says so; a configured embedder that does not answer is told apart from a missing one (`the embedder did not answer` among the context left out). The context left out is capped like the other omission lists, the JSON counting the rest as `trimmed_unlisted`. For installations with heavy use, `docs/magi.toml.example` carries the OpenRouter chain (`openai/gpt-6-luna-decisions` first) as a commented alternative; it is never a default.
- **Batch size is provisional.** A review batch, code plus context, takes at most 50 % of the smallest context window in the trio's pool, with tokens estimated at four bytes each and an unmeasured window counted as 32 768 tokens. The share will rise to 60 % only after the estimator's error is measured against real backends, which would mean fewer, larger batches.
- **`applied_caps.system_ignored`.** A headless `query` or `consult` whose envelope carries a non-blank `system` now says when it was ignored. The new key is `true` in that case and `false` otherwise, and it is never `true` together with `system_override_applied`. `schema_version` does not move, but a consumer that counts the exact keys of `applied_caps` now sees ten, not nine.
- **A stderr warning for an ignored `system`.** Without `--allow-system-override` (or `[headless] allow_system_override = true`), the run prints a fixed warning on stderr whatever `--log-level` is, and writes a warning to the run log. Neither repeats the ignored text. An empty or whitespace-only `system` counts as absent and triggers nothing.
- **`[headless] max_system_bytes`.** Caps the envelope `system` in bytes (default 16384, at least 1) for `query` and `consult`, with or without the flag. A larger `system` is rejected with exit code 2.

### Changed

- **`decide` rotates to the next model on HTTP 400.** A 400 used to end the call at once. It now moves the chain on, because a refusal often belongs to the model and not to the request (an unsupported model format, a cloud model on an older daemon, a context window too small for the state). The attempt is still reported with the cause `rejected`, the token a 413 or 422 also carries; the attempt's `detail` names the status. HTTP 401, 403, 413 and 422 still stop the chain (in the `code-review` gate a 401 or 403 stops the gate for the rest of the review, while a 413 or 422 ends only that finding's chain), and a chain with a single model fails on a 400 as before, with the same `invalid_input` error. So does a longer chain in which every model answered 400; if any model failed another way or answered below its threshold, the chain ends exhausted instead. This applies to `magi decide`, `/decide`, the `decide` tool and the internal classifiers.
- **A 0.24.x database does not open.** Version 0.25.0 adds tables to the encrypted database and offers no migration. Opening a database written by 0.24.x or earlier fails with an error that names the missing table and says the file probably comes from an earlier version; nothing is deleted. Delete `.magi-rs-memory.db*` and load your secrets again with `magi-rs vault set`, since the vault lives in that database.
- **`consult --allow-system-override` now applies the `system`.** Before, the JSON reported the override as applied although the text never reached a mage. Now the text is added to each mage's prompt under `## Additional instructions`, just before `## Output format`, and `system_override_applied` is `true` only when it got there. `query` with the flag behaves as before, except that a blank `system` no longer replaces the operator's prompt.
- **`consult` rejects a reserved line in the applied `system`.** With the flag, a `system` containing a verdict-marker line or a line that is `## Output format` (surrounding whitespace ignored) is rejected with exit code 2. See the README for what this does and does not protect against.
- **A failed `decide` attempt carries its HTTP status.** Each failed attempt in `chain` (and in a review's gate trace) now has a numeric `status` when the provider answered with an error. The `cause` token is unchanged, so `rejected` still covers a 400 and a 413 or 422; `status` tells the 400 that moved the chain on from the 413 or 422 that ended it.
- **A review's lists of left-out files are capped.** The skipped files and the files with no language context are listed up to 20 each in the text and the JSON report; the text ends a longer list with `- ... and N more`, and the JSON adds `skipped_unlisted` and `no_extractor_unlisted`.
- **A `.h` header is read with the C++ rules.** The C++ extractor is the C one plus classes, namespaces, template headers and raw strings, so a C header gets the same units as before, and a C++ header named `.h` now has its classes and namespaces as units, split at their methods when too large for a batch. A C identifier that opens a line as a C++ keyword would (`class = 1;`) becomes a one-line unit of its own; no line is lost either way. The code fence in the prompt labels it `cpp` too.

### Fixed

- **`decide` reports a model missing from Ollama 0.40 or later as `model_not_found` again,** with the pull hint, instead of an unreachable endpoint. Ollama 0.40 changed the 404 text to `model '<name>' not found`; it is matched only when the name is the one the call requested, so a generic 404 still reads as a wrong URL. A bare name also matches its canonical tag (`nimble:latest` for `nimble`).
- **A review reads a text file that `.gitattributes` marks `-diff`.** A file git reports as binary only because of an attribute is reviewed whole when its bytes are UTF-8 text with no NUL. A side that cannot be read is left out under its own cause (`unreadable`, `too large`, ...); a deleted one is still left out as `binary`.
- **The unit scanner recognises more of each language's syntax.** Any spaces or tabs after a keyword, a Python decorator across a blank line or comment, Python class names, C and C++ attributes with parentheses, a C initializer wrapped after a call, a JavaScript function expression with its brace on the next line and a standalone Go interface are now recognised. So are a Rust item with its attributes on the same line (`#[inline] fn f() {`, `#[derive(Debug)] struct S {`), a signature without a body wrapped over several lines (a trait method with a `where` clause, kept up to its `;`), a parameter list with a blank line inside, C++ `operator new` and `operator delete` (with or without `[]`), a C++ function returning `decltype(auto)` or a type with parentheses in it (`std::function<void(int)> make()`, a function returning a function pointer), named by its own name, a JavaScript or TypeScript method named by a reserved word (`delete() {`, `catch(e) {`) directly in a class body, a declaration keyword glued to what it declares (`use::{a}`, `import{foo}`, `#include<stdio.h>`), more than one blank after a keyword (`const  f = () => {`), an annotation argument holding a quoted parenthesis (`@Component(")")`) and a keyword alone on its line with its brace below (`union` then `{`), so an anonymous type and its variable stay in one unit.
- **Preparing a file for review takes linear time.** The brace searches of one file share a budget of 32 line visits per line plus 1 024, so a file that leaves a parameter list open on every line no longer costs minutes before the review clock starts. No line is lost when the budget runs out.

- **The mages see the absolute line number of every reviewed line.** A batch used to carry the code without numbers, so on a long hunk the mages counted from the `@@` header by hand and reported the wrong line; the validator then dropped a real finding as out of range. Each reviewed line now starts with its number (`    12|`): the new-file line for context and added lines of a diff, the old-file line for removed ones, the file's own line for a unit or a whole file. A one-line legend at the top of each batch says so. The batch limit measures the numbered text and the legend, so a batch that fits only without numbers is split. The containing unit of a change is numbered the same way, because the validator counts it as reviewed code; the rest of the retrieved context (definitions, callers, documentation, history) is reference text and is not numbered. The gate's excerpt, which was already numbered, is unchanged.

### Security

- **Every revision a review passes to git follows `--end-of-options`,** so a revision string can never be read as one of git's options.
- **A password inside a URL is a secret (`url-credential`).** A review masks one (`postgres://user:pass@host`) as it does an API key. A URL with no password, or with a placeholder for one, does not count; an example URL with a literal password in a test fixture is masked too.
- **A file that holds a one-line secret is reviewed with the secret masked, not left out.** Each match of a one-line secret pattern (a URL password, an API key or token, an AWS key, and the like) in a file's content is replaced by `<redacted: <pattern>>` before anything is sent: both sides of the diff (a deleted line included), the containing units and the context, the gate's excerpt, the documentation chunks before they are embedded and the earlier findings sent as context, every line keeping its number. The report lists such a file under `masked` (JSON, with `masked_unlisted`) or `Reviewed with secrets masked` (text), with the cause `secret` and the pattern's name, and a file you name that holds one is now reviewed instead of refused. Previously such files were left out whole, which hid exactly the code that handles credentials from the review. Two kinds of file are still left out as `secret`, as before: one whose path matches a secret pattern, and one in which either side of the revision holds a multi-line private-key block (PEM, OpenPGP or SSH2), named or not. A key's body lines match no pattern of their own, so a body line copied, moved or edited outside its block could not be recognized, and masking could not promise that none of it is sent. No other case leaves a file out for a secret. When a file's diff cannot be rebuilt from its masked sides, the file is still reviewed, with every diff line that no masked side shows replaced by a redaction marker, so no byte of a secret is sent. A file however dense in secrets is masked.
- **A path read from a revision cannot leave the workspace.** An empty or absolute path, or one holding `..`, is refused before git is asked for it.
- **Dependencies:** `rustls-webpki` is updated to 0.103.16 and `webpki-root-certs` to 1.0.10, which clears RUSTSEC-2026-0382 and RUSTSEC-2026-0383. `rusqlite` moves from 0.40.2 to 0.41.1 (the `Cargo.toml` requirement goes from `0.40` to `0.41`), which bundles SQLite 3.54.1 (was 3.53.2) and clears RUSTSEC-2026-0459. The engine bump alone changes nothing on disk: the file format SQLite writes and every default the project relies on are the same in both engines (the schema does change in this release, see the note above on 0.24.x databases). The lock file also moves `tempfile` 3.27.0 from `getrandom` 0.3.4 to 0.4.3 with no version change of its own: `tempfile` accepts any `getrandom` from 0.3 up to 0.5, and the update resolved it to the 0.4.3 the build already uses (through `jobserver`).

## [0.24.3] - 2026-10-18

### Fixed

- **A refused connection is no longer reported as an HTTP status.** When a headless `query` or `consult` could not reach its endpoint, the error in the JSON output could name a status taken from the URL. With the host given as an IP, a refused connection to `http://203.0.113.10:11434` came out as `provider error: HTTP 203`, a status that even reads as a success. The status now comes only from the HTTP response, so a transport failure reads as one.
- **An HTTP error from the main provider is always reported as `provider error: HTTP <status>` in headless `query`.** The provider's error format never contains the word `http`, so unless the body did, these errors skipped that template and `error.message` carried the response body, with key-shaped values redacted. The body no longer appears there: it can echo credentials no pattern recognizes. The interactive TUI still shows the full message.
- **A `429` in an error message no longer triggers a rate-limit retry.** Any text containing `429` used to be retried, a port such as `:14290` included. Now only a response with status 429 is, which still covers real rate limits.

### Security

- **Dependencies:** `rustls` is updated to 0.23.46, which clears RUSTSEC-2026-0346, RUSTSEC-2026-0347, RUSTSEC-2026-0348 and RUSTSEC-2026-0349.

## [0.24.2] - 2026-10-14

### Changed

- **Dependencies:** `toml` 0.8 → 1.1, `sha2` 0.10 → 0.11 and `rand` 0.8 → 0.10. Nothing you can observe changes: `magi.toml` files load as before, with the same errors for unknown keys and for credentials written into `base_url`, and memory records keep the ids they already have in the database.
- The data-key mask and the ids that tie split log events together now draw their randomness from `rand`'s `SysRng`, which is the operating system's generator under its new name. The entropy source has not changed.

## [0.24.1] - 2026-10-13

### Changed

- **`magi init` writes a grouped `magi.toml`.** Each section now sits with its own sub-tables: `[magi]` is followed by its `[[magi.fallback]]` rotation pool instead of the pool trailing at the end of the file, and `[decision]` keeps its `[[decision.fallback]]` chain right below it. The order is the root keys, `[openai]`, `[anthropic]`, `[magi]` with its pool, `[memory]`, `[embedding]`, `[decision]`. A comment above the pool says that new `[magi]` keys go above it. Existing files are not touched.
- **Every section with an endpoint of its own shows its `base_url`, commented.** `[magi]`, `[embedding]` and `[decision]` each carry a commented `base_url` line set to the root endpoint, so giving a section its own endpoint means uncommenting one line. `[decision]` no longer writes an active `base_url = "http://localhost:11434"`; it inherits the root `base_url` (`http://localhost:11434/v1`), and the decision URL it resolves to is the same. `[memory]` has no endpoint, and its comment points to `[embedding]`.
- **The scaffold names each section's API key.** The root comment names `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`; `[magi]`, `[embedding]` and `[decision]` name `MAGI_API_KEY`, `EMBEDDING_API_KEY` and `DECISION_API_KEY` with their `magi-rs vault set` command, and say when the section falls back to the main key: only when its endpoint has the root `base_url`'s origin. `docs/magi.toml.example` now names the same variables and groups the pool with `[magi]` too.

### Fixed

- The scaffold said the embedder reads its key from `OPENAI_API_KEY` only. Since 0.24.0 it reads `EMBEDDING_API_KEY` first, and falls back to `OPENAI_API_KEY` only on the root endpoint's origin.

## [0.24.0] - 2026-10-13

### Security

- **The main model's key no longer travels to another origin.** The MAGI trio and the embedder used to receive `OPENAI_API_KEY` wherever their `base_url` pointed. They now receive it only when their endpoint has the same origin as the main one (same scheme, host and port; the path does not count), and otherwise no key is sent. Every section that can have its own endpoint now has its own key: `MAGI_API_KEY` for the trio, `EMBEDDING_API_KEY` for the embedder, `DECISION_API_KEY` for the decision models.
- **Dependencies:** `quinn-proto` is updated to 0.11.19, which clears RUSTSEC-2026-0338, RUSTSEC-2026-0339, RUSTSEC-2026-0340, RUSTSEC-2026-0341 and RUSTSEC-2026-0342. The crate appears in the lockfile, but no feature magi-rs enables compiles it, so released binaries never contained the affected code.

### Breaking: keys for the trio and the embedder follow the origin

- A configuration that relied on `OPENAI_API_KEY` reaching a different origin stops sending it, and an endpoint that needs a key answers `401` or `403`. Three setups are affected: the same machine spelled differently (`localhost` against `127.0.0.1`), the same host on another port (a proxy next to the daemon), and `provider = "anthropic"` with an OpenAI-compatible trio or embedder on an origin other than the root `base_url`. A trio or embedder on the root origin keeps working and needs nothing.
- **To upgrade:** store the section's own key, `magi-rs vault set MAGI_API_KEY` for the trio or `magi-rs vault set EMBEDDING_API_KEY` for the embedder (using the value you used for `OPENAI_API_KEY` restores the old behavior). The error message names the variable, and each withheld key writes an `OPENAI_API_KEY was not sent to ...` entry to the day's log under `.magi/logs/`. The steps are in [Upgrading to 0.24.0](docs/keys.md#upgrading-to-0240).
- An OpenAI-compatible trio seat that ends up with no key is now built without an `Authorization` header instead of failing at startup, so a trio on a second Ollama that needs no authentication works. An Anthropic seat with no key still fails, and the error now names `MAGI_API_KEY` and `ANTHROPIC_API_KEY`.
- With an Anthropic main model, `[decision]` now inherits `OPENAI_API_KEY` when it sits on the root origin (`OPENAI_BASE_URL`, else the root `base_url`). Before, it inherited nothing in that case.
- `magi.toml` does not change: keys never lived in it.

### Added

- **`MAGI_API_KEY`** and **`EMBEDDING_API_KEY`**, from the environment or the vault. They are read and cleared from the environment at startup like the other keys, and child processes do not inherit them. `MAGI_API_KEY` also applies when `[magi].kind = "anthropic"`: the seats use it if set and `ANTHROPIC_API_KEY` otherwise, so the trio can bill to another account. It must be a key for the provider of `[magi].kind`.
- **A key that was not sent is logged.** Each section that did not inherit `OPENAI_API_KEY` because of its origin writes one `INFO` entry to the run log, naming the variable to declare and the origin with any URL credentials hidden. Nothing appears on screen, because an endpoint that needs no key is a valid setup.
- **A rejected key names its source.** A `401` or `403` from the trio says whether no key was sent, the section's own key was refused or the inherited one was, and gives the `magi-rs vault set` command. When all three seats fail, the message still says so if no key was sent. The embedder's status line does the same with `EMBEDDING_API_KEY`.
- **A startup warning for a mis-shaped `MAGI_API_KEY`.** It fires when an `anthropic` trio has a key without the `sk-ant-` prefix, or any other kind has a key with it, and never prints the value. It is only a warning and blocks nothing. It cannot tell two OpenAI-compatible providers apart. After `/login`, which always rebuilds the trio on Anthropic, an own `MAGI_API_KEY` is kept only when the trio already ran on Anthropic (and is checked the same way); any other trio switches to the login key.
- [`docs/keys.md`](docs/keys.md) explains which key each section uses, how origins are compared and what to do when a key is withheld.

### Changed

- **`clef-flash` is the primary decision model** in the file `magi init` writes and in the built-in defaults used when there is no `magi.toml`. Pull it with `ollama pull clef-flash` (10.9 GB, Apache-2.0, Ollama 0.35.1 or later). It loaded in 16.5 s on an idle machine and 49.4 s on a busy one, and 95 % of requests took about 3 s once loaded, measured on an RTX 5060 Ti with 16 GB. The scaffold writes `min_confidence = 0.75` on both chain entries and `max_state_bytes = 61000`; the built-in defaults still set no threshold. In the worst case a consult spends about 135 s in the chain (120 s for `clef-flash` plus the 14.3 s cold load of `nimble`).
- **The decision fallback is `nimble` instead of `tev1`**, in the scaffold and in the built-in defaults.
- A workspace that already has a `magi.toml` keeps its chain, threshold and limits: `magi init` never edits an existing file.
- **`vault set --help` lists `MAGI_API_KEY` and `EMBEDDING_API_KEY`**, and says that `OPENAI_API_KEY` reaches the trio, the embedder and `decide` only on the main endpoint's origin.
- **Dependencies are refreshed to their latest compatible releases**, including the major bumps `thiserror` 2, `axum` 0.8, `base64` 0.23, `region` 4 and `rustix` 1. Behavior does not change. The yanked `chacha20` 0.10.1 is replaced by 0.10.2.

### Fixed

- **`magi-rs query --max-tool-calls 0` now sends requests with no tools declared.** The request carries no `tools` field, for both providers, so a model without tool support can answer. Before, the cap only counted calls and every request still declared all the tools.

## [0.23.0] - 2026-10-11

### Breaking: `magi.toml` needs a `[decision]` section

- A `.magi/magi.toml` that has no `[decision]` section no longer loads, and neither does one that is empty or holds only comments. No command runs (TUI, `query`, `consult`, `vault`, `decide`) until the file is fixed, and the error says so before the database is opened. With no `magi.toml` at all, the built-in defaults still apply, and they now include `[decision]`.
- **To upgrade a workspace:**
  1. Move the whole `.magi/` directory aside (`mv .magi .magi.bak-0.22`) and check that the backup holds `.magi-rs-memory.db` and, if they existed, its `-wal` and `-shm` files.
  2. Run `magi-rs init`. It creates a fresh `.magi/` and writes the new `[decision]` section.
  3. Copy your own settings from the old `magi.toml` into the new one. To keep history, memories and vault secrets, restore the database files from the backup as well. The 0.22.0 database opens unchanged.
- **Conversation history, memories and every vault secret (API keys included) live only in that database.** If you do not restore it, they are lost, and without the original passphrase they cannot be recovered.
- This applies to every existing workspace, including the one the MAGI plugin's gate uses.

### Added

- **`magi-rs decide`**: asks a closed question of a small decision model (System One protocol) and prints, as one JSON object, the chosen option and the probability of every option. Three question types: `choice`, `noul` (a yes/no probability) and `score`; every question must carry `instructions`, and one without them is rejected before any model is called. Flags: `-i`, `-o`, `-q` (a reusable question file), `-w`, `--no-memory` and `--timeout`. Exit codes are `0` (decided), `1` (no decision) and `2` (invalid input or key). See `docs/decide.md`.
- **`[decision]` in `magi.toml`**: `base_url` (defaults to the root `base_url`), `model`, `timeout_secs` (120), `keep_alive`, `auto_approve`, an optional per-model `min_confidence`, and ordered `[[decision.fallback]]` models on the same endpoint. `magi init` writes it with `nimble` and `tev1` on local Ollama, each with `min_confidence = 0.7` already active, and an OpenRouter example in comments. The 0.7 comes from the maintainer's calibration and may not suit your data; commenting it out disables the threshold. With no `magi.toml`, the built-in defaults set no threshold.
- **`DECISION_API_KEY`**, from the environment or the vault, plus `DECISION_BASE_URL_USER` and `DECISION_BASE_URL_PASSWORD` for credentials in the URL. Without `DECISION_API_KEY`, the main model's key is used only when `[decision]` has the same origin; a key is never sent to another host.
- **The `decide` tool and `/decide`.** The agent can call `decide` on its own for closed choices, yes/no questions and scores; it needs no approval by default (`auto_approve`), and `magi query` allows it at its default tier. Its result is kept in `tool_calls[]` with the `state` replaced by `"<omitted>"`. `/decide` in the TUI takes a whole request, `-i`, `-q` plus text, or `-i` plus `-q`, and prints a table.
- **Internal decisions use the decision models first.** Inferring the mode of a consult and checking whether a memory contradicts another now ask `decide`, and fall back to the main model, silently except for one run-log entry per fallback. Consult content over `[decision].max_state_bytes` skips `decide` (default 128 000 bytes; `magi init` writes 19 000, which fits the local `nimble`). Memory pairs are sent to the decision endpoint unredacted, as they already were to the main model; `[memory].distill_enabled = false` turns both judges off.
- Only `confidence` (computed by magi-rs, the same formula for every question type) decides. `provider_confidence` is the provider's own figure and is informational.
- If you use the MAGI plugin's gate, its `.magi/` needs the same upgrade steps as any other workspace once the plugin pins this version.
- Ollama 0.35 or later is needed, with `ollama pull nimble` and `ollama pull tev1`. Without them `magi-rs decide` returns an error that names the missing model.

### Changed

- **Help screens and messages no longer carry internal identifiers.** Every `--help` screen, every message the program prints and the published documentation read in plain terms: no requirement or decision codes, no raw Markdown marks, no notes for maintainers. `vault passwd --help` now says what the command does not protect against, and `vault set --help` lists every vault entry the product reads and what each one is for.
- **Startup warnings in the terminal interface show only the message.** The timestamp, level, run id and source module are kept in the log file and left off the screen.
- **One warning about memory leaving the machine, not two.** When the embedder inherits a non-local `base_url` from the root, a single warning says so and, if the memory distiller is on, says it sends batches to the same endpoint. Declaring `[embedding].base_url` is your own decision and silences it. Inheriting a local endpoint still produces only a log entry.

## [0.22.0] - 2026-10-01

### Changed

- **The bundled SQLite engine moves from 3.45.0 to 3.53.2** (`rusqlite` 0.31 → 0.40.2).

### Breaking: databases from 0.21.0 and earlier are unsupported

- A `.magi-rs-memory.db` written by magi-rs 0.21.0 or earlier is **not supported** by 0.22.0.
  It may open, but nothing guarantees or tests it, and there is no migration. A failure on
  such a file is not a defect.
- **Before first use, delete or move aside the old database together with its `-wal` and
  `-shm` files**: `.magi/.magi-rs-memory.db` in each workspace (`magi init`), including the
  workspace the MAGI plugin's gate uses. The TUI, `vault` and the headless commands all read
  this one file. Keep `magi.toml` and `logs/`: only the database files go.
- **What is lost with it:** conversation history, knowledge, the tiered memories, the
  model-capability cache, and **every vault secret**: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
  `BASE_URL_USER` / `BASE_URL_PASSWORD` and their `MAGI_` / `EMBEDDING_` variants.
- **How to recover:** the first run after the reset creates a new database and needs a
  passphrase that meets the strength floor: at least 12 characters and a zxcvbn score of at
  least 3. On a terminal you are prompted for it; otherwise it is taken from `-p` /
  `MAGI_PASSPHRASE`. Re-enter each secret with `magi-rs vault set <NAME>`, or use `/login` in
  the TUI for `ANTHROPIC_API_KEY`.

## [0.21.0] - 2026-09-28

### Changed

- **The default output cap moves from `16384` to `65536` tokens.** Chosen from replay B of
  REQ-EE-6 (the published v0.20.0 binary, the E-E bundle, measured 2026-09-27 00:21-00:37 UTC):
  the slowest titular seat, `glm-5.3`, needed 56007 tokens, 85% of the cap, to finish without a
  `length` cut. Before publishing, the same replay is repeated against the release candidate in a
  second UTC slot, and the release goes out only if every seat still returns a verdict.
- **Balthasar's default model moves from `gpt-oss:120b-cloud` (lineage `openai`) to
  `kimi-k2.6:cloud` (lineage `moonshot`).** The same replay held it as a titular verdict at
  22612 tokens, with room to spare under the new cap; the principal model now also holds the
  Balthasar seat. The scaffold pool changes with it: `kimi-k2.6:cloud` leaves (a seat now holds
  `moonshot`) and `gpt-oss:120b-cloud` enters with the `openai` lineage that seat freed,
  reordered by measured strength (`minimax-m3`, `nemotron-3-super`, `gpt-oss:120b`,
  `mistral-large-3`, `gemma4`).
- **`agent_timeout_secs`'s default moves from `90` to `2335` seconds.** It derives a
  700-second per-request client timeout and a 1401-second operation budget, sized to cover the
  shipped trio's measured convergence rather than chat-speed responsiveness.
- **`ceiling_above_sanity`'s sanity threshold moves from `600` to `2400` seconds, and it is now
  evaluated only when `--timeout` was passed explicitly.** At the new 2335-second default
  ceiling, evaluating it on the configured/TUI path too would have flagged every default `magi
  consult` as a probable typo. The recommended gate `--timeout 16820` (which derives exactly
  2335) no longer triggers the warning, while a classic typo such as `--timeout 18000` (typed
  for an intended `1800`, deriving 2499) still does.
- **Two blind spots follow from that change.** An explicit `--timeout` whose derived ceiling
  lands between 601 and 2400 seconds no longer warns: `--timeout 9000` (typed for `900`)
  derives 1249 seconds, and `--timeout 12000` (for `1200`) derives 1665 seconds, both silently
  accepted. A configured `[magi].agent_timeout_secs` set implausibly high, such as `23350`
  typed for `2335`, never warns either, because the check only ever measures an explicit
  `--timeout`; the value is visible only in `magi.toml` and is obeyed with no upper bound
  (REQ-TUI-1).

The wire each trio seat sends changes in exactly one field this release: the output cap.

### Notes / Known behaviour

- **The clock-coverage warning still fires on every default consult, by design.** The default
  ceiling covers the trio's measured convergence (roughly 38500 of the 65536-token cap at the
  55 tokens/second reference speed), not the full cap; covering the cap in full needs
  `--timeout 28619` on the headless path or `agent_timeout_secs = 3974` on the interactive one.
- **A TUI `/consult` can now block the session for up to about 14010 seconds (~3.9 hours), and it
  cannot be cancelled mid-flight.** The TUI has no outer wall clock: each attempt gets up to 2335
  seconds, and a seat that rotates through its three models, two attempts each, can chain six of
  them. Cancelling an in-flight consult is tracked separately, under
  REQ-TUI-1's backlog item, and does not ship in this release.
- **`magi consult` with no explicit `--timeout` now runs under a roughly 16818-second
  (~4.7 hour) deadline**, up from 654 seconds. Pass an explicit `--timeout` for a shorter one.
- **`magi query --auto`/`--full-auto` with no explicit `--timeout` now warns `below_formula`
  and publishes it in the JSON**, because their 900-second tier default deadline sits below
  what the derivation formula requires at the new ceiling. The remedy is an explicit
  `--timeout` or `[headless] timeout_secs`.
- **The `65536` default is measured only against the Ollama cloud pool replay B used**
  (`glm-5.3`, `kimi-k2.6`, `deepseek-v4-pro`, none of which returned an HTTP 400 under it). It
  is unmeasured for `mistral-large-3`, for `openai-compat` endpoints, and for `kind =
  "anthropic"`; a model whose own output maximum sits below `65536` answers this default with
  HTTP 400 and loses its lineage for the run.

### Upgrade note

The default output cap moves `16384` → `65536` and the default interactive ceiling moves `90` →
`2335`. Set `max_tokens = 16384` and `agent_timeout_secs = 90` under `[magi]` to restore the
previous values. For a headless review gate, `--timeout 16820` derives exactly the new default
ceiling; see [`docs/REASONING-BUDGET.md`](docs/REASONING-BUDGET.md) for the measurement behind
every number above.

## [0.20.0] - 2026-09-26

### Changed

- **magi-core moves from `=4.1.0` to `=4.2.0`.** The wire each trio seat sends is
  byte-identical to 0.19.1's, output cap included: nothing here changes what a default
  installation talks to or how.
- **`agent_timeout_secs` has no upper bound.** Its floor stays 30 seconds. An interactive
  consult is sized for genuine deliberation, where a reasoning model can legitimately take
  minutes, rather than for chat-speed responsiveness.

### Added

- **Four new `[magi]` keys** controlling and measuring the trio's reasoning channel:
  `reasoning` (`default` / `disabled` / `enabled`, whole trio, absent = `default`),
  `reasoning_spelling` (`openai-compat` seats only, no default), `max_tokens` (absent =
  `16384`, no upper bound of magi-rs's own), and `reasoning_trace` (opt-in, log-only,
  off by default). See [`docs/REASONING-BUDGET.md`](docs/REASONING-BUDGET.md).
- **`reasoning` and `control` in every `completions[]` record** of the consult JSON: the
  reasoning state magi-core measured for that attempt and the control it was sent with.
  This is an addition to an existing object, so `schema_version` does not change, matching
  every previous addition to this envelope.
- **One `WARN` log line per cut completion attempt** (one that finished with `length` or
  came back with empty content), naming the seat, model, cap, token counts, reasoning
  state, and control.
- **A clock-coverage warning at every MAGI panel activation** (TUI `/consult`, an
  autonomous consult, headless `consult`, `query --consult`): when the effective client
  timeout cannot plausibly cover `max_tokens` at a 55 tokens/second reference speed, a
  `WARN` on screen and in the log names the shortfall and the `--timeout` or
  `agent_timeout_secs` that would cover it. The consult still runs.

### Fixed

- **The stdout auditor no longer masks the product's own status labels** (for example
  `window_unmeasured_under_strict_guard`) while continuing to mask genuine secrets of the
  same length and character class, including a diceware-shaped passphrase.

### Security

- **A connection failure no longer echoes an authenticated `base_url`'s credential.** The
  hint text built from a refused or unreachable connection now redacts the URL the same
  way every other notice, error, and report already did.
- **A memory-distillation failure is reported through the audited logging path instead of
  raw `stderr`**, so it can no longer bypass redaction on its way to the screen.
- **The output auditor now recognizes and masks an `Authorization: Basic <token>` header**
  (RFC 7617) echoed inside a server's response body, including the base64 encoding of a
  `base_url` credential itself.
- **An OAuth login failure no longer echoes the authorization code, PKCE verifier, or a
  minted access token** a server sent back in its error response.
- **`-p`/`--passphrase` accepts a value that begins with `-`.** Previously such a value
  could be misparsed as another flag; it is now always taken as the passphrase, so it is
  never echoed back in a parse error.
- **The passphrase strength floor now applies to every envelope bootstrap, not only the
  interactive first run.** A `.magi/` directory scaffolded by `magi init` with no
  passphrase has no envelope yet; that DB's first open under any passphrase, on the
  vault CLI, `--logout`, or headless `query`/`consult`, is now held to the same
  `zxcvbn` ≥ 3 / ≥ 12-character floor as the interactive path, closing a way for a weak
  passphrase to become the master secret unchecked. Unlocking an *existing* envelope is
  unaffected: opening an already-encrypted DB never re-checks strength.

### Notes / Known behaviour

- **The clock-coverage warning fires on every default consult in this release.** The cap
  and the clock keep their v0.19.1 values, so the two do not yet agree by default. This
  release makes that visible for the first time instead of leaving it to surface as an
  unexplained `length` finish. A later release moves the defaults so the warning goes
  quiet on an untouched installation.
- **A `reasoning_spelling` the pinned model rejects returns HTTP 400, and a 400
  condemns the whole lineage for that run.** Verify the spelling against the model you
  have pinned, and again after any provider-side update to it.
- **With `reasoning_trace` enabled, a short credential the model echoes inside a cut
  attempt's trace can reach the local log unmasked** if magi-rs never had that credential
  registered to redact by value. The flag defaults to off for this reason.

## [0.19.1] - 2026-09-17

### Changed

- **The default Melchior seat is `glm-5.3:cloud` (lineage `zhipu`).** Ollama retires
  `qwen3.5:397b` from its cloud on 2026-09-25 and no Qwen successor ships a cloud tag, so the
  no-config trio would have stopped starting. `glm-5.3` is the substitute Ollama names for that
  tag. A `magi.toml` that declares its own `melchior_model` is unaffected; one that leaves the
  seat on the built-in inherits the new model and lineage together.

- **The scaffold's rotation pool carries `mistral-large-3:675b-cloud` (lineage `mistral`)
  instead of `glm-5.2:cloud`, and now opens with the principal, `kimi-k2.6:cloud`.** With
  Melchior on `zhipu`, a `zhipu` entry would have covered one seat instead of three and rotated
  inside the failure domain it exists to escape; `mistral` is the one cloud lineage no seat
  holds. It sits at the tail rather than the head because it has not been measured against
  this product's prompts, so the first rotation of any seat tries a model known to answer.
  Existing files keep whatever pool they declare; only what `magi init` writes changes. Run
  `ollama pull glm-5.3:cloud` and `ollama pull mistral-large-3:675b-cloud` once (manifests only)
  before the first consult.

## [0.19.0] - 2026-09-15

### Changed

- **magi-core moves from `=4.0.0` to `=4.1.0`, and nothing in the tree reads the surface 4.1.0
  deprecates.** The OpenAI-compatible trio seat is now built with `with_dialect`, passing
  `Dialect::MaxTokens` and the derived client timeout. The request body it sends is byte-identical
  to what 4.0.0 sent, which a captured baseline in the test suite pins. A source-reading test keeps
  the deprecated names out of the code for good, so the next magi-core major becomes a pin bump
  and nothing else.

- **`consensus.majority_summary` is removed from the headless JSON output.** magi-core 4.1.0
  deprecated this field and replaced it with `consensus.dissent`, which carries the agents whose
  effective verdict differs from the emitted one, each with their own `summary` and `reasoning`
  strings. The seven-key contract for `consensus` is now: `consensus`, `consensus_verdict`,
  `confidence`, `score`, `agent_count`, `votes`, `dissent`. The README states the confidence
  formula exactly: the emitted side's confidences summed, divided by the agent count, scaled by
  `(|score| + 1) / 2`, clamped to `[0, 1]` and rounded to two decimals.

- **`extraction_failures[].cause` now uses magi-core's serde representation** (`missing-markers`,
  `unterminated`, `ambiguous`, `invalid-json`, `malformed-object`, `schema`, `echoed-example`,
  `agent-identity`) instead of Rust Debug format (`MissingMarkers`, `InvalidJson`, etc.), matching
  the representation in all other consult output channels. `malformed-object` is the new variant
  introduced in magi-core 4.1.0. The set is open on the crate's side; a value not listed here is a
  newer cause added to magi-core, spelled as the crate spells it. Both reports render a foreign
  enum through one shared helper, so the two cannot drift apart again.

- **Retry and abandonment semantics the pin brings in, now stated as the code behaves.** A `529`
  is transient, so an Anthropic seat retries a load spike (up to `max_retries + 1` attempts) inside
  the budget magi-rs derives from the ceiling instead of condemning the lineage on the first
  response. A failure local to one mage (`External`, `ResponseContract`, an oversized or empty
  completion) that exhausts its retries comes back as itself and condemns that seat; the run goes
  on with the other two. `RetryAbandoned` still condemns the lineage run-wide, but only for the
  wrapped classes. A seat that never answers ends typed, as the original `Timeout`, after exactly
  two attempts, well before the ceiling. The `failed_agents` cause that carries an outside
  provider's own message passes through the same redaction as every other foreign string.

- **The capability probe keeps a measured window when the digest times out.** magi-core 4.1.0
  runs the two probes concurrently under one shared deadline and lets each keep its own result;
  the rustdoc that described the old single timeout was corrected, and the per-probe ceilings
  magi-rs applies stay, since `run_preflight` runs per consult.

### Security

- `rustls` moved to 0.23.45 in `Cargo.lock` (RUSTSEC-2026-0285: TLS 1.3 handshake messages
  accepted across encryption level boundaries). A transitive pin, no API change.

### Development

- The smoke harness counts the keys of the `consensus` object exactly (seven), so a key too many
  fails as loudly as one too few. Declared assertions: 74.

## [0.18.1] - 2026-09-02

### Changed

- **The screen policy: only `ERROR` and `WARN` reach it.** `INFO` and everything
  below now goes to the day's log file and nowhere else. A clean startup — nothing
  degraded, nothing misconfigured — puts not one line on the screen before the first
  prompt, where it used to put seven. The diagnostics are not lost; they are in
  `.magi/logs/magi-<date>.log`, which is what makes taking them off the screen
  possible at all.

  Every startup notice was reclassified one site at a time, not in bulk. A notice is
  `warn!` when a capability stopped being available and the user will notice the
  effect, or when something is now working worse without failing; it is `info!` when
  it reports a configuration decision the user already made, a normal startup state,
  or a recovery with no shown degradation behind it.

- **A screen error names three things: what broke, what it means for this session,
  and where to read more.** The third part is the path of the day's log file, spelled
  the way the filesystem spells it so it can be pasted straight into an editor.

- **Four notices moved from `info` to `warn`, so they reach the screen.** A `base_url`
  declared under `provider = "anthropic"` and the `[magi]` one under `kind = "anthropic"`
  are read by nothing, because the endpoint is Anthropic's own; the untouched Ollama
  default sitting under an Anthropic provider reads as a migration nobody finished; and
  two seats declared as separate failure domains that share a cached weights digest may
  buy no diversity when one rotates to the other. The rule that decides is the one
  `strict_context_guard` already followed: `info` is for a decision that is being
  honoured, and a setting nothing reads is the opposite of one.

### Added

- **Health tracking for degradation and recovery.** A subsystem that starts failing
  is announced once, not once per event, and when it starts working again the
  recovery is announced once too (`✓ memory: retrieval restored`). State is kept per
  subsystem, with the cause riding along to say why, so two causes of one subsystem —
  an embedder that refuses connections and an embedder that returns HTTP 500 — share
  one health state instead of taking turns announcing themselves.

  A subsystem's **first** degradation is immediate: making the first "something
  broke" notice wait would turn the defence against flapping into a delay on the
  signal that matters most. Every later transition, including a change of cause
  inside one already-degraded subsystem, has to hold for a 30 second stability
  window before it is shown. An endpoint that flaps down and up six times in twenty
  seconds therefore produces exactly one line on the screen; the file still records
  all twelve events. A run that closes with a transition still serving its window
  shows it on the way out rather than dropping it.

  The success events the recovery half is derived from are `INFO`-level and reach
  the layer through the union of both filters, never a global one. The transition
  itself is not an event and is delivered to the screen directly, so the screen's
  `WARN` level cannot suppress a recovery whose source event is `INFO`.

- **An ephemeral status row for long operations.** A `/consult` now shows
  `consulting the trio…` on its own row between the transcript and the input box.
  The row lives outside the message history, collapses to zero height when there is
  nothing to show, and is cleared by a drop guard — so a failure, a cancellation or
  a panic clears it just as success does. Selection and Visual mode are unchanged,
  and the row is never part of what `y` copies.

### Removed

- **`NoticeTier` is gone**, along with `NOTICE_MAX_INFO` and the
  `… N more diagnostic notice(s) omitted` line. The cap existed because there was
  nowhere to put what it discarded, and it produced the worse of both outcomes: the
  reader got five lines of noise **and** the rest was destroyed instead of filed.
  With `INFO` off the screen entirely and a file that has room for all of it, there
  is nothing left to cap. Every notice is now announced at its own level.

### Fixed

- **A declared cause key never reached the code that consumes it.**
  `MagiLayer::on_event` passed a hardcoded `None` as the cause to the auditor, so an
  event carrying `cause.subsystem` and `cause.name` arrived at `Audited::cause()` as
  `None` every time. Nothing in 0.18.0 read that value, so nothing failed and no test
  went red — the health tracking above would have shipped as dead plumbing. The layer
  now reads both fields off the event and passes the key through.

### Security

- **The JSON envelope is audited before it is printed.** `query` and `consult` write
  `response`, `transcript`, `tool_calls` and the consult object to stdout, and with `-o`
  to a file. The transcript carries tool output: what `view` read, what `bash` returned.
  So a run that touched a file holding a credential published it in the clear. The
  interactive path had been auditing that same content all along. Only the headless one
  was not, and two surfaces disagreeing about one kind of content is what makes this a
  defect rather than a gap. The writer now takes a value only the audit can produce, so a
  raw outcome does not compile at that door.

  A tool result that is itself a JSON document gets masked field by field instead of as
  flat text, and the reason is worth the sentence. Masking the serialized form hands the
  pass a newline escape as the two characters it really is. A match that begins on the
  second one leaves the backslash orphaned, and the document stops parsing. So the mask
  ran on the decoded text instead. One consequence to know about: if a key inside such a
  document collides with a credential, the key is masked too and the shape changes. Do
  not assume a key you did not choose survives verbatim.

- **Every other route to an output now goes through the same auditor.** The alarm the log
  file writes. The notice the headless drain prints while streaming. Both writes the
  process bootstrap makes on its way out, and the confirmation the TUI adds when `y` puts
  a message on the clipboard. Several of these carry nothing secret today. That is an
  argument about content, and it is exactly the argument the route replaces: each was
  safe by its own local reading, and several of those readings were wrong.

- **Alarms no longer suppress each other across surfaces.** The auditor remembers an
  alarm by the pair of secret and target, so two surfaces sharing a target shared the
  memory. Once startup had reported masking a credential, the headless envelope's report
  of masking the same one was dropped. The masking always happened. The notice that it
  happened is the half you act on.

### Known limitations

- **Only the embedder is instrumented.** `provider` and `vault` health have screen
  messages written but no producer: a provider outage shows neither a degradation
  nor a recovery, and two of the four rows in the message table cannot be reached
  today. Each subsystem gains its health events in the task that instruments it.

- **`file_filter = "warn"` turns recovery detection off.** What decides whether an
  event reaches the layer is the union of the file branch's filter and the screen
  branch's level, and the screen branch is fixed at `warn`. So when `file_filter` is
  `warn` or `error`, the union excludes `info`, the `INFO`-level success event a
  recovery is derived from never arrives, and recovery detection stops working:
  degradations still show, they are just never seen to recover. No exception is
  carved into the filter for cause-carrying events — an operator who raises the
  threshold is asking for fewer events and should get exactly that. Startup emits one
  warning naming the consequence whenever the union excludes `info`, so the failure
  is announced rather than only documented here.

## [0.18.0] - 2026-08-31

### Added

- **A real log file.** Magi now writes a daily file under `.magi/logs/`, rotated at
  UTC midnight, compressed to `.xz` once it ages past `compress_after_days`, and
  deleted past `retain_days`. Every line goes through an auditor first, so a
  credential that reaches a log line is masked before it is written — and the
  masking is announced, never silent. Configure it under `[logging]` in
  `magi.toml`: `log_dir`, `file_filter`, `compress`, `compress_after_days`,
  `retain_days`, `max_total_bytes`. Those six and no others — a key that the
  binary does not read yet is not shipped, so setting one is a load error that
  names it rather than a setting that quietly does nothing. `--log-dir` and `MAGI_LOG_DIR` override the
  directory, in that order.

- **Every line carries `run=<id>`, and that id is how you find your own run.** The
  daily file is shared by everything writing at the time, so isolating one
  invocation means filtering by its id rather than opening its own file. The id is
  published three ways: in the JSON envelope of `query` and `consult`, on a
  `run: <id>` line on stderr for a job that only reads stderr, and as the run's
  first log event, which names the subcommand and the workspace. Continuation
  lines of a split event carry it too, so filtering a long event returns all of it
  rather than its first line.

### Removed

- **The JSONL run log (`run-*.jsonl`) is gone**, and with it `[headless]`'s
  `log_retention`, `log_max_bytes` and `log_level` keys. A `magi.toml` that still
  declares one of them now fails to parse with serde's `unknown field`, which is
  fatal — there is no guided migration, deliberately.

  **What replaces it for an automated consumer:** read `run_id` from the output
  envelope, then filter the daily file by `run=<that value>`. The capability the
  per-run file gave you is the same; the way you reach it is not.

  **Read this before copying your old numbers across: retention changed units.**
  `log_retention` counted **runs**; `retain_days` counts **days**. There is no
  conversion between them, and nothing will tell you if you carry the number
  over — the file parses, the agent starts, and it keeps a completely different
  amount of history than you meant. `log_max_bytes` maps to `max_total_bytes`,
  which still counts bytes but now bounds the whole log directory rather than a
  set of run files.

  `--log-level` survives and means what it always meant; it now steers the file
  branch of the new layer instead of the retired run log.

## [0.17.0] - 2026-08-27

### Changed

- **`magi-core` moves from `=3.2.0` to `=4.0.0`, and the MAGI trio changes wire
  protocol with it.** Under `provider = "ollama"` the three mages now reach the daemon
  over the native `POST {base}/api/chat` instead of the OpenAI-compatible
  `POST /v1/chat/completions`. Nothing in `magi.toml` changes and no configuration is
  migrated: a `base_url` ending in `/v1` is still accepted and normalised away, so both
  spellings converge on the same endpoint. The move arrives with the dependency, not with
  a switch, which is why it is stated here rather than left to be noticed — it produced no
  compile error and no warning. `kind = "openai-compat"` keeps `/v1` and is untouched.
- **The `Retry-After` cap is now derived from `agent_timeout_secs`** rather than inherited
  from the crate. Inherited, it was 300 s against an operation budget of 54 s at the
  default ceiling, so a single honoured `Retry-After` overran the per-mage budget and the
  run ended on an opaque cutoff instead of a typed abandonment. Derived, it is
  `client_timeout − 1 s`, which makes the worst case of a mixed retry chain land exactly on
  `operation_budget + client_timeout` — the relation the timeout scale was built around.
  There is still one knob: raising the ceiling raises the cap with it.
- **The completion cap and the reasoning control are declared explicitly.** Both happen to
  equal `magi-core` 4.0.0's own defaults today (16 384 tokens, backend-chosen reasoning);
  declaring them means a future change to those defaults cannot move this product without a
  diff.

### Added

- **`completions` in the consult JSON** — one record per completion **attempt**, carrying
  the model, the cap in force, the token counts, and the finish reason. That last field is
  the point: it separates *the model ran out of output budget* from *the model genuinely had
  nothing to say*. The two look identical from outside and want opposite fixes.
- **`pool_eligibility` in the consult JSON** — which fallback candidates each mage could not
  have rotated into, and why. Emitted even when nothing was rejected, because an absent map
  and an empty one say different things: *not computed* versus *computed, nothing to reject*.
- **`mage_local` on every rotation hop** — whether the cause condemned that one mage or the
  whole run. The distinction matters more now: a `Retry-After` the run declines to wait for
  condemns the lineage run-wide, and that is reachable in ordinary operation.

### Fixed

- Two shipped documentation claims that the dependency made false. One quoted the crate's
  retry defaults as `600 + 300`; the budget default is now 450. The other explained the move
  to `OllamaProvider` by saying it was *not* a protocol change, which was true when it was
  written and is the opposite of true now.


## [0.16.0] - 2026-08-26

### Fixed

- `cargo clippy -D warnings` failed on Rust 1.98, which is what CI runs. The
  TUI drained its input buffer into a new `String` where `std::mem::take` says
  the same thing without the copy, and 1.98 lints that as `drain_collect`. The
  line dates to the initial commit and had been red on `main` since the runners
  moved to 1.98; it went unseen locally because the developer toolchain was
  still 1.97, where the lint does not exist. **A verification gate is only as
  strong as the toolchain it runs on**, so the fix is one line and the lesson
  is to keep the two in step.

### Added

- A smoke-test harness under `smoke/`, run as `python -m smoke`. It builds the
  release binary and drives it against a real backend and a real encrypted
  database, the way somebody who installed it would, and checks 60 assertions
  across 19 scenarios: the JSON contract, the sandbox, the vault's refusal to
  reveal or delete, credential redaction over four channels, workspace
  discovery, the MAGI trio and its derived timeout, tiered memory, and every
  `magi-rs` invocation printed in the published documentation.

  It exists because four releases were broken by defects the unit suite could
  not have caught: a missing shared library, a glibc floor, a stale lockfile,
  and seven documentation defects that shipped to crates.io. None of them could
  have failed `cargo nextest run`, because a test that passes against a mock
  says nothing about the binary a user runs, in release, against a daemon that
  answers slowly or refuses.

  Four outcomes rather than two: `PASS`, `FAIL`, `CANNOT_TEST` for something it
  tried and the environment would not allow, and `OUT_OF_SCOPE` for what this
  invocation never undertook. Without the third, everything unprovable
  disguises itself as green. Exit code 3 is reserved for a failure of the
  harness itself, so its own bugs are never read as a verdict on the product.

  Development tool only: `cargo package` excludes it, along with the
  certificate it emits.

### Fixed

- Notices the agent emits now reach the operator in headless runs. The drain loop
  consumed every stream piece and looked only at content, for time-to-first-byte,
  so `StreamPiece::Notice` was dropped: REQ-29's second half — degrade *and say
  so* — held in the TUI and nowhere else, and somebody running `magi query` with
  a failing embedder watched memories pile up unembedded with no signal at all.
  They go to stderr, prefixed `notice: `, with any authority in them redacted;
  stdout is left alone so a consumer parsing the JSON contract is unaffected.
  **A CI job that asserts stderr is empty on a degraded run will now see a
  line.**

- A present-but-unparseable `magi.toml` now exits **2**, not 1. Exit 2 is the
  published code for invalid input (README, REQ-H23) and the same function
  already used it for an unrecognised envelope `mode`, so one class of failure
  answered two codes and a CI could not tell a malformed config from a corrupt
  database.

### Security

- Update `h2` to 0.4.19, closing RUSTSEC-2026-0258: a peer could send unbounded
  empty DATA frames and force the connection to keep allocating. The crate
  reaches magi-rs transitively through `reqwest`; no magi-rs code changes.

## [0.15.0] - 2026-08-15

Each MAGI mage's per-attempt operation budget used to cap out at 72 s regardless of the run's
`--timeout`. A user reported 2 of 3 mages failing on a 24k-token payload with `--timeout` set
high, and had to read the source to find out why: the budget derived from
`[magi].agent_timeout_secs`, which `config.rs` validates into `30..=120`, so a generous
`--timeout` bought nothing. On the headless path the budget now derives from `--timeout` itself.

### Breaking

- **`TimeoutDecision` is sealed.** A private marker field blocks external construction via a
  struct literal. Replace any such construction with `TimeoutDecision::obeyed(secs)`, a one-line
  change. This seal is why the release takes the minor position rather than a patch.
- **`headless_consult_timeout_secs`'s overflow behaviour changed.** The function is `pub`, and
  folding the slack into `attempt_factor`'s hundredths moved its overflow point roughly 100x
  closer. A `saturating_mul` now guards it, so a caller passing an enormous ceiling gets
  saturation where it previously got a correct result or a panic. Nobody passes a ceiling above
  ~1.8e15 to a timeout calculator, so this is almost certainly inert in practice. Still, it is a
  behavioural change to a published function, and a red build is the wrong place to discover it.

### Added

- **The per-mage operation budget derives from an explicit `--timeout` on the headless path**,
  by inverting the formula that already computed the required wall clock from the ceiling. Both
  directions share one `attempt_factor` function, so they cannot drift apart. Concretely,
  `--timeout 1800` yields a **249 s ceiling and a 149 s per-attempt budget** (the divisor is
  2 attempts x 3 models x 1.2 slack, then x 0.6), against a flat 72 s before this release. The
  TUI path is unchanged: it still reads `agent_timeout_secs` directly.
- **A 15 s floor applies to the derived ceiling** (`AGENT_TIMEOUT_ABSOLUTE_FLOOR_SECS`). It is
  not defensive padding: the derived path bypasses `config.rs`'s validation, and without a floor
  a small `--timeout` would send both internal layers to their minimums, whose sum exceeds the
  ceiling and breaks the relation between them. When the floor fires, the run starts anyway and
  emits one notice naming both levers: the timeout and the rotation count.
- **No upper bound on the derived ceiling.** A `--timeout` with one extra digit buys hours per
  attempt; a `ceiling_above_sanity` flag reports the situation and the run proceeds regardless.
  This is deliberate: capping the value to protect an operator from their own typo is exactly the
  paternalism this change removes. `--timeout` is also the only knob that scales the per-mage
  budget. A tier default under `--auto`, or `[headless] timeout_secs`, sets the run's wall clock
  without scaling the budget.
- **`applied_caps` gains five fields**: `operation_budget_secs`, `ceiling_floored`,
  `floor_activation_threshold_secs`, `max_rotations_effective`, `ceiling_above_sanity`. See the
  [README](README.md#applied_caps) for the full field table. Additive under the existing envelope
  policy, with no `schema_version` bump.

## [0.14.3] - 2026-08-13

### Added

- **`magi consult --structured-verdicts` adds `agents` and `consensus` to the JSON output.**
  A machine consumer gets the trio's verdicts typed — each seat's `verdict`, `confidence`,
  `summary`, `reasoning`, `recommendation` and per-finding `severity`/`title`/`detail`/`file`/
  `line`/`category` — instead of recovering them from rendered markdown. `consensus` carries
  magi-core's own computation so a consumer that runs its own can **contrast** the two; a
  divergence between independently written formulas is a signal nobody could see if only one
  travelled.

  Opt-in, and deliberately so. The same text already travels rendered in `report`, which is
  bounded by the tool-result cap, so emitting it unconditionally would return the bytes that cap
  exists to bound through a second key. The agent-facing `/consult` tool never emits them at all:
  there the value goes straight into the agent's context window.

  The keys are **always present when the flag is passed**, empty array included — an empty
  `agents` certifies that no seat completed. The output shape varies by flag, never by data, so a
  strict-schema consumer still gets one shape on every run. The flag lives on `consult` alone
  (`magi query --structured-verdicts` is a parse error, not an accepted no-op) and requires
  `--output-format json`; with text output it exits **2** rather than being ignored.

  Requested (ref E-A) to delete ~11 Python modules that reimplement what this
  crate already does.

## [0.14.2] - 2026-08-13

### Fixed

- **A model that is both the principal and a fallback candidate keeps its measured window.**
  The magi-rs agent and magi-core's trio/pool are two different levels, so one tag naming both
  is ordinary configuration — and with a handful of good local models it is the common case.
  The startup probe's trio table excludes the principal **on purpose** (a small principal must
  not lower the mage-derived `input_warn_tokens`), but every *per-candidate* decision was asking
  that same table, so a principal measured moments earlier read as unmeasured. One startup said
  both of these about one model in one run:

  ```
  kimi-k2.6:cloud: probe: window 262144 tokens, digest a90cd0d1590c...
  notice: fallback candidate `kimi-k2.6:cloud` has no measured window; it is credited
          with 131072 tokens, the smallest measured this run.
  ```

  Half the real window, on the number that decides whether a rotation into that candidate can
  accept a large prompt. The two views are now distinct values over one probe, and the
  per-candidate one includes the principal.

- **`strict_context_guard = true` is no longer silently downgraded when the only pool candidate
  is the principal.** Same root cause, worse consequence: the guard's fail-safe asks whether any
  *candidate* has a measured window, read "none", and switched the window check off over a pool
  that was in fact eligible. A setting the operator wrote and the system did not apply.

- **The fold is decided on the resolved `(endpoint, model)` pair, not on what the configuration
  declares.** A measurement belongs to the pair, so the principal's measurement may only be
  reused where the pair is genuinely the same one. Deciding that from `[magi].base_url`/`kind`
  being *declared* looks equivalent and is not: writing `kind = "ollama"` under a root that is
  already `ollama` resolves back to the identical endpoint, and would have restored the whole
  defect for that configuration. Endpoints are compared through the same redaction the
  capability cache keys on — a credential difference moves neither a model's window nor its
  digest.

## [0.14.1] - 2026-08-13

> **Supersedes 0.14.0, which was never published.** Its release pipeline failed before the
> publish step on a test whose kill fired before the process it was meant to kill had started
> — a defect in the test's own timing estimate, not in the code under test. Nothing reached
> crates.io under 0.14.0, so its entry is folded here rather than left pointing at a tag that
> does not exist.

### Fixed — release tooling

- **The process-group kill test stopped racing its own worker.** It sizes the kill from a
  measured cold start, and that measurement timed a bare `python` launch while the worker it
  predicts runs through the `bash` tool's shell wrapper — 84 ms against ~900 ms on the
  development box, more than 10x. On a fast machine the floor hid the gap; on the CI runner
  the cheap probe reported 1282 ms while the wrapped path exceeded the floor, so the kill
  landed before the child had written its START marker and the test failed on its own
  precondition. The probe now launches through the same wrapper, and a new test asserts the
  relation between the two rather than a threshold, so it stays honest on any machine.


### Changed — BREAKING (exit code)

- **`query` and `consult` now validate `-w`/`--workdir` like `init` and `vault` do.** A path
  that names no existing directory is rejected before dispatch, **exit 2** (operator misuse)
  with the path in the message. It used to be accepted and fall through to
  `no .magi/ state directory found` at **exit 1** — the misleading message the pre-dispatch
  check was written to remove, still reachable on half the CLI. The quieter half of that bug:
  the unvalidated path also became the file-tool sandbox root, so every later tool call failed
  for a second reason pointing nowhere near the typo.

  The exit code moving `1 -> 2` is the breaking part, and the reason this is a minor. A script
  keying on `1` for a bad `-w` on those two subcommands needs updating; every other failure
  class keeps its code.

### Fixed

- **`magi init` no longer pins the embedding endpoint.** The scaffold emitted
  `[embedding].base_url` **active**, so the embedder overrode the root endpoint instead of
  inheriting it — while the comment three lines above it in the generator said the field is
  left unset precisely *so it can inherit*. The operator-visible cost: run `magi init`, point
  the root `base_url` at a remote host, and the agent and trio move while the embedder keeps
  talking to localhost, with nothing in the file looking wrong because the value it pinned is a
  real endpoint. The key is now emitted **commented**, and two tests lock the behaviour that
  makes omitting it safe: absent inherits the root, declared still overrides.

### Changed

- **The scaffolded rotation pool ships five candidates, up from three**, matching the trio
  configuration this project runs alongside so an operator moving between the two finds the
  same depth. Two of that file's entries could not be copied verbatim — `deepseek-v4-pro` and
  `gpt-oss` are foreign to *its* trio but are two of *this* trio's seats, model and lineage
  both, so copying them would have cut each entry's coverage from three seats to one. The two
  substitutes are the remaining labels from that same file that no seat here holds.
- **`magi init`'s generated header names all three accepted `provider` values.** It mentioned
  only `anthropic`, which reads as a binary choice and hid `openai-compat` entirely — leaving
  an operator pointing at Groq or OpenRouter no way to learn the value from the file they were
  handed, while `deny_unknown_fields` makes a wrong guess fatal rather than a warning.
- **`run-tests.py` now runs doctests and forwards arguments to nextest.** The project copy had
  fallen behind the seed: `cargo nextest` does not execute doctests and `cargo doc` only
  compiles them, so every rustdoc example in this crate sat outside all seven gates. Seven pass
  today. Argument forwarding lets a red-green inner loop be scoped instead of paying eight
  minutes per iteration — the absence of which quietly pushed anyone in a hurry toward plain
  `cargo nextest run`, which is exactly what leaves the TDD-Guard reporter's `test.json` stale.


## [0.13.1] - 2026-08-12

### Added

- **`-w` / `--workdir` now works on `init` and `vault`**, not just `query` and `consult`.
  It is the base for the `.magi/` walk-up, so `magi init -w /srv/project` scaffolds over
  there and `magi vault ls -w /srv/project` reads that workspace, with the current
  directory untouched in both cases. On `vault` the flag parses on either side of the
  nested subcommand — `vault -w <dir> ls` and `vault ls -w <dir>` are the same command.

  A `-w` that is not an existing directory is now rejected before dispatch, **exit code 2**
  (operator misuse, matching this project's existing taxonomy — the same code a symlinked
  `-w` already produced), with the path in the message. That check exists because the same
  typo used to fail two different misleading ways: `init` surfaced a bare I/O error from the
  staging sibling it builds in the target's parent, and `vault` reported `no .magi/ state
  directory found`, which sends the reader looking for a workspace when the problem is the
  path. A missing directory is never created — `init` refuses to nest and refuses to
  overwrite, and quietly building a directory tree does not belong with that.

  On `vault` the flag may appear **before or after** the nested subcommand. Given once on
  each side, the **innermost wins** — the convention `git -C` and `docker` follow; given
  twice on the *same* side it is an error, as it is on `init`, which carries no global. The
  asymmetry comes from clap and is now documented and pinned rather than emergent.

  A `-w` whose path contains a symlinked component is rejected, **including when the target
  itself is the symlink**. This is the pre-existing REQ-H30 hardening applying to the new
  surface, and it is a real difference from the current directory: `getcwd` hands back the
  resolved physical path, so reaching the same directory with `cd` never tripped it.

### Unchanged

- **`query` and `consult` keep their own `-w`**, resolved where it always was, and it is
  **not** covered by the new validation: an invalid path there still surfaces as
  `no .magi/ state directory found` (exit 1). Extending the check to them is deliberately
  left for a minor release rather than done here: it would move that failure from exit 1 to
  exit 2, which a script may key on, and this release is additive.

  The two declarations are separate on purpose: the headless one is also the file-tool
  sandbox root and is resolved after dispatch, while `init`/`vault` need the root *before*
  it, to decide where to look. One `global` flag covering all four is what the code reaches
  for first, and clap rejects it — a global colliding with an arg in its propagation subtree
  trips a `debug_assert!` while the command is built, so the binary panics at startup under
  `debug_assertions` instead of failing to parse.
- **The TUI (no subcommand) still uses the current directory** and takes no `-w`.

## [0.13.0] - 2026-08-12

Lineage rotation: a mage whose model fails now **rotates to a declared fallback of a
different lineage and still emits a verdict**, instead of degrading the whole run. Around
that sit the measurement that decides where a rotation may land, a persistent cache so it
is paid once, and the telemetry that says what actually happened.

### BREAKING — a v0.12.0 `magi.toml` will not start

**The lineage is now mandatory for any seat that declares a model.** A lineage is the
independent failure domain you consider that model to belong to, and it is what decides
every rotation eligibility question. It is never inferred — not from the model name, not
from the endpoint. The same pair of models can legitimately be two lineages for one user
and one for another, so guessing would fabricate a decision that is not ours to make.

```toml
[magi]
melchior_model    = "qwen3.5:397b-cloud"
melchior_lineage  = "alibaba"
balthasar_model   = "gpt-oss:120b-cloud"
balthasar_lineage = "openai"
caspar_model      = "deepseek-v4-pro:cloud"
caspar_lineage    = "deepseek"
```

The startup error names **all** the missing keys at once, with the line to add for each. A
seat left on the built-in model inherits the built-in lineage and owes nothing.

**`enforce_diversity` defaults to `true`**, so the three seats must declare *different*
lineages. Three mages on the same weights add nothing an ensemble can use, and a pool with
no diversity is a safety net the operator believes they have and does not. If you only
have models from one vendor, the better exit is finer labels — by model family, e.g.
`opus`/`sonnet`/`haiku`, which gives you real rotation because they are different weights
with different failure modes. If there is genuinely nothing to diversify with:

```toml
[magi]
enforce_diversity = false
```

**The three v0.11.0 patterns are retired** (`provider = "openai"`, `[openai].base_url`,
`[headless].tool_result_cap_bytes`). A file from that version now receives the v0.13.0
guidance for its missing lineages **plus** generic serde errors for its own stale keys.
That is two versions of distance and it is accepted — but stated here rather than
discovered.

### BREAKING — two observable outputs changed

`kind = "ollama"` now completes through magi-core's `OllamaProvider` rather than the
OpenAI-compatible transport directly. It is not a protocol change — that type delegates to
the same transport internally — but two things you can see are different:

- **`name()` reports `"ollama"`** where it used to report `"openai-compat"`, in errors and
  reports.
- **A `base_url` without `/v1` no longer 404s** under this kind. Both spellings are
  accepted and reach the same endpoint.

### The report's JSON changed shape AND meaning

`schema_version` stays at `1` — it does not move before 1.0, by decision — so this section
is the only channel for both.

**Added, always present:** `rotations` (which mage hopped, from which lineage to which,
why, and the model it ended on) and `ran_unmeasured` (mages that ran without a measured
window, which qualifies confidence in their verdict). Empty is a *positive certificate*
that nobody rotated, not silence — a field that appears and disappears cannot be declared
by a consumer with a strict schema.

**Changed meaning, and this one needs reading:** a reported context window may now be
**assumed** rather than measured. When a candidate could not be measured, it is credited
with the smallest window measured in that run, and the output marks it as assumed. If you
consumed a window on the basis of *"if there is a number, it was measured"*, that
assumption no longer holds.

**A limitation worth knowing before you file it as a bug:** a mage that rotated and whose
task then panicked **or was cancelled** reports the **configured** model, not the one it
ended on, with an empty hop chain. The chain lived on the stack of the task that went
down, either way, and cannot be recovered from outside magi-core. That mage also appears
in `failed_agents`, which is the signal that its rotation entry is not to be trusted.

### Added

- **Rotation.** A shared `[[magi.fallback]]` pool, ordered strongest to weakest, with
  `max_rotations` (default `2`; `0` is a kill-switch restoring v0.12.0 exactly). Shared
  and not per-seat: what consensus needs is that a rotation lands on a lineage the other
  two seats do not hold, which is a property of the pool's diversity rather than of who
  owns the list.
- **Lazy measurement with a persistent cache**, in a new table of the encrypted database.
  Only successful measurements are stored — a cold daemon's silence is transient and must
  never be frozen into a permanent answer — and the key is the `(endpoint, model)` pair,
  because a tag is only unique within an endpoint. Reordering the pool measures nothing:
  the order is rotation preference, not identity.
- **`strict_context_guard`** (default `false`), passed to magi-core **only** when at least
  one candidate has a measured window. A `true` with nothing measured would reject every
  candidate and switch rotation off entirely, which is not a guard.
- **Startup notices** naming a configured model this endpoint could not measure while it
  was measuring others, together with the command that fixes it.

### Changed

- **The headless `--timeout` default now follows `max_rotations` and `retry_disabled`.**
  Both were already exposed, so the worst case is calculated from what you declared rather
  than from a new knob. With the defaults it is ~11 minutes, paid only when something is
  genuinely hung; `--timeout` still overrides it, with a warning naming the computed
  minimum.
- **`input_warn_tokens` stays on the trio's window**, and a pool candidate only lowers it
  when it sits within 10 % of that base. Deriving from the whole pool would let the
  candidate least likely to ever run pull the threshold down on every run, firing the size
  warning on practically every real consult — which does not make it conservative, it
  destroys the signal. Candidates outside the band are reported instead, all in one
  message.


## [0.12.2] - 2026-08-10

Dependency-only patch: `magi-core` moves from 3.1.0 to **3.2.0**. Nothing in this
release uses what that version adds — it is the base the next minor is built on, put in
place on its own so the version bump and the work that depends on it stay separable.

> **0.12.1 does not exist and never will.** Its tag was pushed by hand before the release
> workflow ran. The gate resolves a release by comparing `Cargo.toml`'s version against the
> highest tag already present, so it found `v0.12.1`, concluded the version was already
> released, and skipped the build, the crates.io publish, the tag and the GitHub Release —
> reporting **success**, because declining to release is not a failure. The tag is protected
> by a ruleset and cannot be deleted, so the version number was retired rather than reused.
> `v0.12.1` therefore joins `v0.10.2` as a tag that never reached crates.io.
>
> The release is driven by **pushing a version bump to `main`**, never by pushing a tag; the
> workflow creates the tag last, on purpose, so that a tag always means *this version built,
> published and released*.

### Changed

- **`magi-core` 3.1.0 → 3.2.0**, pinned exactly (`=`) as before. The upstream release is
  purely additive: two new constructors, one new trait method with a defaulting body, and
  a warning on a previously silent condition. No behaviour of this crate changes.

  3.2.0 adds what magi-rs needs for lineage rotation, and adds it in two forms:
  `FallbackPoolBuilder::push_with_probe` / `MagiBuilder::with_agent_and_probe` let a
  rotation probe be declared apart from the provider that serves completions, and
  `OllamaProvider::with_timeout` closes an asymmetry that made that type unusable for
  completions by any consumer sizing its timeout layers against a single ceiling.
  **Neither is used yet.** Wiring them is the next minor's work.

- **The exact pin's stated reason moved to 3.3.0.** It guards the retry defaults, which
  are the numbers the per-mage timeout scale derives from — a `cargo update` that moved
  them would move the floor of a relation the design makes impossible to break from
  configuration. 3.1.0's rustdoc announced that change for 3.2.0; 3.2.0 shipped without
  it. That was **verified before bumping rather than taken from the changelog**: the
  backoff constants and `impl Default for RetryConfig` are byte-identical across the two
  versions. The pin stays, now pointing at the next release.

### Verified

- The full suite passes unchanged at **1088 tests**, the same count as 0.12.0, so the
  upgrade introduces no regression. All seven gates green.

## [0.12.0] - 2026-08-09

Adoption release: magi-rs now uses what `magi-core` 3.1.0 already offered. The MAGI
trio is built on the crate's native providers and the in-tree adapter is gone, consult
modes actually route, the model gets measured when the endpoint allows it, and the
crate's telemetry reaches the output. The dependency itself is unchanged.

Configuration takes a **breaking reshape** in one cut: `base_url` moves to the root as
a system-wide default, `provider = "openai"` splits into two values, and a `magi.toml`
that exists but does not parse now stops the process instead of falling back. Startup
prints a guided migration error naming every incompatibility in the file at once.

### Breaking

- **`base_url` moves to the root of `magi.toml`** and becomes the system-wide default,
  used by the main agent, the MAGI trio and the embedder. **`[openai].base_url` no
  longer exists.** Each consumer may override it with its own key; precedence per
  consumer is its own env var, then its own section, then the root, then the built-in
  default. The previous shape had no way to give the trio or the embedder an endpoint
  of their own, which is exactly what this release needed.
- **`provider = "openai"` splits into `ollama` and `openai-compat`.** They share the
  completions protocol and the same `[openai]` section for the model; they differ in
  that only `ollama` is measurable, because it exposes endpoints for context window and
  weights digest. This is deliberately **not** auto-migrated: `"openai"` was ambiguous,
  that ambiguity is what is being split, and choosing for the user would be guessing.
- **`[headless].tool_result_cap_bytes` moves to the root** as `tool_result_cap_bytes`,
  because it now bounds output on all three routes — the TUI, `magi query` and
  `magi consult` — not just the headless one.
- **A `magi.toml` that exists and does not parse is now fatal.** It used to warn and
  continue on built-in defaults. Writing a config file is declaring an intent; when that
  intent cannot be honoured, carrying on with something else is worse than stopping. An
  **absent** file is still a silent default, and an **empty** one parses as valid and
  yields defaults.
- **Startup emits a guided migration error** that names every incompatibility in the
  file at once, with the corrected lines ready to paste, reporting only what that file
  actually has wrong. When a `base_url` carries embedded credentials the printed line is
  **redacted** and the message says so — redaction wins over paste-ready. Migrating
  straight from 0.10.x is **not supported**: go through 0.11.0 first.
- **`--init-config` and `/init-config` are retired.** `magi init` is the only scaffolder
  and it writes into `.magi/`. The retired flag reports where to go instead of failing
  with an unknown-argument error.
- **The `--output-format json` object of `magi consult` grows fields** — `mode`,
  `mode_source`, `extraction_failures`, `input_size`, `failed_agents`,
  `report_truncated` — while **`schema_version` deliberately stays at 1**. This is a
  contract change even without a schema bump: the project is pre-1.0, so the crate
  version is what signals it instead. **A consumer of this JSON must tolerate new
  fields and pin the crate version** — do not treat an unchanged `schema_version` as a
  backward-compatibility guarantee while magi-rs is `0.x`.
- **`[embedding].base_url` becomes optional and inherits the root `base_url`** when
  absent, instead of always defaulting to `localhost:11434`. Anyone who pointed the
  main agent at a remote endpoint and expected the embedder to stay local now gets
  the remote endpoint for embeddings too, unless `[embedding].base_url` is declared
  explicitly.

### Behaviour Change

Neither of these breaks anything or requires editing `magi.toml` — the agent simply
behaves differently than it did on v0.11.0, and the difference is easy to misread as
a routing regression if it isn't named.

- **The complexity gate ships active by default.** An autonomous consult the agent
  used to run unconditionally can now be vetoed below its mode's threshold before any
  model call happens (see the `### Added` entry below). Explicit `/consult` and
  `magi consult` are never vetoed.
- **`analysis` does not carry a pass-through threshold of `1`.** It has a real veto
  threshold like `code-review` and `design`, and it matters more than the other two
  because `analysis` is the default mode for every invocation that doesn't route
  itself — the path most existing users hit without changing anything.

### Deliberate Behaviours

Three more things worth naming up front, because each one reads like a bug on
first encounter and is not — see the README's "Three behaviours that are
deliberate, not bugs" under [Mode routing](README.md#mode-routing) for the
full explanation of each.

- **A second veto in the same turn is terminal, even for an unrelated
  question.** The complexity gate counts *vetoes*, not content: a second
  autonomous consult attempt in the same turn after a first veto disables
  `consult` for the rest of that turn, whether or not the question is the
  same one. It re-enables on the next turn, and a consult that actually ran
  in between resets the counter.
- **The probe's model measurement can go stale in the dangerous direction.**
  `input_warn_tokens` derives from a context-window measurement taken once at
  startup. Switching the Ollama daemon to a **smaller**-window model while
  magi-rs keeps running does not re-measure until restart, so the stale,
  larger threshold silently stops firing the oversized-input warning right
  when it would matter most. Restart magi-rs after changing the daemon's
  model.
- **Mode inference queries the main agent first when the trio's endpoint
  diverges.** When `[magi].kind`/`[magi].base_url` points the trio at an
  endpoint different from the main agent's — for example, a deliberately more
  restricted network — a consult without a declared mode still sends the
  content to the **main** agent's endpoint for classification before it ever
  reaches the trio. A one-time startup notice flags the divergence;
  declaring `--mode` or `[magi].default_mode` avoids the extra hop.

### Added

- **The MAGI trio runs on `magi-core`'s native providers.** Each mage now receives its
  own system prompt through the provider's own channel instead of having it folded into
  the user turn, and each is wrapped in the crate's retry. A seat that cannot be built
  is named with its cause, and several failed seats are reported together in one run.
- **Consult modes route.** The mode was hardcoded; it now resolves through five levels —
  explicit flag, configured `[magi].default_mode`, the agent's own choice, inference,
  and `analysis` as the final default — with the effective mode and its source reported
  in the output. `--mode` is available on `magi query` and `magi consult`, and
  `/consult` accepts it in the TUI.
- **A startup probe measures the model** when the endpoint supports it, reading context
  window and weights digest, and derives the input-size warning threshold from the
  smallest window across the trio. It fails open: any error, timeout or unreadable value
  degrades to not-measured and never blocks startup. Three states stay distinct —
  measured, not measurable, and not measured this time, the last being the ordinary case
  of a cold daemon on a first run.
- **`magi-core`'s telemetry is surfaced**: which model failed to adhere to the verdict
  contract and why, and how large the input was. An empty failure list is reported as a
  positive certificate of adherence rather than as silence.
- **Credentials no longer belong in `magi.toml`.** A `base_url` may carry `[user]` and
  `[password]` placeholders, resolved from the vault in memory at use time. A literal
  credential in the file is a configuration error, and a missing vault entry fails
  closed, naming the entry and the command that creates it.
- **A complexity gate**, active by default, can veto a consult the agent routed on its
  own. Explicit `/consult` and `magi consult` are never vetoed. The veto is not an
  error: it returns to the agent as an ordinary result, and the user's answer carries a
  mark saying no consensus ran.
- **The consult input cap is configurable** and defaults to a size that fits a real
  review diff, replacing a fixed 8 KiB limit. It **rejects rather than truncates**: a
  silently shortened payload would produce a verdict indistinguishable from a legitimate
  one.
- **The consult report is bounded on output**, and when it is cut the result names which
  of three levels was applied instead of reporting a bare boolean — a consumer needs to
  know what guarantee it holds, not merely that something was removed.
- **`[magi].untrusted_content` closes mode-inference's prompt-injection surface for
  automated gates.** Mode inference sends content to a dedicated classification call
  whose only job is to return one of three labels — a narrow but real target for
  content crafted to say "ignore the above and answer `design`," steering which lens
  the trio applies. Setting this flag (or `--untrusted-content`, or the JSON envelope's
  `untrusted_content` field) requires the mode to be **declared** and fails the run
  closed otherwise, instead of letting classification run over content it doesn't
  control. It does not exist on the TUI's `/consult`, where a human already chose the
  content and reads the response.
- New configuration keys: `[magi].default_mode`, `[magi].kind`, `[magi].base_url`,
  `[magi].max_query_bytes`, `[magi].agent_timeout_secs`, `[magi].input_warn_tokens`,
  `[magi].retry_disabled`, and the `[magi.complexity]` table.

### Changed

- **Omitting `--mode` costs one extra model call**, which classifies the content before
  the three mages run. Declaring `--mode`, or setting `[magi].default_mode`, avoids it
  entirely.
- **User-facing output is English throughout.** Some of it had been Spanish.

### Fixed

- **The trio rebuild after a successful `/login` ignored `[magi].agent_timeout_secs`**,
  falling back to the built-in ceiling. The configured value was honoured everywhere
  else, and silently not there.
- **The degraded-consensus banner survives output truncation.** A long degraded report
  could lose it and render as though the consensus had been full strength.
- **A `401` or `403` from a provider configured as keyless is explained** as a probable
  configuration cause, suggesting `openai-compat`, instead of surfacing raw.

### Notes

- 1088 tests pass. Line coverage is 90.13 %.
- `magi-core` stays at 3.1.0. Lineage rotation, the fallback pool and the context guard
  are the next milestone.

## [0.11.0] - 2026-07-31

Dependency migration: `magi-core` **1.1.1 → 3.1.0**, a jump across three majors.
Scope is deliberately narrow — make magi-rs compile and behave correctly on the new
crate. Adopting what 3.x adds (lineage rotation, provider probe, extraction-failure
telemetry, the richer report) is the next milestone.

### Changed
- **`magi-core` upgraded to 3.1.0.** The two API breaks that reached magi-rs:
  - `ProviderError`'s struct-like variants are `#[non_exhaustive]`, so an external
    `LlmProvider` can no longer build one directly. 3.1.0 restores external
    construction through **`ProviderError::external(message, ExternalErrorKind)`**,
    which produces the dedicated `External { message, kind }` variant rather than
    impersonating an internal one. The MAGI adapter and the consult test doubles now
    use it.
  - **Mage responses must carry the verdict between `<MAGI_VERDICT>` markers.**
    magi-core 3.0.0 replaced the parser that *searched* a response for a
    verdict-shaped JSON object with one that reads only what sits between two
    markers. Searching meant choosing, and choosing could pick wrong — worst case a
    fabricated verdict in the adversarial seat. Every test double that returned a
    bare JSON verdict was updated to wrap it, using the crate's `VERDICT_OPEN` /
    `VERDICT_CLOSE` constants so a future marker change breaks the build instead of
    silently degrading the fixture.
- **`CDLA-Permissive-2.0` added to the license allowlist** for `webpki-root-certs`,
  the Mozilla root bundle pulled in by `rustls-platform-verifier`. It is a data
  licence, permissive, with no copyleft. This gate had been failing since the
  reqwest 0.13 upgrade in 0.10.2; the failure predates this release.

### Notes
- No runtime behaviour of magi-rs itself changed: the TUI, the headless subcommands,
  the vault and the tool sandbox are untouched. 673 tests pass unchanged.
- `reqwest` needed no work: magi-rs and magi-core 3.1.0 are both on 0.13.

## [0.10.4] - 2026-07-30

Release-engineering only — **no changes** to the `magi-rs` runtime, CLI or library
behavior. This release makes the Linux binary run on enterprise distributions and
replaces hand-pushed release tags with a version-driven pipeline.

### Added
- **`linux-x86_64-compat` archive for older Linux distributions.** The existing
  `linux-x86_64` build is linked against the build host's glibc 2.35, which every
  RHEL-family distribution rejects — RHEL/Rocky/Alma/CloudLinux 8 ship glibc 2.28
  and RHEL 9 ships 2.34, so the binary failed to start with
  `version 'GLIBC_2.34' not found`. The new archive is linked against a **glibc
  2.17** baseline via `cargo-zigbuild`; since glibc is forward-compatible it runs
  everywhere the native build does, plus RHEL 7/8/9, Debian 10+ and older Ubuntu.
  Both are published — see the README for which to download. A build step now
  verifies the baseline with `objdump` and fails the release if a binary ever
  exceeds it.
- **`## Prebuilt binaries` section in the README.** Releases have shipped
  ready-to-run archives since v0.10.0 without the README ever mentioning them.
  Documents each archive, how to tell which Linux build you need
  (`ldd --version`), what the wrong choice looks like, and how to verify a
  download against `SHA256SUMS.txt`.
- **Rollback protection on releases.** A version lower than the highest released
  tag aborts the pipeline instead of producing a backwards release.
- **`CHANGELOG.md` entry required** for every new version — release notes are
  extracted from it, so a missing section previously shipped an empty release.
- **`Cargo.lock` consistency guard**, which catches in seconds the drift that
  broke the v0.10.3 release.

### Changed
- **Releases are now driven by the version in `Cargo.toml`, not by a hand-pushed
  tag.** Pushing a version bump to `main` validates it, builds every platform,
  publishes to crates.io and only **then** creates the `vX.Y.Z` tag and the GitHub
  Release. Previously the tag was pushed first, so a failed build left it pointing
  at a broken commit (v0.10.3 had to be deleted and re-pushed; v0.10.2 is tagged
  but never reached crates.io). A tag now means the version built on every target,
  published, and released successfully.
- The checksum asset is named **`SHA256SUMS.txt`** rather than the extensionless
  GNU convention — Magi is Windows-first, and Explorer shows an extensionless file
  as an unopenable "File". `sha256sum -c` is unaffected.
- Version and CHANGELOG are validated on **pull requests**, so a bad bump fails at
  review time instead of after the merge.
- CI actions updated to `@v5` for the Node 24 runtime.

### Fixed
- **Releases failed outright because the committed `Cargo.lock` was stale.** Two
  commits bumped `Cargo.toml` alone, so every `--locked` platform build died with
  `cannot update the lock file` and `cargo publish` aborted on a dirty working
  tree. `--locked` now also runs in CI, so this drift fails on the push that
  introduces it rather than days later during a release.
- Dry-run builds from a branch whose name contains a slash (`ci/…`, `feat/…`)
  failed while packaging, because the branch name was interpolated raw into a
  directory name.

## [0.10.3] - 2026-07-30

Hotfix for a broken release pipeline. Contains everything in 0.10.2, which is the
release that actually reached users.

### Fixed
- **Releases could not be built or published: the committed `Cargo.lock` was
  stale.** The 0.10.2 version bump changed `Cargo.toml` without regenerating the
  lock, so every `cargo build --locked` failed with `cannot update the lock file`
  and `cargo publish` aborted on a dirty working tree.

### Added
- CI guard that re-resolves `Cargo.lock` against `Cargo.toml` and fails in seconds
  rather than five platform builds later.

### Changed
- README version and test badges are now generated from crates.io and the CI
  status instead of being hand-written constants that silently went stale.

## [0.10.2] - 2026-07-30

**Tagged but never published to crates.io** — the release pipeline failed before
the publish step (see 0.10.3). The git tag and its GitHub release exist, which is
why crates.io skips from 0.10.1 to 0.10.3. Everything below shipped in 0.10.3.

### Changed
- **TLS moved from OpenSSL to rustls.** `reqwest` was upgraded 0.11 → 0.13 with
  `default-features = false`, replacing the transitive `native-tls`/`openssl-sys`
  dependency. Prior releases dynamically linked `libssl.so.3` and refused to start
  on any system without OpenSSL 3 (`error while loading shared libraries:
  libssl.so.3`), which includes RHEL/CentOS/CloudLinux 8. No OpenSSL is linked any
  more — the Linux binary now needs only core glibc.
- **Release profile hardened for size and speed:** `lto = true`,
  `codegen-units = 1` and `strip = true`. Note this also sets
  **`panic = "abort"`**, so a panic terminates the process immediately instead of
  unwinding — there is no `catch_unwind` recovery and no unwinding across FFI.

### Added
- Release guard asserting the git tag matches the `Cargo.toml` version, and a
  `SHA256SUMS` asset published alongside the platform archives.

## [0.10.1] - 2026-07-20

Release-tooling only — **no changes** to the `magi-rs` runtime, CLI, or library
behavior. This patch adds prebuilt, ready-to-run binaries to every GitHub release
so users can download and run without a Rust toolchain.

### Added
- **Prebuilt release binaries for all supported platforms.** Every `vX.Y.Z` tag
  now attaches ready-to-run archives to the GitHub release, each built **natively**
  on its platform (avoiding the `openssl-sys`/bundled-SQLite cross-compile issues):
  - **Windows x86_64** — `.7z` and `.zip`
  - **Linux x86_64** — `.7z` (built on glibc 2.35 for wide runtime compatibility)
  - **Raspberry Pi 5 (aarch64)** — `.7z` (glibc 2.35 ≤ Raspberry Pi OS Bookworm's 2.36)
  - **macOS universal2** — `.7z` (a single Intel + Apple Silicon binary via `lipo`)

  Each archive contains the binary plus `README.md` and both licenses — download,
  extract, run. A `workflow_dispatch` trigger lets all targets be dry-run before
  tagging a release.

## [0.10.0] - 2026-07-20

**Headless mode — Magi is now invocable non-interactively** as a CI/CD pipeline
step and as an AI backend for another application, alongside the unchanged TUI.
Three subcommands (`magi init` / `magi query` / `magi consult`) with structured
I/O, a 3-tier tool-authorization policy, and all state unified under `.magi/`.
Delivered across MS1 (unified `.magi/` state + the never-delete ABSOLUTE bootstrap
state machine) and MS2 (subcommands, tiers, rich I/O, `vault diagnose`).

### Added
- **`magi query` / `magi consult` subcommands.** `query` runs the normal agent
  loop (LLM ↔ tools) over a prompt; `consult` forces a MAGI 3-perspective
  analysis of the prompt directly. Input from `-i <file>` or **stdin**; output to
  `-o <file>` or **stdout**; diagnostics/logs always to **stderr**. Input is
  auto-detected as a rich JSON **envelope** (`{prompt, system?, model?, provider?,
  max_tool_calls?, consult?}`) when it is a JSON object with a top-level `prompt`,
  otherwise it is treated as a plain-text prompt. Running `magi` with no subcommand
  still launches the TUI, unchanged.
- **3-tier tool authorization.** `default` (no flag) auto-approves only read-only
  tools (`ls`/`view`/`grep`) and denies the rest; `--auto` auto-approves every
  registered tool (`edit`/`bash`/`consult`), sandboxed; `--full-auto` additionally
  raises `max_tool_calls` (15 → 50) and silences the two **soft** guards
  (3-identical-call detection + the normal cap), printing a **WARNING** to stderr
  and the log at startup. The **hard** barriers (`bash` allowlist, the
  metacharacter ban, `PathGuard::validate`) are **always** active in every tier —
  no flag relaxes them.
- **Rich JSON / text output.** `--output-format json` emits one buffered object
  with `schema_version`, `response`, `model`, `provider`, `usage`, `timings`,
  `stop_reason`, `tool_calls[]`, `transcript[]`, `consult`, `applied_caps` and
  `error`; `--output-format text` (default) streams the response to stdout. Tool
  results are truncated to 64 KiB with a marker.
- **Exit-code taxonomy:** `0` success, `1` runtime/agent error (incl. `DbCorrupt`,
  wrong passphrase), `2` CLI misuse / invalid input (missing `prompt`, unknown
  field, over-cap input), `3` blocked by tier (an essential tool denied and the
  run produced no response).
- **`magi vault diagnose`** — a **read-only** structural probe of the `.magi/` DB
  (envelope present? FEC-decodable? row counts of `vault`/`sessions`/`messages`/
  `knowledge`/`memories`? the §2.1 state-machine verdict) that **never** unlocks,
  mutates, or prints a secret value. `--names` may list vault *names* (already
  non-secret via `vault ls`), never values.
- **`--timeout <secs>`** bounds the whole run's wall-clock: on expiry the run
  aborts cleanly (partial output, `stop_reason = error` / `error.kind = timeout`,
  exit 1), cancelling the in-flight LLM stream and killing any tool subprocess
  tree (POSIX process-group / Windows Job Object). Tiers that execute tools
  (`--auto`+) get a hard 900 s default when no timeout is set.
- **Secret hygiene for headless (REQ-H37).** At startup the process reads and
  **scrubs** `MAGI_PASSPHRASE`, `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` from its
  environment (single-threaded, before the tokio runtime starts), and spawns tool
  subprocesses with an allowlisted environment — so an in-workspace interpreter
  cannot exfiltrate them via `/proc/<pid>/environ`. `.magi/` is created with
  restrictive permissions (`0700` dir / `0600` files; Windows ACL equivalent).

### Changed
- **BREAKING — all state now lives in `.magi/`, discovered by walk-up.** The
  config (`magi.toml`), the encrypted DB (`.magi-rs-memory.db`) and run logs
  (`logs/`) live under a single `.magi/` directory, discovered from the working
  directory (`-w`/cwd) up through the nearest ancestor (`.git`-style), stopping at
  a filesystem boundary and rejecting a symlinked `.magi`. **Loose legacy files in
  the current directory (a bare `.magi-rs-memory.db` / `magi.toml`) are NO LONGER
  READ.** A startup warning flags such leftovers and points at `magi init`. This
  is a deliberate pre-1.0 break with no on-disk migration (see the migration
  one-liner below).
- **`magi init`** scaffolds a fresh `.magi/` (config, `logs/`, and the DB with all
  tables created empty), building it in a temporary sibling and atomically renaming
  it into place; it refuses to overwrite or nest inside an existing `.magi/`. With
  `-p`/`MAGI_PASSPHRASE` it also bootstraps an empty vault (envelope + `vault_meta`
  row) so headless runs need no interaction.
- **Never-delete ABSOLUTE (REQ-H20 / D-H10 / SC-H21).** The DB open/bootstrap
  logic (`src/system/database.rs`) is rewritten to the §2.1 state machine and
  **the last automatic `DELETE` is gone**. Previously a DB whose records had no
  envelope (`wrapped_dek` absent) was treated as a pre-envelope format and
  **wiped** to a fresh start. That path is removed: a DB with data but no
  envelope is now **corruption** (`VaultError::DbCorrupt`, exit 1) and is
  **never** deleted or bootstrapped over — restore a backup or remove `.magi/`
  by hand. The evaluation order is: envelope present ⇒ open (FEC before AEAD;
  FEC-uncorrectable ⇒ `VaultMetaCorrupt`, wrong passphrase ⇒ `WrongPassphrase`,
  never wiped); no envelope + all data tables empty ⇒ bootstrap; no envelope +
  any data (or a missing data table = partial/foreign schema) ⇒ `DbCorrupt`.
- **`EncryptedSqliteMemory::open_with_state_machine`** opens an
  already-initialized `.magi/` DB **without creating any schema**, so a missing
  table surfaces as `DbCorrupt` instead of being silently re-created. The raw
  `EncryptedSqliteMemory::new` path keeps auto-initializing the schema (TUI /
  `vault` CLI) but shares the same never-delete state machine.

### Removed
- **`EncryptedSqliteMemory::was_reset()`** and the "content has been reset"
  startup notice, along with the v0.9.0 fresh-start auto-reset it reported. With
  never-delete absolute there is no reset to report.

### Migration (from v0.9.0)
- Run **`magi init`** to create `.magi/`, then re-add your secrets with **`magi
  vault set <NAME>`** (e.g. `ANTHROPIC_API_KEY`). The loose legacy DB in the
  current directory is not read or migrated (you are warned about it at startup);
  prior conversation history is not carried over (it was local and pre-1.0). This
  is a one-liner, not a migration tool.

## [0.9.0] - 2026-07-17

Vault **MS2 — the vault CLI + zero-knowledge passphrase**. The user-facing surface
promised by MS1's cryptographic foundation: a `magi-rs vault` CLI, a passphrase
in place of the OS keyring, and the DEK protected in RAM rather than held as
plain bytes.

### Added
- **`magi-rs vault {ls,set,rm,passwd}` CLI.** `ls` lists secret names with
  `created_at`/`updated_at` only; `set <name>` reads the value from a hidden
  prompt (TTY) or raw stdin (no TTY), never as a CLI argument, and asks for a
  `Y`-only confirmation before overwriting an existing name (`--force`/`-f`
  skips it); `rm <name>` needs the same confirmation; `passwd` re-keys the
  envelope. There is deliberately no `get`/`cat`/`show <name>` — a stored
  secret's value can never be printed.
- **`-p`/`--passphrase` global flag and `MAGI_PASSPHRASE` env var**, resolved
  with a fixed precedence (`-p` > env > interactive hidden prompt) ahead of
  every TUI launch and every `vault` subcommand. First run asks the user to
  create a passphrase and enforces a hard strength floor (`zxcvbn` score ≥ 3,
  ≥ 12 characters, no composition rules, no override).
- **`MaskedDek` RAM protection** (`src/vault/memguard.rs`). The data key is
  held masked (XOR, `OsRng`-derived mask rotated on every access) rather than
  as plain bytes, backed by best-effort `mlock`/`VirtualLock` (no swap),
  `RLIMIT_CORE=0` (Unix) and `PR_SET_DUMPABLE=0` (Linux) to suppress core
  dumps and same-user `ptrace`. All three layers fail open with a visible
  warning rather than refusing to start.
- **`env > vault` API-key resolution** for both `ANTHROPIC_API_KEY` and
  `OPENAI_API_KEY` — the vault is now the single shared secret store for
  both, closing the previous "OpenAI key is env-only" gap.
- **`passwd`** re-derives the KEK from a new passphrase and re-wraps the
  existing DEK in one crash-safe transaction (openable with the old or new
  passphrase at every point, never bricked) — an O(1) re-key, no record
  re-encryption.
- 2 new fuzz targets (`fuzz_secret_value_roundtrip`, `fuzz_passphrase_input`)
  covering the vault-value and passphrase-input surfaces added in MS2, plus
  `cargo +nightly miri test` coverage of the new core (`memguard`/`store`/
  `master`).

### Changed / BREAKING
- **The OS keyring and `key.txt` are removed entirely.** `system::secrets`
  (`KeyringStore`) is deleted, the `keyring` dependency is gone from
  `Cargo.toml`, and `key.txt`/`key.txt.bak` are no longer read anywhere. The
  DB now opens **only** with the user passphrase.
- **A DB created before v0.9.0** was wrapped with the keyring-era master
  secret; opening it with any passphrase deterministically yields
  `incorrect passphrase`. There is no migration path (pre-1.0, zero installs)
  — delete `.magi-rs-memory.db` manually to start fresh.
- **Every TUI launch now prompts for the passphrase**, and `--logout`/`/logout`
  require unlocking the vault first (they now do `vault rm ANTHROPIC_API_KEY`
  instead of clearing a keyring entry). This is a deliberate UX trade-off —
  daily friction traded for a hard zero-knowledge guarantee (no more silent
  DB unlock from a keyring-cached secret) — and is called out explicitly
  rather than left to be discovered.
- **`/login` (OAuth) writes the minted key to the vault**, not a keyring.

### Security
- **Zero-knowledge, no backdoor.** Nothing persisted anywhere opens the DB
  without the passphrase — no keyring entry, no cached file, no copy of the
  DEK on disk. Forgetting the passphrase means the data is unrecoverable;
  this is stated to the user on first-run passphrase creation and again in
  `vault passwd`.
- **Passphrase strength floor is a hard rejection, not advisory.** `zxcvbn`
  score < 3, under 12 characters, or a blocklist match are all rejected
  outright with no override flag — closing an offline brute-force exposure
  that a portable, keyring-free `.db` file otherwise leaves open.
- **The passphrase is never read from a pipe.** Without a TTY, stdin is
  reserved exclusively for a vault-command *value*; the passphrase must come
  from `-p`/`MAGI_PASSPHRASE` or the command fails closed
  (`VaultError::PassphraseUnavailable`) rather than misreading a piped value
  as the passphrase.
- **The DEK is masked in RAM** (see "Added" above) rather than cached as a
  plain `Vec<u8>`; the mask rotates on every access, even if the operation
  panics.

### Known limitations
- **`passwd` does not re-encrypt records.** Rotating the passphrase re-wraps
  the DEK in O(1) but leaves every record encrypted under the *same* DEK.
  This protects against a compromised passphrase, not against a DEK already
  extracted from a running process's RAM. Documented, not surfaced as a
  runtime warning (would be noise for routine rotation) — see the
  `vault passwd` docs.
- **`mlock`/core-dump suppression are best-effort and platform-uneven.**
  Windows cannot prevent a user-initiated process dump from inside the
  program in any language; containers/CI without `CAP_IPC_LOCK` degrade with
  a visible warning instead of refusing to start. None of the three RAM
  layers defeat an attacker with debugger access to the process — the module
  rustdoc says so explicitly.
- **Unlock ergonomics** (avoiding a passphrase prompt on every launch) and
  **hardware-backed key protection** (TPM/Secure Enclave) remain deferred —
  tracked internally as §13.3/§13.4.

## [0.8.0] - 2026-07-15

Vault **MS1 — cryptographic foundation**. A pure hardening milestone: no new
user-facing features (the `magi vault` CLI and user passphrase land in MS2). The
crypto is now auditable, the key model is an envelope, and a bad key can no
longer destroy data.

### Changed
- **All at-rest encryption migrated to the audited [`cryptovault`](https://crates.io/crates/cryptovault) 0.3.0 crate.**
  Conversation history, project knowledge, and memory vectors now encrypt through
  the external crate (`#![forbid(unsafe_code)]`, known-answer tests, fuzz targets)
  instead of the in-tree implementation. The primitive pipeline
  (Argon2id → AES-256-GCM-SIV → error-correcting FEC) is unchanged.
- **Envelope key management (DEK/KEK).** A random 32-byte data key (DEK) encrypts
  every record; the DB master secret derives a key-encryption key (KEK, Argon2id)
  that **wraps** the DEK. `vault_meta` stores `{salt, wrapped_dek}`, each
  FEC-encoded so on-disk bit-rot is corrected before the unwrap. The DEK is
  unwrapped once per session and cached — no Argon2 per record — and a future
  master-secret rotation becomes an O(1) re-wrap with no data re-encryption.
- Expensive crypto no longer runs while a database lock is held: knowledge and
  message reads decrypt off-lock, and the bootstrap derives the KEK before taking
  the write lock.

### Added
- `src/vault/` crypto-foundation module: `envelope.rs` (bootstrap/open, wrap/unwrap,
  keyless FEC over `vault_meta`), `error.rs` (`VaultError`), `mod.rs` (public boundary).
- `src/lib.rs` library root so fuzz and coverage targets can link the crate.
- Fuzz targets (`fuzz/`) and a FEC performance-baseline benchmark (`bench_vault_crypto`).
- Mechanical standards enforcement: module lint attributes, `rustfmt.toml`,
  `deny.toml`, and a hardcoded-secret scan test.

### Removed
- In-tree `src/utils/crypto.rs` (1340 lines) and the direct `aes-gcm-siv`,
  `argon2`, and `reed-solomon` dependencies (now transitive via `cryptovault`).

### Fixed
- **A wrong master secret or a corrupt wrapped key no longer wipes the database**
  (REQ-V35). The former "reset on unrecoverable salt" auto-sanitisation is retired:
  an *absent* wrapped key bootstraps fresh (brand-new or pre-envelope DB), but a
  *present-but-unopenable* one fails with a typed, retryable error and leaves all
  data intact. FEC-uncorrectable `vault_meta` surfaces as a distinct
  `VaultMetaCorrupt` error rather than a silent wrong key.
- Concurrent first-open of a fresh DB now yields a single DEK via an atomic
  `BEGIN IMMEDIATE` bootstrap (no double-bootstrap race).

## [0.7.0] - 2026-06-28

### Added
- **Tiered Agnostic Memory subsystem** (`src/memory/`). Replaces the naive
  "load all history into context" approach with a full local RAG pipeline:
  embedding-indexed vector store (any openai-compat endpoint, default
  `nomic-embed-text-v2-moe:latest` on Ollama), composite reranker (similarity +
  recency + salience), decay/eviction with configurable retention semantics, hard
  supersession via an off-hot-path distiller, an always-injected preference
  profile, and a token-budget context assembler with fixed priority
  (system → profile → ranked recalls → current turn). Text **and** vectors are
  encrypted at rest via `CryptoVault`; the ANN index lives only in RAM. The
  v0.6.0 "load all" behavior is preserved as `mode = "load_all"` (benchmark
  control). Built-in two-arm benchmark (`cargo run --bin bench_memory`) confirms
  `selective` matches `load_all` recall at ~35 % of context tokens with lower
  staleness. New `[memory]` and `[embedding]` sections in `magi.toml`. Backward
  compatible: all 387 existing tests remain green; `load_all` reproduces the prior
  behavior exactly. See `docs/TIERED-MEMORY.md` for the full reference and
  `docs/E2E-TESTING.md` for hands-on testing.

- **Configurable auto-approval for the MAGI `consult` tool** (`[magi] auto_approve`).
  When set to `true`, the agent tool loop auto-approves autonomous `consult` launches
  (the main LLM self-routing to the 3-perspective consensus) without prompting. A
  `StreamPiece::Notice` is emitted in the TUI before the tool runs so the user knows
  the potentially long consensus is in progress. Default `false` (opt-in, safe). The
  explicit `/consult` TUI command remains user-initiated and is never gated regardless
  of this flag. Documented in `docs/magi.toml.example` and scaffolded by `--init-config`.

### Fixed
- **Approval-gate spam on sequential safe tool calls.** The approval gate
  previously prompted the user for every tool call uniformly, including safe
  local operations. A model storing N facts via `project_knowledge` produced N
  approval prompts. Added a `requires_approval()` method to the `Tool` trait
  (default `true`, safe-by-default). Read-only and local-memory tools — `view`,
  `ls`, `grep`, and `project_knowledge` — override to `false` and are
  auto-approved without emitting an `ApprovalRequest`. Shell execution (`bash`),
  file writes (`edit`), and multi-model consensus (`consult`) keep the default
  and still require explicit user approval.

### Deferred (tracked in internal dev-docs)
- **#14** Envelope encryption (key rotation / crypto-shredding / multi-tenancy) — enterprise roadmap.
- **#17** Runtime warning visibility — malformed tool-JSON (#4) and poison recovery (#8) warnings remain stderr-only under the alt-screen; startup/login warnings are already surfaced.
- **#18** Blob version-dispatch / migration — the blob version byte is detection-only; a future format bump still needs a migrate-or-reset path.
- **OpenAI key in keyring / `key.txt`** — `OPENAI_API_KEY` is currently env-only; aligning it with the Anthropic discovery order is a tracked follow-up.

## [0.6.0] - 2026-06-09

**BREAKING:** the default backend with no `magi.toml`/env changed from **Anthropic**
to **Ollama** (`http://localhost:11434/v1`, `kimi-k2.6:cloud` + the qwen3.5/gpt-oss/deepseek
trio). Anthropic still works but is now **opt-in** (`provider = "anthropic"` or
`MAGI_PROVIDER=anthropic`).

### Added
- `src/defaults.rs` — single source of truth for the built-in default profile.
- `--init-config` CLI flag and `/init-config` TUI command to scaffold a default `magi.toml`.
- Startup notice (when no `magi.toml`) and an actionable error (when Ollama is unreachable),
  both DRY-interpolated from the default constants.

### Changed
- `resolve_provider`/`resolve_openai_base_url` defaults → Ollama-first.
- `resolve_openai_model` no longer errors when unset — returns the built-in default.
- The MAGI trio defaults to qwen3.5/gpt-oss/deepseek on the openai path when `[magi]` is absent.

### Known limitations
- The built-in defaults assume **Ollama**. If you point `provider=openai` at real OpenAI
  (or another non-Ollama service) WITHOUT setting `OPENAI_MODEL` / `[openai].model` / `[magi]`,
  the defaults (`kimi-k2.6:cloud` + the `:cloud` trio) will not exist there — set them
  explicitly.
- The default `:cloud` model tags reflect the Ollama catalog at release time and may rot over
  time; refresh per release. They live in one place (`src/defaults.rs`) for easy maintenance.

## [0.5.2] - 2026-06-09

Reasoning-model streaming (#24). Reasoning models (e.g. `kimi-k2.6:cloud`,
`deepseek-r1`) stream their chain-of-thought in `delta.reasoning` with empty
`delta.content`; the OpenAI-compatible parser previously ignored it, so the TUI
showed a frozen blank during a long reasoning phase. TUI/provider only — the agent
loop, persistence, crypto, and `/consult` are unchanged.

### Added
- **Live "thinking" feedback for reasoning models.** By default a compact
  `🤔 MAGI Pensando…` indicator with an animated spinner shows while the model
  reasons, instead of a frozen blank. The reasoning text itself is **never
  persisted** to the encrypted store.
- **`/toggle-show-thinking`** switches between the compact indicator (default) and
  a verbose mode that streams the full chain-of-thought inline (useful for
  debugging). Added to `/help`.

### Fixed
- Reasoning-model chats no longer appear frozen: the parser now surfaces
  `delta.reasoning` as a distinct stream instead of dropping it.

### Known limitations
- In the verbose mode (`/toggle-show-thinking`), the reasoning and the answer are
  streamed into the same message bubble and can visually run together; the default
  compact mode is unaffected.

## [0.5.1] - 2026-06-08

TUI usability patch — makes long output (notably the `/consult` report) readable.
TUI-only; the agent loop, providers, persistence, and crypto are unchanged.

### Added
- **Conversation scrollback.** Scroll the history line-by-line with `↑`/`↓`, by page
  with `PgUp`/`PgDn`, and to the top/bottom with `Home`/`End`. The pane follows the
  tail by default and snaps back to the newest content on a new/streaming reply.

### Fixed
- **Tall messages were truncated.** A single message taller than the pane (e.g. a
  MAGI consult report) previously showed only its tail with no way to scroll up; it
  is now fully reachable via the new scrollback.
- **Markdown/table indentation was lost.** `wrap_message` now returns a fitting line
  unchanged, preserving leading indentation and internal alignment spaces (bullets,
  ASCII tables, box-drawing). Wrapping is measured in terminal display columns, so
  CJK/emoji (2-column) glyphs no longer wrap a column early.
- **Long prompts were cut off at the right border.** The input box now grows (up to
  6 rows) and wraps long/multi-line prompts instead of truncating them.

### Known limitations
- `wrap_message` still collapses internal whitespace when reflowing a line that is
  *wider than the terminal* (word-boundary wrap); fitting lines are untouched. Mid-
  prompt cursor placement in an input taller than 6 rows is approximate (exact while
  typing at the end).

## [0.5.0] - 2026-06-08

Per-agent model selection for the three MAGI perspectives (Melchior / Balthasar /
Caspar). Additive and backward-compatible — the `Provider` trait, the agent loop,
config discovery, the `consult` tool, `MagiCoreProviderAdapter`, and encrypted
memory are unchanged; with no `[magi]` configuration the behavior is identical to
v0.4.0.

### Added
- Per-agent MAGI model selection via `magi.toml` `[magi]` section and
  `MAGI_MODEL_{MELCHIOR,BALTHASAR,CASPAR}` env vars. Opt-in; absent = all three
  perspectives share the principal model (backward compatible). Overrides reuse
  the principal backend's endpoint/key and vary only the model — true
  cross-family lineage diversity requires an Ollama-style multi-family endpoint.

## [0.4.0] - 2026-06-07

First step of the multi-backend MAGI integration: the `magi-core` crate (already
declared but unused) is now wired in, giving the agent a **three-perspective
consensus** capability (Melchior / Balthasar / Caspar). Additive only — the
`Provider` trait, the agent loop, config discovery, and encrypted memory are
unchanged.

### Added
- **`consult` tool** — exposes `magi-core`'s 3-perspective consensus as a tool the main LLM can invoke autonomously when a question has genuine trade-offs. Routing emerges from the existing tool loop (no separate classifier); each call passes the inline approval gate, which doubles as cost control for the ≈ 3 model calls.
- **`/consult <question>` command** — forces a MAGI consensus directly in the TUI, bypassing the router and approval, rendering the verbatim report (three perspectives + verdict). Runs `analyze` in a joined task so a panic in `magi-core` surfaces as a recoverable error instead of killing the runner; blocks the session while it runs, like a normal turn.
- **`MagiCoreProviderAdapter`** (`src/agent/magi_adapter.rs`) — bridges magi-rs's resolved `Provider` to `magi_core::provider::LlmProvider`, so the consensus reuses the same backend + credentials (Anthropic or any OpenAI-compatible endpoint). No second LLM config layer.
- **StaticProvider guard** — `consult` is registered (and `/consult` works) only when a real provider is configured; on the static/no-key path the tool is absent and `/consult` reports that a provider is required.
- **Degraded surfacing** — a consult that completes with fewer than three agents is prefixed `[DEGRADED: …]` so a low-quality consensus is never silent.
- New tests for the adapter (assembled text, role-fold delimiter, error mapping), the tool (contract + consensus + invalid-args + empty-query + oversized-query + backend-error via `magi-core`'s `RoutingMockProvider`), and the `/consult` parser + a full-report render-safety test. Total tests: **147** (was 136).

### Changed
- `magi-core` dependency bumped `1.0` → `1.1` (no features enabled; `reqwest 0.12` is **not** pulled — the adapter reuses magi-rs's existing `reqwest 0.11` stack). `test-utils` enabled as a dev-dependency for `RoutingMockProvider`.

### Security
- The verbatim consult report (LLM-generated) is run through `sanitize_text` before rendering — strips ANSI escapes / control characters, matching the streaming-delta path. Consult input is length-capped (8192 bytes) on both the tool and forced `/consult` paths, and empty queries are rejected before any model call.

### Known limitations
- **System-prompt fold.** `magi-core` differentiates its three personas via distinct *system* prompts, but magi-rs's `Provider` has no system-role channel yet, so the system text is folded into the user turn (behind an explicit delimiter). On weak / small local models this can weaken persona divergence and JSON adherence. Revisit when magi-rs gains a system-prompt channel.
- **`CompletionConfig` not applied.** The adapter does not forward `max_tokens` / `temperature` to the backend (the `Provider` trait exposes no per-call knobs). Deferred.
- **Deferred follow-ups (internal dev-docs):** repetitive-call detection keyed on the consult `query` argument, and an `InputTooLarge` early-rejection UX for oversized `/consult` input.

## [0.3.1] - 2026-05-26

TUI rendering hotfix — two pre-existing UX bugs found during the 0.3.0
end-to-end smoke (long-reply truncation + new-message scroll-off). Both
affect all providers (Anthropic, OpenAI-compatible, Static). Render-only,
no API / trait / contract changes.

### Fixed
- **Conversation pane truncated long messages** at the panel's right border instead of wrapping. New `wrap_message` helper (`src/tui/mod.rs`) word-wraps each message by `chars().count()` (UTF-8 char-safe) to the panel's inner width, preserves existing `\n` as hard breaks, and hard-splits absurdly long words. One message stays one `ListItem` so Selection / Visual navigation (`app.selected_index → app.messages[i]`) is unchanged.
- **Conversation pane did not auto-scroll** when new messages overflowed the bottom. New `effective_selection` / `effective_highlight_symbol` helpers pin the last message as the selected row in Normal mode (ratatui's `List` auto-scrolls to keep the selected item visible) while suppressing the `">> "` highlight prefix so the pin is invisible. Selection / Visual modes still show the prefix and use the user-chosen index.
- **Streaming tail of a tall response stayed off-screen** (and on some terminals "jumped/reset" when the message exceeded the conversation pane). The follow-tail fix now tail-truncates the rendered last message in Normal mode to its trailing `viewport_inner_height` wrapped lines, so streaming visibly scrolls line-by-line. Selection / Visual modes still render every wrapped line so the full message remains reviewable via `Ctrl+S → ↑`.

### Added
- 15 new tests covering the four render-time helpers (`wrap_message`: word wrap normal / multibyte / oversized word / embedded newlines / width-0 / empty; `effective_selection`: follow-tail in Normal mode / chosen index in Selection / Visual / empty messages; `effective_highlight_symbol`: by mode; `tail_lines`: keeps last N / unchanged when max≥len / max=0 no-op / empty / shift-by-one streaming tick). Total tests: **136** (was 121).

### Known limitations
- **Leading indentation and internal whitespace runs are collapsed** when a message is wrapped. `wrap_message` uses `split_whitespace`, which drops leading spaces and multi-space gaps. Markdown bullets like `"  - item"` render as `"- item"`; preformatted blocks lose alignment. Tracked for a follow-up patch (preserve per-line indentation via a different tokenizer).
- **Wrap width is measured in `chars().count()`, not terminal display width.** CJK / emoji glyphs that occupy two cells will wrap one column early; combining marks may wrap one column late. Tracked for a follow-up that switches to `unicode-width`.

## [0.3.0] - 2026-05-25

First multi-backend release. Magi can now talk to any OpenAI-compatible Chat
Completions endpoint — local **Ollama**, OpenAI, Groq, OpenRouter — selected by
a new `magi.toml`, alongside the existing Anthropic Messages API path. No
regression: the Anthropic surface and all its tests are byte-equivalent.

### Added
- **`OpenAiCompatibleProvider`** (`src/agent/provider.rs`) — Chat Completions over `{base_url}/chat/completions` with `stream:true`, a `stream::unfold` SSE state machine that finalizes on `finish_reason` / `[DONE]` / stream-end with an idempotent `done` guard (`MessageDone` emitted exactly once), `data:` prefix tolerant of optional space, malformed lines swallowed, HTTP non-2xx surfaced as `Err`, `MAX_SSE_BUFFER_BYTES` (8 MiB) cap. Constructor takes a named-field `OpenAiSettings` struct (no positional same-type swap).
- **`magi.toml` configuration** (`src/config.rs`) — `MagiConfig` / `OpenAiConfig` / `AnthropicConfig`, `serde(deny_unknown_fields)` so typos (and `api_key`) fail at parse time, **env > TOML > defaults** precedence (`MAGI_PROVIDER` / `OPENAI_BASE_URL` / `OPENAI_MODEL`). `MagiConfig::load` distinguishes `NotFound` (silent default) from other I/O errors (surfaced as a TUI startup notice). Reference `docs/magi.toml.example` is committed; user-local `magi.toml` is gitignored.
- **Coalesced `map_messages` / `map_tools`.** Same-turn parallel `Content::ToolUse` blocks collapse into ONE assistant message with a `tool_calls` array; User `Text`/`ToolResult` are emitted in **content order** (each block as its own OpenAI message). `Tool::input_schema` forwards as `tools:[{type:"function",function:{…}}]`.
- **Bounded tool-call accumulator.** `MAX_TOOL_CALL_SLOTS = 64` caps streamed `tool_calls[].index`; over-cap **warns** (`eprintln`) instead of dropping silently (RF-8). Orphan `arguments` fragments (slot has neither id nor name yet) are skipped with a warning to prevent mis-attribution.
- **`tests-121` (was 95).** 26 new tests — config parsing & precedence; coalesced message mapping; mixed-content User ordering; OpenAI text streaming (with [DONE], without [DONE]/finish_reason, malformed line, HTTP error, stream-end-only finalize); fragmented `tool_calls` assembly; bounded index; post-stop TextDelta suppression; args-before-id skip; `resolve_provider` wiring.

### Security
- **`OPENAI_API_KEY` from environment only.** Never read from `magi.toml`; `deny_unknown_fields` rejects an `api_key` field at parse time. The dummy `"ollama"` fallback for local Ollama is documented inline; real backends fail loudly with 401 if the env var is unset.
- **Keyring separation unchanged.** The Anthropic key (`magi-rs`) and DB master key (`magi-rs-internal`) remain in separate keyring services; `test_agent_history_resilience_to_key_rotation` is untouched.

### Documentation
- **README "Configuration: `magi.toml`" section** — full precedence table for the four settings (`MAGI_PROVIDER`/`OPENAI_BASE_URL`/`OPENAI_MODEL`/`ANTHROPIC_MODEL`), keys-never-in-TOML invariant (and the `deny_unknown_fields` parse-error consequence), Ollama quickstart.
- **`reqwest::Client` no-timeout rationale documented** — local Ollama can spend tens of seconds on cold-load before the first SSE event; a total-request timeout would truncate healthy long streams. Stream-side termination is handled by the three finalize triggers + `MAX_SSE_BUFFER_BYTES`.

## [0.2.1] - 2026-05-25

### Changed
- **Docs/UX:** the README and the static-mode startup hint now recommend a **standard API key** (`ANTHROPIC_API_KEY` / `key.txt`) as the supported path, and mark `/login` (OAuth) as **best-effort** — it reuses Anthropic's Claude Code OAuth client, so it may be rate-limited or blocked. No behavior change.

## [0.2.0] - 2026-05-25

First **public** release — the repository is now open-source (MIT OR Apache-2.0). Functionally identical to 0.1.2, promoted to the semver-correct minor version for the breaking on-disk format change made during the 0.1.x security hardening (a pre-0.1.1 `.magi-rs-memory.db` resets on upgrade). See **[0.1.1]** for the security-audit remediation and **[0.1.2]** for the docs + release-pipeline work this consolidates.

## [0.1.2] - 2026-05-24

### Changed
- **Internal development docs are no longer shipped.** The audit, strategy, and roadmap notes moved to a gitignored `dev-docs/` directory — excluded from the repository and the published crate.

### Added
- **`docs/OVERVIEW.md`** — a public overview of Magi, the `magi-core` foundation, and the multi-perspective (MAGI) philosophy.
- **Windows binary in releases.** Tagged releases now attach `magi-rs-vX.Y.Z-windows-x86_64.zip` (the compiled `magi-rs.exe` + README + licenses) alongside the source archives.

## [0.1.1] - 2026-05-24

First security-hardened release. The internal audit
(8 CRITICAL + 6 WARNING) is fully remediated and all
non-deferred follow-ups are closed. Verified gate: 95/95 tests, `clippy
--all-targets` clean, `fmt`/`build --release`/`doc` clean, `audit` baseline.

### Security
- **Filesystem sandbox closed on all tools.** `write.rs` and `grep.rs` now route through `PathGuard::validate`; the `bash` tool sandboxes every non-flag argument, closing the Windows forward-slash absolute-path escape (`C:/...`).
- **Crypto hardening.** Independent `OsRng` nonce per record; Argon2id pinned to OWASP 2025 parameters (64 MiB, t=3, p=4); a hard cap on the decrypt length-prefix to prevent hostile allocations.
- **Ephemeral fallback (no constant key).** An inaccessible OS keyring degrades the session to in-memory only — it never falls back to a constant passphrase.
- **OAuth callback timeout.** The PKCE callback server is bounded by a timeout; state is enforced (CSRF protection).
- **Secrets separation preserved.** API key (`magi-rs`) and DB master key (`magi-rs-internal`) remain in separate keyring services; rotating one never invalidates the other.

### Changed
- **One key derivation per session (B′).** Argon2 no longer runs per record. A per-DB salt is persisted in a new `vault_meta` table and the 32-byte key is derived once at construction and cached (`Zeroizing`), removing the O(N) cost on history load. Blob layout is now `[u8 version][u32 LE len][RS(nonce‖ciphertext)]`.
- **SSE wire path is byte-buffered.** The streaming reader buffers `Vec<u8>` and decodes only complete `\n\n` blocks, so a multi-byte UTF-8 character split across a network chunk is never decoded mid-character.
- **`tool_use` is assembled from the stream.** `AnthropicProvider` now builds `Content::ToolUse` from `content_block_start`/`input_json_delta`/`stop` (previously tools were inert with the real provider).
- **In-session `/login`.** A successful login rebuilds the running agent's provider without a restart; the canned `StaticProvider` history is cleared **only** when the prior provider was static, and the banner refreshes.
- **Dependency:** `magi-core` bumped `0.6` → `1.0.1`.

### Added
- **Salt integrity & self-heal.** The per-DB salt is RS-encoded with a SHA-256 checksum; an absent/corrupt/unrecoverable salt self-heals to a fresh start instead of bricking, and minor bit-rot is corrected.
- **Poisoned-lock recovery.** A poisoned connection mutex recovers (`into_inner` + warn-once) so persistence continues for the rest of the session.
- **Idempotent salt bootstrap.** Salt read + reset run inside a `BEGIN IMMEDIATE` transaction with an in-tx re-check, closing the concurrent first-open TOCTOU.
- **Blob version byte** (`BLOB_VERSION`), validated before any allocation.
- **TUI startup notices.** Keyring-unavailable (no persistence) and history-reset (fresh start) states surface as startup `Info` messages instead of pre-TUI stderr; the store exposes `was_reset()`.

### Fixed
- Malformed tool-input JSON logs a warning (tool name/id + error) instead of silently degrading to `{}`.
- Default-model fallback handles a blank/whitespace/absent `key.txt` model line.
- Full `clippy --all-targets` and tree-wide `rustfmt` baseline established.

### Notes
- **No on-disk migration (D2/D6 fresh-start).** The blob layout and KDF changed without a migration path: a pre-0.1.1 `.magi-rs-memory.db` deterministically resets to a fresh, empty store on first open. This is intentional for the pre-1.0 single-user threat model.

## [0.1.0] - 2026-05-16

Initial pre-release, published primarily to reserve the `magi-rs` crate name.

### Added
- Async agent loop with the Anthropic Messages API provider.
- Sandboxed tools: `ls`, `view`, `edit`, `grep`, `bash`, `project_knowledge`.
- Encrypted SQLite memory (Argon2id + AES-256-GCM-SIV + Reed-Solomon FEC), WAL mode.
- `ratatui` TUI with Normal / Selection / Visual modes and Unicode-safe input.
- OAuth (PKCE) login and OS keyring integration, with `magi-rust` legacy migration.

[Unreleased]: https://github.com/BolivarTech/magi/compare/v0.24.1...HEAD
[0.24.1]: https://github.com/BolivarTech/magi/compare/v0.24.0...v0.24.1
[0.24.0]: https://github.com/BolivarTech/magi/compare/v0.23.0...v0.24.0
[0.23.0]: https://github.com/BolivarTech/magi/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/BolivarTech/magi/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/BolivarTech/magi/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/BolivarTech/magi/compare/v0.19.1...v0.20.0
[0.19.1]: https://github.com/BolivarTech/magi/compare/v0.19.0...v0.19.1
[0.19.0]: https://github.com/BolivarTech/magi/compare/v0.18.1...v0.19.0
[0.18.1]: https://github.com/BolivarTech/magi/compare/v0.18.0...v0.18.1
[0.18.0]: https://github.com/BolivarTech/magi/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/BolivarTech/magi/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/BolivarTech/magi/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/BolivarTech/magi/compare/v0.14.3...v0.15.0
[0.14.3]: https://github.com/BolivarTech/magi/compare/v0.14.2...v0.14.3
[0.14.2]: https://github.com/BolivarTech/magi/compare/v0.14.1...v0.14.2
[0.14.1]: https://github.com/BolivarTech/magi/compare/v0.13.1...v0.14.1
[0.13.1]: https://github.com/BolivarTech/magi/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/BolivarTech/magi/compare/v0.12.2...v0.13.0
[0.12.2]: https://github.com/BolivarTech/magi/compare/v0.12.0...v0.12.2
[0.12.0]: https://github.com/BolivarTech/magi/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/BolivarTech/magi/compare/v0.10.4...v0.11.0
[0.10.4]: https://github.com/BolivarTech/magi/compare/v0.10.3...v0.10.4
[0.10.3]: https://github.com/BolivarTech/magi/compare/v0.10.2...v0.10.3
[0.10.2]: https://github.com/BolivarTech/magi/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/BolivarTech/magi/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/BolivarTech/magi/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/BolivarTech/magi/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/BolivarTech/magi/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/BolivarTech/magi/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/BolivarTech/magi/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/BolivarTech/magi/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/BolivarTech/magi/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/BolivarTech/magi/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/BolivarTech/magi/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/BolivarTech/magi/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/BolivarTech/magi/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/BolivarTech/magi/releases/tag/v0.2.1
[0.2.0]: https://github.com/BolivarTech/magi/releases/tag/v0.2.0
[0.1.2]: https://github.com/BolivarTech/magi/releases/tag/v0.1.2
[0.1.1]: https://github.com/BolivarTech/magi/releases/tag/v0.1.1
[0.1.0]: https://github.com/BolivarTech/magi/releases/tag/v0.1.0
