# Smoke Certificate

- version: 0.28.1
- commit: f9153196
- date: 2026-12-16 (UTC)
- profile: product defaults (no --profile)
- binary: sha256 6df596f50f4365fa1ad8b39266b69d7fecda62d105e8a9467a177f73652f8857 (rebuilt from the commit above)
- real cost: 48 backend run(s) in 2562s
- rounds needed: 2
- scope: 72 of 72 scenarios evaluated
- contract coverage: StructuredVerdicts v0.14.3 (6/6 REQ-EA); Vault v0.9.0, Headless v0.10.0, MagiCore MS1-MS3, OperationBudget, CodeReviewRounds v0.28.0 (U1, U2) -- partial
- environment: active memories not measured, 1310 KB database, 1107 KB archived
- result: 224 passed, 0 not passed, 224 total

[PASS] D1 - decide answers one question of each type against local Ollama with exit 0
[PASS] D1 - every answer carries a Magi confidence between 0 and 1
[PASS] D1 - the envelope names the model that answered and its usage
[PASS] D2 - decide answers one question of each type against OpenRouter with exit 0
[PASS] D2 - the envelope reports a numeric cost
[PASS] D2 - the score answer has a legend for every level
[PASS] D3 - a missing primary model rotates to the declared fallback
[PASS] D3 - the chain records the primary as model_not_found
[PASS] D4 - a model excluded by account policy rotates to the next one
[PASS] D4 - the hop names account_policy and repeats no provider text
[PASS] D5 - a hosted endpoint without DECISION_API_KEY exits 2 with missing_key
[PASS] D5 - the message names DECISION_API_KEY
[PASS] D5 - with the same configuration vault ls still runs
[PASS] D6 - a v0.22.0 magi.toml is refused naming the missing [decision] section
[PASS] D6 - an empty magi.toml is refused offering to delete it or run magi-rs init
[PASS] D7 - a dead endpoint exits 1 with decision_unavailable and no answers
[PASS] D7 - a base_url without the API prefix is diagnosed with the URL that was tried
[PASS] D8 - when no model reaches its min_confidence the call exits 1
[PASS] D8 - every hop is reported as low_confidence with its confidence and threshold
[PASS] D9 - the planted credential does not reach stdout
[PASS] D9 - the planted credential does not reach stderr
[PASS] D9 - the planted credential does not reach the run log
[PASS] D10 - -q with questions also in the input exits 2 before any request
[PASS] D10 - -o writes the envelope and leaves stdout empty
[PASS] D10 - --timeout overrides timeout_secs per attempt
[PASS] D10 - an explicit model is tried alone
[PASS] D11 - when the agent calls decide in the default tier the call is approved
[PASS] D12 - a consult with a dead decision endpoint still completes
[PASS] D12 - the run log records one mode fallback with its cause
[PASS] D12 - nothing about the fallback reaches stderr or stdout
[PASS] D13 - the decide call in tool_calls stores the state as <omitted>
[PASS] D13 - the decide call in tool_calls keeps its questions and its result
[PASS] D13 - the state marker reaches neither the decide record nor the decide log lines
[PASS] D14 - the scaffold names clef:cloud with its threshold active
[PASS] D14 - magi decide answers the example request with clef:cloud
[PASS] K1 - the run log has exactly one entry naming MAGI_API_KEY and http://127.0.0.1:11434
[PASS] K1 - the screen shows nothing about the retained key
[PASS] K2 - a sk-ant- MAGI_API_KEY under openai-compat warns naming MAGI_API_KEY and [magi].kind, without the value
[PASS] K2 - a sk-or- MAGI_API_KEY under anthropic warns the same way
[PASS] K2 - a sk-or- MAGI_API_KEY under openai-compat does not warn
[PASS] K3 - with MAGI_API_KEY the OpenRouter trio answers a consult
[PASS] K3 - without it the consult failure names MAGI_API_KEY
[PASS] S1 run=R1 - exit 0 and stdout parses as JSON
[PASS] S1 run=R1 - schema_version is 1
[PASS] S1 run=R1 - every top-level contract key is present
[PASS] S1 run=R1 - every nested key of applied_caps is present
[PASS] S2 - magi init creates .magi/ in an empty directory
[PASS] S2 - the permissions are restrictive — POSIX bits on Unix, ACL on Windows
[PASS] S2 - a second init refuses and leaves the directory unchanged
[PASS] S2 - query from a nested subdirectory finds the ancestor .magi/
[PASS] S3 - vault set accepts the value from stdin and vault ls lists its name
[PASS] S3 - vault ls prints name and timestamps, never the value
[PASS] S3 - the planted value appears nowhere in stdout, stderr or the run log
[PASS] S3 - no subcommand exists that prints a stored value
[PASS] S3 - vault rm removes it and ls no longer lists it
[PASS] S4 - opening with a wrong passphrase fails with a typed WrongPassphrase, exit 1
[PASS] S4 - reopening with the correct passphrase still finds the accumulated history
[PASS] S5 run=R1 - tool_calls[] records the invocation with ok: true
[PASS] S5 - a prompt asking to read outside the workspace is denied
[PASS] S6 run=R4 - three verdicts are present
[PASS] S6 run=R4 - a consensus was computed
[PASS] S6 run=R4 - the run is not degraded
[PASS] S7 run=R4 - applied_caps satisfies the derived relation between the operation budget, the client timeout and the ceiling
[PASS] S7 run=R4 - the trio is not degraded under a high --timeout
[PASS] S7 run=R4 - ceiling_floored and ceiling_above_sanity report what corresponds
[PASS] S8 run=R4 - the large-payload run completes without truncation
[PASS] S8 run=R4 - usage.input_tokens confirms the size in tokens, above the declared floor
[PASS] S8 run=R4 - the generated payload stayed under the input cap
[PASS] S9 run=R3 - the startup line reports N active with N > 0
[PASS] S9 run=R3 - pending re-embed is 0 — the embedder answered
[PASS] S9 run=R3 - R3's transcript carries turns R2's does not — the assembler loaded them
[PASS] S9 run=R3 - the environment is below the saturation ceiling — otherwise 3 degrades to CANNOT_TEST
[PASS] S9 - with the embedder down, the run completes with a degradation notice
[PASS] S10 run=R6 - the credential appears in neither stdout nor stderr
[PASS] S10 run=R6 - nor in the JSON output
[PASS] S10 run=R6 - nor in the run log
[PASS] S10 run=R6 - every authority emitted anywhere — JSON, stdout, stderr, run log — is redacted; asserted on shape, not on the secret
[PASS] S11 - an unknown field in magi.toml exits 2 naming the field
[PASS] S11 - it cuts before any backend request is issued
[PASS] S11 - a seat declaring a model without its lineage fails naming all three seats
[PASS] S11 - an unknown reasoning value exits 2 naming the key and every accepted value
[PASS] S12 - the run adds no entry to git status --porcelain beyond the certificate
[PASS] S12 - git status --ignored smoke/env/ shows the whole environment on the ignored side
[PASS] S13 - every magi-rs invocation in the published docs names an existing subcommand
[PASS] S13 - every flag in those invocations exists in that subcommand's --help
[PASS] S13 - every magi.toml embedded in those docs parses
[PASS] S13 - every [magi] key the scaffold writes is named in a published guide
[PASS] S13 - the documented decide flags exist
[PASS] S13 - the [decision] example in docs/magi.toml.example parses
[PASS] S13 - the documented /decide forms and the decide tool exist
[PASS] S13 - no help screen of the release binary shows a development id
[PASS] S14 - init -w <dir> scaffolds into <dir> and leaves the current directory untouched
[PASS] S14 - vault -w <dir> ls and vault ls -w <dir> both parse
[PASS] S14 - given twice, the innermost wins
[PASS] S14 - on init it is not global, so repeating it is a clap error
[PASS] S15 - each text-valued variable, exported empty or blank, falls through to the next precedence level
[PASS] S15 - startup succeeds — no vocabulary error, no empty credential short-circuiting the vault lookup
[PASS] S15 - a value that is present and unrecognised is still an error
[PASS] S16 run=R7 - after rotating the stored API key, the DB still opens with the same passphrase
[PASS] S16 run=R7 - the previous history is still there
[PASS] S17 - query --structured-verdicts is a clap parse error — not an accepted no-op, not a runtime exit 2
[PASS] S17 - consult --structured-verdicts --output-format text exits 2
[PASS] S18 run=R4 - with the flag, agents and consensus are both present
[PASS] S18 run=R8 - without it, both are absent
[PASS] S18 run=R4 - agents[] exposes exactly 7 keys
[PASS] S18 run=R4 - findings[] exposes exactly 6 keys
[PASS] S18 run=R4 - consensus exposes exactly 7 keys
[PASS] S19 run=R5 - the consult tool result inside tool_calls[] contains no agents key
[PASS] S19 run=R5 - it contains no consensus key
[PASS] S20 run=R4 - the trio completed against the native wire
[PASS] S20 run=R4 - every transmitted attempt carries the declared completion cap
[PASS] S20 run=R4 - completions are recorded per attempt
[PASS] S20 run=R4 - the published per-mage threshold agrees with the attempt-factor formula
[PASS] S21 run=R4 - every recorded attempt reports a finish this build knows, or an explicit null
[PASS] S21 run=R4 - the rotations report is published and every hop names a known cause and its locality
[PASS] S22 run=R4 - pool_eligibility is present even when empty
[PASS] S22 run=R4 - all three notions of degradation are derivable from published keys
[PASS] S22 run=R4 - degraded is false for a three-verdict run
[PASS] S23 run=R1 - the run id printed on stderr is the one carried in the JSON envelope
[PASS] S23 run=R1 - that same run id appears inside a file in the workspace log directory, so the log survived process exit and belongs to this run
[PASS] S24 run=R1 - the memory-count diagnostic notice never reaches stdout or stderr, the headless run's screen
[PASS] S24 run=R1 - that same notice is written into the day's log file under the workspace's log directory
[PASS] S25 - a consult under reasoning = disabled reports the disabled control on every recorded attempt
[PASS] S25 - under reasoning = disabled no attempt reports a measured reasoning count above zero
[PASS] S25 - no attempt record carries reasoning text, even with the trace opted in
[PASS] S26 run=R4 - with no reasoning key declared every recorded attempt reports the default control
[PASS] S26 run=R4 - every recorded attempt reports its reasoning state in magi-core's own shape
[PASS] S44 run=R9 - exit 0
[PASS] S44 run=R9 - stderr contains the ignored-system warning even at --log-level error
[PASS] S44 run=R9 - applied_caps.system_ignored is true
[PASS] S44 run=R9 - applied_caps.system_override_applied is false
[PASS] S45 run=R10 - the run produced a consult envelope (a provider or timeout error is CANNOT_TEST)
[PASS] S45 run=R10 - applied_caps.system_override_applied is true in any envelope the run produced
[PASS] S45 run=R10 - applied_caps.system_ignored is false in any envelope the run produced
[PASS] S46 run=R11 - exit 2
[PASS] S46 run=R11 - stderr names max_system_bytes
[PASS] S46 run=R11 - no consult or query output on stdout
[PASS] S47 run=R12 - exit 0
[PASS] S47 run=R12 - stdout parses as JSON with a code_review.discarded list
[PASS] S47 run=R12 - code_review.batches_planned is at least 3, batches_completed equals it and failed_batches is empty
[PASS] S47 run=R12 - consult has one consensus
[PASS] S47 run=R12 - every main finding points inside the reviewed files
[PASS] S48 run=R13 - exit 2
[PASS] S48 run=R13 - stderr names the outside path
[PASS] S49 run=R14 - exit 2
[PASS] S49 run=R14 - stderr says nothing to review, leaving out the binary as binary and the secret as secret
[PASS] S49 run=R14 - the toy secret reaches neither stdout, stderr nor the run log
[PASS] S50 run=R15 - exit 2
[PASS] S50 run=R15 - stderr names the batches, the per-batch ceiling, the 15 s floor and a minimum --timeout
[PASS] S50 run=R15 - the run log carries the same refusal
[PASS] S51 run=R16 - exit 2
[PASS] S51 run=R16 - stderr says nothing to review: no file under .magi/ or .git/ was taken for review
[PASS] S51 run=R16 - a .magi/ file git lists is left out as ignored, and no .magi/ or .git/ path is read
[PASS] S52 run=R17 - exit 0
[PASS] S52 run=R17 - code_review.without_embedder is true
[PASS] S52 run=R17 - code_review.trimmed names an unavailable index or an embedder that did not answer
[PASS] S53 run=R18 - exit 0
[PASS] S53 run=R18 - code_review.masked lists exactly the keyed file with cause secret and pattern anthropic-key, and masked_unlisted is 0
[PASS] S53 run=R18 - code_review.skipped is empty and skipped_unlisted is 0: the keyed file was reviewed
[PASS] S53 run=R18 - the toy key reaches neither stdout, stderr, the run log nor any request the relay forwarded, and a trio prompt carries the file's code with the key masked, and an embedding request went through the relay
[PASS] S54 run=R19 - exit 2
[PASS] S54 run=R19 - stderr says nothing to review, leaving out the private-key file as secret and nothing else
[PASS] S54 run=R19 - no line of the private-key block, header and footer included, reaches stdout, stderr or the run log
[PASS] S55 run=R18 - code_review.without_embedder is false: the embedder answered the review
[PASS] S55 run=R18 - code_review.trimmed names no unavailable index and no embedder that did not answer
[PASS] S55 run=R18 - the embedder was sent the file's doc comment alone, as a chunk, and a query of the batch
[PASS] S56 run=R20 - exit 0
[PASS] S56 run=R20 - the embedder was sent the reviewed commit's doc comment as a chunk, and the trio its code
[PASS] S56 run=R20 - no request the relay forwarded carries the working tree's doc comment, and no embedded chunk is the parent commit's doc comment alone
[PASS] S57 run=R21 - every review exits 0
[PASS] S57 run=R21 - the last review sends the trio a validated history item on the reviewed file
[PASS] S58 run=R22 - the setup reviews and the measured review all exit 0
[PASS] S58 run=R22 - the measured review declares without_embedder true and its history layer names a degraded cause
[PASS] S58 run=R22 - the measured review still delivers its findings list
[PASS] S59 run=R23 - a gate model failing on the server every time is asked exactly SERVER_FAILURE_LIMIT times in one review
[PASS] S59 run=R23 - after the drop the dropped model is never asked again and the next model judges the rest
[PASS] S59 run=R23 - code_review.gate_dropped names the dropped model with one server-failure cause per failure
[PASS] S59 run=R23 - the text report carries the line gate dropped: <model> (3 server failures: ...)
[PASS] S59 run=R23 - the run log holds exactly one WARN entry for the dropped model
[PASS] S60 run=R24 - the last eligible gate model is asked exactly SERVER_FAILURE_LIMIT times
[PASS] S60 run=R24 - the findings past the drop pass unfiltered with cause server failures
[PASS] S60 run=R24 - code_review.gate_dropped names the dropped model
[PASS] S61 run=R25 - the context file's text reaches every trio request of the review
[PASS] S61 run=R25 - the review planned at least three batches with the context charged and lost none
[PASS] S61 run=R25 - code_review.context_file names the file in use
[PASS] S61 run=R25 - no gate request carries text of the context file
[PASS] S62 run=R26 - a single-line secret in the context reaches no trio request in clear
[PASS] S62 run=R26 - the rest of a masked context still reaches the trio
[PASS] S62 run=R27 - a context holding a key block is refused before any model call
[PASS] S62 run=R27 - the key-block refusal names --context
[PASS] S63 run=R28 - a context over MAX_CONTEXT_FILE_BYTES is refused before any model call
[PASS] S63 run=R28 - the size refusal names the limit
[PASS] S64 run=R29 - the suppress_file of the toml applies when no option is given
[PASS] S64 run=R30 - --suppress replaces the toml's suppress_file for the run
[PASS] S64 run=R31 - a --suppress path outside the workspace is refused before any model call, naming --suppress
[PASS] S64 run=R32 - a context_file that does not exist is refused before any model call, naming context_file
[PASS] S64 run=R48 - a --context path outside the workspace is refused before any model call, naming --context, though the toml's context_file is valid
[PASS] S64 run=R49 - a --suppress file .gitignore excludes still applies for the run and is named under code_review.rules_files_uncommitted
[PASS] S65 run=R29 - the suppressed finding is listed under code_review.suppressed with its reason, entry and suppress_file
[PASS] S65 run=R29 - the suppressed finding is not in the main findings list
[PASS] S65 run=R29 - the suppressed finding never reaches the gate
[PASS] S65 run=R29 - an entry that suppressed nothing is listed under code_review.suppressions_unused
[PASS] S65 run=R29 - the text report lists the suppressed finding with its reason
[PASS] S65 run=R29 - the suppression entries reach the batch prompt
[PASS] S66 run=R34 - code_review.suppressed_reported_by counts the suppressed finding against the mage that reported it
[PASS] S66 run=R34 - code_review.verdict_may_rest_on_suppressed names that mage, its verdict and the entry
[PASS] S66 run=R34 - the text report says <mage> reported N suppressed findings despite the suppression list
[PASS] S67 run=R35 - a review with suppressions against the real trio exits 0 and reports suppressed_reported_by
[PASS] S67 run=R35 - observation: suppressed findings the real mages reported despite the list (no verdict)
[PASS] S68 run=R36 - a suppression entry with an unknown key is a load error before any model call
[PASS] S68 run=R37 - a suppression entry with an empty reason is a load error before any model call
[PASS] S68 run=R38 - an entry with only file and reason is refused as too broad before any model call
[PASS] S69 run=R39 - a suppression file changed by the reviewed commit is named under code_review.rules_files_in_change
[PASS] S69 run=R40 - a suppression file the reviewed commit leaves alone is not named
[PASS] S70 run=R41 - the working tree's version of the suppression file is the one applied
[PASS] S70 run=R41 - a suppression file modified in the working tree is named under code_review.rules_files_uncommitted
[PASS] S70 run=R42 - a suppression file never committed is named under code_review.rules_files_uncommitted
[PASS] S70 run=R40 - a clean suppression file raises no uncommitted warning
[PASS] S71 run=R44 - the agent tool refuses a suppress field before any model call
[PASS] S71 run=R45 - the agent tool refuses a context path outside the workspace before any model call
[PASS] S71 run=R46 - the agent tool applies the toml's suppress_file like the subcommand
[PASS] S71 run=R45b - the agent tool refuses a context path the review never sends before any model call
[PASS] S72 run=R47 - without options the new keys are present and empty: no suppression, no rules file, no dropped model
[PASS] S72 run=R47 - without options the text report has no Suppressed section and both findings stay in the main list
[OUT_OF_SCOPE] - cross-OS linkage and the published crate (REQ-S26, REQ-S27)
[NOT_COVERED] v0.28.0 - C1 (no output change), non_blank and the runs split (refactors), Linux CI (the job itself), TUI /code-review (no TTY), C-S12 (the gate never sees the context: S61.4 passes vacuously, R25 sends no gate request): covered by the suites (REQ-S02)
