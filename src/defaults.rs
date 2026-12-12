// Author: Julian Bolivar
// Version: 0.28.0
// Date: 2026-12-12

//! Built-in default backend profile (Ollama-first). MANUAL MAINTENANCE: these
//! `:cloud` tags reflect the Ollama catalog at release time and rot as it changes
//! (e.g. `qwen3-max` never existed; `qwen3.5:397b` was retired from the cloud). Refresh per
//! release; users override via `magi.toml`/env. All default literals live HERE, in one place.

/// Default provider when no `magi.toml`/env is present (RF-1, REQ-A01b).
///
/// **`"ollama"` — the REQ-A01b vocabulary value, not the retired legacy `"openai"`
/// label.** Task 4.1 flips this (it was `"openai"` through v0.11.0-era code, feeding the
/// now-retired `resolve_provider`/`legacy_backend_label` shim and `main.rs`'s
/// `provider_kind == "openai"` string chain): with that chain migrated onto
/// `ProviderKind` in the same task, there is nothing left to normalize onto, so this
/// constant can finally name the REAL default instead of a translation of it.
///
/// Also the single source of truth [`render_default_magi_toml`] emits for `provider =`
/// and the value `MagiConfig`'s "provider is blank" startup notice interpolates —
/// collapsed from the formerly separate `RENDERED_DEFAULT_PROVIDER` constant (Task 4.1),
/// which existed ONLY because this constant used to disagree with it (B3: two constants
/// holding the same string is exactly the kind of accidental-coincidence duplication
/// REQ-A21b already flagged once, for `emb_base_url()`/`DEFAULT_OPENAI_BASE_URL`).
pub const DEFAULT_PROVIDER: &str = "ollama";
/// Default OpenAI-compatible base URL — local Ollama (RF-2).
pub const DEFAULT_OPENAI_BASE_URL: &str = "http://localhost:11434/v1";
/// Default principal model on the openai path (RF-3).
pub const DEFAULT_OPENAI_MODEL: &str = "kimi-k2.6:cloud";
/// Default MAGI trio (openai path only, RF-4). Lineages: Zhipu / Moonshot / DeepSeek.
///
/// Balthasar moved off `gpt-oss:120b` (`openai`) onto `kimi-k2.6` (`moonshot`) in v0.21.0
/// (REQ-DEF-1), confirmed by replay B — see [`DEFAULT_MAGI_BALTHASAR_LINEAGE`].
pub const DEFAULT_MAGI_MELCHIOR: &str = "glm-5.3:cloud";
pub const DEFAULT_MAGI_BALTHASAR: &str = "kimi-k2.6:cloud";
pub const DEFAULT_MAGI_CASPAR: &str = "deepseek-v4-pro:cloud";
/// Lineage of [`DEFAULT_MAGI_MELCHIOR`] — the independent failure domain its model belongs to.
///
/// Read off the model tag by hand, once: `glm-5.3` is Zhipu's family. It is **declared**, not
/// inferred at runtime (R-R03): a label the project writes down for the models the project ships is
/// a decision, whereas guessing one from an arbitrary user tag would fabricate the value that
/// decides all rotation eligibility.
///
/// It replaced `alibaba` in v0.19.1 when Ollama retired `qwen3.5:397b` from its cloud and no Qwen
/// successor shipped a cloud tag — the family left the cloud catalogue, so the label left the trio.
///
/// It is also the label the guided migration error offers as an example, so what `magi init` writes
/// and what the error suggests cannot drift apart.
pub const DEFAULT_MAGI_MELCHIOR_LINEAGE: &str = "zhipu";
/// Lineage of [`DEFAULT_MAGI_BALTHASAR`] — see [`DEFAULT_MAGI_MELCHIOR_LINEAGE`].
pub const DEFAULT_MAGI_BALTHASAR_LINEAGE: &str = "moonshot";
/// Lineage of [`DEFAULT_MAGI_CASPAR`] — see [`DEFAULT_MAGI_MELCHIOR_LINEAGE`].
pub const DEFAULT_MAGI_CASPAR_LINEAGE: &str = "deepseek";

/// Primary decision model applied when no `[decision]` is declared (REQ-D06, REQ-D21).
///
/// Kept apart from [`SCAFFOLD_DECISION_MODEL`] on purpose: the built-in chain runs with no
/// threshold, the scaffold's with a calibrated one, so the two are adopted on separate evidence
/// and may differ (in 0.26.0 both name `clef:cloud`; before that both named `clef-flash`, which
/// no longer loads on machines with a small GPU under Ollama 0.40.18, while `clef:cloud` is the
/// same model family served by Ollama's cloud).
pub const DEFAULT_DECISION_MODEL: &str = "clef:cloud";
/// Ordered fallbacks of the default decision chain, on the same endpoint as the primary.
pub const DEFAULT_DECISION_FALLBACK_MODELS: [&str; 1] = ["nimble"];
/// Primary decision model the scaffold writes, with its calibrated threshold
/// ([`SCAFFOLD_DECISION_MIN_CONFIDENCE`]). See [`DEFAULT_DECISION_MODEL`] for why it is separate.
pub const SCAFFOLD_DECISION_MODEL: &str = "clef:cloud";
/// Ordered fallbacks the scaffold writes, on the same endpoint as the primary.
pub const SCAFFOLD_DECISION_FALLBACK_MODELS: [&str; 1] = ["nimble"];
/// Confidence threshold the scaffold writes, active, on every chain entry (REQ-D24). It comes from
/// the maintainer's calibration of the chain `clef:cloud` followed by `nimble` on 2026-11-26: at
/// 0.75 the memory contradiction check fell short of its accuracy bar (61 of 99 against 63
/// required), while 0.85 met every criterion (mode 440 of 500, contradiction 63 of 99, 17 false
/// "yes" answers out of 61). The built-in defaults of [`default_decision_section`] carry none.
pub const SCAFFOLD_DECISION_MIN_CONFIDENCE: f64 = 0.85;
/// Per-attempt timeout in seconds; sized to cover a local cold model load (REQ-D21).
pub const DEFAULT_DECISION_TIMEOUT_SECS: u64 = 120;
/// Whether the agent's `decide` tool runs without asking (REQ-D16).
pub const DEFAULT_DECISION_AUTO_APPROVE: bool = true;
/// Largest serialized mode-inference `state`, in UTF-8 bytes, sent to `decide` when
/// `[decision].max_state_bytes` is absent (D-PM-1). Sized for `typesafe/jev-1.13`, whose window
/// is 64 000 tokens: at roughly 4 bytes per token of English text, 128 000 bytes stay well inside
/// it. A local Ollama daemon refused request bodies over 64 KiB for the local `clef-flash`
/// before loading it (measured in v0.24.0), so with a local model a larger state just falls back
/// to the main model at no cost; `clef:cloud` accepted states up to 131 087 bytes with no
/// rejection (measured 2026-11-26).
///
/// No calibrated threshold applies at this size. Without a `magi.toml` the built-in chain has no
/// `min_confidence`, so every answer is taken; the 0.85 threshold of the scaffold was calibrated
/// on consults of up to 54 742 bytes, well under 128 000. The value also bounds what leaves for
/// ollama.com with the default `clef:cloud`: the raw consult is checked against it before
/// masking and the masked state after, so at most 128 000 bytes, masked, are sent.
pub const DEFAULT_DECISION_MAX_STATE_BYTES: usize = 128_000;
/// State limit the scaffold writes, active. It is not a limit of the daemon: a size probe of
/// `clef:cloud` on 2026-11-26 accepted states up to 131 087 bytes without a rejection. The
/// scaffold's 0.85 threshold was calibrated on consults of up to 54 742 bytes (the calibration
/// skipped states over 60 000); 61 000 keeps the earlier limit and bounds what leaves the machine
/// for ollama.com. `nimble`, the fallback, rejects by window from about 19 KB; that falls through
/// to the main model.
pub const SCAFFOLD_DECISION_MAX_STATE_BYTES: usize = 61_000;

/// The decision section applied when `magi.toml` is absent, and the chain the scaffold writes
/// (REQ-D02, REQ-D06, REQ-D21).
///
/// `base_url` stays `None`: absent means "inherit the root `base_url`". Neither the primary nor the
/// fallbacks carry a `min_confidence`: no threshold hides in code (REQ-D24); the scaffold is where
/// one is written.
///
/// # Returns
/// A valid [`magi_rs::decision::DecisionSection`] naming [`DEFAULT_DECISION_MODEL`] and the
/// models of [`DEFAULT_DECISION_FALLBACK_MODELS`] in order.
///
/// # Examples
/// ```ignore
/// let chain = default_decision_section().chain();
/// assert_eq!(chain.len(), 2);
/// ```
pub fn default_decision_section() -> magi_rs::decision::DecisionSection {
    magi_rs::decision::DecisionSection {
        base_url: None,
        model: DEFAULT_DECISION_MODEL.to_string(),
        timeout_secs: Some(DEFAULT_DECISION_TIMEOUT_SECS),
        keep_alive: None,
        auto_approve: Some(DEFAULT_DECISION_AUTO_APPROVE),
        min_confidence: None,
        max_state_bytes: Some(DEFAULT_DECISION_MAX_STATE_BYTES),
        fallback: DEFAULT_DECISION_FALLBACK_MODELS
            .iter()
            .map(|model| magi_rs::decision::DecisionFallback {
                model: (*model).to_string(),
                min_confidence: None,
            })
            .collect(),
    }
}
/// Primary model of the code-review false-positive gate, built in and written by the scaffold.
///
/// `clef:cloud` runs in Ollama's cloud: it needs Ollama 0.40.5 or later and `ollama signin`, it
/// spends the Ollama account's quota, and each judged finding leaves with its code for
/// ollama.com. The private alternative is the local `clef` model (commented in the scaffold).
pub const DEFAULT_CODE_REVIEW_MODEL: &str = "clef:cloud";
/// Threshold of [`DEFAULT_CODE_REVIEW_MODEL`], from the maintainer's calibration of the gate's
/// question (a post hoc choice on the verify half; see the calibration notes).
pub const DEFAULT_CODE_REVIEW_MIN_CONFIDENCE: f64 = 0.40;
/// Ordered fallbacks of the gate, on the same endpoint, each with its calibrated threshold.
pub const DEFAULT_CODE_REVIEW_FALLBACKS: [(&str, f64); 2] =
    [("clef-flash", 0.32), ("nimble", 0.80)];
/// HTTP timeout of each gate call, in seconds; sized like `[decision]` to cover a cold load.
pub const DEFAULT_CODE_REVIEW_TIMEOUT_SECS: u64 =
    magi_rs::review::config::DEFAULT_CALL_TIMEOUT_SECS;
/// Largest serialized gate `state`, in bytes. It was measured as the request-body cap of the
/// local `clef-flash` model and is kept for the gate's whole chain, whose local fallbacks still
/// need it (`clef:cloud` accepted decision states up to 131 087 bytes on 2026-11-26). A larger
/// state is never truncated: the finding passes unjudged.
pub const DEFAULT_CODE_REVIEW_MAX_STATE_BYTES: usize = 61_000;
/// Whether the agent's `code-review` tool runs without asking: a review costs one consult per
/// batch, so it asks by default, like `consult`.
pub const DEFAULT_CODE_REVIEW_AUTO_APPROVE: bool = false;

/// The `[code_review]` section applied when the file declares none (the section is optional).
///
/// `base_url` stays `None` (inherit the root `base_url`); unlike `[decision]`, the built-in
/// chain carries its calibrated thresholds, because the gate is only meaningful with them.
///
/// # Returns
/// A valid section naming [`DEFAULT_CODE_REVIEW_MODEL`] and [`DEFAULT_CODE_REVIEW_FALLBACKS`].
///
/// # Examples
/// ```ignore
/// let chain = default_code_review_section().chain();
/// assert_eq!(chain.len(), 3);
/// ```
pub fn default_code_review_section() -> magi_rs::review::config::CodeReviewSection {
    magi_rs::review::config::CodeReviewSection {
        base_url: None,
        model: DEFAULT_CODE_REVIEW_MODEL.to_string(),
        timeout_secs: Some(DEFAULT_CODE_REVIEW_TIMEOUT_SECS),
        max_state_bytes: Some(DEFAULT_CODE_REVIEW_MAX_STATE_BYTES),
        auto_approve: Some(DEFAULT_CODE_REVIEW_AUTO_APPROVE),
        min_confidence: Some(DEFAULT_CODE_REVIEW_MIN_CONFIDENCE),
        context_file: None,
        suppress_file: None,
        fallback: DEFAULT_CODE_REVIEW_FALLBACKS
            .iter()
            .map(|(model, min)| magi_rs::review::config::CodeReviewFallback {
                model: (*model).to_string(),
                min_confidence: Some(*min),
            })
            .collect(),
    }
}

/// Example path the scaffold shows, commented, for `[code_review].context_file`: a suggestion,
/// never a default (absent means no context file).
pub const SCAFFOLD_CODE_REVIEW_CONTEXT_FILE: &str = "docs/review-context.md";
/// Example path the scaffold shows, commented, for `[code_review].suppress_file`.
pub const SCAFFOLD_CODE_REVIEW_SUPPRESS_FILE: &str = "docs/review-suppressions.toml";

/// Default Anthropic model on the opt-in path (RF-5). Was `main.rs::DEFAULT_MODEL`.
pub const DEFAULT_ANTHROPIC_MODEL: &str = "claude-sonnet-4-6";
/// Default embedding model (Ollama-first, local). Single source of truth — also
/// re-exported by `memory::config::d::emb_model` so both resolve identically.
pub const DEFAULT_EMBEDDING_MODEL: &str = "nomic-embed-text-v2-moe:latest";

// ── Lineage rotation (MS3) ────────────────────────────────────────────────────

// These three were `cfg(test)` while nothing in production read them — the honest way to say "no
// caller yet", as opposed to an `#[allow(dead_code)]` or a fabricated caller, which are both lies
// the linter cannot catch. The scaffold below is that first production caller, so the gate is gone.

/// Fallback models a mage may rotate through before its run degrades (REQ-R05).
///
/// **2 — the same value magi-core ships, deliberately not a default of our own** (D-R14). A
/// divergent default would have to be explained in the CHANGELOG and defended on every upgrade.
///
/// The cost is the worst case it implies: with the default 2 335 s ceiling and retry enabled the
/// derived headless `--timeout` becomes `2 attempts x 3 models x 2 335 s` plus slack, i.e.
/// ~16 818 s (~4.7 h). That is paid **only when something is genuinely hung** — a healthy consult
/// never approaches it — and the escape valve is the same: an explicit `--timeout` with a notice
/// naming the computed minimum.
///
/// **`0` is the kill-switch** and must stay reachable: it restores v0.12.0 behaviour exactly.
pub const DEFAULT_MAX_ROTATIONS: u32 = 2;

/// Whether a candidate whose context window could not be measured is refused (REQ-R11).
///
/// **`false`, including on Ollama.** The case the guard bites is the **cold start**: a daemon that
/// has not warmed up answers no probe inside the 5 s ceiling, so with the guard on, the first run
/// anyone makes would find no eligible candidate. That is the worst possible first impression and
/// it is transitory.
pub const DEFAULT_STRICT_CONTEXT_GUARD: bool = false;

/// Whether distinct lineages are required rather than merely encouraged (REQ-R29).
///
/// **`true`.** Lineage diversity is what makes rotation worth anything, so the system demands it and
/// whoever genuinely cannot meet it opts out in one line. It is the correct failure direction: a
/// pool without diversity that starts silently is a safety net the operator believes they have and
/// do not — and they find out when a model falls over, which is the worst moment to find out.
///
/// This key is **exclusive to magi-rs**: magi-core treats the lineage as an opaque string and is
/// agnostic to it, so the value is never passed down.
pub const DEFAULT_ENFORCE_DIVERSITY: bool = true;

/// Fallback pool that `magi init` scaffolds, ordered strongest to weakest (REQ-R27).
///
/// **Every label here is one NO SEAT HAS**, and that is the point rather than a stylistic choice.
/// An entry whose lineage matches a seat covers **only that seat**; an entry with a foreign label
/// covers **all three**. Three foreign labels therefore buy three-way coverage for the same three
/// declared lines that a matching-label pool would spend one per seat.
///
/// The scaffold ships this pool **ACTIVE, not commented**: a commented pool next to a live
/// `max_rotations` tells the operator they have a safety net while they silently fall back to
/// no-rotation behaviour — the same shape of defect as a setting that is declared and not applied.
///
/// **Five entries, one per cloud lineage no seat holds.** Ollama's cloud catalogue offers eight
/// vendor families; the trio takes three (`zhipu`, `moonshot`, `deepseek`) and the pool takes the
/// other five, so depth here is bounded by the catalogue, not chosen. The ordering is by measured
/// strength in the think-quality experiment (`planning/experiments/think-quality-2026-09-23/`:
/// `minimax-m3` 3.5, `nemotron-3-super` 3.0, `gpt-oss:120b` 2.5 of 5 seeded defects), with
/// `mistral-large-4` (unmeasured against this product's prompts; it replaced
/// `mistral-large-3:675b-cloud` in v0.27.1) and `gemma4` (the smoke
/// harness's other inherited exclusion) closing the list as last resorts. The principal model
/// (`DEFAULT_OPENAI_MODEL`) now holds the Balthasar seat, so it cannot also lead the pool — see
/// `the_scaffold_pool_follows_the_measured_order_and_the_principal_holds_a_seat`.
///
/// **Why `mistral` is in the pool at all.** Through v0.19.0 Melchior was `qwen3.5:397b`
/// (`alibaba`) and the pool carried `glm-5.2` (`zhipu`). When Ollama retired that Qwen tag with
/// no cloud successor, Melchior moved to `glm-5.3` — and a `zhipu` entry in the pool would then
/// have covered one seat instead of three, and rotated inside the very failure domain it was
/// meant to escape. `mistral` was the one label left that no seat holds, so it took the slot; the
/// test `the_scaffold_ships_an_active_pool_with_lineages_no_seat_has` is what turns that rule
/// into a compile-adjacent check rather than a note.
pub const DEFAULT_SCAFFOLD_POOL: [(&str, &str); 5] = [
    ("minimax-m3:cloud", "minimax"),
    ("nemotron-3-super:cloud", "nvidia"),
    ("gpt-oss:120b-cloud", "openai"),
    ("mistral-large-4:cloud", "mistral"),
    ("gemma4:cloud", "google"),
];

// ── Headless mode constants ───────────────────────────────────────────────────
//
// The headless numeric caps (`MAX_INPUT_BYTES`, `MAX_JSON_DEPTH`, …) live in the
// lib module `magi_rs::headless::limits` — lib-visible so the `headless` lib
// modules can use them directly, which the bin-only `defaults` module cannot
// provide across the crate split. Reference them via `magi_rs::headless::limits`
// (bin) or `crate::limits` (within `headless`). Overridable via the `[headless]`
// section of `magi.toml`. Origin per the spec, §11.

/// Startup notice shown when no `magi.toml` is present (RF-9). Built by
/// interpolating the default constants (RF-8 DRY) so it tracks any constant edit.
pub fn no_config_notice() -> String {
    format!(
        "No magi.toml — using Ollama defaults ({base}, {model}, \
         Melchior: {mel}, Balthasar: {bal}, Caspar: {cas}). Copy \
         docs/magi.toml.example to customize; `provider` accepts {vocab}.",
        base = DEFAULT_OPENAI_BASE_URL,
        model = DEFAULT_OPENAI_MODEL,
        mel = DEFAULT_MAGI_MELCHIOR,
        bal = DEFAULT_MAGI_BALTHASAR,
        cas = DEFAULT_MAGI_CASPAR,
        // Derived from the vocabulary, never a hand-written fourth copy. This notice reaches
        // the operator who has NOT run `magi init` — precisely the one who never sees the
        // scaffold's improved comment — so naming only `anthropic` here left the openai-compat
        // user, pointing at Groq or OpenRouter, with no surface at all to learn the value
        // from, while a wrong guess is a fatal parse error rather than a warning.
        vocab = magi_rs::magi::kind::ProviderKind::VOCABULARY
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" | "),
    )
}

/// Renders a **complete, self-contained** `magi.toml` from code — every field of
/// [`crate::memory::config::MemoryConfig`] and [`crate::memory::config::EmbeddingConfig`]
/// appears, either as an active essential or as a commented knob showing its default
/// value. Values are derived from the structs' `Default` impls (single source of truth;
/// no hand-copied literals). The binary is self-contained: this function does **not**
/// `include_str!` any external file.
///
/// # Layout
/// Sections are grouped with their own sub-tables, in this order: the root keys, `[openai]`,
/// `[anthropic]`, `[magi]` followed by its `[[magi.fallback]]` pool, `[memory]`, `[embedding]`,
/// `[decision]` followed by its `[[decision.fallback]]` chain, and `[code_review]` followed by
/// its `[[code_review.fallback]]` chain.
/// - **Active**: `provider` and the root `base_url`, `[openai]`, `[anthropic]`, `[magi]`, the
///   five `[memory]` essentials (`mode`, `context_budget_tokens`, `distill_enabled`,
///   `evicted_retention_days`, `max_records`), the `[embedding]` essentials (`model`, `dim`)
///   and the `[decision]` and `[code_review]` chains.
/// - **Commented**: the `base_url` of `[magi]`, `[embedding]`, `[decision]` and `[code_review]`, whose whole
///   purpose is to be ABSENT so each section inherits the root endpoint (REQ-A21); emitting one
///   active pins a value and silently ends that inheritance. Each sits next to the name of the
///   section's API key. Plus all remaining `[memory]`/`[embedding]` fields with inline
///   documentation, ready to uncomment. `[memory]` has no endpoint and says so.
pub fn render_default_magi_toml() -> String {
    use crate::memory::config::{EmbeddingConfig, MemoryConfig};
    use std::fmt::Write as FmtWrite;

    let mem = MemoryConfig::default();
    let emb = EmbeddingConfig::default();

    // Format salience_markers as a TOML inline array: ["a", "b", ...]
    let markers: String = mem
        .salience_markers
        .iter()
        .map(|s| format!("\"{}\"", s))
        .collect::<Vec<_>>()
        .join(", ");

    let mut out = String::with_capacity(4096);

    // ── Header ──────────────────────────────────────────────────────────────
    // REQ-A22 (fix round 1, coordinator, 2026-08-02): `--init-config` and
    // `/init-config` are both retired; `magi init` is the only scaffolder that still
    // calls this function. A header naming two retired commands as the source would
    // be exactly the kind of stale reference this round exists to remove.
    writeln!(
        out,
        "# Generated by magi init — built-in Ollama-first defaults."
    )
    .unwrap();
    // The accepted values are named HERE, in the comment block, rather than only as a trailing
    // comment on the key: a value parked at the end of a long line is the part a reader skips.
    //
    // The previous text mentioned `anthropic` alone, which reads as a binary choice and hides
    // `openai-compat` entirely — so an operator pointing at Groq, OpenRouter or any other
    // OpenAI-shaped endpoint had no way to learn the value they needed from the very file
    // `magi init` handed them. `deny_unknown_fields` makes a wrong guess a FATAL parse error
    // rather than a warning, so not knowing costs a process that refuses to start.
    writeln!(
        out,
        "# Edit to customize. `provider` accepts exactly three values:"
    )
    .unwrap();
    writeln!(
        out,
        "#   ollama         local or remote Ollama daemon (this file's default)"
    )
    .unwrap();
    writeln!(
        out,
        "#   openai-compat  any OpenAI-shaped endpoint — OpenAI, Groq, OpenRouter, vLLM, …"
    )
    .unwrap();
    writeln!(
        out,
        "#   anthropic      the Anthropic Messages API (key from the env or the vault)"
    )
    .unwrap();
    writeln!(
        out,
        "# Anything else is a parse error, and a magi.toml that fails to parse is fatal."
    )
    .unwrap();
    // `DEFAULT_PROVIDER` is `"ollama"` (Task 4.1 flipped it) — the REQ-A01b vocabulary
    // value `from_toml_str`'s vocabulary validation actually accepts.
    writeln!(out, "provider = \"{}\"", DEFAULT_PROVIDER).unwrap();
    // `base_url` moved to the ROOT in Task 1.1 (REQ-A21) — it used to live under
    // `[openai]`, which no longer accepts it (`deny_unknown_fields`).
    writeln!(out, "base_url = \"{}\"", DEFAULT_OPENAI_BASE_URL).unwrap();
    // The main key is named here once; each endpoint section below names its own key and when it
    // falls back to this one (REQ-K08).
    out.push_str(concat!(
        "# API key of the main model, never written in this file: OPENAI_API_KEY for ollama and\n",
        "# openai-compat (a local Ollama needs none) or ANTHROPIC_API_KEY for anthropic, read from the\n",
        "# environment or stored with `magi-rs vault set <NAME>`. [magi], [embedding] and [decision]\n",
        "# can each have a key of their own; without one they use this main key, under the conditions\n",
        "# each section states. Details in docs/keys.md.\n",
    ));
    writeln!(out).unwrap();

    // ── [openai] ─────────────────────────────────────────────────────────────
    writeln!(out, "[openai]").unwrap();
    writeln!(out, "model    = \"{}\"", DEFAULT_OPENAI_MODEL).unwrap();
    writeln!(out).unwrap();

    // ── [anthropic] (opt-in; model = none means built-in default applies) ────
    writeln!(out, "[anthropic]").unwrap();
    writeln!(out, "model = \"{}\"", DEFAULT_ANTHROPIC_MODEL).unwrap();
    writeln!(out).unwrap();

    // ── [magi] ───────────────────────────────────────────────────────────────
    out.push_str(concat!(
        "# ---------------------------------------------------------------------------\n",
        "# [magi] — the trio behind `consult`, followed by its rotation pool.\n",
    ));
    writeln!(out, "[magi]").unwrap();
    writeln!(
        out,
        "# Endpoint of the trio. Commented = the root base_url; uncomment and edit it to send the\n\
         # trio somewhere else.\n\
         # base_url = \"{}\"",
        DEFAULT_OPENAI_BASE_URL
    )
    .unwrap();
    out.push_str(concat!(
        "# API key of the trio: MAGI_API_KEY, from the environment or\n",
        "# `magi-rs vault set MAGI_API_KEY`; never in this file. Without it, an openai-compat trio uses\n",
        "# the main key, OPENAI_API_KEY, as long as its endpoint has the root base_url's origin (scheme,\n",
        "# host and port), and sends no key on any other origin. An anthropic trio uses ANTHROPIC_API_KEY\n",
        "# instead, and an ollama trio (this file's default) sends no key.\n",
    ));
    writeln!(out, "melchior_model  = \"{}\"", DEFAULT_MAGI_MELCHIOR).unwrap();
    writeln!(out, "balthasar_model = \"{}\"", DEFAULT_MAGI_BALTHASAR).unwrap();
    writeln!(out, "caspar_model    = \"{}\"", DEFAULT_MAGI_CASPAR).unwrap();
    // A seat that declares a model must declare its lineage (REQ-R02/R22): the scaffold has to
    // satisfy the same rule it teaches, or `magi init` would write a file that does not start.
    writeln!(
        out,
        "# The independent failure domain of each model. Declared, never inferred: rotation only \
         accepts a candidate from a lineage no OTHER seat is holding."
    )
    .unwrap();
    writeln!(
        out,
        "melchior_lineage  = \"{}\"",
        DEFAULT_MAGI_MELCHIOR_LINEAGE
    )
    .unwrap();
    writeln!(
        out,
        "balthasar_lineage = \"{}\"",
        DEFAULT_MAGI_BALTHASAR_LINEAGE
    )
    .unwrap();
    writeln!(
        out,
        "caspar_lineage    = \"{}\"",
        DEFAULT_MAGI_CASPAR_LINEAGE
    )
    .unwrap();
    writeln!(
        out,
        "auto_approve    = false \
         # true = launch MAGI consult automatically (announces in TUI); \
         false = ask before each autonomous launch (default). \
         The explicit /consult TUI command is always user-initiated and never gated."
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "# Rotation. 0 disables it and restores the pre-rotation behaviour exactly."
    )
    .unwrap();
    writeln!(out, "max_rotations   = {DEFAULT_MAX_ROTATIONS}").unwrap();
    writeln!(
        out,
        "# enforce_diversity = {DEFAULT_ENFORCE_DIVERSITY}  \
         # require three distinct lineages; set false if every model you have shares one"
    )
    .unwrap();
    writeln!(
        out,
        "# strict_context_guard = {DEFAULT_STRICT_CONTEXT_GUARD}  \
         # refuse candidates whose context window could not be measured"
    )
    .unwrap();

    // ── E-E (v0.20.0): reasoning control and the output cap ───────────────────
    // `push_str` rather than `writeln!(..).unwrap()`: writing to a `String` cannot fail, and the
    // new code carries no `unwrap` (spec §0).
    out.push_str(concat!(
        "
",
        "# Reasoning control for the whole trio (applies to all three seats — magi-core
",
        "# declined a per-seat override). \"default\" says nothing and the backend's own
",
        "# behaviour applies; \"disabled\" asks it to skip its reasoning channel; \"enabled\"
",
        "# forces the channel on. Measured 2026-09-23: turning reasoning off lost 20-48% of
",
        "# detection at every cap tested, so it is not recommended for a review gate even
",
        "# though it terminates faster.
",
        "# reasoning = \"default\"  # \"default\" | \"disabled\" | \"enabled\"
",
        "
",
        "# Output cap per completion, per seat, in tokens — billed as completion tokens
",
        "# on every attempt. At roughly 55 tok/s a full cap can take minutes; raise
",
        "# agent_timeout_secs (or --timeout on the headless path) before raising this. A
",
        "# value above the pinned model's own output maximum returns HTTP 400.
",
    ));
    out.push_str(&format!(
        "# max_tokens = {cap}  # tokens; no upper bound of magi-rs's own
",
        cap = crate::DECLARED_COMPLETION_CAP
    ));
    out.push_str(&format!(
        "# agent_timeout_secs = {}  # per-mage ceiling in seconds; 30 s floor, no upper bound
",
        magi_rs::magi::AGENT_TIMEOUT_SECS
    ));
    out.push_str(concat!(
        "
",
        "# Opt-in: for cut attempts (finish = length or empty content) the log gets a
",
        "# bounded head and tail of the reasoning trace, file only, off by default. The
",
        "# trace is untrusted model text: a credential shorter than 32 characters that was
",
        "# never registered with magi-rs and that the model echoes can still reach the log
",
        "# unmasked.
",
        "# reasoning_trace = false
",
        "
",
        "# Only sent to openai-compat seats; no default. Accepted: effort-none,
",
        "# effort-minimal, reasoning-enabled-object. A spelling the pinned model rejects
",
        "# returns HTTP 400, and magi-core treats a 400 as lineage-condemning: all three seats
",
        "# of that lineage are lost for the run. Verify against the pinned model first, and
",
        "# again after any provider-side model update.
",
        "# reasoning_spelling = \"effort-none\"  # (no default)
",
        "
",
    ));

    // ── The pool closes the [magi] group ──────────────────────────────────────────────────────
    // In TOML a loose key written below `[[magi.fallback]]` belongs to the last pool entry, so the
    // comment tells the operator where new [magi] keys go; a misplaced one fails to load
    // (`deny_unknown_fields` on the entry) rather than landing silently in the wrong table.
    writeln!(
        out,
        "# Rotation pool, shared by the three seats, strongest first. Every label here is one no \
         seat holds, so each entry can serve any of the three."
    )
    .unwrap();
    writeln!(
        out,
        "# New [magi] keys go ABOVE this pool: a key written below it belongs to the last entry."
    )
    .unwrap();
    for (model, lineage) in DEFAULT_SCAFFOLD_POOL {
        writeln!(out).unwrap();
        writeln!(out, "[[magi.fallback]]").unwrap();
        writeln!(out, "model   = \"{model}\"").unwrap();
        writeln!(out, "lineage = \"{lineage}\"").unwrap();
    }
    writeln!(out).unwrap();

    // ── [memory] active essentials ────────────────────────────────────────────
    writeln!(
        out,
        "# ---------------------------------------------------------------------------"
    )
    .unwrap();
    writeln!(
        out,
        "# [memory] — tiered memory subsystem (absent = built-in defaults apply)."
    )
    .unwrap();
    writeln!(
        out,
        "# Default mode is \"selective\" (embedding-indexed, bounded context)."
    )
    .unwrap();
    writeln!(
        out,
        "# Set mode = \"load_all\" to reproduce v0.6.0 behavior (benchmark control)."
    )
    .unwrap();
    writeln!(out, "[memory]").unwrap();
    // [memory] has no endpoint, and `deny_unknown_fields` refuses a `base_url` here, so the
    // section says where its endpoint lives instead of showing a line that would stop the load.
    out.push_str(concat!(
        "# No endpoint or key of its own: memories are embedded through the [embedding] endpoint\n",
        "# below, which also carries the key. A base_url in this section stops the file from loading.\n",
    ));
    writeln!(
        out,
        "mode = \"{}\"                  # selective | load_all  (load_all = v0.6.0 control)",
        mem.mode
    )
    .unwrap();
    writeln!(
        out,
        "context_budget_tokens = {}        # assembled-context token budget",
        mem.context_budget_tokens
    )
    .unwrap();
    writeln!(
        out,
        "distill_enabled = {}              # false = zero LLM egress for distillation",
        mem.distill_enabled
    )
    .unwrap();
    writeln!(
        out,
        "# Retention: -1 = archive forever (never hard-delete), 0 = hard-delete on eviction,"
    )
    .unwrap();
    writeln!(
        out,
        "# N>0 = hard-delete N days after eviction. For truly unlimited storage set BOTH"
    )
    .unwrap();
    writeln!(
        out,
        "# evicted_retention_days = -1 AND max_records = 0 (max_records still prunes the"
    )
    .unwrap();
    writeln!(
        out,
        "# weakest active records when the count exceeds the cap, even at -1)."
    )
    .unwrap();
    writeln!(out, "evicted_retention_days = {}         # -1 archive forever | 0 hard-delete now | N>0 delete after N days", mem.evicted_retention_days).unwrap();
    writeln!(out, "max_records = {}                 # hard ceiling on active records; 0 = unlimited (opt-out the cap)", mem.max_records).unwrap();

    // ── [memory] advanced knobs — commented, default value shown ─────────────
    writeln!(
        out,
        "# --- Advanced [memory] knobs (default values shown; uncomment to override) ---"
    )
    .unwrap();
    writeln!(
        out,
        "# response_headroom_tokens = {}    # tokens reserved for the model reply",
        mem.response_headroom_tokens
    )
    .unwrap();
    writeln!(
        out,
        "# safety_margin_ratio = {}           # fraction of budget held back (heuristic guard)",
        toml_f64(mem.safety_margin_ratio)
    )
    .unwrap();
    writeln!(
        out,
        "# chars_per_token = {}               # token heuristic; es ~3.5, code ~3.0, CJK ~2.0",
        toml_f64(mem.chars_per_token)
    )
    .unwrap();
    writeln!(
        out,
        "# oversized_turn_policy = \"{}\"  # truncate | error",
        mem.oversized_turn_policy
    )
    .unwrap();
    writeln!(
        out,
        "# top_k = {}                          # retrieval candidate count",
        mem.top_k
    )
    .unwrap();
    writeln!(
        out,
        "# weight_similarity = {}              # reranker weight on cosine similarity",
        toml_f64(mem.weight_similarity)
    )
    .unwrap();
    writeln!(
        out,
        "# weight_recency = {}                 # reranker weight on recency",
        toml_f64(mem.weight_recency)
    )
    .unwrap();
    writeln!(
        out,
        "# weight_salience = {}              # reranker weight on salience",
        toml_f64(mem.weight_salience)
    )
    .unwrap();
    writeln!(
        out,
        "# default_salience = {}               # base salience assigned at write",
        toml_f64(mem.default_salience)
    )
    .unwrap();
    writeln!(
        out,
        "# preference_salience = {}            # protected floor for kind=preference",
        toml_f64(mem.preference_salience)
    )
    .unwrap();
    writeln!(
        out,
        "# protect_salience_threshold = {}    # salience at/above which a memory is never evicted",
        toml_f64(mem.protect_salience_threshold)
    )
    .unwrap();
    writeln!(
        out,
        "# decay_half_life_days = {}         # wall-clock recency half-life",
        toml_f64(mem.decay_half_life_days)
    )
    .unwrap();
    writeln!(
        out,
        "# access_saturation_cap = {}         # cap on access-reinforcement contribution",
        mem.access_saturation_cap
    )
    .unwrap();
    writeln!(
        out,
        "# forget_strength_threshold = {}     # strength below which a memory is forgettable",
        toml_f64(mem.forget_strength_threshold)
    )
    .unwrap();
    writeln!(
        out,
        "# supersede_similarity_threshold = {}  # same-subject hard-supersession similarity gate",
        toml_f64(mem.supersede_similarity_threshold)
    )
    .unwrap();
    writeln!(
        out,
        "# distill_every_n_turns = {}        # 0 = on-demand/session-close only",
        mem.distill_every_n_turns
    )
    .unwrap();
    writeln!(
        out,
        "# distill_on_session_close = {}     # run distiller on session close",
        mem.distill_on_session_close
    )
    .unwrap();
    writeln!(
        out,
        "# profile_max_tokens = {}            # always-injected preference profile token bound",
        mem.profile_max_tokens
    )
    .unwrap();
    writeln!(
        out,
        "# seed = {}                         # determinism for retrieval/decay/benchmark",
        mem.seed
    )
    .unwrap();
    writeln!(
        out,
        "# salience_markers = [{}]        # substrings that lift salience at write",
        markers
    )
    .unwrap();
    writeln!(out, "# index = \"{}\"                    # exact (default, deterministic) | ann (build feature)", mem.index).unwrap();
    writeln!(
        out,
        "# distill_max_batch_tokens = {}     # per-run LLM payload cap (privacy)",
        mem.distill_max_batch_tokens
    )
    .unwrap();
    writeln!(
        out,
        "# supersede_max_candidate_pairs = {}  # distiller hard-supersession pair cap per run",
        mem.supersede_max_candidate_pairs
    )
    .unwrap();
    writeln!(
        out,
        "# reembed_batch_size = {}            # lazy re-embed throttle per pass",
        mem.reembed_batch_size
    )
    .unwrap();
    writeln!(
        out,
        "# max_evictions_per_pass = {}       # clock-jump guard on evictions per pass",
        mem.max_evictions_per_pass
    )
    .unwrap();
    writeln!(
        out,
        "# migration_throttle_batch = {}      # lazy migration batch size",
        mem.migration_throttle_batch
    )
    .unwrap();
    writeln!(out).unwrap();

    // ── [embedding] active essentials ────────────────────────────────────────
    writeln!(
        out,
        "# ---------------------------------------------------------------------------"
    )
    .unwrap();
    writeln!(
        out,
        "# [embedding] — embedding provider (OpenAI-compatible, Ollama-first)."
    )
    .unwrap();
    writeln!(out, "# Set model to your installed embedding model.").unwrap();
    writeln!(out, "# Run: ollama pull {}", emb.model).unwrap();
    writeln!(out, "[embedding]").unwrap();
    // `emb.base_url` is `Option<String>` and `EmbeddingConfig::default()` leaves it
    // `None` (REQ-A21, so it can inherit the root `base_url`) — the display text for
    // the generated file's active essential line comes from
    // `memory::config::d::emb_base_url()`, which wraps the same
    // `DEFAULT_OPENAI_BASE_URL` constant instead of a duplicated literal (B3).
    // COMMENTED, and that is the whole point of the line. `EmbeddingConfig::default()`
    // leaves `base_url` at `None` precisely so the embedder inherits the root endpoint
    // (REQ-A21); emitting it active pinned a value instead, and the two statements —
    // this comment and the line under it — used to contradict each other.
    //
    // The operator-visible cost of getting it wrong: run `magi init`, then point the root
    // `base_url` at a remote host. The agent and the trio move, the embedder silently keeps
    // talking to localhost, and nothing in the file looks wrong, because what it pins is a
    // real and valid endpoint.
    writeln!(
        out,
        "# Endpoint of the embedder. Commented = the root base_url; uncomment and edit it to embed\n\
         # somewhere else.\n\
         # base_url = \"{}\"",
        crate::memory::config::d::emb_base_url()
    )
    .unwrap();
    out.push_str(concat!(
        "# API key of the embedder: EMBEDDING_API_KEY, from the environment or
",
        "# `magi-rs vault set EMBEDDING_API_KEY`; never in this file. Without it the embedder uses the
",
        "# main key, OPENAI_API_KEY, as long as its endpoint has the root base_url's origin (scheme,
",
        "# host and port), and sends no key on any other origin.
",
    ));
    writeln!(
        out,
        "model    = \"{}\"  # CHANGE to your installed embedding model — run: ollama pull <model>",
        emb.model
    )
    .unwrap();
    writeln!(
        out,
        "dim      = {}              # 0 = autodetect the vector size from the first response",
        emb.dim
    )
    .unwrap();

    // ── [embedding] advanced knobs — commented ────────────────────────────────
    writeln!(out, "# --- Advanced [embedding] knobs ---").unwrap();
    writeln!(
        out,
        "# provider = \"{}\"             # embedding provider kind (openai-compatible)",
        emb.provider
    )
    .unwrap();
    writeln!(
        out,
        "# query_prefix = \"{}\"          # prefix applied to query text before embedding",
        emb.query_prefix
    )
    .unwrap();
    writeln!(
        out,
        "# document_prefix = \"{}\"       # prefix applied to stored text before embedding",
        emb.document_prefix
    )
    .unwrap();

    // ── [decision] (REQ-D06, REQ-D21), followed by its own fallbacks ──────────
    writeln!(out).unwrap();
    out.push_str(concat!(
        "# ---------------------------------------------------------------------------\n",
        "# [decision] — typed decisions from System One models (`magi decide`).\n",
    ));
    writeln!(out, "[decision]").unwrap();
    writeln!(
        out,
        "# Endpoint of the System One decision models. Commented = the root base_url; uncomment and\n\
         # edit it to use another one. The protocol path is derived from it: a base_url ending in /v1\n\
         # gets /systemone, any other gets /v1/systemone.\n\
         # base_url     = \"{}\"",
        DEFAULT_OPENAI_BASE_URL
    )
    .unwrap();
    out.push_str(concat!(
        "# API key of the decision models: DECISION_API_KEY, from the environment or\n",
        "# `magi-rs vault set DECISION_API_KEY`; never in this file. Without it `decide` uses the main\n",
        "# key, OPENAI_API_KEY, as long as its endpoint has the root base_url's origin (scheme, host\n",
        "# and port), and sends no key on any other origin.\n",
    ));
    writeln!(out, "# Primary decision model. Required in this section.").unwrap();
    writeln!(out, "model        = \"{}\"", SCAFFOLD_DECISION_MODEL).unwrap();
    out.push_str(
        "# To keep decisions local, replace the model above with \"clef-flash\" (ollama pull clef-flash).
",
    );
    writeln!(
        out,
        "# The {} thresholds below were calibrated for {}; the maintainer's calibration chose 0.75",
        SCAFFOLD_DECISION_MIN_CONFIDENCE, SCAFFOLD_DECISION_MODEL
    )
    .unwrap();
    writeln!(
        out,
        "# for clef-flash, so set min_confidence again, or re-measure it, after the swap."
    )
    .unwrap();
    writeln!(
        out,
        "# Per-attempt timeout in seconds (covers a local cold load). Optional, default {}.",
        DEFAULT_DECISION_TIMEOUT_SECS
    )
    .unwrap();
    out.push_str(concat!(
        "# `clef:cloud` runs in Ollama's cloud: it needs Ollama 0.40.5 or later and `ollama signin`,
",
        "# spends the Ollama account's quota, and sends each decision state to ollama.com, its secrets
",
        "# masked first. The fallback `nimble` runs locally; its cold load took 14.3 s (RTX 5060 Ti,
",
        "# 16 GB). Other hardware will differ.
",
    ));
    writeln!(out, "timeout_secs = {}", DEFAULT_DECISION_TIMEOUT_SECS).unwrap();
    writeln!(
        out,
        "# Ollama only. Optional: absent = not sent (server default). \"10m\", \"2h\", or -1 (keep loaded)."
    )
    .unwrap();
    writeln!(out, "# keep_alive = \"10m\"").unwrap();
    writeln!(
        out,
        "# Approval of the agent's `decide` tool. Optional, default {}.",
        DEFAULT_DECISION_AUTO_APPROVE
    )
    .unwrap();
    writeln!(out, "auto_approve = {}", DEFAULT_DECISION_AUTO_APPROVE).unwrap();
    writeln!(
        out,
        "# Largest consult, in bytes, whose mode is inferred with `decide`; larger consults go straight"
    )
    .unwrap();
    writeln!(
        out,
        "# to the main model. The line below sets {}. The {} threshold was calibrated on consults",
        SCAFFOLD_DECISION_MAX_STATE_BYTES, SCAFFOLD_DECISION_MIN_CONFIDENCE
    )
    .unwrap();
    writeln!(
        out,
        "# of up to 54742 bytes; {} keeps the earlier limit and bounds what leaves for ollama.com,",
        SCAFFOLD_DECISION_MAX_STATE_BYTES
    )
    .unwrap();
    writeln!(
        out,
        "# so keep it with the default {}.",
        SCAFFOLD_DECISION_MODEL
    )
    .unwrap();
    writeln!(
        out,
        "# Without the line the built-in default, {}, applies instead. With another hosted provider",
        DEFAULT_DECISION_MAX_STATE_BYTES
    )
    .unwrap();
    writeln!(
        out,
        "# (for example typesafe/jev-1.13 on OpenRouter), you may raise the value or delete the line."
    )
    .unwrap();
    writeln!(
        out,
        "max_state_bytes = {}",
        SCAFFOLD_DECISION_MAX_STATE_BYTES
    )
    .unwrap();
    out.push_str(concat!(
        "# Below this confidence the answer is discarded and the next model in the chain is tried. When the
",
        "# chain is exhausted, internal decisions fall back to the LLM and explicit calls return an error.
",
        "# Optional, per model; commenting it out disables the threshold (the top option is always taken).
",
        "# The value below comes from the maintainer's own calibration and may not fit your data or use
",
        "# case: measure on yours before relying on it.
",
    ));
    writeln!(out, "min_confidence = {}", SCAFFOLD_DECISION_MIN_CONFIDENCE).unwrap();
    out.push_str(concat!(
        "
",
        "# Ordered fallbacks on the SAME endpoint, tried after the primary fails.
",
    ));
    for model in SCAFFOLD_DECISION_FALLBACK_MODELS {
        writeln!(out, "[[decision.fallback]]").unwrap();
        writeln!(out, "model = \"{}\"", model).unwrap();
        writeln!(out, "min_confidence = {}", SCAFFOLD_DECISION_MIN_CONFIDENCE).unwrap();
        writeln!(out).unwrap();
    }
    out.push_str(concat!(
        "# --- Example: OpenRouter (hosted). Needs DECISION_API_KEY in the environment or
",
        "# --- `magi-rs vault set DECISION_API_KEY`. The key never goes in this file.
",
        "# --- Comment out the [decision] section above before uncommenting this one: a file holds one.
",
        "# [decision]
",
        "# base_url     = \"https://openrouter.ai/api/v1\"
",
        "# model        = \"typesafe/jev-1.13\"
",
        "# timeout_secs = 30
",
        "#
",
        "# [[decision.fallback]]
",
        "# model = \"togethercomputer/tev1-4b-experimental\"
",
        "#
",
        "# [[decision.fallback]]
",
        "# model = \"upstage/solar-decide\"
",
        "
",
    ));

    render_code_review_section(&mut out);
    out
}

/// Appends the `[code_review]` section: the default gate chain, active, with the private
/// alternative and the optional OpenRouter chain commented.
fn render_code_review_section(out: &mut String) {
    use std::fmt::Write as _;
    out.push_str(concat!(
        "# ---------------------------------------------------------------------------
",
        "# [code_review] - the false-positive gate of `magi code-review`: a System One model judges
",
        "# each finding with the code around it. Optional: without it this same chain applies.
",
        "[code_review]
",
        "# Endpoint of the gate's models. Commented = the root base_url; uncomment and edit it to
",
        "# use another one. The protocol path is derived as in [decision].
",
    ));
    writeln!(out, "# base_url = \"{}\"", DEFAULT_OPENAI_BASE_URL).unwrap();
    out.push_str(concat!(
        "# API key of the gate's models: CODE_REVIEW_API_KEY, from the environment or
",
        "# `magi-rs vault set CODE_REVIEW_API_KEY`; never in this file. Without it the gate uses the
",
        "# main key, OPENAI_API_KEY, only when its endpoint has the root base_url's origin.
",
        "# clef:cloud runs in Ollama's cloud: it needs Ollama 0.40.5 or later and `ollama signin`,
",
        "# spends your Ollama account's quota, and sends each judged finding with its code to
",
        "# ollama.com. To keep the code local, use the private alternative below.
",
    ));
    writeln!(out, "model          = \"{}\"", DEFAULT_CODE_REVIEW_MODEL).unwrap();
    out.push_str(concat!(
        "# A false_positive answer filters a finding only at or above this confidence. The values
",
        "# come from the maintainer's calibration of the gate's question and may not fit your code.
",
    ));
    writeln!(
        out,
        "min_confidence = {}",
        toml_f64(DEFAULT_CODE_REVIEW_MIN_CONFIDENCE)
    )
    .unwrap();
    writeln!(
        out,
        "# HTTP timeout of each gate call, in seconds. Optional, default {}.",
        DEFAULT_CODE_REVIEW_TIMEOUT_SECS
    )
    .unwrap();
    writeln!(out, "timeout_secs   = {}", DEFAULT_CODE_REVIEW_TIMEOUT_SECS).unwrap();
    out.push_str(concat!(
        "# Largest state sent per finding, in bytes. A larger one (a minified file, say) is never
",
        "# truncated: that finding passes unjudged.
",
    ));
    writeln!(
        out,
        "max_state_bytes = {}",
        DEFAULT_CODE_REVIEW_MAX_STATE_BYTES
    )
    .unwrap();
    writeln!(
        out,
        "# Approval of the agent's `code-review` tool. Optional, default {}.",
        DEFAULT_CODE_REVIEW_AUTO_APPROVE
    )
    .unwrap();
    writeln!(out, "auto_approve   = {}", DEFAULT_CODE_REVIEW_AUTO_APPROVE).unwrap();
    out.push_str(concat!(
        "# Optional rules files, paths relative to the workspace root. They live in the repository,\n",
        "# not in .magi/. Context is free Markdown sent to every batch; suppressions are TOML entries\n",
        "# for findings you already settled (format in docs/code-review.md). The --context and\n",
        "# --suppress options replace these two paths for one run.\n",
    ));
    writeln!(
        out,
        "# context_file  = \"{SCAFFOLD_CODE_REVIEW_CONTEXT_FILE}\""
    )
    .unwrap();
    writeln!(
        out,
        "# suppress_file = \"{SCAFFOLD_CODE_REVIEW_SUPPRESS_FILE}\""
    )
    .unwrap();
    out.push_str(
        "
# Ordered fallbacks on the SAME endpoint, tried after the primary fails.
",
    );
    for (model, min) in DEFAULT_CODE_REVIEW_FALLBACKS {
        writeln!(out, "[[code_review.fallback]]").unwrap();
        writeln!(out, "model = \"{}\"", model).unwrap();
        writeln!(out, "min_confidence = {}", toml_f64(min)).unwrap();
        writeln!(out).unwrap();
    }
    out.push_str(concat!(
        "# --- Private alternative: the local `clef` model (about 18 GB) at the head, same quality,
",
        "# --- and the gate's excerpts stay on this machine (the trio still gets each batch at its own
",
        "# --- endpoint: keeping all reviewed code local also needs a local [magi] trio).
",
        "# --- Replace the model line above with:
",
        "# model = \"clef\"
",
        "#
",
        "# --- Optional: OpenRouter (hosted), suited to high demand. Needs CODE_REVIEW_API_KEY.
",
        "# --- Comment out the [code_review] section above before uncommenting this one.
",
        "# [code_review]
",
        "# base_url       = \"https://openrouter.ai/api/v1\"
",
        "# model          = \"openai/gpt-6-luna-decisions\"
",
        "# min_confidence = 0.88
",
        "#
",
        "# [[code_review.fallback]]
",
        "# model = \"nace-ai/drex-v1.5\"
",
        "# min_confidence = 0.17
",
        "#
",
        "# [[code_review.fallback]]
",
        "# model = \"microsoft/microsoft-decision-1\"
",
        "# min_confidence = 0.68
",
    ));
}

/// Formats an `f64` for TOML, ensuring a decimal point is always present.
///
/// Rust's `Display` for whole-number floats omits the decimal (e.g. `1.0` →
/// `"1"`, `30.0` → `"30"`), which TOML would parse as integers. This helper
/// appends `.0` when the formatted string contains no `.` or exponent marker,
/// preserving correct TOML float semantics for generated config files.
fn toml_f64(v: f64) -> String {
    let s = format!("{}", v);
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{}.0", s)
    }
}

/// Whether to emit the no-config Ollama-defaults startup notice (RF-9): only when
/// the resolved backend speaks the `[openai]`-transport path (`Ollama` or
/// `OpenAiCompat` — REQ-A01b, they share the same `DEFAULT_OPENAI_*` constants this
/// notice interpolates) AND no `magi.toml` exists. Prevents a misleading "using Ollama
/// defaults" notice under `MAGI_PROVIDER=anthropic` with no file.
///
/// Task 4.1: took `&str` (compared against the legacy `"openai"` label) before the
/// vocabulary unification; now takes [`ProviderKind`] directly — the eighth and last of
/// the `provider_kind == "openai"` sites the migration retires.
#[must_use]
pub fn should_emit_default_notice(
    provider_kind: magi_rs::magi::kind::ProviderKind,
    magi_toml_exists: bool,
) -> bool {
    use magi_rs::magi::kind::ProviderKind;
    matches!(
        provider_kind,
        ProviderKind::Ollama | ProviderKind::OpenAiCompat
    ) && !magi_toml_exists
}

/// [`no_config_notice`] as the startup notice a surface pushes, level included.
///
/// # Returns
///
/// A `WARN` notice carrying [`no_config_notice`]'s text.
///
/// # Why the level lives here and not at the call site
///
/// It is a property of what the text says, and keeping it beside the text is what lets a
/// test read it. Neither surface decides it.
///
/// # Why `WARN` follows from RF-9
///
/// RF-9 is a never-silent requirement: the operator running without a `magi.toml` is told
/// which backend and which trio they are talking to. `INFO` cannot satisfy it, because
/// `ERROR` and `WARN` reach the screen while `INFO` goes only to the file (REQ-L19) — and
/// RF-9's own audience is the first run with no `.magi/` either. No workspace means no log
/// directory, no layer, and `emit_notices_into`'s no-subscriber branch, which applies that
/// same screen policy to the list: filed at `INFO` this notice reached **no mouth at all**
/// in exactly the state it exists for.
///
/// The `magi init` warning that state also produces does not stand in for it — that one
/// says there is no workspace, never which backend and which three models the defaults
/// picked. An operator can act on it, keep working, and still never learn what they are
/// talking to.
///
/// Nor is this "a configuration decision the user made and is being honoured", which is
/// what files a notice at `INFO`: no decision was made here, the default was chosen for
/// them. The cost is one extra line on screen for an operator with no `magi.toml`, and
/// only until they run `magi init`.
///
/// # Complexity
///
/// [`no_config_notice`]'s.
#[must_use]
pub fn no_config_startup_notice() -> magi_rs::notices::Notice {
    magi_rs::notices::Notice::warn(no_config_notice())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `[code_review]` table of `text`, from its header line to the first fallback entry.
    fn code_review_block(text: &str) -> &str {
        text.split("\n[code_review]\n")
            .nth(1)
            .expect("an active [code_review] header")
            .split("[[code_review.fallback]]")
            .next()
            .expect("the table before its fallbacks")
    }

    #[test]
    fn the_scaffold_shows_the_rules_file_keys_commented_in_the_code_review_table() {
        let text = render_default_magi_toml().replace('\r', "");
        let parsed: toml::Table = toml::from_str(&text).expect("scaffold parses");
        let section = parsed["code_review"].as_table().expect("[code_review]");
        assert!(
            section.get("context_file").is_none(),
            "context_file must be commented"
        );
        assert!(
            section.get("suppress_file").is_none(),
            "suppress_file must be commented"
        );
        let block = code_review_block(&text);
        for line in [
            format!("# context_file  = \"{SCAFFOLD_CODE_REVIEW_CONTEXT_FILE}\""),
            format!("# suppress_file = \"{SCAFFOLD_CODE_REVIEW_SUPPRESS_FILE}\""),
        ] {
            assert!(
                block.lines().any(|l| l == line),
                "missing `{line}` in:\n{block}"
            );
        }
        for flag in ["--context", "--suppress"] {
            assert!(
                block.contains(flag),
                "the comment names the {flag} override:\n{block}"
            );
        }
    }

    #[test]
    fn uncommenting_the_rules_file_keys_loads_them_into_the_effective_section() {
        let uncommented: String = render_default_magi_toml()
            .lines()
            .map(|l| {
                for key in ["# context_file", "# suppress_file"] {
                    if let Some(rest) = l.strip_prefix(key) {
                        return format!("{}{rest}", key.trim_start_matches("# "));
                    }
                }
                l.to_string()
            })
            .collect::<Vec<_>>()
            .join("\n");
        let cfg = crate::config::MagiConfig::from_toml_str(&uncommented)
            .expect("the uncommented scaffold must load");
        let section = cfg.effective_code_review();
        assert_eq!(
            section.context_file.as_deref(),
            Some(SCAFFOLD_CODE_REVIEW_CONTEXT_FILE)
        );
        assert_eq!(
            section.suppress_file.as_deref(),
            Some(SCAFFOLD_CODE_REVIEW_SUPPRESS_FILE)
        );
    }

    #[test]
    fn the_example_shows_the_rules_file_keys_commented_in_its_code_review_table() {
        let example = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/docs/magi.toml.example"
        ))
        .expect("docs/magi.toml.example must be readable")
        .replace('\r', "");
        let block = code_review_block(&example);
        for key in ["# context_file", "# suppress_file"] {
            assert!(
                block.lines().any(|l| l.starts_with(key) && l.contains('=')),
                "docs/magi.toml.example does not show `{key}` commented in [code_review]:\n{block}"
            );
        }
    }

    #[test]
    fn the_scaffold_writes_the_default_chain_and_the_private_alternative_commented() {
        let t = render_default_magi_toml();
        let parsed: toml::Table = toml::from_str(&t).expect("scaffold parses");
        assert_eq!(parsed["code_review"]["model"].as_str(), Some("clef:cloud"));
        assert!(
            t.contains("# model = \"clef\""),
            "private alternative missing"
        );
        assert!(
            t.contains("openai/gpt-6-luna-decisions"),
            "optional OpenRouter chain missing"
        );
        assert!(
            parsed["code_review"].get("base_url").is_none(),
            "base_url must be commented: the section inherits the root"
        );
        assert!(
            t.contains("# base_url ="),
            "the commented base_url line is missing"
        );
    }

    // ── Task 3d (E-E): the new [magi] keys in the scaffold ──────────────────────────────────

    /// The four new keys are SHOWN in the scaffold's [magi] section, commented, with their
    /// defaults — so an existing `.magi/magi.toml` needs no migration and a fresh one documents
    /// them.
    #[test]
    fn the_scaffold_shows_the_new_magi_keys_commented_with_their_defaults() {
        let scaffold = render_default_magi_toml();
        let lines: Vec<&str> = scaffold.lines().collect();
        let header = lines
            .iter()
            .position(|l| l.trim() == "[magi]")
            .expect("the scaffold declares [magi]");
        let section: Vec<&str> = lines[header + 1..]
            .iter()
            .take_while(|l| !l.trim_start().starts_with('['))
            .copied()
            .collect();
        let expected_prefixes = [
            "# reasoning = \"default\"".to_string(),
            format!("# max_tokens = {}", crate::DECLARED_COMPLETION_CAP),
            "# reasoning_trace = false".to_string(),
            "# reasoning_spelling = \"".to_string(),
        ];
        for prefix in &expected_prefixes {
            assert!(
                section
                    .iter()
                    .any(|l| l.trim_start().starts_with(prefix.as_str())),
                "[magi] must show `{prefix}` commented: {section:?}"
            );
        }
        for active in [
            "reasoning",
            "max_tokens",
            "reasoning_trace",
            "reasoning_spelling",
        ] {
            assert!(
                !section
                    .iter()
                    .any(|l| l.trim_start().starts_with(&format!("{active} "))
                        || l.trim_start().starts_with(&format!("{active}="))),
                "`{active}` must not be ACTIVE in the scaffold"
            );
        }
    }

    /// Uncommenting each shown line yields a file that loads and resolves to exactly the
    /// defaults the comments claim — the scaffold cannot advertise a value the product does not
    /// use.
    #[test]
    fn uncommenting_the_new_scaffold_keys_loads_and_resolves_to_the_defaults() {
        let uncommented: String = render_default_magi_toml()
            .lines()
            .map(|l| {
                let t = l.trim_start();
                for key in ["# reasoning = ", "# max_tokens = ", "# reasoning_trace = "] {
                    if let Some(rest) = t.strip_prefix(key) {
                        return format!("{}{rest}", key.trim_start_matches("# "));
                    }
                }
                l.to_string()
            })
            .collect::<Vec<_>>()
            .join("\n");
        let cfg = crate::config::MagiConfig::from_toml_str(&uncommented)
            .expect("the uncommented scaffold must load");
        assert_eq!(
            cfg.effective_reasoning(),
            magi_core::provider::ReasoningControl::default()
        );
        assert_eq!(
            cfg.magi().max_tokens,
            Some(i64::from(crate::DECLARED_COMPLETION_CAP))
        );
        assert_eq!(cfg.magi().reasoning_trace, Some(false));
    }

    /// The `max_tokens` comment tells the operator to raise `agent_timeout_secs` before raising
    /// the cap, so `[magi]` must show that key too — commented, at its default — or the
    /// instruction points at a key the file never names. Uncommenting it must load and resolve
    /// to the same default.
    #[test]
    fn the_scaffold_shows_the_agent_timeout_key_the_cap_comment_tells_the_operator_to_raise() {
        let scaffold = render_default_magi_toml();
        let shown = format!(
            "# agent_timeout_secs = {}",
            magi_rs::magi::AGENT_TIMEOUT_SECS
        );
        let lines: Vec<&str> = scaffold.lines().collect();
        let header = lines
            .iter()
            .position(|l| l.trim() == "[magi]")
            .expect("the scaffold declares [magi]");
        assert!(
            lines[header + 1..]
                .iter()
                .take_while(|l| !l.trim_start().starts_with('['))
                .any(|l| l.trim_start().starts_with(shown.as_str())),
            "[magi] must show `{shown}` commented"
        );
        let uncommented = scaffold.replace(&shown, &shown["# ".len()..]);
        let cfg = crate::config::MagiConfig::from_toml_str(&uncommented)
            .expect("the uncommented scaffold must load");
        assert_eq!(
            cfg.magi().agent_timeout_secs,
            Some(magi_rs::magi::AGENT_TIMEOUT_SECS)
        );
    }

    /// REQ-V42-4 / PM-S-12: the spelling's comment carries the accepted hazard — a rejected
    /// spelling is HTTP 400 and condemns the lineage for all three seats; verify first, and
    /// again after any provider-side model update.
    #[test]
    fn the_scaffold_warns_that_a_rejected_spelling_condemns_the_lineage() {
        let scaffold = render_default_magi_toml();
        let at = scaffold
            .find("# reasoning_spelling = \"")
            .expect("the spelling line is shown");
        // The comment block that precedes the line (up to the previous blank line) carries the
        // hazard; `rfind` on the text before it is char-boundary safe (ASCII needle).
        let before = &scaffold[..at];
        let block_start = before.rfind("\n\n").map_or(0, |i| i + 2);
        let block = &scaffold[block_start..at + 1];
        for needle in [
            "HTTP 400",
            "all three seats",
            "openai-compat",
            "model update",
        ] {
            assert!(block.contains(needle), "missing `{needle}` in:\n{block}");
        }
        for tag in magi_rs::magi::reasoning::VALID_REASONING_SPELLINGS.split(", ") {
            assert!(
                block.contains(tag),
                "the accepted spelling `{tag}` is not listed:\n{block}"
            );
        }
    }

    /// REQ-EE-4: the trace's comment states the declared residual and that it is off by
    /// default.
    #[test]
    fn the_scaffold_states_the_reasoning_trace_residual() {
        let scaffold = render_default_magi_toml();
        let at = scaffold
            .find("# reasoning_trace = false")
            .expect("the trace line is shown");
        let before = &scaffold[..at];
        let block_start = before.rfind("\n\n").map_or(0, |i| i + 2);
        let block = &scaffold[block_start..at + 1];
        for needle in [
            "cut attempts",
            "log",
            "32",
            "never registered",
            "off by default",
        ] {
            assert!(block.contains(needle), "missing `{needle}` in:\n{block}");
        }
    }

    #[test]
    fn test_default_constants_are_the_ollama_first_profile() {
        assert_eq!(DEFAULT_PROVIDER, "ollama");
        assert_eq!(DEFAULT_OPENAI_BASE_URL, "http://localhost:11434/v1");
        assert_eq!(DEFAULT_OPENAI_MODEL, "kimi-k2.6:cloud");
        // Melchior moved off qwen3.5:397b when Ollama retired it from its cloud (2026-09-25);
        // glm-5.3 is the substitute Ollama itself names for that tag.
        assert_eq!(DEFAULT_MAGI_MELCHIOR, "glm-5.3:cloud");
        // REQ-DEF-1 (v0.21.0): Balthasar moved off gpt-oss:120b, confirmed by replay B
        // (titular verdict, 22 612 tokens; `planning/milestones/replays-record.md`).
        assert_eq!(DEFAULT_MAGI_BALTHASAR, "kimi-k2.6:cloud");
        assert_eq!(DEFAULT_MAGI_CASPAR, "deepseek-v4-pro:cloud");
        assert_eq!(DEFAULT_ANTHROPIC_MODEL, "claude-sonnet-4-6");
    }

    /// The seat lineages are declared, never inferred (R-R03), so a model swap that forgets its
    /// lineage compiles and ships a seat whose halves disagree. Pin both halves together.
    #[test]
    fn the_default_seats_declare_three_distinct_lineages_matching_their_models() {
        assert_eq!(DEFAULT_MAGI_MELCHIOR_LINEAGE, "zhipu");
        assert_eq!(DEFAULT_MAGI_BALTHASAR_LINEAGE, "moonshot");
        assert_eq!(DEFAULT_MAGI_CASPAR_LINEAGE, "deepseek");
        let mut lineages = vec![
            DEFAULT_MAGI_MELCHIOR_LINEAGE,
            DEFAULT_MAGI_BALTHASAR_LINEAGE,
            DEFAULT_MAGI_CASPAR_LINEAGE,
        ];
        lineages.sort_unstable();
        lineages.dedup();
        assert_eq!(
            lineages.len(),
            3,
            "the default trio must span three failure domains"
        );
    }

    /// REQ-DEF-1 (v0.21.0): the scaffold pool, in rotation-preference order, is exactly the one
    /// the spec fixes — minimax-m3 → nemotron-3-super → gpt-oss:120b → mistral-large-4 →
    /// gemma4. The order is by measured strength in the think-quality experiment
    /// (`planning/experiments/think-quality-2026-09-23/`: 3.5, 3.0 and 2.5 of 5 seeded
    /// defects), with `mistral-large-4` (unmeasured against this product's prompts; it replaced
    /// `mistral-large-3:675b-cloud` in v0.27.1) and
    /// `gemma4` (the smoke harness's other inherited exclusion) closing it as last resorts.
    /// `gpt-oss:120b` enters with the `openai` lineage the Balthasar seat freed, and
    /// `kimi-k2.6` leaves because a seat now holds `moonshot`.
    ///
    /// **The v0.19.1 invariant "the pool leads with the principal" is RETIRED deliberately.**
    /// The principal model (`DEFAULT_OPENAI_MODEL`) now holds the Balthasar seat, so it cannot
    /// also be a pool entry: a pool entry in a seat's lineage covers one seat, not three
    /// (`the_scaffold_ships_an_active_pool_with_lineages_no_seat_has`). One tag as principal
    /// AND seat is ordinary configuration.
    ///
    /// MUTATIONS (required): swap any two pool entries ⇒ red on the order; put
    /// `("kimi-k2.6:cloud", "moonshot")` back at the head ⇒ red on the order and on the
    /// principal check.
    #[test]
    fn the_scaffold_pool_follows_the_measured_order_and_the_principal_holds_a_seat() {
        assert_eq!(
            DEFAULT_SCAFFOLD_POOL,
            [
                ("minimax-m3:cloud", "minimax"),
                ("nemotron-3-super:cloud", "nvidia"),
                ("gpt-oss:120b-cloud", "openai"),
                ("mistral-large-4:cloud", "mistral"),
                ("gemma4:cloud", "google"),
            ],
            "REQ-DEF-1 fixes the pool and its order"
        );
        assert_eq!(
            DEFAULT_MAGI_BALTHASAR, DEFAULT_OPENAI_MODEL,
            "the principal model also holds a seat (REQ-DEF-1)"
        );
        assert!(
            DEFAULT_SCAFFOLD_POOL
                .iter()
                .all(|(model, _)| *model != DEFAULT_OPENAI_MODEL),
            "a seated model is never also a pool entry"
        );
    }

    /// The gate `--timeout` the MS2 amendment recommends in `docs/` (2026-09-27): the exact
    /// value replay B ran with. A test-module constant, not a production one — nothing in the
    /// product reads it; the docs quote it and these tests hold the docs to it.
    const RECOMMENDED_GATE_TIMEOUT_SECS: u64 = 16_820;

    /// REQ-TUI-1 [MS2] and the MS2 amendment: the default per-mage ceiling derives a 700 s
    /// per-request client timeout — the clock basis the user chose on 2026-09-27 (kimi-k2.6's
    /// convergence in the think-quality experiment, ~658 s; replay B measured ≤ 531 s for the
    /// slowest seat in one evening slot, PM-S-8) — with the operation budget replay B ran
    /// under, and it is exactly the ceiling the recommended gate `--timeout` derives, so the
    /// gate and the TUI are documented with ONE number.
    ///
    /// MUTATIONS (required): `AGENT_TIMEOUT_SECS = 2_333` ⇒ red on the client timeout (699 s);
    /// `AGENT_TIMEOUT_SECS = 2_336` ⇒ red on the gate derivation.
    #[test]
    fn the_default_ceiling_covers_the_measured_convergence_and_is_the_gates() {
        let ceiling = magi_rs::magi::AGENT_TIMEOUT_SECS;
        assert_eq!(
            magi_rs::magi::derive_client_timeout(ceiling).as_secs(),
            700,
            "the default must derive the 700 s convergence clock"
        );
        assert_eq!(
            magi_rs::magi::derive_operation_budget(ceiling).as_secs(),
            1_401,
            "the operation budget replay B ran under"
        );
        // `retry_disabled` is `false` unless declared: the default keeps magi-core's retry.
        assert_eq!(
            magi_rs::magi::derive_ceiling_from_timeout(
                RECOMMENDED_GATE_TIMEOUT_SECS,
                DEFAULT_MAX_ROTATIONS,
                false
            ),
            ceiling,
            "the recommended gate --timeout must derive exactly the default ceiling"
        );
    }

    /// REQ-EE-5/REQ-TUI-1 [MS2], documentation half: `docs/REASONING-BUDGET.md` recommends the
    /// gate `--timeout` the MS2 amendment decided, and its "shipped defaults" fragment and its
    /// `max_tokens` key line write out the values THIS build ships. The fragment exists to be
    /// copied; a copy that pins last release's numbers silently undoes the release.
    ///
    /// MUTATIONS (required): delete the recommendation sentence ⇒ red on the needle; change
    /// `DECLARED_COMPLETION_CAP` or `AGENT_TIMEOUT_SECS` without the doc ⇒ red on the fragment.
    #[test]
    fn the_budget_doc_recommends_the_gate_timeout_and_writes_out_the_shipped_defaults() {
        let doc = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/docs/REASONING-BUDGET.md"
        ))
        .expect("docs/REASONING-BUDGET.md must be readable")
        .replace('\r', "");
        let recommended = format!("--timeout {RECOMMENDED_GATE_TIMEOUT_SECS}");
        assert!(
            doc.contains(&recommended),
            "the doc must recommend `{recommended}` for the gate"
        );
        for line in [
            format!("\n# max_tokens = {}  #", crate::DECLARED_COMPLETION_CAP),
            format!("\nmax_tokens = {}\n", crate::DECLARED_COMPLETION_CAP),
            format!(
                "\nagent_timeout_secs = {}\n",
                magi_rs::magi::AGENT_TIMEOUT_SECS
            ),
        ] {
            assert!(
                doc.contains(&line),
                "the doc must write out the shipped default `{}`",
                line.trim()
            );
        }
    }

    #[test]
    fn test_should_emit_default_notice_only_for_openai_without_file() {
        use magi_rs::magi::kind::ProviderKind;
        // Notice is for the no-config Ollama default ONLY: [openai]-transport + no magi.toml.
        assert!(should_emit_default_notice(ProviderKind::Ollama, false));
        assert!(should_emit_default_notice(
            ProviderKind::OpenAiCompat,
            false
        ));
        assert!(!should_emit_default_notice(ProviderKind::Ollama, true)); // file present
        assert!(!should_emit_default_notice(ProviderKind::Anthropic, false)); // env opt-in, no file
        assert!(!should_emit_default_notice(ProviderKind::Anthropic, true));
    }

    #[test]
    fn test_no_config_notice_interpolates_all_defaults() {
        // S-9: the notice is built from the constants (DRY), not hardcoded strings.
        let n = no_config_notice();
        assert!(n.contains(DEFAULT_OPENAI_BASE_URL));
        assert!(n.contains(DEFAULT_OPENAI_MODEL));
        assert!(n.contains(DEFAULT_MAGI_MELCHIOR));
        assert!(n.contains(DEFAULT_MAGI_BALTHASAR));
        assert!(n.contains(DEFAULT_MAGI_CASPAR));
    }

    #[test]
    fn test_render_default_magi_toml_interpolates_and_parses() {
        // S-12: rendered from constants (DRY) and valid TOML with provider="ollama".
        // Active [memory] and [embedding] sections must parse into real config values.
        let s = render_default_magi_toml();
        assert!(s.contains(DEFAULT_OPENAI_BASE_URL));
        assert!(s.contains(DEFAULT_OPENAI_MODEL));
        assert!(s.contains(DEFAULT_MAGI_MELCHIOR));
        assert!(s.contains(DEFAULT_MAGI_BALTHASAR));
        assert!(s.contains(DEFAULT_MAGI_CASPAR));
        let parsed = crate::config::MagiConfig::from_toml_str(&s).unwrap();
        assert_eq!(parsed.provider(), Some(DEFAULT_PROVIDER));
        assert_eq!(parsed.base_url(), Some(DEFAULT_OPENAI_BASE_URL));
        assert_eq!(
            parsed.magi().melchior_model.as_deref(),
            Some(DEFAULT_MAGI_MELCHIOR)
        );
        // Active [memory] section must parse into real values (not just commented stubs).
        assert_eq!(parsed.memory().mode, "selective");
        // Active [embedding] section must carry the current default model (DRY).
        assert_eq!(parsed.embedding().model, DEFAULT_EMBEDDING_MODEL);
    }

    /// SC-NEW: `render_default_magi_toml` must include active `[memory]` and
    /// `[embedding]` sections so users can edit the embedding model (the field most
    /// likely to cause a 404) without reading separate docs. Generated TOML must
    /// parse cleanly and the active sections must surface real config values.
    #[test]
    fn test_render_default_magi_toml_includes_memory_and_embedding_sections() {
        let s = render_default_magi_toml();
        // Active section headers must be present
        assert!(
            s.contains("[memory]"),
            "generated toml must contain an active [memory] section"
        );
        assert!(
            s.contains("[embedding]"),
            "generated toml must contain an active [embedding] section"
        );
        // Default embedding model must be shown so users know which model to pull
        assert!(
            s.contains(DEFAULT_EMBEDDING_MODEL),
            "generated toml must show the default embedding model ({DEFAULT_EMBEDDING_MODEL})"
        );
        // Active sections must not break TOML parsing and must parse into real values
        let parsed = crate::config::MagiConfig::from_toml_str(&s)
            .expect("render_default_magi_toml() must produce valid TOML");
        assert_eq!(
            parsed.provider(),
            Some(DEFAULT_PROVIDER),
            "parsed provider must be the value magi_init/render_default_magi_toml emits"
        );
        assert_eq!(
            parsed.memory().mode,
            "selective",
            "active [memory] section must parse mode as 'selective'"
        );
        assert_eq!(
            parsed.embedding().model,
            DEFAULT_EMBEDDING_MODEL,
            "active [embedding] section must parse model as the current default"
        );
    }

    /// Regression guard: every public field of `MemoryConfig` and `EmbeddingConfig`
    /// must appear — active or commented — in the generated TOML so a newly-added
    /// field that is forgotten in `render_default_magi_toml` fails this test
    /// immediately. Also confirms the commented advanced lines are inert (parse
    /// succeeds without them) and that active essentials parse to their defaults.
    #[test]
    fn test_render_default_magi_toml_covers_all_field_names() {
        let s = render_default_magi_toml();

        // ── MemoryConfig fields (all 31 must appear) ─────────────────────────
        let mem_fields = [
            "mode",
            "context_budget_tokens",
            "response_headroom_tokens",
            "safety_margin_ratio",
            "chars_per_token",
            "oversized_turn_policy",
            "top_k",
            "weight_similarity",
            "weight_recency",
            "weight_salience",
            "default_salience",
            "preference_salience",
            "protect_salience_threshold",
            "decay_half_life_days",
            "access_saturation_cap",
            "forget_strength_threshold",
            "evicted_retention_days",
            "max_records",
            "supersede_similarity_threshold",
            "distill_every_n_turns",
            "distill_on_session_close",
            "profile_max_tokens",
            "seed",
            "salience_markers",
            "index",
            "distill_max_batch_tokens",
            "supersede_max_candidate_pairs",
            "distill_enabled",
            "reembed_batch_size",
            "max_evictions_per_pass",
            "migration_throttle_batch",
        ];
        for field in &mem_fields {
            assert!(
                s.contains(field),
                "render_default_magi_toml() is missing MemoryConfig field: {field}"
            );
        }

        // ── EmbeddingConfig fields (all 6 must appear) ───────────────────────
        let emb_fields = [
            "query_prefix",
            "document_prefix",
            "base_url",
            "model",
            "dim",
        ];
        for field in &emb_fields {
            assert!(
                s.contains(field),
                "render_default_magi_toml() is missing EmbeddingConfig field: {field}"
            );
        }
        // The sixth field is checked by its commented line: a bare `provider` would be satisfied
        // by the root `provider = ...` key and could not see the embedding one go missing.
        assert!(
            s.contains("# provider = \""),
            "render_default_magi_toml() is missing EmbeddingConfig field: provider"
        );

        // The commented advanced lines must be inert — TOML parses correctly
        let parsed = crate::config::MagiConfig::from_toml_str(&s)
            .expect("render_default_magi_toml() must produce valid TOML (commented lines inert)");
        assert_eq!(parsed.memory().mode, "selective");
        assert_eq!(parsed.embedding().model, DEFAULT_EMBEDDING_MODEL);

        // S1 Loop 2 (Caspar): the embedding model was pinned against its constant and the other
        // two were not, so the scaffold could teach a model the project no longer defaults to
        // and nothing would say so. A scaffold that drifts from `defaults.rs` is worse than no
        // scaffold: it is documentation that looks authoritative and is wrong.
        assert_eq!(
            crate::config::resolve_openai_model(&parsed, None),
            DEFAULT_OPENAI_MODEL,
            "the scaffold's [openai].model must track defaults.rs, not a stale literal"
        );
        assert!(
            s.contains(DEFAULT_ANTHROPIC_MODEL),
            "and so must its [anthropic].model"
        );
    }

    /// SC-25: `docs/magi.toml.example` must contain no actual secret material.
    ///
    /// Checks that:
    /// - No TOML field named `api_key` (with underscore) is present — keys live in env vars or
    ///   the vault only (`env > vault`, REQ-V12), never in the config file.
    /// - No `sk-` prefix (Anthropic / OpenAI raw key format) appears anywhere.
    ///
    /// The word "key" in prose (e.g. "API keys NEVER live here") is allowed.
    ///
    /// **The positive control is not ceremony** (S1 Loop 2, Balthasar). Both assertions are
    /// ABSENCE claims, and an absence claim holds trivially against nothing: truncate the example
    /// to an empty file, or replace it with unrelated content, and this test stays green while
    /// the thing it guards has evaporated. So it first establishes that the file IS the artefact
    /// under test, then that the two predicates actually discriminate — a scanner that never
    /// fires is indistinguishable from a file that is clean.
    #[test]
    fn test_config_example_has_no_secret_material() {
        let s = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/docs/magi.toml.example"
        ))
        .unwrap();

        // Control 1: this is the real example, not an empty or unrelated file.
        assert!(
            s.contains("[magi]") && s.contains("melchior_lineage"),
            "precondition: the file scanned below must be the v0.13.0 example itself"
        );

        // The two scan predicates, defined ONCE so the control below and the real assertions
        // run the same code: a control that re-states the planted text instead of calling the
        // predicate is a tautology, and stays green when the predicate is broken.
        // A key ASSIGNMENT, active or commented (`api_key = ...`, `# openai_api_key = ...`): that
        // is what would put a credential in the file. Prose naming a variable such as the trio's
        // key does not assign anything and stays allowed, so each section can say which variable
        // holds its key.
        let names_an_api_key = |text: &str| {
            text.lines().any(|line| {
                let t = line.trim_start();
                let t = t.strip_prefix('#').unwrap_or(t).trim_start();
                t.split_once('=').is_some_and(|(key, _)| {
                    let key = key.trim();
                    !key.contains(' ') && key.to_lowercase().contains("api_key")
                })
            })
        };
        let carries_a_key_prefix = |text: &str| text.contains("sk-");

        // Control 2: each predicate fires on material that SHOULD be caught, planted into the
        // real example — otherwise the assertions below cannot tell a clean file from a scanner
        // that never fires.
        let planted_name = format!("{s}\napi_key = \"x\"\n");
        let planted_prefix = format!("{s}\n# sk-not-a-real-key\n");
        assert!(
            names_an_api_key(&planted_name),
            "the api_key predicate must fire on a planted field, or it detects nothing at all"
        );
        assert!(
            names_an_api_key(&format!(
                "{s}
# openai_api_key = \"x\"
"
            )),
            "a commented-out key assignment must be caught too"
        );
        assert!(
            !names_an_api_key(
                "# Set MAGI_API_KEY in the environment.
"
            ),
            "prose naming a key variable assigns nothing and must not be caught"
        );
        assert!(
            carries_a_key_prefix(&planted_prefix),
            "the sk- predicate must fire on a planted prefix, or it detects nothing at all"
        );

        assert!(
            !names_an_api_key(&s),
            "docs/magi.toml.example must not assign an api_key"
        );
        assert!(
            !carries_a_key_prefix(&s),
            "docs/magi.toml.example must not contain 'sk-' key prefix"
        );
    }

    /// SC-R34: `magi init` ships REAL rotation, not decorative.
    ///
    /// A commented pool next to an active `max_rotations` makes the operator believe they have a
    /// safety net while they fall back to no-rotation behaviour — the same shape of defect as a
    /// setting that is declared and never applied.
    #[test]
    fn the_scaffold_ships_an_active_pool_with_lineages_no_seat_has() {
        let scaffold = render_default_magi_toml();
        let cfg = crate::config::MagiConfig::from_toml_str(&scaffold)
            .expect("the scaffold must pass the very validation it teaches");

        let pool = cfg.fallback_pool();
        // DERIVED from the constant, never a literal. This assertion is about the pool being
        // emitted ACTIVE rather than commented — a hardcoded count made it fail for a second,
        // unrelated reason the moment the pool grew, and the message it printed then ("must be
        // ACTIVE, not commented out") described neither the change nor the real problem.
        assert_eq!(
            pool.len(),
            DEFAULT_SCAFFOLD_POOL.len(),
            "the pool must be ACTIVE, not commented out — every declared candidate has to \
             survive the round-trip through the generated file"
        );

        let seat_lineages = [
            DEFAULT_MAGI_MELCHIOR_LINEAGE,
            DEFAULT_MAGI_BALTHASAR_LINEAGE,
            DEFAULT_MAGI_CASPAR_LINEAGE,
        ];
        for entry in pool {
            assert!(
                !seat_lineages.contains(&entry.lineage.as_str()),
                "each pool entry must carry a label NO seat holds, so it covers all three: {entry:?}"
            );
        }

        assert_eq!(
            cfg.effective_max_rotations(),
            DEFAULT_MAX_ROTATIONS,
            "the scaffold must declare rotation, not leave it implicit"
        );
    }

    /// Active table headers of `toml_text` (`[x]`, `[x.y]`, `[[x.y]]`), in file order, with the
    /// brackets stripped. Commented headers such as `# [decision]` are not headers.
    ///
    /// Complexity: O(lines).
    fn active_table_headers(toml_text: &str) -> Vec<String> {
        toml_text
            .lines()
            .map(str::trim)
            .filter(|l| l.starts_with('['))
            .map(|l| l.trim_matches(|c| c == '[' || c == ']').to_string())
            .collect()
    }

    /// The lines that belong to the table `[name]` itself: from the line after its header up to
    /// the next active table header of any kind, so a sub-table or a pool closes it.
    ///
    /// Complexity: O(lines).
    ///
    /// # Panics
    /// When the scaffold has no `[name]` header.
    fn own_section_lines<'a>(toml_text: &'a str, name: &str) -> Vec<&'a str> {
        let header = format!("[{name}]");
        let lines: Vec<&str> = toml_text.lines().collect();
        let start = lines
            .iter()
            .position(|l| l.trim() == header)
            .unwrap_or_else(|| panic!("the scaffold must declare {header}"));
        lines[start + 1..]
            .iter()
            .take_while(|l| !l.trim_start().starts_with('['))
            .copied()
            .collect()
    }

    /// Every sub-table and every array of tables sits right after its parent's group: `[magi]`,
    /// then its own sub-tables and `[[magi.fallback]]` pool, before any other section starts.
    /// A pool parked at the end of the file, far from `[magi]`, is the layout this replaces.
    #[test]
    fn every_sub_table_follows_its_parent_section() {
        let headers = active_table_headers(&render_default_magi_toml());
        for (i, header) in headers.iter().enumerate() {
            let Some((parent, _)) = header.split_once('.') else {
                continue;
            };
            let previous = &headers[..i]
                .last()
                .unwrap_or_else(|| panic!("[{header}] cannot open the file"));
            let previous_parent = previous.split_once('.').map_or(previous.as_str(), |p| p.0);
            assert_eq!(
                previous_parent, parent,
                "[{header}] must follow [{parent}] or another of its sub-tables, not [{previous}]; \
                 headers: {headers:?}"
            );
        }
    }

    /// The three sections with an endpoint of their own each show their `base_url` COMMENTED:
    /// visible, so the operator knows the knob exists, and inactive, so the section inherits the
    /// root endpoint until someone uncomments it.
    #[test]
    fn every_endpoint_section_offers_its_base_url_commented() {
        let scaffold = render_default_magi_toml();
        for name in ["magi", "embedding", "decision"] {
            let section = own_section_lines(&scaffold, name);
            assert!(
                section
                    .iter()
                    .any(|l| l.trim_start().starts_with("# base_url")),
                "[{name}] must show a commented base_url line: {section:?}"
            );
            assert!(
                !section
                    .iter()
                    .any(|l| l.trim_start().starts_with("base_url")),
                "[{name}].base_url must stay commented so the section inherits the root: \
                 {section:?}"
            );
        }
    }

    /// Uncommenting a section's `base_url` line, and nothing else, gives a file that still loads
    /// and points that section at the root endpoint's value: the line is ready to edit.
    #[test]
    fn uncommenting_a_section_base_url_loads_and_sets_that_endpoint() {
        let scaffold = render_default_magi_toml();
        for name in ["magi", "embedding", "decision"] {
            let header = format!("[{name}]");
            let mut in_section = false;
            let mut uncommented = false;
            let edited: String = scaffold
                .lines()
                .map(|line| {
                    let t = line.trim_start();
                    if t.starts_with('[') {
                        in_section = t == header;
                    }
                    if in_section && !uncommented && t.starts_with("# base_url") {
                        uncommented = true;
                        let value = t.trim_start_matches("# ");
                        // Drop a trailing `# ...` note after the quoted value.
                        let end = value.rfind('"').map_or(value.len(), |i| i + 1);
                        return value[..end].to_string();
                    }
                    line.to_string()
                })
                .collect::<Vec<_>>()
                .join("\n");
            assert!(
                uncommented,
                "[{name}] has no commented base_url to uncomment"
            );
            crate::config::MagiConfig::from_toml_str(&edited)
                .unwrap_or_else(|e| panic!("uncommenting [{name}].base_url must load: {e}"));
            let table: toml::Table = toml::from_str(&edited).expect("parses");
            let value = table
                .get(name)
                .and_then(|s| s.get("base_url"))
                .and_then(toml::Value::as_str);
            assert_eq!(value, Some(DEFAULT_OPENAI_BASE_URL), "[{name}]");
        }
    }

    /// `[memory]` has no endpoint: the parser refuses a `base_url` there, so the section says
    /// where its endpoint lives instead of showing a line that would stop the program.
    #[test]
    fn the_memory_section_points_to_the_embedding_endpoint() {
        let scaffold = render_default_magi_toml();
        let section = own_section_lines(&scaffold, "memory");
        assert!(
            !section.iter().any(|l| l.contains("base_url =")),
            "[memory] accepts no base_url: {section:?}"
        );
        assert!(
            section
                .iter()
                // `endpoint` too: the `# [embedding] — ...` banner that opens the next section
                // also falls inside this range and must not satisfy the check.
                .any(|l| l.trim_start().starts_with('#')
                    && l.contains("[embedding]")
                    && l.contains("endpoint")),
            "[memory] must say its endpoint is [embedding]'s: {section:?}"
        );
    }

    /// Each endpoint section names the variable that holds its key and the main key it falls
    /// back to; the root names the main keys. The line that said the embedder reads
    /// `OPENAI_API_KEY` only predates per-section keys and must be gone.
    #[test]
    fn each_endpoint_section_names_its_key_and_the_main_key_it_falls_back_to() {
        let scaffold = render_default_magi_toml();
        for (name, own) in [
            ("magi", "MAGI_API_KEY"),
            ("embedding", "EMBEDDING_API_KEY"),
            ("decision", "DECISION_API_KEY"),
            ("code_review", "CODE_REVIEW_API_KEY"),
        ] {
            let text = own_section_lines(&scaffold, name).join("\n");
            for needle in [own, "OPENAI_API_KEY", "magi-rs vault set"] {
                assert!(text.contains(needle), "[{name}] must name {needle}: {text}");
            }
        }
        let root: String = scaffold
            .lines()
            .take_while(|l| !l.trim_start().starts_with('['))
            .collect::<Vec<_>>()
            .join("\n");
        for needle in ["OPENAI_API_KEY", "ANTHROPIC_API_KEY"] {
            assert!(root.contains(needle), "the root must name {needle}: {root}");
        }
        assert!(
            !scaffold.contains("OPENAI_API_KEY env only"),
            "stale embedder key line"
        );
    }

    /// The no-config startup notice must name every accepted `provider` value too.
    ///
    /// This is the MORE operator-visible of the two surfaces: it fires for whoever has not run
    /// `magi init`, which is exactly the person who never sees the scaffold comment. Naming
    /// only `anthropic` there left the `openai-compat` user — pointing at Groq, OpenRouter or a
    /// vLLM server — with no surface at all to learn the value from, while a wrong guess is a
    /// fatal parse error rather than a warning.
    #[test]
    fn the_no_config_notice_names_every_accepted_provider_value() {
        let notice = no_config_notice();
        for kind in magi_rs::magi::kind::ProviderKind::VOCABULARY {
            assert!(
                notice.contains(&kind.to_string()),
                "the no-config notice must name `{kind}`; it said: {notice:?}"
            );
        }
    }

    /// RF-9's notice is levelled for the mouth that exists in the state it exists for.
    ///
    /// **Not an assertion that it equals `WARN`.** What the requirement needs is that it
    /// reaches a human, and the predicate the production fallback applies to decide that is
    /// `partition_by_mouth` — so this drives that, and would still pass if RF-9 were one day
    /// judged an `ERROR`. Asserting the level as a literal would pin a decision instead of
    /// the property behind it.
    ///
    /// The state under test is the first run with no `.magi/`: no workspace, therefore no
    /// log directory and no layer, therefore the no-subscriber branch, which keeps only the
    /// screen half of the list and drops the rest on the floor. `INFO` put this notice in the
    /// half that is dropped.
    #[test]
    fn the_no_config_notice_is_levelled_for_the_mouth_a_first_run_has() {
        let (screen, file) = magi_rs::notices::partition_by_mouth(vec![no_config_startup_notice()]);
        assert!(
            file.is_empty(),
            "RF-9's notice went to the half whose only mouth is a log file, and the run it \
             is written for has no log file: {file:?}"
        );
        let text = screen
            .first()
            .map(|n| n.text.clone())
            .unwrap_or_else(|| "<nothing reached the screen half>".to_string());
        assert!(
            text.contains(DEFAULT_MAGI_MELCHIOR),
            "the operator must be told which trio the defaults picked for them, and the \
             `magi init` warning they also get says nothing about it: {text}"
        );
    }

    /// The line above `provider =` must NAME the three accepted values.
    ///
    /// The generated header only ever mentioned `anthropic` ("or set provider = \"anthropic\"
    /// to use Anthropic instead"), which reads as a binary choice and hides `openai-compat`
    /// entirely. An operator pointing at Groq or OpenRouter had no way to learn the value they
    /// needed from the file `magi init` handed them — and `deny_unknown_fields` makes a wrong
    /// guess a FATAL parse error, not a warning, so the cost of not knowing is a process that
    /// refuses to start.
    ///
    /// Asserted on the comment BLOCK, not on a trailing comment: a value at the end of a long
    /// line is the part a reader skips.
    #[test]
    fn the_scaffold_names_every_accepted_provider_value_above_the_key() {
        let scaffold = render_default_magi_toml();
        let lines: Vec<&str> = scaffold.lines().collect();
        let key = lines
            .iter()
            .position(|l| l.trim_start().starts_with("provider ="))
            .expect("the scaffold must declare provider");

        let preceding_comments: String = lines[..key]
            .iter()
            .rev()
            .take_while(|l| l.trim_start().starts_with('#'))
            .copied()
            .collect::<Vec<_>>()
            .join(
                "
",
            );

        for value in ["ollama", "openai-compat", "anthropic"] {
            assert!(
                preceding_comments.contains(value),
                "the comment above `provider =` must name `{value}`; it said:                  {preceding_comments:?}"
            );
        }
    }

    /// The scaffolded pool carries **five** candidates, matching the trio configuration this
    /// project ships alongside (`magi-ollama.toml`) rather than a shorter list of its own.
    ///
    /// The count is the point, and so is what could NOT be copied. `deepseek-v4-pro`/`deepseek`
    /// is foreign to that file's trio but is one of THIS project's three seats — model and
    /// lineage both — so it stays excluded from the pool. `gpt-oss`/`openai` returned to the pool
    /// in v0.21.0 (REQ-DEF-1): the seat that used to hold it (Balthasar) moved to
    /// `kimi-k2.6`/`moonshot`, freeing that lineage for the pool to cover all three seats again.
    /// Copying a seat's own lineage into the pool would cut its coverage from three seats to one
    /// and trip the duplicate-model notice.
    #[test]
    fn the_scaffolded_pool_has_five_candidates() {
        assert_eq!(
            DEFAULT_SCAFFOLD_POOL.len(),
            5,
            "the pool ships five candidates, like the trio configuration this project runs"
        );
    }

    /// The scaffold must leave `[embedding].base_url` **commented**, so the embedder inherits
    /// the root endpoint instead of pinning its own.
    ///
    /// This was a live defect, not a style preference. The generator emitted the key ACTIVE
    /// while the comment three lines above it in this same file explained that
    /// `EmbeddingConfig::default()` leaves it `None` "so it can inherit the root `base_url`" —
    /// the stated intent and the adjacent line disagreeing, which is the shape of defect this
    /// codebase keeps paying for.
    ///
    /// What it cost the operator: `magi init`, then point the root `base_url` at a remote host.
    /// The main agent and the trio move; the embedder silently keeps talking to localhost, and
    /// nothing in the file looks wrong because the value it pins is a real, valid endpoint.
    #[test]
    fn the_scaffold_leaves_the_embedding_endpoint_commented_so_it_inherits() {
        let scaffold = render_default_magi_toml();

        // Located by WHOLE LINE, never by substring. The scaffold also emits a COMMENT
        // mentioning `[embedding]` before the real header, so `split("[embedding]")` lands in
        // the gap between the two and inspects a span holding no keys at all — which reads as
        // a passing test right up until the moment it has to catch something.
        let lines: Vec<&str> = scaffold.lines().collect();
        let header = lines
            .iter()
            .position(|l| l.trim() == "[embedding]")
            .expect("the scaffold must declare an [embedding] section");
        let section: Vec<&str> = lines[header + 1..]
            .iter()
            .take_while(|l| !l.trim_start().starts_with('['))
            .copied()
            .collect();

        for line in &section {
            let t = line.trim();
            assert!(
                !t.starts_with("base_url"),
                "[embedding].base_url must be commented out, not active — an active value \
                 overrides the root endpoint and stops inheriting it: {t}"
            );
        }
        assert!(
            section.iter().any(|l| l.trim().starts_with("# base_url")),
            "the key must still be SHOWN, commented: a knob the operator cannot see is a knob \
             they will not know exists. Section was: {section:?}"
        );
    }

    // ── Task 15 (REQ-V42-7 / spec §0.1): scaffold and reference stay in sync ────────────────

    /// Keys declared in the `[magi]` table of `toml_text`, ACTIVE or COMMENTED, in first-seen order,
    /// deduplicated.
    ///
    /// A key line is `^\s*#?\s*([a-z][a-z0-9_]*)\s*=` inside the `[magi]` table. The table opens at
    /// the line `[magi]` exactly and closes at the next line whose first non-blank character is `[`
    /// (`[magi.complexity]`, `[[magi.fallback]]`, `[memory]`, ...). A commented table header such as
    /// `# [memory] — ...` does not close it. Prose comments do not match because the pattern needs an
    /// identifier immediately followed by `=`.
    ///
    /// Complexity: O(lines), once per test.
    ///
    /// # Arguments
    /// * `toml_text` - the file text, already stripped of `\r`.
    ///
    /// # Returns
    /// The key names; empty when there is no `[magi]` table.
    fn magi_table_keys(toml_text: &str) -> Vec<String> {
        let mut keys = Vec::new();
        let mut in_magi = false;
        for line in toml_text.lines() {
            let trimmed = line.trim_start();
            if trimmed == "[magi]" {
                in_magi = true;
                continue;
            }
            if !in_magi {
                continue;
            }
            if trimmed.starts_with('[') {
                break;
            }
            // Strip at most one leading `#` (and the whitespace around it) so both an active
            // key line and a commented one reduce to the same "identifier = " shape; a line
            // that is prose (no `=` right after the identifier) never matches at all.
            let candidate = trimmed.strip_prefix('#').unwrap_or(trimmed).trim_start();
            let ident_end = candidate
                .char_indices()
                .find(|(i, c)| {
                    if *i == 0 {
                        !(c.is_ascii_lowercase() || *c == '_')
                    } else {
                        !(c.is_ascii_lowercase() || c.is_ascii_digit() || *c == '_')
                    }
                })
                .map_or(candidate.len(), |(i, _)| i);
            if ident_end == 0 {
                continue;
            }
            let ident = &candidate[..ident_end];
            let rest = candidate[ident_end..].trim_start();
            if !rest.starts_with('=') {
                continue;
            }
            if !keys.iter().any(|k| k == ident) {
                keys.push(ident.to_string());
            }
        }
        keys
    }

    /// REQ-V42-7 / spec §0.1: every `[magi]` key the scaffold writes, active or commented, is
    /// documented in `docs/magi.toml.example`, the annotated reference the README tells operators
    /// to copy.
    ///
    /// Derived from `render_default_magi_toml()` rather than from a hand-written list, so a key
    /// that reaches the scaffold without reaching the reference turns this red, whichever task
    /// added it. The file is read at run time and `\r` is stripped, so a CRLF checkout and an LF
    /// one give the same answer.
    #[test]
    fn the_example_documents_every_magi_key_the_scaffold_writes() {
        let example = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/docs/magi.toml.example"
        ))
        .expect("docs/magi.toml.example must be readable")
        .replace('\r', "");
        let scaffold = render_default_magi_toml().replace('\r', "");

        let scaffolded = magi_table_keys(&scaffold);
        assert!(
            !scaffolded.is_empty(),
            "the scaffold's [magi] table yielded no keys, so this check would hold over nothing"
        );
        let documented = magi_table_keys(&example);
        let missing: Vec<&String> = scaffolded
            .iter()
            .filter(|key| !documented.contains(key))
            .collect();
        assert!(
            missing.is_empty(),
            "docs/magi.toml.example does not document these [magi] keys the scaffold writes: \
             {missing:?}"
        );
    }

    /// The four keys v0.20.0 adds to `[magi]` reach BOTH the scaffold and the reference.
    ///
    /// The derived test above cannot see a key that never reached the scaffold in the first place,
    /// because both of its sides would lack it. This pins the milestone's own four, by name, on
    /// both sides. `agent_timeout_secs` is not in the list: it already existed, and only its range
    /// changed.
    #[test]
    fn the_v0_20_magi_keys_reach_the_scaffold_and_the_example() {
        const V0_20_MAGI_KEYS: [&str; 4] = [
            "reasoning",
            "reasoning_spelling",
            "max_tokens",
            "reasoning_trace",
        ];
        let example = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/docs/magi.toml.example"
        ))
        .expect("docs/magi.toml.example must be readable")
        .replace('\r', "");
        let scaffolded = magi_table_keys(&render_default_magi_toml().replace('\r', ""));
        let documented = magi_table_keys(&example);
        for key in V0_20_MAGI_KEYS {
            assert!(
                scaffolded.iter().any(|k| k == key),
                "the scaffold's [magi] table does not declare `{key}` (spec §0.1: every new key \
                 is written commented out with its default) -- the task that added the key owes it"
            );
            assert!(
                documented.iter().any(|k| k == key),
                "docs/magi.toml.example's [magi] table does not document `{key}`"
            );
        }
    }

    /// The helper reads active and commented keys of `[magi]` only, and stops at the next table.
    ///
    /// Test code gets a test here because a helper that answers too little makes both tests above
    /// vacuous, and one that answers too much, by reading `[[magi.fallback]]` or `[memory]`, makes
    /// them demand documentation for keys `[magi]` does not have.
    #[test]
    fn magi_table_keys_reads_active_and_commented_keys_of_the_magi_table_only() {
        let text = "provider = \"ollama\"\n\
                    [magi]\n\
                    melchior_model = \"a\"\n\
                    # The failure domain of each model. Declared, never inferred.\n\
                    # reasoning = \"default\"   # default | disabled | enabled\n\
                    #reasoning_trace = false\n\
                    melchior_model = \"again\"\n\
                    # [memory] - a commented header does not close the table\n\
                    max_rotations = 2\n\
                    [magi.complexity]\n\
                    code_review = 200\n\
                    [[magi.fallback]]\n\
                    model = \"x\"\n\
                    lineage = \"y\"\n";
        assert_eq!(
            magi_table_keys(text),
            vec![
                "melchior_model".to_string(),
                "reasoning".to_string(),
                "reasoning_trace".to_string(),
                "max_rotations".to_string(),
            ]
        );
        assert!(magi_table_keys("provider = \"ollama\"\n").is_empty());
    }

    #[test]
    fn the_default_decision_section_is_the_scaffold_chain() {
        let d = default_decision_section();
        assert_eq!(d.model, "clef:cloud");
        assert_eq!(
            d.fallback
                .iter()
                .map(|f| f.model.as_str())
                .collect::<Vec<_>>(),
            vec!["nimble"]
        );
        assert_eq!(d.timeout_secs, Some(DEFAULT_DECISION_TIMEOUT_SECS));
        assert_eq!(d.auto_approve, Some(DEFAULT_DECISION_AUTO_APPROVE));
        assert_eq!(d.base_url, None, "absent = inherit the root base_url");
        assert_eq!(d.validate(), Ok(()));
    }

    fn scaffold_decision() -> toml::Table {
        let text = render_default_magi_toml();
        let table: toml::Table = toml::from_str(&text).expect("the scaffold parses");
        table
            .get("decision")
            .and_then(toml::Value::as_table)
            .cloned()
            .expect("the scaffold declares an ACTIVE [decision] section (REQ-D06)")
    }

    #[test]
    fn the_scaffold_declares_the_default_decision_chain_active() {
        let d = scaffold_decision();
        assert_eq!(
            d.get("model").and_then(toml::Value::as_str),
            Some("clef:cloud")
        );
        assert_eq!(
            d.get("timeout_secs").and_then(toml::Value::as_integer),
            Some(120)
        );
        assert_eq!(
            d.get("auto_approve").and_then(toml::Value::as_bool),
            Some(true)
        );
        assert!(
            d.get("keep_alive").is_none(),
            "keep_alive stays commented (REQ-D01)"
        );
        assert!(
            d.get("min_confidence").is_some(),
            "the calibrated threshold is active in the scaffold (REQ-D24)"
        );
        let fallbacks: Vec<&str> = d
            .get("fallback")
            .and_then(toml::Value::as_array)
            .expect("fallbacks")
            .iter()
            .filter_map(|f| f.get("model").and_then(toml::Value::as_str))
            .collect();
        assert_eq!(fallbacks, vec!["nimble"]);
        let section: magi_rs::decision::DecisionSection = d
            .try_into()
            .expect("the scaffold section deserializes into the lib type");
        assert_eq!(section.validate(), Ok(()));
    }

    #[test]
    fn the_scaffold_names_clef_cloud_with_nimble_as_its_fallback() {
        let d = scaffold_decision();
        assert_eq!(
            d.get("model").and_then(toml::Value::as_str),
            Some("clef:cloud")
        );
        let fallbacks: Vec<&str> = d
            .get("fallback")
            .and_then(toml::Value::as_array)
            .expect("fallbacks")
            .iter()
            .filter_map(|f| f.get("model").and_then(toml::Value::as_str))
            .collect();
        assert_eq!(fallbacks, vec!["nimble"]);
        assert_eq!(
            d.get("min_confidence").and_then(toml::Value::as_float),
            Some(SCAFFOLD_DECISION_MIN_CONFIDENCE)
        );
        assert_eq!(
            d.get("max_state_bytes").and_then(toml::Value::as_integer),
            Some(i64::try_from(SCAFFOLD_DECISION_MAX_STATE_BYTES).expect("fits"))
        );
    }

    #[test]
    fn the_built_in_defaults_never_carry_a_threshold() {
        let d = default_decision_section();
        assert_eq!(d.min_confidence, None);
        assert!(d.fallback.iter().all(|f| f.min_confidence.is_none()));
    }

    #[test]
    fn the_scaffold_comment_states_the_cloud_egress_and_the_fallback_cold_load() {
        let text = render_default_magi_toml();
        assert!(
            text.contains("each decision state to ollama.com"),
            "the cloud requirements are written next to timeout_secs"
        );
        assert!(
            text.contains("14.3 s"),
            "the measured cold load of the fallback is written next to timeout_secs"
        );
    }

    #[test]
    fn the_scaffold_keeps_the_openrouter_example_commented() {
        let text = render_default_magi_toml();
        for line in text.lines().filter(|l| l.contains("openrouter")) {
            assert!(
                line.trim_start().starts_with('#'),
                "must be commented: {line}"
            );
        }
        assert!(
            text.contains("may not fit your data"),
            "the calibration warning is in the file"
        );
        assert!(text.contains("https://openrouter.ai/api/v1"));
        assert!(text.contains("magi-rs vault set DECISION_API_KEY"));
        assert!(text.contains("typesafe/jev-1.13"));
    }

    #[test]
    fn the_scaffold_activates_the_calibrated_threshold_on_every_chain_entry() {
        let d = scaffold_decision();
        assert_eq!(
            d.get("min_confidence").and_then(toml::Value::as_float),
            Some(0.85),
            "the primary carries an active threshold"
        );
        let fallbacks = d
            .get("fallback")
            .and_then(toml::Value::as_array)
            .expect("fallbacks");
        assert_eq!(fallbacks.len(), 1);
        for entry in fallbacks {
            assert_eq!(
                entry.get("min_confidence").and_then(toml::Value::as_float),
                Some(0.85),
                "every fallback carries the same active threshold"
            );
        }
        let models: Vec<&str> = fallbacks
            .iter()
            .filter_map(|f| f.get("model").and_then(toml::Value::as_str))
            .collect();
        assert_eq!(models, vec!["nimble"], "the chain is clef:cloud -> nimble");
        assert!(
            render_default_magi_toml().contains("commenting it out disables"),
            "the file says how to switch the threshold off"
        );
        assert!(
            render_default_magi_toml().contains("bounds what leaves for ollama.com"),
            "the file says the state limit bounds what leaves for ollama.com"
        );
    }

    #[test]
    fn the_built_in_defaults_carry_the_hosted_state_limit() {
        assert_eq!(default_decision_section().max_state_bytes, Some(128_000));
    }

    #[test]
    fn the_scaffold_writes_an_active_state_limit_within_the_calibrated_sizes() {
        let d = scaffold_decision();
        assert_eq!(
            d.get("max_state_bytes").and_then(toml::Value::as_integer),
            Some(61_000),
            "the scaffold limit is active and bounds the states the threshold was calibrated on"
        );
        let text = render_default_magi_toml();
        let comment_names_the_hosted_default = text
            .lines()
            .filter(|l| l.trim_start().starts_with('#'))
            .any(|l| l.contains("128000"));
        assert!(
            comment_names_the_hosted_default,
            "a comment tells the operator the built-in default for hosted models"
        );
        let section: magi_rs::decision::DecisionSection = d
            .try_into()
            .expect("the scaffold section deserializes into the lib type");
        assert_eq!(section.max_state_bytes, Some(61_000));
    }

    #[test]
    fn the_scaffolded_toml_loads_with_the_calibrated_state_limit() {
        let cfg = crate::config::MagiConfig::from_toml_str(&render_default_magi_toml())
            .expect("the scaffold loads");
        assert_eq!(cfg.effective_decision().max_state_bytes, Some(61_000));
    }

    #[test]
    fn the_built_in_defaults_hide_no_threshold_in_code() {
        let d = default_decision_section();
        assert_eq!(d.min_confidence, None);
        assert!(d.fallback.iter().all(|f| f.min_confidence.is_none()));
        assert_eq!(d.fallback.len(), 1);
    }

    #[test]
    fn no_scaffold_comment_carries_a_run_of_spaces_inside_its_prose() {
        for line in render_default_magi_toml().lines() {
            // Prose comments open with `# `; the aligned provider table opens with `#   `.
            let Some(prose) = line.trim_start().strip_prefix("# ") else {
                continue;
            };
            if prose.starts_with(' ') {
                continue;
            }
            if let Some((_, after_first_word)) = prose.split_once(' ') {
                // A commented-out `key     = value` line keeps its column alignment on purpose.
                if after_first_word.trim_start().starts_with('=') {
                    continue;
                }
                assert!(
                    !after_first_word.contains("   "),
                    "a comment has a run of spaces: {line}"
                );
            }
        }
    }
}
