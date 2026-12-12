// Author: Julian Bolivar
// Version: 0.28.0
// Date: 2026-12-12

// The strict lint set of `src/logging/`, applied HERE because this file
// implements `NoticeSink` and its contract says an implementation must not
// panic. `Cargo.toml` sets `panic = "abort"` in release, so a panicking sink
// kills the process — and a contract stated in a rustdoc that no lint enforces
// in the file where it is violated is a convention, not a guarantee.
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
#![cfg_attr(not(test), deny(clippy::expect_used))]
#![cfg_attr(not(test), deny(clippy::panic))]

//! This module implements the Terminal User Interface using Ratatui.

use crate::agent::{Agent, AgentRunConfig, ApprovalRequest, StreamPiece};
use crossterm::{
    event::{
        self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, Event, KeyCode,
        KeyEventKind, KeyModifiers,
    },
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use magi_core::error::MagiError;
use magi_core::provider::CompletionConfig;
use magi_core::reporting::MagiReport;
use magi_core::schema::Mode;
use magi_rs::decision::protocol::parse_decide_input;
use magi_rs::decision::{Answer, Decision, DecisionClient, DecisionError, DecisionRequest};
use magi_rs::magi::kind::ProviderKind;
use magi_rs::magi::mode::{
    normalize_label, resolve_mode_guarded, ModeClassifier, ModeError, ModeResolution, ModeSources,
};
use magi_rs::notices::{emit_notices_into, Notice};
use magi_rs::redact::redact_foreign_error;
use magi_rs::vault::{SecretStore, VaultError};
use ratatui::{
    backend::{Backend, CrosstermBackend},
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    text::{Line, Span, Text},
    widgets::{Block, Borders, List, ListItem, ListState, Paragraph},
    Frame, Terminal,
};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// A vault-backed secret store shared with `main.rs`, used by the `/login`
/// and `/logout` handlers. `None` in an ephemeral (no-persistence) session.
///
/// The concrete `VaultStore` behind this trait object is `Send` but
/// deliberately **not** `Sync` (its mask rotates on every access); the
/// `Mutex` supplies the exclusion `Mutex<T>: Sync` requires of `T: Send`.
pub type SharedSecretStore = Arc<Mutex<dyn SecretStore + Send>>;

/// The last-resort mouth for startup notices when NO logging layer exists.
///
/// # Why the terminal cannot use `stderr` for this
///
/// `init_logging` is guarded on a discovered `.magi/` workspace, so a session
/// started outside one installs no subscriber and
/// [`magi_rs::notices::emit_notices_into`] takes its fallback branch. Writing
/// to `stderr` there puts the lines on the PRIMARY buffer, which
/// `EnterAlternateScreen` swaps out immediately afterwards — so the one message
/// that case exists to deliver, "no `.magi/` state directory found — run
/// `magi init`", is written and hidden in the same breath, and reappears only
/// once the user quits. This writes into the transcript instead, where the
/// layer's screen branch would have put it.
///
/// The screen POLICY is not re-implemented here: `emit_notices_into` has
/// already ordered, deduplicated and filtered to `WARN` and above by the time
/// anything reaches this writer.
struct NoticeTranscript {
    /// The response channel `run_app` drains into the message list.
    tx: mpsc::Sender<AgentResponse>,
    /// Bytes seen since the last newline. `emit_notices_into` writes one
    /// `writeln!` per notice, so this is normally empty between notices; it
    /// exists because `Write` may be handed any split of the bytes and a
    /// notice cut across two calls must not become two lines.
    partial: Vec<u8>,
}

impl NoticeTranscript {
    /// Wraps the response channel as a `Write`.
    fn new(tx: mpsc::Sender<AgentResponse>) -> Self {
        Self {
            tx,
            partial: Vec::new(),
        }
    }

    /// Audits one finished line, then puts it — and any alarm it raised — in
    /// the transcript.
    ///
    /// **The audit is HERE, at the boundary, and not only upstream** (MS2 gate
    /// S4 finding 1). REQ-L48's mechanism is that every sink takes an
    /// [`Audited`](magi_rs::logging::auditor::Audited), so handing one a raw
    /// `String` does not compile — and a `&str` written to an `io::Write` is
    /// the one shape that escapes it. This writer is exactly that shape, and
    /// what it writes into is worse than a screen: in Selection mode `y` copies
    /// a message to the system CLIPBOARD, so a credential reaching the
    /// transcript is exfiltration rather than a corrupted frame.
    ///
    /// The one producer today ([`emit_notices_into`]) audits before it writes,
    /// so this is a second pass over already-masked text and finds nothing —
    /// which is the point: it costs a scan of a startup line and it does not
    /// depend on a caller in another crate keeping a promise. Nothing here is
    /// static; a startup notice carries a resolved `base_url`, an error chain
    /// or a vault entry name.
    ///
    /// **The alarm travels with the masking — both, never one.** Its target is
    /// this writer's own, so an alarm the producer already raised at ITS target
    /// is not swallowed by the latch: if a value reached the clipboard, that is
    /// a second place worth naming. The loop terminates by the auditor's own
    /// bookkeeping — `alarm` latches `(secret, target)` and the target is fixed
    /// here, so each pass must find a secret not yet latched at it, and the
    /// registered set is finite.
    ///
    /// # Complexity
    ///
    /// `O(k*n)` — the auditor's, over one line.
    fn line(&self, text: String) {
        for line in audit_for_transcript(&text) {
            self.deliver(line);
        }
    }

    /// Sends one already-audited line down the response channel.
    ///
    /// `try_send` cannot fail in practice at the one call site: this runs
    /// before `run_app`, so the receiver is alive and the 100-slot channel is
    /// empty.
    ///
    /// **What the fallback actually costs, said plainly** (MS2 gate S4 third
    /// pass, Caspar). "`stderr` is still correct here" was too kind to it. This
    /// runs before `EnterAlternateScreen`, so the write lands on the PRIMARY
    /// buffer — the one the alternate screen covers a moment later and does not
    /// uncover until the user quits. Nothing is corrupted, because there is no
    /// frame yet; but the line is written and hidden in the same breath, which
    /// is the very defect this whole type exists to fix for the startup list.
    /// So the fallback is a degradation to a mouth that will be looked at
    /// AFTER the session rather than during it — not silence, and not the
    /// screen either.
    ///
    /// **Not closed, and the reason is the branch, not the cost.** The
    /// deferral that would close it is [`TuiNoticeSink`]'s `PendingNotices`,
    /// which means giving this writer a second queue and `run_tui_ext` a second
    /// thing to flush. It would buy that for a branch reachable only if a
    /// 100-slot channel created two statements earlier, whose receiver this
    /// function's own caller is holding, were already full or already closed.
    /// A queue for a state that cannot arise is machinery to maintain and
    /// nothing to show for it; the honest move is to name what the branch does
    /// if it ever fires.
    fn deliver(&self, text: String) {
        if let Err(mpsc::error::TrySendError::Full(AgentResponse::Notice(text)))
        | Err(mpsc::error::TrySendError::Closed(AgentResponse::Notice(text))) =
            self.tx.try_send(AgentResponse::Notice(text))
        {
            eprintln!("{text}");
        }
    }
}

/// Where an alarm raised by [`NoticeTranscript`]'s own audit says it happened.
///
/// Its own, not the producer's: the latch is keyed by `(secret, target)`, so
/// sharing a target with `emit_notices_into` would silence the alarm that says
/// the value also reached a surface the user can copy out of.
const TRANSCRIPT_TARGET: &str = "magi_rs::tui::transcript";

/// Audits one line bound for the transcript, and renders any alarm it raised.
///
/// **Every line the transcript holds passes through here, whichever door it came
/// in by** (MS2 gate S4 second pass, Caspar). [`NoticeTranscript`] was the first
/// door and carried this logic inline; `run_app`'s drain loop is the second and
/// carried none, so the two were never one rule. They are now, because the
/// transcript is a single object with a single property: in Selection mode `y`
/// copies a message to the system CLIPBOARD and Visual mode copies any slice of
/// one, so an unmasked value in it is exfiltration, not a corrupted frame.
///
/// **That sentence was false when it was written, on the arms that matter
/// most** (MS2 gate S4 third pass, all three seats). `AgentResponse::Text` and
/// both delta arms were exempt, on the reasoning that model output is
/// `Agent::sanitize_text`'s business — and `sanitize_text` strips ANSI escapes
/// and control characters and consults no auditor, so it masks nothing. The
/// exemption is gone. The streamed arms reach this through
/// [`refresh_stream_audit`] rather than through [`apply_response`], because a
/// credential leaves a model one token at a time and only the assembled turn
/// can be scanned for it; every other arm calls this directly.
///
/// **The alarm travels with the masking — both, never one.** Its target is the
/// transcript's own, so an alarm the producer already raised at ITS target is
/// not swallowed by the auditor's latch: a value that reached the clipboard is
/// a second place worth naming. The loop terminates by that same bookkeeping —
/// `alarm` latches `(secret, target)` and the target is fixed here, so each pass
/// must find a secret not yet latched at it, and the registered set is finite.
///
/// A second pass over text a producer already masked finds nothing, which is the
/// point: it costs one scan and it does not depend on a caller in another crate
/// keeping a promise.
///
/// # Parameters
///
/// * `text` — the line as its producer composed it.
///
/// # Returns
///
/// The masked line first, then one line per alarm raised, in order.
///
/// # Complexity
///
/// `O(k*n)` — the auditor's, over one line.
fn audit_for_transcript(text: &str) -> Vec<String> {
    let auditor = magi_rs::logging::process_auditor();
    let (audited, alarm) = auditor.audit(text, TRANSCRIPT_TARGET, None, NO_RESERVATION);
    let mut out = vec![audited.as_str().to_string()];
    let mut pending = alarm;
    while let Some(raised) = pending {
        let rendered = magi_rs::logging::auditor::render_alarm(&raised);
        let (audited_alarm, next) =
            auditor.audit(&rendered, TRANSCRIPT_TARGET, None, NO_RESERVATION);
        out.push(audited_alarm.as_str().to_string());
        pending = next;
    }
    out
}

/// What a transcript line reserves on the log queue: nothing. It never goes
/// near one — the transcript is a screen.
const NO_RESERVATION: usize = 0;

/// What the transcript prefixes an assistant message with.
///
/// Named because [`App::append_stream_delta`] writes it and
/// [`refresh_stream_audit`] rewrites the same line: two literals would let one
/// of them drift and the label would change mid-turn.
const STREAM_LABEL: &str = "Magi Agent: ";

impl io::Write for NoticeTranscript {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.partial.extend_from_slice(buf);
        while let Some(newline) = self.partial.iter().position(|b| *b == b'\n') {
            let mut finished: Vec<u8> = self.partial.drain(..=newline).collect();
            finished.pop();
            if finished.last() == Some(&b'\r') {
                finished.pop();
            }
            self.line(String::from_utf8_lossy(&finished).into_owned());
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if !self.partial.is_empty() {
            let trailing = std::mem::take(&mut self.partial);
            self.line(String::from_utf8_lossy(&trailing).into_owned());
        }
        Ok(())
    }
}

/// Persists a freshly-minted `ANTHROPIC_API_KEY` in the vault (SC-V36).
///
/// Extracted from the `/login` event handler so the storage step is
/// unit-testable without driving a real OAuth flow or terminal (MAGI run 8).
/// A poisoned `store` mutex is recovered (`into_inner`) rather than
/// panicking, mirroring the `seal`/`unseal` poison-recovery pattern used
/// elsewhere in this codebase (`system::database`).
///
/// # Returns
/// [`AgentResponse::Info`] on success (stored, or — with no vault attached —
/// an explicit "ephemeral session" notice, never a silent no-op);
/// [`AgentResponse::Error`] if the vault write itself fails.
fn handle_login(store: Option<&SharedSecretStore>, api_key: &str) -> AgentResponse {
    match store {
        Some(ss) => {
            let mut guard = ss.lock().unwrap_or_else(|p| p.into_inner());
            match guard.set("ANTHROPIC_API_KEY", api_key) {
                Ok(()) => AgentResponse::Info("API key stored in the vault.".to_string()),
                Err(e) => AgentResponse::Error(e.to_string()),
            }
        }
        None => AgentResponse::Info("ephemeral session: key not persisted".to_string()),
    }
}

/// Removes `ANTHROPIC_API_KEY` from the vault (the `/logout` analogue of
/// [`handle_login`]). An absent key, or no vault attached at all, reports
/// "no stored session" rather than an error — logging out twice, or logging
/// out of an ephemeral session, is not a failure.
fn handle_logout(store: Option<&SharedSecretStore>) -> AgentResponse {
    match store {
        Some(ss) => {
            let mut guard = ss.lock().unwrap_or_else(|p| p.into_inner());
            match guard.remove("ANTHROPIC_API_KEY") {
                Ok(()) => AgentResponse::Info("Logged out successfully.".to_string()),
                Err(VaultError::SecretNotFound(_)) => {
                    AgentResponse::Info("no stored session".to_string())
                }
                Err(e) => AgentResponse::Error(e.to_string()),
            }
        }
        None => AgentResponse::Info("no stored session".to_string()),
    }
}

/// The mode classifier's one-time notices, routed through the TUI's notice channel instead of
/// stderr (REQ-A07c's two notices: the cost heads-up and the expiry report).
///
/// **Why this type exists.** `ProcessNoticeSink` writes with `eprintln!`, which is correct for
/// the headless CLI and wrong for the TUI: from the moment `run_tui_ext` enters raw mode and
/// the alternate screen, an external write to stderr lands on top of the ratatui frame and
/// desynchronises its previous-frame diff buffer. That is precisely why
/// [`StreamPiece::Notice`](crate::agent::StreamPiece) exists — and the classifier fires on the
/// *first* `/consult` without `--mode` under the default scaffold, so it was not an exotic
/// corner. The destination is injected rather than hardcoded because the same classifier code
/// runs headless, where stderr **is** the right destination.
///
/// **Why the channel is attached late.** `main.rs` builds the classifier before `run_tui_ext`
/// creates the response channel, so the sink is constructed first and connected afterwards.
/// Until it is connected — i.e. before raw mode is entered — a notice still has to go
/// somewhere, and stderr is then the correct place: the frame it could corrupt does not exist
/// yet.
pub struct TuiNoticeSink {
    /// Keys already emitted, for the "once per process" contract of [`NoticeSink::once`].
    seen: Mutex<std::collections::BTreeSet<&'static str>>,
    /// The TUI's response channel, present once [`TuiNoticeSink::attach`] has run.
    tx: Mutex<Option<mpsc::Sender<AgentResponse>>>,
    /// Notices that could not be delivered through `tx` (closed, or full and later closed)
    /// while the alternate screen might still be up — see [`Self::flush`] for why a fallback
    /// never prints for itself.
    pending: Arc<Mutex<PendingNotices>>,
    /// Tasks still waiting for room on a full channel, so [`Self::join_spawned`] has
    /// something to wait on.
    ///
    /// While such a task is in flight it holds the ONLY copy of its message — `pending`
    /// does not have it and neither does the channel — so a runtime that shuts down
    /// before polling it drops the notice silently. Finished handles are dropped as new
    /// ones arrive, so this measures what is in flight rather than what the session has
    /// spilled.
    spawned: Mutex<Vec<tokio::task::JoinHandle<()>>>,
}

/// The state [`TuiNoticeSink::pending`] moves through exactly once, in exactly one direction.
///
/// **Why a state, not a flag plus a buffer.** A prior version of this sink fell back to
/// `eprintln!` directly from inside `once` — including from the `tokio::spawn`ed task queued
/// when the channel was momentarily full (MS2 gate S7-f finding, Caspar): that spawned task's
/// own "the channel closed while I waited" check and its `eprintln!` were two steps with an
/// `.await` between them, and nothing synchronized either step against `run_tui_ext` calling
/// `LeaveAlternateScreen` on a different task. The fallback could print while the alternate
/// screen was still up, or concurrently with the very call that was tearing it down — a real,
/// if low-probability, frame corruption.
///
/// The fix is not "check a flag, then write" (that is the same two-step race with extra
/// steps) — it is "the check AND the write happen under the SAME lock as the state
/// transition, so there is exactly one linearization point". While `Buffering`, a fallback
/// defers its message into the `Vec` under the lock and returns; nothing is printed. Once
/// [`TuiNoticeSink::flush`] — called by `run_tui_ext` strictly AFTER `LeaveAlternateScreen` —
/// swaps the state to `Flushed` under that same lock, EVERY fallback that observes `Flushed`
/// (whether it ran before, during, or after the swap) knows the terminal has already been
/// restored, because `flush` is the only thing that produces `Flushed` and it is only called
/// post-teardown. There is no window in which "closed" and "still on screen" can be true at
/// once from the writer's point of view.
enum PendingNotices {
    /// The alternate screen may still be active; fallbacks accumulate here instead of
    /// printing.
    Buffering(Vec<String>),
    /// `run_tui_ext` has already left the alternate screen; a fallback observing this state
    /// prints immediately — doing so is now always safe.
    Flushed,
}

impl TuiNoticeSink {
    /// A fresh, unattached sink.
    #[must_use]
    pub fn new() -> Self {
        Self {
            seen: Mutex::new(std::collections::BTreeSet::new()),
            tx: Mutex::new(None),
            pending: Arc::new(Mutex::new(PendingNotices::Buffering(Vec::new()))),
            spawned: Mutex::new(Vec::new()),
        }
    }

    /// Connects the sink to the TUI's response channel and hands over everything raised
    /// before there was one; every later notice is rendered in the frame.
    ///
    /// **The hand-over is the point** (MS2 gate S4, finding 2). The sink goes live at
    /// `init_logging` and this runs inside `run_tui_ext`, so the layer's screen branch has a
    /// window in which it delivers with no channel to deliver to — and the live emitter in
    /// that window is magi-core's own `tracing::warn!`. [`Self::route`] used to `eprintln!`
    /// there, onto the PRIMARY buffer, which `EnterAlternateScreen` covers for the rest of the
    /// session: written and hidden in the same breath, exactly the defect
    /// [`NoticeTranscript`] exists to fix for the startup list. It cannot be closed from
    /// `main.rs` — the channel is born here and `init_logging` is one-shot — so the deferral
    /// the teardown end already had serves the setup end too.
    ///
    /// **The channel is published FIRST, then the queue drained, and the two locks are never
    /// held at once.** Nesting them would make this the one place in the sink that acquires a
    /// second lock while holding the first, which is the discipline the rest of the type is
    /// built on. The residual that ordering leaves is named rather than hidden: a `route`
    /// that read `tx == None` a moment before the publish, and defers a moment after the
    /// drain, waits in the queue until [`Self::flush`] prints it at teardown. That is late,
    /// not lost — and the window is one racing notice wide, against a call that happens once
    /// on the main task.
    ///
    /// The state stays `Buffering` afterwards: the alternate screen is about to go up, and
    /// only [`Self::flush`] — post-teardown — may license an immediate print.
    ///
    /// # Parameters
    /// * `tx` - the sender half of the channel `run_tui_ext` already owns.
    ///
    /// # Complexity
    /// `O(n)` in what was deferred; bounded by what a startup can emit.
    pub fn attach(&self, tx: mpsc::Sender<AgentResponse>) {
        *self.tx.lock().unwrap_or_else(|p| p.into_inner()) = Some(tx.clone());
        let waiting = {
            let mut guard = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            match &mut *guard {
                PendingNotices::Buffering(queued) => std::mem::take(queued),
                PendingNotices::Flushed => Vec::new(),
            }
        };
        for msg in waiting {
            // **Put back in the queue rather than printed** (MS2 gate S4 third pass,
            // Caspar). This used to `eprintln!`, on the reasoning that the alternate
            // screen is still down — which is true and is not the same as the line
            // being seen. `EnterAlternateScreen` runs one statement after this call
            // and covers the primary buffer for the whole session, so the print would
            // be written and hidden in one breath: the exact defect the deferral was
            // introduced to fix, taken at the last step of the hand-over.
            //
            // Deferring costs nothing here. The queue was just emptied above, `flush`
            // has not run yet so the state is still `Buffering`, and `flush` — after
            // `LeaveAlternateScreen` — prints whatever went back into it. The loop is
            // over `waiting`, which was taken out of `pending`, so putting a message
            // back cannot feed this loop again.
            if let Err(mpsc::error::TrySendError::Full(AgentResponse::Notice(text)))
            | Err(mpsc::error::TrySendError::Closed(AgentResponse::Notice(text))) =
                tx.try_send(AgentResponse::Notice(msg))
            {
                Self::defer_or_print(&self.pending, text);
            }
        }
    }

    /// Routes one fallback message through [`PendingNotices`]: buffered while the alternate
    /// screen might still be active, printed immediately once [`Self::flush`] has run. See
    /// the enum's doc for why the check and the write must share one lock with the state
    /// transition.
    fn defer_or_print(pending: &Mutex<PendingNotices>, msg: String) {
        let mut guard = pending.lock().unwrap_or_else(|p| p.into_inner());
        match &mut *guard {
            PendingNotices::Flushed => {
                drop(guard);
                eprintln!("{msg}");
            }
            PendingNotices::Buffering(queued) => queued.push(msg),
        }
    }

    /// Marks the sink as safe to print immediately from now on, and returns every message
    /// that had to be deferred before this call. **Must be called by `run_tui_ext` AFTER
    /// `LeaveAlternateScreen` — never before** — the caller is responsible for printing the
    /// returned messages (this method has no I/O of its own, which is what keeps it testable
    /// without capturing stderr). A second call returns an empty `Vec`: once `Flushed`, later
    /// fallbacks print themselves immediately instead of accumulating here.
    pub(crate) fn flush(&self) -> Vec<String> {
        let mut guard = self.pending.lock().unwrap_or_else(|p| p.into_inner());
        match std::mem::replace(&mut *guard, PendingNotices::Flushed) {
            PendingNotices::Buffering(queued) => queued,
            PendingNotices::Flushed => Vec::new(),
        }
    }

    /// Waits for every task spawned to sit out a full channel.
    ///
    /// Must be called by `run_tui_ext` after `LeaveAlternateScreen` and BEFORE
    /// [`Self::flush`]: by then the receiver is gone with `run_app`'s `App`, so each
    /// task's `send` fails immediately and the wait is bounded. Waiting BEFORE the
    /// teardown would be a different thing entirely — the channel might still be
    /// drained, so the wait would be for as long as the session runs.
    ///
    /// **One drain is NOT enough, and the old claim confused starting with registering**
    /// (MS2 gate S4 fourth pass, Caspar). It read: after the receiver is dropped
    /// `try_send` answers `Closed` rather than `Full`, so [`Self::route`] takes the
    /// deferral arm and spawns nothing more, therefore there is no second wave. The
    /// premise holds and the conclusion does not — a `route` that spawned just BEFORE the
    /// teardown pushes its handle whenever it gets the lock, which can be after this
    /// method has taken the queue, and a single take walks past it. That straggler holds
    /// the only copy of its message.
    ///
    /// So the queue is drained until a take comes back empty. What the old argument
    /// really established is that this TERMINATES: no new deferral starts once the
    /// receiver is gone, so each round can only collect handles from calls already in
    /// flight when it began, and that set is finite and shrinking.
    ///
    /// A task that panicked is not an error here — its message is lost either way and
    /// the process is on its way out — so the join result is discarded rather than
    /// unwrapped.
    ///
    /// # Complexity
    /// `O(n)` in the tasks still in flight, which the layer's own deduplication bounds.
    pub(crate) async fn join_spawned(&self) {
        // Taken out from under the lock and awaited outside it: holding a `Mutex` across
        // an `.await` is what the rest of this type is built to avoid, and here it would
        // also block `route` — the very producer whose task is being waited on.
        // Drained until it stays empty, not taken once. A `route` already in
        // flight when the take happens registers its handle AFTER it, and the
        // single take left that one unawaited — holding the only copy of its
        // message, which is precisely what this method exists to stop being
        // dropped on the way out.
        loop {
            let waiting: Vec<tokio::task::JoinHandle<()>> = {
                let mut spawned = self.spawned.lock().unwrap_or_else(|p| p.into_inner());
                std::mem::take(&mut *spawned)
            };
            if waiting.is_empty() {
                return;
            }
            for handle in waiting {
                let _ = handle.await;
            }
        }
    }

    /// Test-only, non-destructive peek at how many notices are currently buffered — lets a
    /// test poll for "the background fallback landed" without calling [`Self::flush`] itself,
    /// which would prematurely flip the sink to `Flushed` and hide the very race window under
    /// test.
    #[cfg(test)]
    pub(crate) fn pending_len(&self) -> usize {
        match &*self.pending.lock().unwrap_or_else(|p| p.into_inner()) {
            PendingNotices::Buffering(queued) => queued.len(),
            PendingNotices::Flushed => 0,
        }
    }
}

impl Default for TuiNoticeSink {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for TuiNoticeSink {
    /// Last resort for anything still queued, so deferral can never become silence.
    ///
    /// [`Self::route`]'s unattached arm defers instead of printing, which is right while a
    /// TUI is on its way. It is wrong if one never arrives: `run()` can return early between
    /// `init_logging` and `run_tui_ext`, and on that path no alternate screen was ever
    /// entered, so `stderr` is the correct mouth and silence is the regression this exists
    /// to prevent.
    ///
    /// **The two ways out of that window, named because guessing them wrong is what put a
    /// vault and a database here before.** Neither of those is one: `run()` opens the
    /// database FIRST, several hundred lines above `init_logging`, and a failure there
    /// pushes a startup notice and runs without persistence rather than returning. What
    /// actually returns is D-L20's `bail!` — a log directory that was DECLARED and cannot
    /// be created — and the endpoint resolution below it (`resolve_endpoints`,
    /// `resolve_effective_principal_endpoint`), which fails closed when a `base_url`
    /// placeholder names a vault entry that is not there (REQ-A16c).
    ///
    /// Safe wherever it runs. `flush` is the only producer of `Flushed`, and `run_tui_ext`
    /// calls it strictly after `LeaveAlternateScreen`, so a normal session finds the queue
    /// empty here and prints nothing. Best-effort like the rest of the sink: a
    /// `std::process::exit` runs no destructor.
    fn drop(&mut self) {
        for msg in self.flush() {
            eprintln!("{msg}");
        }
    }
}

impl crate::agent::mode_classifier::NoticeSink for TuiNoticeSink {
    /// Emits `msg` the first time it is called with `key`.
    ///
    /// A notice is **never dropped silently** (B9), and it never corrupts a LIVE frame either
    /// — the two fallbacks used to be conflated (MAGI S7 fix round, finding 1) and that was a
    /// real bug: `tx.try_send(..).is_ok()` failing on a **full** channel fell back to
    /// `eprintln!` exactly like a closed one, even though a full channel means the TUI is very
    /// much alive and about to have its frame written over — precisely the corruption this
    /// sink exists to prevent (see the module rustdoc). The two cases are distinguished by
    /// `TrySendError`'s variant, not lumped into "any send failure":
    /// - **No channel attached yet** (`self.tx` is `None`) — the sink went live at
    ///   `init_logging` and the channel is attached inside `run_tui_ext`, so this arm covers
    ///   the whole of startup, and a TUI is usually still on its way. It DEFERS through
    ///   [`Self::defer_or_print`] rather than printing: printing here put the line on the
    ///   primary buffer that `EnterAlternateScreen` covered for the session. `attach` hands
    ///   the queue to the transcript; on a path that never attaches, `flush` — which `Drop`
    ///   calls — still reaches stderr, where no frame was ever taken over.
    /// - **`TrySendError::Closed`** — the receiver is gone, which only happens once `run_app`
    ///   has returned and dropped it, i.e. once teardown has *started*. That is not the same as
    ///   teardown having *finished*: `LeaveAlternateScreen` runs on a different task and is not
    ///   synchronized with this one, so printing here directly used to be a second instance of
    ///   the same race the `Full` branch has (MS2 gate S7-f finding, Caspar). This now routes
    ///   through [`Self::defer_or_print`] instead of printing unconditionally.
    /// - **`TrySendError::Full`** — the frame IS at risk, so this never prints inline. It waits
    ///   for room with a real `.send().await` in a spawned task (`once` is a sync trait method
    ///   called from inside an async caller, so it must not stall its executor thread) and, if
    ///   the channel closes before room frees up (the run ended), defers through the same
    ///   [`Self::defer_or_print`] path rather than printing directly from the spawned task —
    ///   see [`PendingNotices`] for why that indirection is what actually closes the race.
    ///
    ///   **How many such tasks can be in flight is bounded by the PRODUCERS, and since MS2
    ///   there are two of them.** `seen` above caps what reaches here through `once` at two
    ///   keys for the life of the process — the classifier's cost heads-up and its expiry
    ///   report — and that used to be the whole answer. It no longer is: `ScreenDelivery`
    ///   (`agent::mode_classifier`) hands the logging layer's screen branch into this same sink
    ///   through [`Self::emit`], which does NOT deduplicate, so every `WARN` and `ERROR` the
    ///   process raises can spawn one. The bound that remains is the layer's own: the tracker
    ///   deduplicates by cause and window before a line is ever delivered, and each task holds
    ///   one short `String` and ends as soon as a slot frees or the channel closes. It is a
    ///   real bound and a looser one than the sentence it replaces, which counted only the
    ///   producer that existed when this comment was written.
    fn once(&self, key: &'static str, msg: &magi_rs::logging::auditor::Audited) {
        {
            let mut seen = self.seen.lock().unwrap_or_else(|p| p.into_inner());
            if !seen.insert(key) {
                return;
            }
        }
        self.route(msg.as_str());
    }

    /// Delivers without deduplicating; the auditor already did it, by
    /// `(secret, target)`, which a `'static` key cannot express.
    fn emit(&self, msg: &magi_rs::logging::auditor::Audited) {
        self.route(msg.as_str());
    }
}

impl TuiNoticeSink {
    /// The routing every notice shares, whatever deduplicated it.
    ///
    /// Extracted when `emit` arrived: two copies of the three-way fallback below
    /// is two chances for one of them to lose the distinction between a closed
    /// channel and a full one, which is the bug this whole comment records.
    fn route(&self, msg: &str) {
        let tx = self
            .tx
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .cloned();
        let Some(tx) = tx else {
            // **No channel YET — which is not the same as no TUI** (MS2 gate S4, finding
            // 2). The sink goes live at `init_logging` and the channel is attached inside
            // `run_tui_ext`, so this arm covers the whole of startup, and printing here put
            // the line on the primary buffer that `EnterAlternateScreen` then covered for
            // the session. Deferred instead: `attach` hands the queue to the transcript,
            // and on a path that never attaches `flush` — which `Drop` calls — still gets
            // it to `stderr`, where no frame was ever taken over.
            Self::defer_or_print(&self.pending, msg.to_string());
            return;
        };
        match tx.try_send(AgentResponse::Notice(msg.to_string())) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Closed(_)) => {
                Self::defer_or_print(&self.pending, msg.to_string());
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                // The frame is live and momentarily saturated — printing here is exactly the
                // corruption this sink exists to prevent, so this waits for room instead
                // (`spawn`, not a blocking wait, since `once` is a sync trait method called
                // from inside an async caller and must not stall its executor thread).
                let msg = msg.to_string();
                let pending = Arc::clone(&self.pending);
                let handle = tokio::spawn(async move {
                    if tx.send(AgentResponse::Notice(msg.clone())).await.is_err() {
                        // The channel closed while this was queued (the run ended before
                        // room freed up) — deferred rather than printed here directly, because
                        // this task's own "found it closed" and "write to stderr" are two
                        // steps with nothing synchronizing them against `LeaveAlternateScreen`
                        // on the main task; see `PendingNotices`.
                        Self::defer_or_print(&pending, msg);
                    }
                });
                // **The handle is KEPT, and B9 is why** (MS2 gate S4 third pass, Melchior).
                // Until `send` resolves, that task holds the only copy of the message: it is
                // in neither `pending` nor the channel, so `flush` cannot return it and
                // `Drop` cannot rescue it. A runtime shut down before the task is ever
                // polled therefore drops the notice with no trace — which is what
                // `join_spawned` exists to stop, and it needs something to wait on.
                //
                // Finished handles are dropped on the way in rather than accumulating: the
                // vector then measures what is IN FLIGHT, not what the session has ever
                // spilled, so a long run cannot grow it without bound.
                let mut spawned = self.spawned.lock().unwrap_or_else(|p| p.into_inner());
                spawned.retain(|h| !h.is_finished());
                spawned.push(handle);
            }
        }
    }
}

/// Fallback text for a `/consult` issued with no trio available AND no precomputed
/// reason (Task 4.3, REQ-A06/SC-A06b).
///
/// Structurally unreachable given `run()`'s invariant — `consult` is `None` if and
/// only if building the MAGI trio failed, and that failure always produces a message
/// via `trio_unavailable_message` — kept anyway so a future change to that invariant
/// degrades to a generic-but-honest reply instead of silently sending nothing (B9).
const CONSULT_UNAVAILABLE_FALLBACK: &str =
    "MAGI consult is unavailable for this session: no trio was built.";

/// The `/consult` response when no MAGI trio is available for this session (Task 4.3,
/// REQ-A06, SC-A06b).
///
/// Extracted from the `UiEvent::Consult` handler for the same reason as
/// [`handle_login`]/[`handle_trio_rebuild_failure`]: the full TUI event loop is
/// intractable to drive in a test, so the exact text this arm sends is verified here
/// as a plain `fn`. `reason` must be the SAME text already pushed to the startup
/// notices (via `trio_unavailable_message` in `main.rs`) — never a second,
/// independently-worded message, or the notice and the `/consult` reply would look
/// like two unrelated problems to the user.
fn consult_unavailable_response(reason: &str) -> AgentResponse {
    AgentResponse::Error(reason.to_string())
}

/// Validates a `/consult` query's size before any model call, INCLUDING a
/// classification call (REQ-A11b, SC-A11c) — the SAME `check_query_size` the
/// `ConsultTool` path and the headless direct path apply, against the SAME
/// `MagiConfig`-resolved cap (`TuiMagiRuntimeConfig::max_query_bytes`).
///
/// Extracted from the `UiEvent::Consult` handler for the same reason as
/// [`consult_unavailable_response`]/[`handle_login`]: the full TUI event loop is
/// intractable to drive in a test, so the decision is tested here as a plain fn.
///
/// # Returns
/// `Ok(())` when the query passes; `Err(AgentResponse::Error(_))` with the exact
/// text `check_query_size` produced, ready to send back to the user.
fn tui_consult_size_check(query: &str, max_query_bytes: usize) -> Result<(), AgentResponse> {
    crate::tools::consult::check_query_size(query, max_query_bytes)
        .map_err(|e| AgentResponse::Error(e.to_string()))
}

/// The `[DEGRADED: ...]` banner text (REQ-A12c, SC-A12f, fix round 4, finding 2) —
/// TUI-only presentation, not part of the JSON `report`/`degraded` shape the other
/// two surfaces emit (see [`tui_consult_success_body`]'s own doc).
///
/// A named `const` rather than an inline literal (B3/B4): [`tui_consult_success_body`]
/// needs it standalone (never pre-joined to the report) so a caller that has to
/// truncate can reserve room for it BEFORE cutting the report — see
/// [`tui_consult_success_reply`] for why that ordering is the entire point of a fix
/// applied in this task.
const DEGRADED_BANNER: &str =
    "[DEGRADED: fewer than 3 agents responded — consensus may be unreliable]";

/// The `/consult` response BODY pieces for a successful `MagiReport` (REQ-A12c,
/// SC-A12f, fix round 4, finding 2; restructured in a later fix — see below).
///
/// **Before the fix round 4 changes, `UiEvent::Consult` built its body from
/// `report.report` directly — bypassing `annotate_report_text` entirely.** A human
/// typing `/consult` is arguably the most direct "first use" surface REQ-A12c
/// describes, and they got NONE of this task's keyless-auth guidance: a partial
/// failure (`degraded = true`) with a seat rejected on auth under a keyless kind
/// rendered as an unexplained `[DEGRADED: …]` banner over the raw report, same as
/// any other partial failure.
///
/// Reuses [`crate::tools::consult::annotate_report_text`] — the SAME function
/// `ConsultTool::execute`/`analyze_direct` already call — so the TUI never carries its
/// own, fourth copy of this wording (B3).
///
/// **Returns the banner and the annotated report SEPARATE, not pre-joined.** A prior
/// version of this function returned one already-joined `String`
/// (`banner + "\n\n" + annotated`), and the production call site truncated THAT whole
/// string with [`crate::tools::consult::truncate_report`]. That function's three
/// levels all cut the kept region starting from the verdict anchor onward — which
/// sits AFTER a pre-joined banner — so a sufficiently long degraded report silently
/// lost its banner on truncation: a thin, unreliable consensus rendered
/// indistinguishable from a full-strength one, which is worse than an obviously
/// broken reply because there is nothing telling the user to distrust it. Keeping the
/// pieces separate lets [`tui_consult_success_reply`] reserve room for the banner
/// BEFORE truncating the report, instead of after.
///
/// Extracted from the `UiEvent::Consult` handler for the same reason as
/// [`consult_unavailable_response`]/[`handle_login`]: the full TUI event loop is
/// intractable to drive in a test.
struct ConsultSuccessBody {
    /// The caveat that must survive any truncation applied afterward — present
    /// only when `report.degraded`.
    banner: Option<&'static str>,
    /// The annotated report text (REQ-A12c) — never the raw `MagiReport::report`
    /// on its own.
    annotated: String,
}

fn tui_consult_success_body(
    report: &MagiReport,
    auth: &crate::tools::consult::TrioAuth,
) -> ConsultSuccessBody {
    ConsultSuccessBody {
        banner: report.degraded.then_some(DEGRADED_BANNER),
        annotated: crate::tools::consult::annotate_report_text(report, auth),
    }
}

/// The truncation-safe `/consult` reply for a successful `MagiReport` — the exact
/// combination `UiEvent::Consult`'s success arm performs (fix: see
/// [`tui_consult_success_body`]'s own doc for the defect this replaces).
///
/// When [`ConsultSuccessBody::banner`] is present, `cap` is applied via
/// [`crate::tools::consult::truncate_report_with_preserved_prefix`], which reserves
/// room for the banner FIRST and truncates the report under whatever remains — the
/// banner is the highest-value text in the reply (it says how much to trust
/// everything below it) and is never the thing sacrificed to fit the cap. Without a
/// banner this is exactly [`crate::tools::consult::truncate_report`] on the annotated
/// text, unchanged from before this fix.
///
/// Extracted from the `UiEvent::Consult` handler for the same reason as every other
/// `tui_consult_*` helper in this file: the full TUI event loop is intractable to
/// drive in a test, so the exact bytes the user receives are verified here instead.
fn tui_consult_success_reply(
    report: &MagiReport,
    auth: &crate::tools::consult::TrioAuth,
    cap: usize,
) -> crate::tools::consult::Truncated {
    let pieces = tui_consult_success_body(report, auth);
    let section = crate::tools::consult::completions_section(report);
    match pieces.banner {
        Some(banner) => crate::tools::consult::truncate_report_with_preserved_prefix(
            banner,
            &pieces.annotated,
            cap,
            &section,
        ),
        None => crate::tools::consult::truncate_report(&pieces.annotated, cap, &section),
    }
}

/// The `/consult` response BODY for a failed `Magi::analyze()` call (REQ-A12c,
/// SC-A12f, fix round 4, finding 2).
///
/// **Before this fix, `UiEvent::Consult` sent a hardcoded generic string** — "MAGI
/// consult failed — check your provider/credentials and try again." — on EVERY
/// failure, including a total failure (`MagiError::InsufficientAgents`) under a
/// keyless kind, where [`crate::tools::consult::explain_magi_error`] would have named
/// the configuration as a probable cause. Reuses that SAME function — the one
/// `ConsultTool::execute`/`analyze_direct` already call — so the hint reads
/// identically on all three surfaces (B3), never a fourth wording.
///
/// `explain_magi_error` already redacts the underlying `err` via
/// `redact_foreign_error` before this function ever sees it (B11) — nothing here
/// needs to redact again.
///
/// Extracted for the same reason as [`tui_consult_success_body`].
fn tui_consult_error_body(err: &MagiError, auth: &crate::tools::consult::TrioAuth) -> String {
    format!(
        "MAGI consult failed: {}",
        crate::tools::consult::explain_magi_error(err, auth)
    )
}

/// The truncation-safe `/consult` reply for a FAILED `Magi::analyze()` call — the error-arm
/// counterpart of [`tui_consult_success_reply`] (REQ-A11b/SC-A11d, S7 gate re-review fix).
///
/// **Before this fix, the error arm of `UiEvent::Consult` sent [`tui_consult_error_body`]'s
/// output straight to `AgentResponse::Error` with no cap at all.** The success arm has been
/// bounded since the REQ-A11b work landed, but the error arm was never brought in line with
/// it: a foreign provider's HTTP error body can be arbitrarily long (`ProviderError::Http`
/// carries the response body verbatim), so an unbounded error reply defeated the exact
/// budget the success path exists to enforce, on the surface most likely to actually hit
/// it — an HTTP error page or a misconfigured endpoint's response.
///
/// Reuses [`crate::tools::consult::truncate_report`] directly rather than the
/// preserved-prefix variant [`tui_consult_success_reply`] uses for the `[DEGRADED: ...]`
/// banner: [`tui_consult_error_body`] never carries a `MagiReport`'s verdict/finding
/// structure, so there is no anchor to preserve — `truncate_report` degrades to its
/// byte-only level for text with no contractual anchors, which is exactly what an
/// arbitrary error string needs.
///
/// Also runs the result through [`crate::agent::Agent::sanitize_text`] (sixth-pass gate
/// finding, S7): the success arm's call site sanitizes `tui_consult_success_reply`'s output
/// before rendering it, but this error arm did not, even though `tui_consult_error_body`
/// embeds `explain_magi_error`'s text — which in turn can carry a `ProviderError::Http`
/// body composed by a foreign HTTP endpoint we do not control. `explain_magi_error` already
/// redacts credentials (B11) via `redact_foreign_error`, but redaction is not sanitization:
/// it strips secrets, not ANSI escapes or control characters. Sanitizing AFTER truncation,
/// same order as the success arm, so a cut mid-escape-sequence is still cleaned up rather
/// than leaving a dangling `ESC` at the tail.
fn tui_consult_error_reply(
    err: &MagiError,
    auth: &crate::tools::consult::TrioAuth,
    cap: usize,
) -> crate::tools::consult::Truncated {
    let mut truncated =
        crate::tools::consult::truncate_report(&tui_consult_error_body(err, auth), cap, "");
    truncated.text = crate::agent::Agent::sanitize_text(&truncated.text);
    truncated
}

/// Handles a failed post-`/login` MAGI trio rebuild (I4, fix round 2).
///
/// Extracted from the `/login` event handler for the same reason as
/// [`handle_login`]/[`handle_logout`]: the full TUI event loop is intractable
/// to test directly, so the logic that decides what happens on a rebuild
/// failure is tested here as a plain `fn`.
///
/// Two things must happen together, and both are about not lying to the
/// user by omission:
///
/// - **The error text is redacted.** `e` is a foreign [`ProviderError`] from magi-core — its `Display` can cite the endpoint URL, and magi-core does not know this crate's redaction rule (REQ-A16c). Every other foreign- error surface in this codebase routes through [`redact_foreign_error`] for exactly this reason; this one must too.
/// - **Nothing keeps using the OLD credentials.** By the time this runs, [`handle_login`] already wrote a NEW key to the vault, so the running session and the vault now disagree about what the current credential is. Leaving `consult_magi_runner` and the registered `consult` tool pointed at whatever built successfully before this attempt — possibly nothing, possibly a stale provider from an earlier session — would let consult keep answering under a diverged credential while the user was told the rebuild failed. Dropping both makes the direct `/consult` path and the autonomous tool path fail closed the same way an unconfigured trio always does (REQ-A06), instead of silently using the wrong thing.
///
/// [`ProviderError`]: magi_core::error::ProviderError
fn handle_trio_rebuild_failure(
    e: &magi_core::error::ProviderError,
    consult_magi_runner: &mut Option<Arc<magi_core::orchestrator::Magi>>,
    runner_agent: &mut Agent,
) -> magi_rs::redact::SafeErrorText {
    *consult_magi_runner = None;
    runner_agent.remove_tool("consult");
    redact_foreign_error(e)
}

/// Different interaction modes for the TUI.
#[derive(Debug, PartialEq, Clone, Copy)]
pub enum AppMode {
    Normal,
    Selection,
    Visual, // Mode for selecting text within a message
}

/// Rows the status line takes while an operation is running.
const STATUS_ROW_HEIGHT_SHOWN: u16 = 1;
/// Rows the status line takes while there is nothing to show (REQ-L26).
const STATUS_ROW_HEIGHT_COLLAPSED: u16 = 0;

/// What the row says while a `/consult` is being deliberated.
///
/// A program constant, never a composed `String` — see [`StatusRow`] for why
/// the type of the text is the guarantee rather than the convention.
const STATUS_CONSULTING_THE_TRIO: &str = "consulting the trio…";

/// The ephemeral status row: one line while a long operation runs, and nothing
/// at all the rest of the time.
///
/// **It lives OUTSIDE [`App::messages`]** (REQ-L25). The transcript is
/// append-only and both Selection and Visual index into it, so a line that
/// appears and disappears would need mutability there and would change two
/// modes that have no business knowing an operation is in flight.
///
/// **The text is `&'static str`, and that is the guarantee rather than a
/// convention.** The row is ephemeral, so it never passes through the auditor —
/// which means nothing composed at runtime may reach it. A program constant
/// cannot carry a credential, a path or a provider's error body, and the type
/// is what enforces it, the same argument
/// [`SecretName`](magi_rs::logging::auditor::SecretName) makes for a secret's
/// name. If a counter is ever wanted ("seat 2 of 3") it is added as its OWN
/// field with its own bounded format, never concatenated into this text.
///
/// **Cloning shares one row, and that is the point.** The task that starts the
/// operation and the task that draws the frame are different tasks: the event
/// loop holds one handle and [`App`] holds another, both naming the same line.
/// The shared cell is how the renderer gets to see what the other task set.
///
/// **Two concurrent setters are possible and nothing here prevents them.** The
/// state is interior-mutable, so `set` takes `&self`: an exclusive borrow would
/// exclude per HANDLE and not per row, promising a guarantee the type cannot
/// keep. What actually happens with two overlapping `set` calls is that the
/// later one overwrites the line, and the first guard to drop collapses the row
/// while the other operation is still running — one row, one line, last writer
/// wins. It is pinned by
/// `test_two_handles_on_one_status_row_do_not_exclude_each_other`. There is one
/// setter today; whoever adds the second — R-L15 names a startup probe as the
/// other candidate — has to decide the policy rather than assume the borrow
/// checker already did.
///
/// # Example
///
/// ```ignore
/// let row = StatusRow::new();
/// {
///     let _showing = row.set("consulting the trio…");
///     // …the long operation runs here; the row is one line tall…
/// }
/// // The guard is gone, so the row is collapsed again.
/// assert_eq!(row.height(), 0);
/// ```
#[derive(Clone, Default)]
pub struct StatusRow {
    /// The line currently shown, or `None` while the row is collapsed.
    shown: Arc<Mutex<Option<&'static str>>>,
}

impl StatusRow {
    /// A collapsed row.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Shows `text` until the returned guard is dropped.
    ///
    /// # Parameters
    ///
    /// * `text` — a program constant naming the operation, supplied by whoever
    ///   STARTS it. Only operations known to be long qualify (R-L15).
    ///
    /// # Returns
    ///
    /// The guard whose `Drop` clears the row — on success, on failure, on
    /// cancellation and on a panic alike (REQ-L27).
    ///
    /// # Why `&self`
    ///
    /// The row is interior-mutable because two tasks share it, so `&mut self`
    /// would exclude per handle rather than per row and promise a guarantee
    /// this type cannot keep. See [`StatusRow`] for what two overlapping setters
    /// actually do.
    ///
    /// # Complexity
    ///
    /// `O(1)`.
    pub fn set(&self, text: &'static str) -> StatusGuard<'_> {
        *self.cell() = Some(text);
        StatusGuard { row: self }
    }

    /// The rows this line occupies: one while something is shown, zero
    /// otherwise (REQ-L26).
    ///
    /// # Complexity
    ///
    /// `O(1)`.
    #[must_use]
    pub fn height(&self) -> u16 {
        if self.current().is_some() {
            STATUS_ROW_HEIGHT_SHOWN
        } else {
            STATUS_ROW_HEIGHT_COLLAPSED
        }
    }

    /// What the row says, or `None` while it is collapsed.
    ///
    /// # Complexity
    ///
    /// `O(1)`.
    #[must_use]
    pub fn current(&self) -> Option<&'static str> {
        *self.cell()
    }

    /// The shared cell, with a poisoned lock recovered rather than unwrapped —
    /// a panic in one task must not take the row down for the other.
    fn cell(&self) -> std::sync::MutexGuard<'_, Option<&'static str>> {
        self.shown.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// Clears the [`StatusRow`] when it is dropped (REQ-L27).
///
/// **A drop guard rather than a clear in each exit branch**, because the
/// branches are not enumerable: a failure, a cancellation and a panic all have
/// to give the line back, and the one that gets forgotten is whichever branch
/// is added last. Precedent in this repository: `AbortOnDrop` in `src/task.rs`.
///
/// **On a RELEASE panic this never runs, and the requirement is still met by
/// something else.** `Cargo.toml` sets `panic = "abort"` for the release
/// profile, so a panic in the shipped binary tears the process down without
/// unwinding and no `Drop` is called. What clears the row there is the process
/// exiting — there is no session left to leave a stale line in, so the cost is
/// nil. It is written down because the gap between REQ-L27's wording and what a
/// build profile does is exactly the kind of thing someone later "fixes" by
/// scattering explicit clears through the exit branches, which is the design
/// this guard replaced. The unwinding path is real under the test profile,
/// which is where `test_the_status_row_is_cleared_even_when_the_operation_panics`
/// observes it.
pub struct StatusGuard<'a> {
    /// The row this guard is holding open.
    row: &'a StatusRow,
}

impl Drop for StatusGuard<'_> {
    fn drop(&mut self) {
        *self.row.cell() = None;
    }
}

/// Parses a trimmed input line as a `/consult` command. `Some(query)` for
/// `/consult <query>` (empty string for bare `/consult`), `None` otherwise.
/// Requires a space boundary so `/consultation` is treated as normal input.
pub(crate) fn parse_consult_command(trimmed: &str) -> Option<&str> {
    let rest = trimmed.strip_prefix("/consult")?;
    if rest.is_empty() {
        return Some("");
    }
    Some(rest.strip_prefix(' ')?.trim())
}

/// Flag that declares an explicit `--mode` on the TUI's `/consult` (REQ-A07b).
const TUI_MODE_FLAG: &str = "--mode";

/// Why `/consult`'s flags failed to parse (REQ-A07b/A07d).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TuiConsultParseError {
    /// The line was not a `/consult` command at all.
    NotAConsultCommand,
    /// `--mode` appeared with no value after it.
    MissingModeValue,
    /// The `--mode` value does not name one of the three valid modes.
    UnknownMode(String),
    /// Any other `--flag`-shaped leading token — in particular
    /// `--untrusted-content`: the TUI never exposes that mark (SC-A07t) because a
    /// human already chose the content here, so the classification guard it would
    /// gate doesn't apply.
    UnsupportedFlag(String),
}

/// A parsed `/consult` command (REQ-A07b): the explicit mode, if any, and the
/// free-text query with the recognized flags stripped out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TuiConsultCommand {
    /// Explicit mode declared with `--mode`; `None` when omitted.
    pub mode: Option<Mode>,
    /// The query text, with any recognized leading flags removed.
    pub query: String,
}

/// Splits `s` into its first whitespace-delimited token and the (left-trimmed)
/// remainder, or `None` if `s` is empty after trimming leading whitespace.
///
/// `O(n)` in `s.len()`: a single forward scan for the first whitespace byte.
fn split_leading_token(s: &str) -> Option<(&str, &str)> {
    let s = s.trim_start();
    if s.is_empty() {
        return None;
    }
    match s.find(char::is_whitespace) {
        Some(i) => Some((&s[..i], s[i..].trim_start())),
        None => Some((s, "")),
    }
}

/// Parses `/consult [--mode <value>] <query>` — the only flag this surface
/// exposes (REQ-A07b). Any other `--flag`-shaped leading token is rejected,
/// `--untrusted-content` included: that mark belongs to the surfaces a gate
/// automates (CLI, envelope), never to the TUI, where a human already chose the
/// content (REQ-A07d/SC-A07t).
///
/// `--mode`'s value is validated with the same closed, model-output
/// normalization as an inferred label ([`normalize_label`]) rather than the
/// config rule: a human typing at a prompt is closer to that case than to a
/// `magi.toml` value, and reusing it avoids a third, slightly different
/// acceptance rule for the same three labels.
///
/// A REPEATED `--mode` is last-value-wins (each occurrence overwrites the
/// previous one) — a DELIBERATE mirror of clap's own default behavior for a
/// non-multiple arg (`HeadlessArgs.mode: Option<CliMode>` on the CLI surface
/// behaves identically), not an oversight, despite this parser otherwise
/// failing closed on every unrecognized `--flag`.
///
/// # Errors
/// See [`TuiConsultParseError`]'s variants.
///
/// Consumed in production by the `KeyCode::Enter` handler in [`run_app`] (REQ-A07d): it
/// replaces the older `parse_consult_command`, which only stripped the `/consult ` prefix
/// and left any `--mode design` text embedded in the query — the flag never worked and
/// silently polluted the prompt. Also covered by `every_surface_accepts_an_explicit_mode` and
/// `untrusted_content_is_declarable_where_the_threat_lives` (in `main.rs`), plus the
/// edge-case tests in this module's `tests`.
pub(crate) fn parse_tui_consult(trimmed: &str) -> Result<TuiConsultCommand, TuiConsultParseError> {
    let mut rest =
        parse_consult_command(trimmed).ok_or(TuiConsultParseError::NotAConsultCommand)?;
    let mut mode = None;

    while let Some((token, after)) = split_leading_token(rest) {
        if token == TUI_MODE_FLAG {
            let (value, after_value) =
                split_leading_token(after).ok_or(TuiConsultParseError::MissingModeValue)?;
            mode = Some(
                normalize_label(value)
                    .ok_or_else(|| TuiConsultParseError::UnknownMode(value.to_string()))?,
            );
            rest = after_value;
            continue;
        }
        if token.starts_with("--") {
            return Err(TuiConsultParseError::UnsupportedFlag(token.to_string()));
        }
        break;
    }

    Ok(TuiConsultCommand {
        mode,
        query: rest.to_string(),
    })
}

/// Resolves the effective mode for a parsed `/consult` command and hands back the
/// (already flag-stripped) query alongside it — the exact pair the `UiEvent::Consult`
/// handler passes to `Magi::analyze` (REQ-A07d).
///
/// **Returns the whole [`ModeResolution`], not just its `mode`.** REQ-A08 requires the level
/// the mode came from to be visible on all four surfaces, and this one used to drop it: a bare
/// `/consult` running `CodeReview` because the operator configured it, because the classifier
/// inferred it, or because a classification timed out and fell to the default were three
/// materially different situations that rendered identically. Only the resolver knows which
/// happened; a caller cannot re-derive it.
///
/// Extracted into its own function, same precedent as `handle_login`/`handle_logout`
/// above: the full TUI event loop is intractable to test directly, so the logic that
/// decides the mode is tested here as a plain `async fn`.
///
/// `agent_chosen` is always `None`: `/consult` is a human-written command, never something
/// the agent routed to on its own, so there is no third level to feed in. `untrusted` comes
/// from the OPERATOR's `magi.toml` only — never from this command line, because
/// [`parse_tui_consult`] already rejects `--untrusted-content` here (SC-A07t): a human
/// already chose the content, so the surface never carries the mark.
///
/// # Errors
/// [`ModeError::UntrustedContentRequiresExplicitMode`] if the operator declared
/// `untrusted_content = true` in `[magi]` and neither `cmd.mode` nor `default_mode` names a
/// lens (REQ-A07r) — the classification level is exactly what that configuration blocks.
async fn resolve_tui_consult_mode(
    cmd: TuiConsultCommand,
    default_mode: Option<Mode>,
    untrusted_content: bool,
    classifier: &dyn ModeClassifier,
) -> Result<(ModeResolution, String), ModeError> {
    let resolution = resolve_mode_guarded(
        ModeSources {
            explicit: cmd.mode,
            configured: default_mode,
            ..ModeSources::default()
        },
        untrusted_content,
        Some(classifier),
        &cmd.query,
    )
    .await?;
    Ok((resolution, cmd.query))
}

/// The line the TUI shows when it dispatches an explicit `/consult`, naming the effective mode
/// and the level it came from (REQ-A08).
///
/// **Why it is folded into the "deliberating" line rather than added to the report.** The reply
/// path reserves room for the `[DEGRADED: …]` banner before truncating the report, and appending
/// to it would change that byte accounting; this line is emitted before the analysis instead, so
/// it appears identically whether the consult succeeds or fails — which is the case REQ-A08's
/// auditability actually needs, since a failed run is when "which lens ran?" is hardest to
/// answer.
///
/// **The source is rendered with `ModeSource`'s `Display`** (loop 1 fix round CE, F26) — a
/// dedicated human-facing label added to `src/magi/mode.rs` rather than the derived `Debug` this
/// line used before. The five strings are pinned to match `Debug`'s output exactly, so this
/// change is not observable to anyone reading the terminal; what changes is that the label is no
/// longer borrowed from a trait meant for developers.
///
/// # Parameters
/// * `res` - the resolution `resolve_tui_consult_mode` produced for this command.
///
/// # Returns
/// The text sent as an [`AgentResponse::Info`] just before the three model calls start.
#[must_use]
fn tui_consult_dispatch_notice(res: &ModeResolution) -> String {
    format!(
        "MAGI deliberating in {} mode ({}) — 3 model calls…",
        res.mode, res.source
    )
}

/// The notice sent when the spawned `magi.analyze` task panics (loop 1 fix round CE, F24).
///
/// **Replaces a pre-existing `eprintln!`** that predates this gate's merge-base and wrote
/// straight to stderr while the TUI holds raw mode and the alternate screen — the same
/// frame-corruption class F3 fixed for the mode classifier's notices. Unlike its sibling arm
/// (`Ok(Err(e))`, whose `eprintln!` was a pure duplicate of the `AgentResponse::Error` sent
/// right after and was simply dropped), this one carries [`tokio::task::JoinError`] detail —
/// e.g. which panic message the task exited with — that the generic "crashed unexpectedly"
/// error text sent alongside it does not transport. Routed through
/// [`AgentResponse::Notice`] instead of dropped, so the diagnostic survives losing its
/// stderr line.
///
/// **Also runs the result through [`crate::agent::Agent::sanitize_text`]** (S7 gate
/// re-review finding, Caspar): this is the third and last arm of the `match join { ... }`
/// block in `run_app`'s `/consult` handler, and the only one that still sent its text to
/// the UI unsanitized — the success arm sanitizes at its call site and the error arm's
/// `tui_consult_error_reply` sanitizes internally. `{join_err}` embeds whatever panic
/// message `magi.analyze` exited with, which this crate does not compose and does not
/// control, and it lands in a terminal sitting in raw mode on the alternate screen —
/// exactly the combination `sanitize_text` exists to guard.
///
/// Empirically, `tokio::task::JoinError`'s `Display` already Debug-escapes a `String`/
/// `&str` panic payload (`{:?}` turns a raw ESC or other control byte into the literal
/// text `\u{1b}`), verified against the tokio 1.53.1 this crate pins — so no panic
/// triggered through the public `panic!` API can put a raw control byte in this
/// function's output today. Sanitizing anyway is still correct: that guarantee lives
/// inside a dependency this crate does not control and did not design for this purpose,
/// the cost is a linear pass over a short string, and it keeps this arm identical in
/// shape to its two siblings instead of exempt for a reason a future reader would have
/// to rediscover.
#[must_use]
fn consult_panic_notice(join_err: &tokio::task::JoinError) -> String {
    crate::agent::Agent::sanitize_text(&format!("[consult] analyze panicked: {join_err}"))
}

/// What the TUI says when a `/decide` call crashed instead of answering.
const DECIDE_CRASH_MESSAGE: &str =
    "The decide call crashed unexpectedly; the session is still alive.";

/// The `/decide` usage line shown for a malformed command.
const DECIDE_USAGE: &str = concat!(
    "Usage: /decide {request json} | /decide -i <request file> | ",
    "/decide -q <questions file> <text> | ",
    "/decide -i <request file> -q <questions file>"
);

/// A parsed `/decide` command (REQ-D15): where the request and the questions come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TuiDecideCommand {
    /// The full request, pasted after the command.
    Request(String),
    /// The full request, in a file.
    RequestFile(PathBuf),
    /// A questions file plus the text that becomes the `state` (always a text state).
    QuestionsAndText {
        /// The file holding only the questions map.
        questions: PathBuf,
        /// The `state`, taken verbatim as text.
        text: String,
    },
    /// A request file (state and optional model) plus a questions file.
    RequestFileAndQuestions {
        /// The file holding the `state` and the optional `model`.
        request: PathBuf,
        /// The file holding only the questions map.
        questions: PathBuf,
    },
}

/// Why a line did not parse as a `/decide` command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TuiDecideParseError {
    /// The line is not a `/decide` command at all.
    NotADecideCommand,
    /// The command has no valid shape.
    Usage,
    /// A flag was given without its value.
    MissingFlagValue(&'static str),
    /// The flag is not one `/decide` accepts.
    UnsupportedFlag(String),
}

/// A `/code-review` command, parsed with the subcommand's own arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TuiCodeReviewCommand {
    /// What to review.
    pub input: magi_rs::review::input::ReviewInput,
    /// The review's total, when `--timeout` was given.
    pub timeout: Option<u64>,
    /// The flags given that parse but that the TUI does not apply (output, log and tier
    /// flags), named in the confirmation.
    pub ignored_flags: Vec<String>,
    /// `--no-memory`: the review runs without the review stores, as on the other surfaces.
    pub no_memory: bool,
    /// `--context`: the round context file of this review.
    pub context: Option<PathBuf>,
    /// `--suppress`: the suppression file of this review.
    pub suppress: Option<PathBuf>,
}

impl Default for TuiCodeReviewCommand {
    /// A bare `/code-review`: the `HEAD` commit, no total, no ignored flag, with the stores,
    /// and no rules file but the session's `[code_review]` ones.
    fn default() -> Self {
        Self {
            input: magi_rs::review::input::ReviewInput::Commit(None),
            timeout: None,
            ignored_flags: Vec::new(),
            no_memory: false,
            context: None,
            suppress: None,
        }
    }
}

/// What the notice says while the post-report work (the review history, the documentation index
/// clean-up) is awaited: no key is read meanwhile, and the wait has its bound.
const CODE_REVIEW_SAVING: &str =
    "saving the review history and cleaning the documentation index (up to 30 s; no key is read meanwhile)";

/// What a delivered `/code-review` leaves for the post-report drain.
pub(crate) struct CodeReviewDrain {
    /// The runner whose reviews left the work.
    runner: Arc<dyn crate::tools::code_review::CodeReviewRunner>,
    /// The run's cancellation.
    cancel: tokio_util::sync::CancellationToken,
}

/// A `/code-review` error as the transcript may show it: the transcript sanitizer first, then
/// the tool path's `egress_text` (control characters stripped again, URL credentials redacted,
/// the RV22 detector last), so a control byte inside a key cannot hide it from the detector.
/// One helper for the plan, the run and the post-report warning arms (`plan_refusal_is_masked`).
///
/// # Arguments
/// * `e` - The error (or warning) text, which may carry a control byte, a credential URL or a
///   key-shaped string.
///
/// # Returns
/// The text safe for the transcript: no control character, no credential, the rest intact.
// MAGI FIX (MS3 §6 loop8): the plan arm redacted URL credentials alone.
fn code_review_error_text(e: &dyn std::fmt::Display) -> String {
    // MAGI FIX (MS3 §6 loop11): sanitized, then masked, as `egress_safe` orders it, so a control
    // byte inside a key cannot hide it from the detector (`error_text_strips_then_masks`).
    crate::tools::code_review::surface_text(e)
}

/// The runner a `/code-review` command runs on: the session's, or with `--no-memory` the same
/// runner without its review stores ([`crate::tools::code_review::CodeReviewRunner::stateless`]).
///
/// Declared (S6 loop 17, R5b): the session's embedder client is built eagerly at startup, so a
/// `--no-memory` review never calls it but its construction already happened (it sends
/// nothing); and `--no-memory` exists on this slash command and on the subcommand only: the
/// agent's `code-review` tool has no such flag and runs on the session's stores.
///
/// # Errors
/// The stateless runner's build error: the review is refused, never run with the stores.
fn runner_for_command(
    cmd: &TuiCodeReviewCommand,
    runner: Arc<dyn crate::tools::code_review::CodeReviewRunner>,
) -> Result<Arc<dyn crate::tools::code_review::CodeReviewRunner>, magi_rs::review::error::ReviewError>
{
    if !cmd.no_memory {
        return Ok(runner);
    }
    // MAGI FIX (S6 loop 17, R5b): `Ok(None)` ("already stateless") is proved here, not trusted.
    match runner.stateless()? {
        Some(twin) => Ok(twin),
        None if !runner.holds_review_stores() => Ok(runner),
        None => Err(magi_rs::review::error::ReviewError::Io(
            "this review runner holds review stores but reported it is already stateless; \
             --no-memory is refused"
                .into(),
        )),
    }
}

/// The runner a command runs on ([`runner_for_command`]) and its plan with the options the
/// command's flags and the session's `[code_review]` resolve to; nothing is planned when they
/// fail (REQ-C09, C11: refused before spending).
///
/// # Arguments
/// * `cmd` - The parsed `/code-review` command.
/// * `runner` - The session's review runner.
/// * `rules` - The session's rules configuration (workspace and `[code_review]`).
///
/// # Returns
/// The runner the review runs on and its plan.
///
/// # Errors
/// A rules-file error of [`crate::tools::code_review::ReviewRulesConfig::resolve`], the
/// stateless runner's build error, or the plan's error.
fn plan_tui_code_review(
    cmd: &TuiCodeReviewCommand,
    runner: Arc<dyn crate::tools::code_review::CodeReviewRunner>,
    rules: &crate::tools::code_review::ReviewRulesConfig,
) -> Result<
    (
        Arc<dyn crate::tools::code_review::CodeReviewRunner>,
        crate::tools::code_review::ReviewPlan,
    ),
    magi_rs::review::error::ReviewError,
> {
    let options = rules.resolve(cmd.context.as_deref(), cmd.suppress.as_deref())?;
    let runner = runner_for_command(cmd, runner)?;
    let plan = runner.plan(&cmd.input, options)?;
    Ok((runner, plan))
}

#[cfg(test)]
mod no_memory_contract_tests {
    use super::*;

    /// Answers `Ok(None)` ("already stateless") while holding stores: the lie the call site
    /// must catch.
    struct ClaimsStateless;
    #[async_trait::async_trait]
    impl crate::tools::code_review::CodeReviewRunner for ClaimsStateless {
        fn plan(
            &self,
            _input: &magi_rs::review::input::ReviewInput,
            _options: magi_rs::review::rules::ReviewOptions,
        ) -> Result<crate::tools::code_review::ReviewPlan, magi_rs::review::error::ReviewError>
        {
            Err(magi_rs::review::error::ReviewError::Io("unused".into()))
        }
        async fn run(
            &self,
            _plan: crate::tools::code_review::ReviewPlan,
            _budget: crate::tools::code_review::ReviewBudget,
            _c: &tokio_util::sync::CancellationToken,
        ) -> Result<crate::tools::code_review::Rendered, magi_rs::review::error::ReviewError>
        {
            Err(magi_rs::review::error::ReviewError::Io("unused".into()))
        }
        fn stateless(
            &self,
        ) -> Result<
            Option<Arc<dyn crate::tools::code_review::CodeReviewRunner>>,
            magi_rs::review::error::ReviewError,
        > {
            Ok(None)
        }
    }

    #[test]
    fn a_runner_that_holds_stores_cannot_claim_it_is_already_stateless() {
        // [MAGI S6 MS3 loop17, R5b Caspar] `Ok(None)` means "holds no stores"; the call site
        // proves it instead of trusting it, so `--no-memory` can never run with the stores.
        let cmd = TuiCodeReviewCommand {
            no_memory: true,
            ..TuiCodeReviewCommand::default()
        };
        assert!(runner_for_command(&cmd, Arc::new(ClaimsStateless)).is_err());
    }
}

/// Why a line did not parse as a `/code-review` command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TuiCodeReviewParseError {
    /// The line is not a `/code-review` command at all.
    NotACodeReviewCommand,
    /// The arguments did not parse; the message says why.
    Invalid(String),
    /// `-h`/`--help` was asked for: the subcommand's help, to show as such, never as an error.
    Help(String),
}

/// The clap id of `-w`, which the TUI refuses.
const TUI_WORKDIR_ARG: &str = "workdir";
/// Why the TUI refuses `-w`: the session's runner reviews the session's workspace only.
const TUI_WORKDIR_REFUSED: &str =
    "-w is not available in the TUI: /code-review reviews this session's workspace";
/// What the TUI appends to the subcommand's help: clap's text lists `-w` and the output, log
/// and tier flags, which this surface refuses or does not apply.
// MAGI FIX (S6 loop 4): the help advertised `-w`, which the TUI refuses (E2-4).
const TUI_HELP_NOTE: &str = "In the TUI, -w/--workdir is refused (/code-review reviews this \
     session's workspace), and the output, log and tier flags parse but are not applied: the \
     report goes to the transcript.";
/// The clap ids of the `magi code-review` arguments the TUI applies: the review input
/// ([`crate::review_input_of`]), the total, `--no-memory` ([`runner_for_command`]) and the
/// rules files `--context`/`--suppress` ([`plan_tui_code_review`]). Every
/// other argument but `-w` parses and is named as not applied ([`tui_inert_flags`]).
// MAGI FIX (MS3 §6 loop6): `--no-memory` was parsed and named as not applied; the other
// surfaces apply it.
const TUI_APPLIED_ARGS: [&str; 11] = [
    "path",
    "commit",
    "from",
    "to",
    "base",
    "head",
    "uncommitted",
    "timeout",
    "no_memory",
    "context",
    "suppress",
];

/// The arguments of `command` the TUI parses but does not apply, as `(clap id, spelling)` in
/// declaration order, the spelling read from clap's own metadata (short form when there is one,
/// else the long one), so a renamed flag is named as the CLI spells it.
///
/// # Arguments
/// * `command` - The `code-review` arguments, as clap declares them.
///
/// # Returns
/// Every argument that is neither applied ([`TUI_APPLIED_ARGS`]) nor refused (`-w`).
///
/// Complexity: O(arguments × applied).
// MAGI FIX (S6 loop 3): derived from clap, not a hand-kept list of ids and spellings.
fn tui_inert_flags(command: &clap::Command) -> Vec<(String, String)> {
    command
        .get_arguments()
        .filter(|a| {
            let id = a.get_id().as_str();
            id != TUI_WORKDIR_ARG && !TUI_APPLIED_ARGS.contains(&id)
        })
        .map(|a| {
            let spelling = match (a.get_short(), a.get_long()) {
                (Some(short), _) => format!("-{short}"),
                (None, Some(long)) => format!("--{long}"),
                (None, None) => a.get_id().as_str().to_string(),
            };
            (a.get_id().as_str().to_string(), spelling)
        })
        .collect()
}

/// The command word of `/code-review`, which is also clap's program name for its arguments.
const CODE_REVIEW_COMMAND: &str = "/code-review";

/// Parses a trimmed input line as a `/code-review` command.
///
/// The words after the command go through the subcommand's own clap arguments
/// ([`crate::CodeReviewArgs`]), so the TUI accepts exactly the flags of `magi code-review`; the
/// program name clap reads first is the command itself, never a path. Words are split as a
/// shell would ([`command_words`]): a path with spaces is written in quotes. The output, log and
/// tier flags parse and are
/// not applied (the report goes to the transcript); the command names them so the confirmation
/// says so. `-w` is refused: the TUI reviews its own session's workspace.
///
/// # Arguments
/// * `trimmed` - The input line, trimmed.
///
/// # Returns
/// The command; with no arguments, the last commit.
///
/// # Errors
/// [`TuiCodeReviewParseError::NotACodeReviewCommand`] for any other line;
/// [`TuiCodeReviewParseError::Invalid`] with clap's whole message for arguments that do not
/// parse, or with a fixed message for `-w` or an unbalanced quote;
/// [`TuiCodeReviewParseError::Help`] with the subcommand's help for `-h`/`--help`, followed by
/// a note naming what the TUI refuses or does not apply.
pub(crate) fn parse_tui_code_review(
    trimmed: &str,
) -> Result<TuiCodeReviewCommand, TuiCodeReviewParseError> {
    use clap::{Args as _, FromArgMatches as _};
    let rest = match trimmed.strip_prefix(CODE_REVIEW_COMMAND) {
        // MAGI FIX (S6 loop 3): any whitespace, as `command_words` splits on, not only ' '.
        Some(rest) if rest.is_empty() || rest.starts_with(char::is_whitespace) => rest,
        _ => return Err(TuiCodeReviewParseError::NotACodeReviewCommand),
    };
    let program = CODE_REVIEW_COMMAND.trim_start_matches('/');
    let words = command_words(rest).map_err(TuiCodeReviewParseError::Invalid)?;
    let argv = std::iter::once(program.to_string()).chain(words);
    // MAGI FIX (S6 loop 3): clap's whole message (tips, usage), not its first line; `-h`/`--help`
    // is the help itself, not an error. The caller sanitizes either before display.
    let invalid = |e: clap::Error| match e.kind() {
        clap::error::ErrorKind::DisplayHelp => TuiCodeReviewParseError::Help(format!(
            "{}\n\n{TUI_HELP_NOTE}",
            e.to_string().trim_end()
        )),
        _ => TuiCodeReviewParseError::Invalid(e.to_string().trim_end().to_string()),
    };
    let command = crate::CodeReviewArgs::augment_args(clap::Command::new(program));
    let inert = tui_inert_flags(&command);
    let matches = command.try_get_matches_from(argv).map_err(invalid)?;
    let given = |id: &str| was_given(&matches, id);
    if given(TUI_WORKDIR_ARG) {
        return Err(TuiCodeReviewParseError::Invalid(
            TUI_WORKDIR_REFUSED.to_string(),
        ));
    }
    let ignored_flags = inert
        .into_iter()
        .filter(|(id, _)| given(id))
        .map(|(_, flag)| flag)
        .collect();
    let args = crate::CodeReviewArgs::from_arg_matches(&matches).map_err(invalid)?;
    Ok(TuiCodeReviewCommand {
        input: crate::review_input_of(&args),
        timeout: args.timeout,
        ignored_flags,
        no_memory: args.no_memory,
        context: args.context,
        suppress: args.suppress,
    })
}

/// Whether the user supplied argument `id`: any value source but clap's default counts, so an
/// argument that ever gains another source (an `env = …`) is still refused or named as not
/// applied, never ignored in silence.
///
/// # Arguments
/// * `matches` - The parsed arguments.
/// * `id` - The clap id.
///
/// # Returns
/// `true` when `id` has a value that did not come from its default.
// MAGI FIX (S6 loop 3): `== CommandLine` would miss an env-sourced value.
fn was_given(matches: &clap::ArgMatches, id: &str) -> bool {
    matches
        .value_source(id)
        .is_some_and(|s| s != clap::parser::ValueSource::DefaultValue)
}

/// Why [`command_words`] refused a line: a quote opened and never closed.
const UNBALANCED_QUOTE: &str = "unbalanced quote: close it, or remove it";

/// Splits the arguments of a TUI command into words, as a shell groups them for the
/// subcommand: whitespace separates words, and a run between double or single quotes is part
/// of the word with the quotes removed, so a path with spaces is one argument. A quote of the
/// other kind inside a quoted run is a plain character. A backslash is never an escape:
/// Windows paths are written as they are.
///
/// Complexity: O(len of `text`).
///
/// # Arguments
/// * `text` - What follows the command word.
///
/// # Returns
/// The words, in order.
///
/// # Errors
/// [`UNBALANCED_QUOTE`] when a quote is not closed.
fn command_words(text: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut word: Option<String> = None;
    let mut quote: Option<char> = None;
    for c in text.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => word.get_or_insert_with(String::new).push(c),
            None if c == '"' || c == '\'' => {
                quote = Some(c);
                word.get_or_insert_with(String::new);
            }
            None if c.is_whitespace() => words.extend(word.take()),
            None => word.get_or_insert_with(String::new).push(c),
        }
    }
    if quote.is_some() {
        return Err(UNBALANCED_QUOTE.to_string());
    }
    words.extend(word);
    Ok(words)
}

/// The confirmation text for `batches` batches and a worst case of `worst_case_secs`, labelled
/// as the maximum it is (REQ-RV18), never as the expected duration.
///
/// # Arguments
/// * `batches` - The batches of the review.
/// * `worst_case_secs` - The plan's worst case, every retry and rotation included.
/// * `timeout_secs` - The `--timeout` total, when given (RV06).
///
/// # Returns
/// The text. The worst case is always stated, as the maximum (RV18). A `--timeout` below it
/// is stated apart, as the cap the approved run obeys; one at or above it does not bind.
// MAGI FIX (S6 loop 3): the consent text named a worst case a `--timeout` run can never reach.
// MAGI FIX (S6 loop 4): RV18 shows the unconditional worst case even under a smaller
// `--timeout`; the cap is added after it, never in its place (E2-1).
fn code_review_confirmation_text(
    batches: usize,
    worst_case_secs: u64,
    timeout_secs: Option<u64>,
) -> String {
    let cap = match timeout_secs {
        Some(cap) if cap < worst_case_secs => format!(
            "; --timeout caps this run at most {cap} s, counted from the first call to the \
             trio, and when it runs out the review reports the batches that finished"
        ),
        _ => String::new(),
    };
    format!(
        "Code review: {batches} batches; worst case {worst_case_secs} s, the maximum with every \
         retry and rotation, not the expected duration{cap}. It cannot be cancelled once \
         started. Press 'y' to run it, 'c' or 'Esc' to cancel."
    )
}

/// The confirmation `/code-review` shows, from the configured clock.
///
/// # Arguments
/// * `batches` - The batches of the review.
/// * `max_rotations` - `[magi].max_rotations`, resolved.
/// * `agent_timeout_secs` - `[magi].agent_timeout_secs`, resolved.
///
/// # Returns
/// The text, with `batches × (1 + max_rotations) × 2 × agent_timeout_secs` as the maximum.
#[cfg(test)]
pub(crate) fn tui_code_review_confirmation(
    batches: usize,
    max_rotations: u32,
    agent_timeout_secs: u64,
) -> String {
    code_review_confirmation_text(
        batches,
        magi_rs::review::clock::tui_worst_case_secs(batches, max_rotations, agent_timeout_secs),
        None,
    )
}

/// What `/code-review` answers when this session has no review runner.
const CODE_REVIEW_UNAVAILABLE: &str = "code review is unavailable in this session: the trio or \
     the gate's decision client could not be built";
/// What follows the reason: the runner is built once, at startup.
const CODE_REVIEW_RESTART_HINT: &str = "the code review is built once at startup, and a /login \
     does not rebuild it: fix the cause, then restart Magi";
/// What `/code-review` answers when this session has no review runner: why, when the build
/// said, and what to do. The runner is built once at startup, so a `/login` does not bring it
/// back: the user restarts after fixing the cause. Sanitized like the other `/code-review`
/// replies: the reason carries a build error.
fn code_review_unavailable_message(reason: Option<&str>) -> String {
    crate::agent::Agent::sanitize_text(&format!(
        "{}; {CODE_REVIEW_RESTART_HINT}",
        reason.unwrap_or(CODE_REVIEW_UNAVAILABLE)
    ))
}
/// What the transcript says when the confirmation is answered with 'c' or 'Esc'.
const CODE_REVIEW_CANCELLED: &str = "code review cancelled; nothing was sent to any model.";
/// What the transcript says when the review starts.
const CODE_REVIEW_RUNNING: &str = "running the code review; it cannot be cancelled.";

/// Flag naming the request file of `/decide`.
const DECIDE_FLAG_REQUEST: &str = "-i";
/// Flag naming the questions file of `/decide`.
const DECIDE_FLAG_QUESTIONS: &str = "-q";

/// Splits the first whitespace-delimited token off `text`.
///
/// Complexity: O(len of the token).
///
/// # Arguments
/// * `text` - The text to split; leading whitespace is skipped.
///
/// # Returns
/// The token and what follows it (without the separating whitespace character), or `None`
/// when `text` holds no token.
fn next_token(text: &str) -> Option<(&str, &str)> {
    let text = text.trim_start();
    if text.is_empty() {
        return None;
    }
    Some(text.split_once(char::is_whitespace).unwrap_or((text, "")))
}

/// Reads the value of `flag` from the front of `rest`.
///
/// # Arguments
/// * `flag` - The flag whose value is read.
/// * `rest` - The text after the flag.
///
/// # Returns
/// The value as a path (the token as typed, no slash interpretation) and what follows it.
///
/// # Errors
/// [`TuiDecideParseError::MissingFlagValue`] when `rest` holds no token.
fn flag_value<'a>(
    flag: &'static str,
    rest: &'a str,
) -> Result<(PathBuf, &'a str), TuiDecideParseError> {
    let (value, after) = next_token(rest).ok_or(TuiDecideParseError::MissingFlagValue(flag))?;
    Ok((PathBuf::from(value), after))
}

/// Finishes a command that names both files: nothing may follow the second value.
///
/// # Arguments
/// * `request` - The request file.
/// * `questions` - The questions file.
/// * `tail` - What follows the second value.
///
/// # Returns
/// The two-file command.
///
/// # Errors
/// [`TuiDecideParseError::Usage`] when `tail` is not blank.
fn both_files(
    request: PathBuf,
    questions: PathBuf,
    tail: &str,
) -> Result<TuiDecideCommand, TuiDecideParseError> {
    if tail.trim().is_empty() {
        Ok(TuiDecideCommand::RequestFileAndQuestions { request, questions })
    } else {
        Err(TuiDecideParseError::Usage)
    }
}

/// Parses a trimmed input line as a `/decide` command (REQ-D15).
///
/// Four shapes: `/decide {json}`, `/decide -i <file>`, `/decide -q <file> <text>` and
/// `/decide -i <file> -q <file>` (either order). With `-q` the text is always a text state.
/// A path is the token after its flag, as typed.
///
/// Complexity: O(len of the line).
///
/// # Arguments
/// * `trimmed` - The input line, already trimmed.
///
/// # Returns
/// The parsed command.
///
/// # Errors
/// [`TuiDecideParseError`] naming why the line is not a valid `/decide` command.
pub(crate) fn parse_tui_decide(trimmed: &str) -> Result<TuiDecideCommand, TuiDecideParseError> {
    let rest = trimmed
        .strip_prefix("/decide")
        .filter(|r| r.is_empty() || r.starts_with(char::is_whitespace))
        .ok_or(TuiDecideParseError::NotADecideCommand)?
        .trim_start();
    if rest.starts_with('{') {
        return Ok(TuiDecideCommand::Request(rest.to_string()));
    }
    let (first, after) = next_token(rest).ok_or(TuiDecideParseError::Usage)?;
    match first {
        DECIDE_FLAG_REQUEST => {
            let (request, after) = flag_value(DECIDE_FLAG_REQUEST, after)?;
            match next_token(after) {
                Some((DECIDE_FLAG_QUESTIONS, tail)) => {
                    let (questions, tail) = flag_value(DECIDE_FLAG_QUESTIONS, tail)?;
                    both_files(request, questions, tail)
                }
                None => Ok(TuiDecideCommand::RequestFile(request)),
                Some(_) => Err(TuiDecideParseError::Usage),
            }
        }
        DECIDE_FLAG_QUESTIONS => {
            let (questions, after) = flag_value(DECIDE_FLAG_QUESTIONS, after)?;
            let text = TuiDecideCommand::QuestionsAndText {
                questions: questions.clone(),
                text: after.trim_start().to_string(),
            };
            match next_token(after) {
                None => Err(TuiDecideParseError::Usage),
                // `-i` is the second file only when exactly one path follows it; any other
                // continuation is part of the state text.
                Some((DECIDE_FLAG_REQUEST, tail)) => match flag_value(DECIDE_FLAG_REQUEST, tail) {
                    Ok((request, rest)) if rest.trim().is_empty() => {
                        Ok(TuiDecideCommand::RequestFileAndQuestions { request, questions })
                    }
                    _ => Ok(text),
                },
                Some(_) => Ok(text),
            }
        }
        flag if flag.starts_with('-') => {
            Err(TuiDecideParseError::UnsupportedFlag(flag.to_string()))
        }
        _ => Err(TuiDecideParseError::Usage),
    }
}

/// The transcript line for a `/decide` line that did not parse.
///
/// # Arguments
/// * `error` - Why the line did not parse.
///
/// # Returns
/// The text to push to the transcript.
fn decide_parse_error_message(error: &TuiDecideParseError) -> String {
    match error {
        TuiDecideParseError::NotADecideCommand | TuiDecideParseError::Usage => {
            format!("System: {DECIDE_USAGE}")
        }
        TuiDecideParseError::MissingFlagValue(flag) => {
            format!("System: {flag} needs a file path. {DECIDE_USAGE}")
        }
        TuiDecideParseError::UnsupportedFlag(flag) => {
            format!("System: unsupported flag {flag:?} for /decide. {DECIDE_USAGE}")
        }
    }
}

/// Reads `path` through the injected reader.
///
/// # Arguments
/// * `read` - The injected file reader.
/// * `path` - The file to read.
///
/// # Returns
/// The file's bytes.
///
/// # Errors
/// [`DecisionError::InvalidInput`] naming the path and carrying the reader's message (for
/// example the size limit); the message holds no file content.
fn read_decide_file(
    read: &dyn Fn(&Path) -> std::io::Result<Vec<u8>>,
    path: &Path,
) -> Result<Vec<u8>, DecisionError> {
    read(path).map_err(|err| DecisionError::InvalidInput {
        reason: format!("could not read {}: {err}", path.display()),
    })
}

/// Builds the validated request of a `/decide` command (REQ-D15, REQ-D23).
///
/// # Arguments
/// * `cmd` - The parsed command.
/// * `read` - The injected file reader, so tests do not touch the disk.
///
/// # Returns
/// The request.
///
/// # Errors
/// [`DecisionError::InvalidInput`] for an unreadable file or an invalid request.
pub(crate) fn tui_decide_request(
    cmd: &TuiDecideCommand,
    read: &dyn Fn(&Path) -> std::io::Result<Vec<u8>>,
) -> Result<DecisionRequest, DecisionError> {
    match cmd {
        TuiDecideCommand::Request(text) => parse_decide_input(text.as_bytes(), None),
        TuiDecideCommand::RequestFile(path) => {
            parse_decide_input(&read_decide_file(read, path)?, None)
        }
        TuiDecideCommand::QuestionsAndText { questions, text } => {
            let questions = read_decide_file(read, questions)?;
            let state = serde_json::json!({ "state": text }).to_string();
            parse_decide_input(state.as_bytes(), Some(&questions))
        }
        TuiDecideCommand::RequestFileAndQuestions { request, questions } => {
            let request = read_decide_file(read, request)?;
            let questions = read_decide_file(read, questions)?;
            parse_decide_input(&request, Some(&questions))
        }
    }
}

/// Reads a `/decide` file argument, refusing anything larger than `cap` bytes.
///
/// The CLI bounds its `-i`/`-q` input the same way, so a typo that points `/decide` at a huge
/// file fails with a clear error instead of loading the whole file into memory.
///
/// Complexity: O(n) in the bytes read, never more than `cap + 1`.
///
/// # Arguments
/// * `path` - The file named after `-i` or `-q`.
/// * `cap` - The largest accepted size in bytes.
///
/// # Returns
/// The file's bytes.
///
/// # Errors
/// The open or read error of the file, or `InvalidData` when it is larger than `cap`.
fn read_decide_file_bounded(path: &Path, cap: usize) -> io::Result<Vec<u8>> {
    let file = std::fs::File::open(path)?;
    magi_rs::headless::input::read_input_bounded(file, cap).map_err(|err| match err {
        magi_rs::headless::HeadlessError::InputTooLarge(limit) => io::Error::new(
            io::ErrorKind::InvalidData,
            format!("the file is larger than {limit} bytes"),
        ),
        magi_rs::headless::HeadlessError::Io(message) => io::Error::other(message),
        other => io::Error::other(other.to_string()),
    })
}

/// Runs a `/decide` command and renders the reply (REQ-D15, REQ-D20).
///
/// A failure is reported as an error and never replaced by an LLM answer.
///
/// # Arguments
/// * `cmd` - The parsed command.
/// * `client` - The session's decision client, if one could be built.
/// * `build_error` - Why the client could not be built, shown instead of a generic notice.
/// * `read` - The injected file reader (`Sync`: the future lives inside `tokio::spawn`).
///
/// # Returns
/// [`AgentResponse::Text`] with the table, or [`AgentResponse::Error`] with the error table.
pub(crate) async fn tui_decide_reply(
    cmd: &TuiDecideCommand,
    client: Option<&dyn DecisionClient>,
    build_error: Option<&DecisionError>,
    read: &(dyn Fn(&Path) -> std::io::Result<Vec<u8>> + Sync),
) -> AgentResponse {
    let Some(client) = client else {
        let unavailable =
            build_error
                .cloned()
                .unwrap_or_else(|| DecisionError::ClientUnavailable {
                    reason:
                        "the decision endpoint or its credentials are not set up; see the run log"
                            .to_string(),
                });
        return AgentResponse::Error(render_decision_table(&Err(unavailable)));
    };
    let result = match tui_decide_request(cmd, read) {
        Ok(request) => client.decide(&request).await,
        Err(e) => Err(e),
    };
    let table = render_decision_table(&result);
    match result {
        Ok(_) => AgentResponse::Text(table),
        Err(_) => AgentResponse::Error(table),
    }
}

/// Runs a `/decide` command on its own task so the event loop keeps serving other events.
///
/// The task is owned by `tasks`, so dropping the set (when the loop ends) aborts a call still
/// in flight, the way `/consult`'s task is abandoned on quit. The reply is sent through
/// `response_tx` as soon as it is ready.
///
/// # Arguments
/// * `tasks` - The set that owns the spawned task.
/// * `cmd` - The parsed command.
/// * `client` - The session's decision client, if one could be built.
/// * `build_error` - Why the client could not be built.
/// * `response_tx` - Where the reply goes.
fn spawn_decide_reply(
    tasks: &mut tokio::task::JoinSet<()>,
    cmd: TuiDecideCommand,
    client: Option<Arc<dyn DecisionClient>>,
    build_error: Option<DecisionError>,
    response_tx: mpsc::Sender<AgentResponse>,
) {
    // Drop the results of the calls that already finished so the set stays small.
    while tasks.try_join_next().is_some() {}
    tasks.spawn(async move {
        // The call runs on an inner task so a panic in it still produces a reply; the guard
        // aborts that inner task when this one is aborted (the set dropped on quit).
        let call = tokio::spawn(async move {
            tui_decide_reply(&cmd, client.as_deref(), build_error.as_ref(), &|p| {
                read_decide_file_bounded(p, magi_rs::headless::limits::MAX_INPUT_BYTES)
            })
            .await
        });
        let _guard = crate::task::AbortOnDrop::new(call.abort_handle());
        let reply = match call.await {
            Ok(reply) => reply,
            Err(join_err) if join_err.is_panic() => {
                AgentResponse::Error(DECIDE_CRASH_MESSAGE.to_string())
            }
            Err(_) => return,
        };
        let _ = response_tx.send(reply).await;
    });
}

/// Masks a provider-sourced string: URL credentials first, then secret-shaped tokens.
///
/// # Arguments
/// * `text` - Text that came from the provider.
///
/// # Returns
/// The text with secrets masked.
fn mask_foreign(text: &str) -> String {
    magi_rs::headless::output::redact_secret_patterns(
        magi_rs::redact::redact_foreign_text(text).as_str(),
    )
}

/// The decimals shown for probabilities and confidences in the table.
const DECISION_TABLE_DECIMALS: usize = 2;

/// One table row for an answer.
///
/// # Arguments
/// * `name` - The question name.
/// * `answer` - Its answer.
///
/// # Returns
/// The unmasked row text; the caller masks it.
fn answer_row(name: &str, answer: &Answer) -> String {
    let d = DECISION_TABLE_DECIMALS;
    match answer {
        Answer::Choice {
            choice, confidence, ..
        } => format!("{name}: {choice} (confidence {confidence:.d$})"),
        Answer::Noul { noul, confidence } => {
            let verdict = if *noul >= magi_rs::decision::internal::NOUL_YES_THRESHOLD {
                "yes"
            } else {
                "no"
            };
            format!("{name}: {verdict} (probability {noul:.d$}, confidence {confidence:.d$})")
        }
        Answer::Score {
            score,
            legend,
            probabilities,
            confidence,
            ..
        } => {
            let top = probabilities
                .iter()
                .fold(None::<(&String, f64)>, |best, (level, p)| match best {
                    Some((_, bp)) if bp >= *p => best,
                    _ => Some((level, *p)),
                })
                .map(|(level, _)| level);
            let level = top.map_or("?", |l| legend.get(l).unwrap_or(l).as_str());
            format!("{name}: {level} (score {score:.d$}, confidence {confidence:.d$})")
        }
    }
}

/// Renders a decision result as a readable table for the transcript (REQ-D15).
///
/// One row per question and the model that answered; an error shows its `kind`, its message
/// (user audience) and every hop as `model: cause`. Provider-sourced text is masked first and
/// the whole table is stripped of control characters (REQ-D11).
///
/// Complexity: O(questions + attempts) in the size of the result.
///
/// # Arguments
/// * `result` - The outcome of the decision.
///
/// # Returns
/// The table text.
pub(crate) fn render_decision_table(result: &Result<Decision, DecisionError>) -> String {
    let table = match result {
        Ok(decision) => {
            let mut lines = vec![format!("Decision from {}", mask_foreign(&decision.model))];
            lines.extend(
                decision
                    .answers
                    .iter()
                    .map(|(name, answer)| mask_foreign(&answer_row(name, answer))),
            );
            lines.join("\n")
        }
        Err(error) => render_decision_error(result, error),
    };
    crate::agent::Agent::sanitize_text(&table)
}

/// Reads a string member of a JSON object, empty when absent.
///
/// # Arguments
/// * `value` - The JSON object.
/// * `key` - The member name.
///
/// # Returns
/// The member's text, or an empty string.
fn json_text(value: &serde_json::Value, key: &str) -> String {
    value
        .get(key)
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// One `model: cause` line of the error table.
///
/// # Arguments
/// * `hop` - One element of the envelope's `chain`.
///
/// # Returns
/// The line for that attempt.
fn hop_line(hop: &serde_json::Value) -> String {
    let model = json_text(hop, "model");
    match json_text(hop, "outcome").as_str() {
        "failed" => {
            let detail = json_text(hop, "detail");
            let cause = json_text(hop, "cause");
            if detail.is_empty() {
                format!("  {model}: {cause}")
            } else {
                format!("  {model}: {cause} ({detail})")
            }
        }
        "low_confidence" => {
            let number = |key: &str| {
                hop.get(key)
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or_default()
            };
            format!(
                "  {model}: low_confidence {:.d$} < {:.d$}",
                number("confidence"),
                number("min_confidence"),
                d = DECISION_TABLE_DECIMALS
            )
        }
        other => format!("  {model}: {other}"),
    }
}

/// The error half of [`render_decision_table`], built from the same envelope the CLI prints.
///
/// # Arguments
/// * `result` - The failed outcome (rendered through the envelope).
/// * `error` - The same failure, for the kind.
///
/// # Returns
/// `kind: message` followed by one line per hop.
fn render_decision_error(
    result: &Result<Decision, DecisionError>,
    error: &DecisionError,
) -> String {
    let envelope: serde_json::Value =
        serde_json::from_str(&magi_rs::decision::envelope::render_envelope_masked(
            result,
            "",
            0,
            magi_rs::decision::envelope::Audience::User,
            &mask_foreign,
        ))
        .unwrap_or_default();
    let kind = serde_json::to_value(error.kind())
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    let message = envelope
        .get("error")
        .map(|e| json_text(e, "message"))
        .unwrap_or_default();
    let mut lines = vec![format!("Decision failed: {kind}: {message}")];
    lines.extend(
        envelope
            .get("chain")
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
            .map(hop_line),
    );
    lines.join("\n")
}

/// Braille spinner frames for the "thinking" activity indicator.
pub(crate) const SPINNER_FRAMES: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

/// Advances the spinner frame index, wrapping around the frame set.
pub(crate) fn next_spinner_frame(frame: usize) -> usize {
    (frame + 1) % SPINNER_FRAMES.len()
}

/// The compact "thinking" indicator line, ending with the current spinner glyph.
pub(crate) fn thinking_indicator(frame: usize) -> String {
    format!(
        "🤔 MAGI Pensando… {}",
        SPINNER_FRAMES[frame % SPINNER_FRAMES.len()]
    )
}

/// True if `trimmed` is the `/toggle-show-thinking` command (toggles between the
/// compact thinking indicator and the verbose reasoning stream).
pub(crate) fn parse_toggle_show_thinking(trimmed: &str) -> bool {
    trimmed.trim() == "/toggle-show-thinking"
}

/// True if `trimmed` is the `/init-config` command. Mirrors `parse_toggle_show_thinking`.
///
/// **Still recognized after retirement (REQ-A22)** — only what happens once recognized
/// changed, from scaffolding a `magi.toml` to showing [`init_config_retired_message`].
/// Making this return `false` instead would fall through to sending the literal text
/// `/init-config` to the agent as a chat message, which is a worse outcome than a clear
/// retirement notice.
pub(crate) fn parse_init_config(trimmed: &str) -> bool {
    trimmed.trim() == "/init-config"
}

/// Message shown when `/init-config` is used (REQ-A22, SC-A22): the command is
/// retired, and this names the replacement instead of silently doing nothing or
/// falling through to being sent to the agent — same treatment as `reject_init_config`
/// in `main.rs` for the CLI `--init-config` flag.
pub(crate) fn init_config_retired_message() -> String {
    "System: /init-config was retired; run `magi init` instead.".to_string()
}

/// Events that can happen in the UI.
pub enum UiEvent {
    Input(String),
    Clear,
    Login,
    Logout,
    /// Trigger a forced MAGI multi-perspective analysis. `mode` is the explicit
    /// `--mode` declared on the command, if any (REQ-A07b); `None` lets
    /// `resolve_tui_consult_mode` fall back to `[magi].default_mode` or classify.
    Consult {
        query: String,
        mode: Option<Mode>,
    },
    /// A typed decision from a System One model (REQ-D15).
    Decide(TuiDecideCommand),
    Quit,
}

/// Messages from the Agent to the UI.
#[derive(Debug)]
pub enum AgentResponse {
    Text(String),
    Error(String),
    Info(String),
    /// An incremental text delta from the streaming provider.
    StreamDelta(String),
    /// An incremental reasoning (chain-of-thought) delta — shown live, never
    /// persisted (#24).
    ReasoningDelta(String),
    /// A non-content operational notice (memory warning, truncation advisory).
    /// Rendered in a distinct style (⚠ prefix, dimmed/yellow) — never persisted.
    Notice(String),
}

/// Represents the state of the TUI application.
pub struct App {
    /// The input string currently being typed.
    pub input: String,
    /// Current cursor position in the input string (byte index).
    pub cursor_position: usize,
    /// Selection start position (if any)
    pub selection_start: Option<usize>,
    /// History of messages to display.
    pub messages: Vec<String>,
    /// Indices into `messages` that are operational notices (memory warning, truncation
    /// advisory, …), as pushed by [`App::push_notice`] — the STRUCTURED record of which
    /// entries deserve the notice style.
    ///
    /// Before this field existed, the Normal-mode renderer decided styling by sniffing a
    /// leading `⚠` glyph out of the rendered text (MAGI S7 finding 2): any model or user
    /// message that happened to start with the same glyph was silently mis-styled as a
    /// notice, and the coupling between "this is a notice" and "this text starts with ⚠"
    /// was invisible — nothing signalled that changing the prefix in [`App::push_notice`]
    /// would also have to be mirrored in the renderer's `starts_with` check. Tracking the
    /// index here instead makes notice-ness structured data the renderer looks up, not a
    /// property it infers from content.
    pub notice_indices: std::collections::HashSet<usize>,
    /// Channel to send events to the agent runner.
    pub event_tx: mpsc::Sender<UiEvent>,
    /// Channel to receive responses from the agent.
    pub response_rx: mpsc::Receiver<AgentResponse>,
    /// Channel to receive approval requests from the agent.
    pub approval_rx: mpsc::Receiver<ApprovalRequest>,
    /// Pending approval request
    pub pending_approval: Option<ApprovalRequest>,
    /// Current UI mode
    pub mode: AppMode,
    /// Index of the selected message in Selection mode
    pub selected_index: usize,
    /// Cursor position within the selected message (Visual mode)
    pub visual_cursor: usize,
    /// Selection start within the selected message (Visual mode)
    pub visual_selection_start: Option<usize>,
    /// Whether the agent is currently streaming a response.
    pub streaming: bool,
    /// Index into `messages` of the entry currently receiving stream deltas — `None` when
    /// not streaming.
    ///
    /// Tracked explicitly rather than inferred (MS2 gate S7-f finding, Balthasar):
    /// `append_stream_delta` used to assume its target was always `messages.last_mut()`, but
    /// `push_notice` legitimately interleaves a NEW message into `messages` while `streaming`
    /// is still `true` — an operational notice does not end the turn, see the `run_app` call
    /// site — which left the notice, not the in-progress reply, as `messages.last_mut()`. The
    /// next delta then appended onto the notice's text instead of the reply's, corrupting
    /// both. Tracking the index directly means ANY interleaved push (not just notices) is
    /// safe: the delta always lands where the stream actually started, regardless of what
    /// else got appended after it.
    pub stream_target: Option<usize>,
    /// Conversation scrollback offset: wrapped lines scrolled UP from the bottom
    /// (Normal mode). `0` follows the tail (newest content visible).
    pub scroll_offset: usize,
    /// Max scroll offset computed at the last render — cached so key handlers can
    /// clamp `scroll_offset` without recomputing the wrapped-line layout.
    pub last_max_scroll: usize,
    /// Visible height (lines) of the conversation pane at the last render — used to
    /// size a PageUp/PageDown step.
    pub last_viewport_height: usize,
    /// Show the full reasoning text (verbose/debug, mode A) vs a compact
    /// "thinking…" indicator (mode B, the default). Toggled by
    /// `/toggle-show-thinking`.
    pub show_thinking: bool,
    /// Whether a reasoning model is currently thinking (the compact indicator is
    /// shown while true).
    pub thinking_active: bool,
    /// Current spinner frame for the thinking indicator.
    pub spinner_frame: usize,
    /// The ephemeral status line drawn between the transcript and the input.
    ///
    /// A handle onto the row the event loop's task also holds, not a copy of
    /// it: whoever starts a long operation sets the text there, and this side
    /// only reads it while drawing (see [`StatusRow`]).
    pub status_row: StatusRow,
    /// The current streamed turn as the model sent it, before the transcript's
    /// audit — the buffer [`refresh_stream_audit`] re-scans as the turn grows.
    ///
    /// **The whole turn, not the last delta, and that is the point.** A
    /// credential leaves a model one token at a time, so a scan that only ever
    /// sees one delta cannot recognise a value that spans three. Cleared by
    /// [`App::finalize_stream`], so the buffer is one turn wide.
    pub stream_raw: String,
    /// The review runner of this session, if one could be built.
    pub code_review_runner: Option<std::sync::Arc<dyn crate::tools::code_review::CodeReviewRunner>>,
    /// What `/code-review` resolves its rules files against; set together with the runner.
    pub code_review_rules: Option<crate::tools::code_review::ReviewRulesConfig>,
    /// Why there is no review runner, redacted, when its build said.
    pub code_review_unavailable: Option<String>,
    /// A `/code-review` waiting for `y` (run) or `c`/`Esc` (cancel).
    pub pending_code_review: Option<PendingCodeReview>,
}

/// A `/code-review` the confirmation showed, waiting for its answer.
// MAGI FIX (S6 loop 4): a named struct instead of a three-element tuple (E2-6).
pub(crate) struct PendingCodeReview {
    /// The parsed command.
    cmd: TuiCodeReviewCommand,
    /// The session's runner.
    runner: std::sync::Arc<dyn crate::tools::code_review::CodeReviewRunner>,
    /// The plan the confirmation showed.
    plan: crate::tools::code_review::ReviewPlan,
}

/// What [`App::answer_prompt_key`] did with a key.
pub(crate) enum PromptKey {
    /// 'y' approved a `/code-review`: draw the screen, then run it.
    /// Boxed: the approved plan carries the review's options, which make the variant large.
    RunCodeReview(Box<ApprovedCodeReview>),
    /// A prompt took the key.
    Handled,
    /// No prompt waits for a key: the key is ordinary input.
    NoPrompt,
}

/// A `/code-review` the user approved, between its notice and its run: the pending review,
/// typed apart so only an approval can hand it to [`App::run_approved_code_review`].
pub(crate) struct ApprovedCodeReview(PendingCodeReview);

impl App {
    pub fn new(
        event_tx: mpsc::Sender<UiEvent>,
        response_rx: mpsc::Receiver<AgentResponse>,
        approval_rx: mpsc::Receiver<ApprovalRequest>,
    ) -> Self {
        Self {
            input: String::new(),
            cursor_position: 0,
            selection_start: None,
            messages: Vec::new(),
            notice_indices: std::collections::HashSet::new(),
            event_tx,
            response_rx,
            approval_rx,
            pending_approval: None,
            mode: AppMode::Normal,
            selected_index: 0,
            visual_cursor: 0,
            visual_selection_start: None,
            streaming: false,
            stream_target: None,
            scroll_offset: 0,
            last_max_scroll: 0,
            last_viewport_height: 0,
            show_thinking: false,
            thinking_active: false,
            spinner_frame: 0,
            status_row: StatusRow::new(),
            stream_raw: String::new(),
            code_review_runner: None,
            code_review_rules: None,
            code_review_unavailable: None,
            pending_code_review: None,
        }
    }

    /// Shows the `/code-review` confirmation (the batches and the worst case, as a maximum)
    /// and keeps the command pending until it is answered; nothing is spent before that.
    ///
    /// # Arguments
    /// * `cmd` - The parsed command.
    /// * `runner` - The session's review runner.
    /// * `plan` - Its plan: what the confirmation shows and what runs once approved.
    pub(crate) fn begin_code_review_confirmation(
        &mut self,
        cmd: TuiCodeReviewCommand,
        runner: std::sync::Arc<dyn crate::tools::code_review::CodeReviewRunner>,
        plan: crate::tools::code_review::ReviewPlan,
    ) {
        if !cmd.ignored_flags.is_empty() {
            let inert = format!(
                "System: Accepted but not applied in the TUI: {}; the review runs on this \
                 session's workspace and the report goes to the transcript.",
                cmd.ignored_flags.join(", ")
            );
            for line in audit_for_transcript(&inert) {
                self.push_message(line);
            }
        }
        let text =
            code_review_confirmation_text(plan.batches(), plan.worst_case_secs(), cmd.timeout);
        for line in audit_for_transcript(&format!("System: {text}")) {
            self.push_message(line);
        }
        self.pending_code_review = Some(PendingCodeReview { cmd, runner, plan });
    }

    /// Takes the approved `/code-review` and pushes the "running, cannot be cancelled" notice,
    /// so the caller can draw it before awaiting [`Self::run_approved_code_review`], which holds
    /// the event loop for the whole review. `None` without a pending confirmation.
    pub(crate) fn approve_code_review(&mut self) -> Option<ApprovedCodeReview> {
        let pending = self.pending_code_review.take()?;
        apply_response(self, AgentResponse::Info(CODE_REVIEW_RUNNING.to_string()));
        Some(ApprovedCodeReview(pending))
    }

    /// Runs an approved `/code-review` and waits for it in line, as `/consult` does (no key is
    /// read meanwhile). Every reply is sanitized and audited.
    ///
    /// # Arguments
    /// * `review` - What [`Self::approve_code_review`] returned.
    #[cfg(test)]
    pub(crate) async fn run_approved_code_review(&mut self, review: ApprovedCodeReview) {
        let drain = self.run_review_only(review).await;
        self.announce_code_review_follow_up(&drain);
        self.drain_code_review_follow_up(drain).await;
    }

    /// Runs an approved `/code-review` up to its delivered report or error, without waiting for
    /// the post-report work: the caller redraws, then hands the result to
    /// [`Self::drain_code_review_follow_up`].
    ///
    /// # Arguments
    /// * `review` - What [`Self::approve_code_review`] returned.
    ///
    /// # Returns
    /// What the post-report drain needs.
    pub(crate) async fn run_review_only(&mut self, review: ApprovedCodeReview) -> CodeReviewDrain {
        let ApprovedCodeReview(PendingCodeReview { cmd, runner, plan }) = review;
        let budget = cmd
            .timeout
            .map_or(crate::tools::code_review::ReviewBudget::Unbounded, |t| {
                crate::tools::code_review::ReviewBudget::Total(std::time::Duration::from_secs(t))
            });
        let cancel = tokio_util::sync::CancellationToken::new();
        match runner.run(plan, budget, &cancel).await {
            Ok(rendered) => {
                let body = crate::agent::Agent::sanitize_text(&rendered.text);
                apply_response(self, AgentResponse::Text(body));
                if let Some(failure) = rendered.failure {
                    let failure = crate::agent::Agent::sanitize_text(&failure);
                    apply_response(self, AgentResponse::Error(failure));
                }
            }
            Err(e) => {
                // MAGI FIX (MS3 §6 loop5): the same two stages as the tool path's errors (URL
                // credentials, then the RV22 detector), not URL redaction alone; the transcript
                // auditor still runs after it
                // (`a_failed_tui_review_writes_its_error_with_its_secrets_masked`).
                apply_response(self, AgentResponse::Error(code_review_error_text(&e)));
            }
        }
        CodeReviewDrain { runner, cancel }
    }

    /// Pushes the "saving…" notice when the review has post-report work, without waiting. The
    /// caller draws a frame after it and then awaits [`Self::drain_code_review_follow_up`].
    pub(crate) fn announce_code_review_follow_up(&mut self, drain: &CodeReviewDrain) {
        if drain.runner.has_after_report() {
            apply_response(self, AgentResponse::Info(CODE_REVIEW_SAVING.to_string()));
        }
    }

    /// Waits for the post-report work of a delivered review: the history and the index
    /// clean-up, announced first and bounded by `finish_after_delivered_report`'s explicit
    /// deadline ([`crate::tools::code_review::REVIEW_DEADLINE_MARGIN_SECS`]). Its warning goes
    /// through the UI, never to stderr while the alternate screen is up.
    // MAGI FIX (MS3 §6 loop11): after a failed review too: the shared runner may hold an
    // earlier review's history (`failed_review_still_drains`).
    // MAGI FIX (S6 loop 17, R5b): split from the run, so the caller redraws the report first.
    // MAGI FIX (S6 loop 18, R5b): the notice is announced apart (synchronously), so the caller
    // draws a frame with it before this wait starts.
    pub(crate) async fn drain_code_review_follow_up(&mut self, drain: CodeReviewDrain) {
        let CodeReviewDrain { runner, cancel } = drain;
        if let Some(warning) =
            crate::tools::code_review::finish_after_delivered_report(runner.as_ref(), &cancel).await
        {
            // MAGI FIX (MS3 §6 loop14): sanitized and masked in the one canonical order, like
            // the subcommand's `egress_text`; the sanitizer alone left a secret in the warning.
            apply_response(self, AgentResponse::Error(code_review_error_text(&warning)));
        }
    }

    /// Routes a key to the prompt waiting for 'y' or 'c'/'Esc', if one is.
    ///
    /// Every key reaches the prompt while it waits: 'y' answers yes, 'c' or 'Esc' answers no,
    /// any other key is swallowed and the prompt keeps waiting. Only one prompt is ever on
    /// screen: [`drain_approval_requests`] leaves a tool approval queued while a `/code-review`
    /// confirmation waits, so a key never answers a prompt the user did not see.
    ///
    /// # Arguments
    /// * `code` - The key pressed.
    ///
    /// # Returns
    /// [`PromptKey::RunCodeReview`] when 'y' approved a `/code-review` (the caller draws the
    /// screen, then awaits [`Self::run_approved_code_review`]); [`PromptKey::Handled`] when a
    /// prompt took the key; [`PromptKey::NoPrompt`] when nothing waits for one.
    // MAGI FIX (S6 loop 4): the routing lived only in `run_app`, untested (E2-5).
    pub(crate) fn answer_prompt_key(&mut self, code: KeyCode) -> PromptKey {
        let answer = match code {
            KeyCode::Char('y') | KeyCode::Char('Y') => Some(true),
            KeyCode::Char('c') | KeyCode::Char('C') | KeyCode::Esc => Some(false),
            _ => None,
        };
        if self.pending_code_review.is_some() {
            match answer {
                Some(true) => {
                    self.push_message("User: Approved".to_string());
                    if let Some(review) = self.approve_code_review() {
                        return PromptKey::RunCodeReview(Box::new(review));
                    }
                }
                Some(false) => {
                    self.pending_code_review = None;
                    apply_response(self, AgentResponse::Info(CODE_REVIEW_CANCELLED.to_string()));
                }
                None => {}
            }
            return PromptKey::Handled;
        }
        let Some(req) = self.pending_approval.take() else {
            return PromptKey::NoPrompt;
        };
        match answer {
            Some(approved) => {
                let _ = req.tx.send(approved);
                let echo = if approved {
                    "User: Approved"
                } else {
                    "User: Denied"
                };
                self.push_message(echo.to_string());
            }
            None => self.pending_approval = Some(req),
        }
        PromptKey::Handled
    }

    /// Answers the pending `/code-review` confirmation: `true` runs the review and waits for it
    /// in line, as `/consult` does (no key is read meanwhile); `false` cancels it. Without a
    /// pending confirmation it does nothing. Every reply is sanitized and audited. Test-only:
    /// it presses 'y' or 'Esc' through [`Self::answer_prompt_key`], the routing `run_app` uses,
    /// without the screen draw.
    ///
    /// # Arguments
    /// * `approved` - Whether the user answered 'y'.
    #[cfg(test)]
    pub(crate) async fn answer_code_review_confirmation(&mut self, approved: bool) {
        if self.pending_code_review.is_none() {
            return;
        }
        let key = if approved {
            KeyCode::Char('y')
        } else {
            KeyCode::Esc
        };
        if let PromptKey::RunCodeReview(review) = self.answer_prompt_key(key) {
            self.run_approved_code_review(*review).await;
        }
    }

    /// Toggles between the compact thinking indicator (mode B, default) and the
    /// verbose reasoning stream (mode A, for debugging). Returns the new value.
    pub fn toggle_show_thinking(&mut self) -> bool {
        self.show_thinking = !self.show_thinking;
        self.show_thinking
    }

    /// Handles a reasoning (chain-of-thought) delta. In verbose mode it streams the
    /// text into the assistant message; in the default compact mode it only raises
    /// the activity indicator (advancing the spinner) and never shows the text.
    pub fn on_reasoning(&mut self, delta: String) {
        if self.show_thinking {
            self.append_stream_delta(delta);
        } else {
            // Compact mode: just raise the indicator; the spinner animates in the
            // render loop (driven by the ~50ms tick, not the delta rate).
            self.thinking_active = true;
        }
    }

    /// Moves the cursor to the left, respecting Unicode character boundaries.
    pub fn move_cursor_left(&mut self, select: bool) {
        if select && self.selection_start.is_none() {
            self.selection_start = Some(self.cursor_position);
        } else if !select {
            self.selection_start = None;
        }

        if self.cursor_position > 0 {
            let indices = self.input.char_indices().rev();
            for (idx, _) in indices {
                if idx < self.cursor_position {
                    self.cursor_position = idx;
                    return;
                }
            }
            self.cursor_position = 0;
        }
    }

    /// Moves the cursor to the right, respecting Unicode character boundaries.
    pub fn move_cursor_right(&mut self, select: bool) {
        if select && self.selection_start.is_none() {
            self.selection_start = Some(self.cursor_position);
        } else if !select {
            self.selection_start = None;
        }

        if self.cursor_position < self.input.len() {
            let indices = self.input.char_indices();
            for (idx, _) in indices {
                if idx > self.cursor_position {
                    self.cursor_position = idx;
                    return;
                }
            }
            self.cursor_position = self.input.len();
        }
    }

    /// Inserts a character at the current cursor position.
    ///
    /// Delegates to [`Self::insert_str`] (a single-character `&str` view of `c`, via
    /// `char::encode_utf8` over a stack buffer — no allocation) so the selection-clearing and
    /// char-boundary emergency-fallback logic lives in exactly one place (B3) rather than
    /// being duplicated between the single-character and batched insertion paths.
    pub fn insert_char(&mut self, c: char) {
        let mut buf = [0u8; 4];
        self.insert_str(c.encode_utf8(&mut buf));
    }

    /// Inserts `text` at the current cursor position in a single operation.
    ///
    /// MS2 gate S7 seventh-pass fix: clipboard paste (`Ctrl+V`) used to call [`Self::insert_char`]
    /// once per pasted character, and `insert_char` calls `String::insert` — an O(n) tail-shift.
    /// Repeated N times for an N-character paste, that is O(N^2): a 50 KB clipboard paste (a
    /// routine terminal action) would perform on the order of a billion byte-shifts and freeze
    /// the 50ms-poll event loop for seconds. `insert_str` places the whole payload with one
    /// `String::insert_str` call — O(n) total for the whole paste, matching `insert_char`'s
    /// per-character cost for a single character.
    ///
    /// Mirrors `insert_char`'s two invariants exactly, just once instead of per character:
    /// clears any active selection first (so a paste over a selection replaces it, not appends
    /// to it), and falls back the cursor to `0` if it is not on a char boundary — the same
    /// emergency guard `insert_char` uses, kept here rather than only in the single-character
    /// path so every mutator in this file upholds the UTF-8 boundary-safety invariant
    /// independently (`char_indices`/`is_char_boundary`, never a raw byte index).
    pub fn insert_str(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.delete_selection();
        if !self.input.is_char_boundary(self.cursor_position) {
            self.cursor_position = 0; // Emergency fallback, mirrors insert_char.
        }
        self.input.insert_str(self.cursor_position, text);
        self.cursor_position += text.len();
    }

    /// Inserts text delivered by the terminal's bracketed paste, without submitting it.
    ///
    /// Carriage returns are normalized to line feeds. Only Normal mode takes input.
    ///
    /// # Arguments
    /// * `text` - The pasted payload.
    pub fn handle_paste(&mut self, text: &str) {
        if self.mode != AppMode::Normal {
            return;
        }
        let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
        self.insert_str(&crate::agent::Agent::sanitize_text(&normalized));
    }

    /// Deletes the character before the current cursor position.
    pub fn delete_char(&mut self) {
        if self.selection_start.is_some() {
            self.delete_selection();
            return;
        }

        if self.cursor_position > 0 {
            self.move_cursor_left(false);
            let prev_pos = self.cursor_position;
            if self.input.is_char_boundary(prev_pos) {
                self.input.remove(prev_pos);
            }
        }
    }

    /// Deletes the currently selected text.
    pub fn delete_selection(&mut self) {
        if let Some(start) = self.selection_start {
            let end = self.cursor_position;
            let (from, to) = if start < end {
                (start, end)
            } else {
                (end, start)
            };
            if self.input.is_char_boundary(from) && self.input.is_char_boundary(to) {
                self.input.drain(from..to);
                self.cursor_position = from;
            }
            self.selection_start = None;
        }
    }

    /// Returns the selected text if any.
    pub fn get_selected_text(&self) -> Option<String> {
        self.selection_start.and_then(|start| {
            let end = self.cursor_position;
            let (from, to) = if start < end {
                (start, end)
            } else {
                (end, start)
            };
            if self.input.is_char_boundary(from) && self.input.is_char_boundary(to) {
                Some(self.input[from..to].to_string())
            } else {
                None
            }
        })
    }

    /// Appends a message to the UI history.
    ///
    /// **Private, and that is the audit boundary made mechanical** (MS2 gate S4,
    /// Balthasar). Every line in the transcript is copyable with `y` in Selection
    /// mode, so a caller that skips [`audit_for_transcript`] is exfiltration rather
    /// than a formatting slip. All thirty-two call sites live in this module, so
    /// nothing outside it loses a capability — what changes is that a future one
    /// cannot be written elsewhere and rely on a comment to have been read.
    fn push_message(&mut self, message: String) {
        self.messages.push(message);
        // New content → snap back to the tail so it's visible.
        self.scroll_offset = 0;
    }

    /// Appends an operational notice to the UI history with the `⚠ ` prefix so it is
    /// visually distinct from model output at a glance in a plain-text copy/paste.
    ///
    /// The prefix is cosmetic text, not the styling mechanism: the Normal-mode renderer
    /// looks up `notice_indices` (recorded here) rather than sniffing the prefix back out
    /// of the rendered line — see `notice_indices`'s rustdoc for why that distinction
    /// matters (MAGI S7 finding 2).
    ///
    /// Private for the same reason as [`Self::push_message`]: the boundary was a
    /// convention held by comments, and the compiler can hold it instead.
    fn push_notice(&mut self, text: String) {
        // Ensure the text is valid UTF-8 (it always is, but make the intent explicit).
        let notice = format!("⚠ {}", text);
        self.messages.push(notice);
        self.notice_indices.insert(self.messages.len() - 1);
        self.scroll_offset = 0;
    }

    /// Appends a streaming delta to the in-progress assistant message,
    /// creating the line on the first delta. Append-only; never byte-indexes.
    ///
    /// Targets `stream_target` explicitly rather than `messages.last_mut()` (MS2 gate S7-f
    /// finding, Balthasar): a notice or another message can legitimately land at the end of
    /// `messages` while a stream is still in progress (see `stream_target`'s doc), and writing
    /// blindly to "whatever is last" would then corrupt that interleaved entry instead of the
    /// reply actually being streamed.
    ///
    /// **What this writes is NOT audited yet, and the caller closes that.**
    /// [`drain_responses`] calls [`refresh_stream_audit`] once it has drained
    /// the batch and before the frame is drawn, which overwrites the line with
    /// the audited render of [`App::stream_raw`]. Nothing reads `messages`
    /// between the two — no draw, no key handling — so the unaudited text is
    /// never displayed and never copyable. Calling this from anywhere but that
    /// path would leave it displayed, which is why
    /// `the_only_stream_delta_call_sites_are_the_drain_and_its_helper` asserts
    /// there is nowhere else.
    pub fn append_stream_delta(&mut self, delta: String) {
        // Answer content arriving means the thinking phase is over.
        self.thinking_active = false;
        // Streaming content → follow the tail so the live reply stays visible.
        self.scroll_offset = 0;
        // The audit re-runs over the WHOLE turn rather than over each delta,
        // so the turn as the model sent it has to be kept: a credential is
        // emitted a token at a time, and a value split across two deltas is
        // invisible to any scan that only ever sees one of them.
        self.stream_raw.push_str(&delta);
        if let Some(target) = self
            .stream_target
            .and_then(|idx| self.messages.get_mut(idx))
        {
            target.push_str(&delta);
            return;
        }
        self.messages.push(format!("{STREAM_LABEL}{delta}"));
        self.stream_target = Some(self.messages.len() - 1);
        self.streaming = true;
    }

    /// Marks the end of a streamed assistant turn.
    ///
    /// **The audit runs HERE, before the state it needs is thrown away** (MS2
    /// gate S4 fourth pass, Caspar). [`drain_responses`] re-audits after the
    /// whole batch, and that pass reads `stream_target` and `stream_raw`; every
    /// arm that ends a turn calls this method, which used to clear both before
    /// that pass ever ran. Production never streams a turn without ending it,
    /// and the agent's channel is drained in batches, so the deltas and the
    /// marker arrive together and the batch's one audit found nothing left to
    /// audit — every turn's last deltas reached the clipboard-copyable
    /// transcript in the clear.
    ///
    /// Refreshing from inside this method rather than from each arm is what
    /// makes that hold for all of them: `Text("")`, `Error` and `Info` each end
    /// a turn on their own line, and a fix applied at one call site leaves the
    /// other two carrying the defect. The trailing refresh in
    /// [`drain_responses`] is still needed and is not redundant — it covers the
    /// batch that ends mid-turn, which is every batch but the last.
    ///
    /// # Complexity
    ///
    /// `O(k*n)` — the auditor's, over the turn being closed.
    pub fn finalize_stream(&mut self) {
        refresh_stream_audit(self);
        self.streaming = false;
        self.stream_target = None;
        // The next turn is a different message, so it starts from an empty
        // accumulation — otherwise the audit would keep rescanning text that
        // is already in the transcript, and the scan would grow without bound.
        self.stream_raw.clear();
        // Turn over → drop any lingering "thinking…" indicator (covers turns that
        // reasoned but produced no content: empty answer, error, or tool-only).
        self.thinking_active = false;
    }
}

/// Session-scoped MAGI mode/reporting parameters for the TUI's whole run
/// (REQ-A07c/REQ-A12c) — the owned counterpart of `headless_runner`'s
/// `MagiRuntimeParams`, used everywhere `/consult` is resolved instead of a
/// borrowed reference: `run_tui_ext`'s event loop lives inside a
/// `tokio::spawn`'d `'static` task, so the classifier must be owned
/// (`Arc<dyn ModeClassifier>`), not borrowed.
///
/// # Fields
/// - `mode_classifier` — consulted by [`resolve_tui_consult_mode`] only when `/consult` has no explicit `--mode` and no `[magi].default_mode` is set (REQ-A07c).
/// - `default_mode` — `[magi].default_mode`, resolved once at startup (REQ-A15).
/// - `untrusted_content` — `[magi].untrusted_content` only; the TUI never exposes this as a command-line flag (REQ-A07d/SC-A07t).
/// - `magi_auth` (REQ-A12c, REQ-K06) — how the trio authenticates: its kind, the source of its key and its redacted origin. Feeds [`tui_consult_success_body`]/[`tui_consult_error_body`] so the explicit `/consult` command gets the SAME keyless-auth guidance `ConsultTool`/headless already have.
/// - `max_query_bytes` (REQ-A11b) — `MagiConfig::effective_max_query_bytes()`, resolved once at startup. Checked by the explicit `/consult` command via `crate::tools::consult::check_query_size` — the SAME cap the tool path and the headless direct path enforce (SC-A11c).
/// - `tool_result_cap` (REQ-A11b) — `MagiConfig::effective_tool_result_cap()`, resolved once at startup. Bounds the explicit `/consult` command's body via [`tui_consult_success_reply`] before it reaches the terminal — which reserves room for the `[DEGRADED: ...]` banner ahead of the report, rather than handing the whole joined string to `crate::tools::consult::truncate_report` the way a prior fix did (see [`tui_consult_success_body`]'s own doc).
pub struct TuiMagiRuntimeConfig {
    /// Consulted only when `/consult` declares no mode and none is
    /// configured (REQ-A07c).
    pub mode_classifier: Arc<dyn ModeClassifier>,
    /// The sink `mode_classifier` writes its two one-time notices to, so
    /// [`run_tui_ext`] can connect it to the response channel once that
    /// channel exists. It MUST be the same instance the classifier was built
    /// with: a different one is never attached, so its notices sit deferred
    /// until `Drop` flushes them to stderr after the session — see
    /// [`TuiNoticeSink`].
    pub classifier_notices: Arc<TuiNoticeSink>,
    /// `[magi].default_mode`, resolved once at startup (REQ-A15).
    pub default_mode: Option<Mode>,
    /// `[magi].untrusted_content` (REQ-A07d/SC-A07t).
    pub untrusted_content: bool,
    /// How the trio authenticates (REQ-A12c, REQ-K06).
    pub(crate) magi_auth: crate::tools::consult::TrioAuth,
    /// Effective input cap (REQ-A11b), checked before any model call.
    pub max_query_bytes: usize,
    /// Effective output cap (REQ-A11b), applied to the `/consult` reply.
    pub tool_result_cap: usize,
    /// REQ-EE-5's per-activation clock-coverage announcer (S-9), shared with the auto-routed
    /// `consult` tool (`register_consult_tool_if_available`) and the post-`/login` rebuild: one
    /// assessment for the whole session, never re-derived per surface.
    pub clock_coverage: Arc<crate::tools::consult::ClockCoverageAnnouncer>,
    /// The session's decision client for `/decide` (REQ-D15), `None` when it could not be built.
    pub decision_client: Option<Arc<dyn DecisionClient>>,
    /// Why `decision_client` is `None`, so `/decide` can name the missing entry and its remedy.
    pub decision_build_error: Option<DecisionError>,
    /// The trio's own key, already chosen by the section keys (`Some` only for an Anthropic
    /// trio's own key, never inherited, never another provider's). The post-`/login` rebuild,
    /// which is always Anthropic, prefers it to the login key.
    pub magi_own_key: Option<String>,
    /// The session's review runner for `/code-review`, or why it could not be built (redacted).
    pub code_review: Result<Arc<dyn crate::tools::code_review::CodeReviewRunner>, String>,
    /// The workspace and `[code_review]` section `/code-review` resolves its rules files against.
    pub(crate) code_review_rules: crate::tools::code_review::ReviewRulesConfig,
}

/// The MAGI `consult` tool's wiring for the TUI's whole run: whether a live
/// trio is available, what to tell the user when it is not, and how the
/// tool auto-approves — the same three values consulted both at startup and
/// again on every post-`/login` trio rebuild (I-5).
///
/// # Fields
/// - `consult` — the live orchestrator, or `None` if the trio failed to build at startup (REQ-A06).
/// - `consult_unavailable_message` (Task 4.3, REQ-A06/SC-A06b) — the SAME text already pushed to `startup_notices` when `consult` is `None`. Read only when a `/consult` is issued with no trio available, so a later `/consult` echoes the exact reason the startup notice already gave instead of a second, independently-worded message.
/// - `magi_auto_approve` — whether the registered `consult` tool auto-approves an autonomous invocation, mirrored into every rebuilt `ConsultTool` after `/login` (I-5).
/// - `agent_timeout_secs` — `[magi].agent_timeout_secs` as read from config, UNRESOLVED (may be `None`). Fed to [`post_login_agent_timeout_secs`] on every post-`/login` rebuild, which applies the SAME precedence `build_magi_orchestrator` (`main.rs`) already uses at startup. Before this field existed, the rebuild ignored config entirely and hardcoded [`magi_rs::magi::AGENT_TIMEOUT_SECS`] — a configured ceiling silently stopped applying after a `/login` even though it kept being honored everywhere else in the process.
/// - `completion` (Task 4, D-8) — the SAME `CompletionConfig` the startup trio was built with. Before this field existed, a post-`/login` rebuild called `magi_core::orchestrator::Magi::new` directly, which uses the crate's own default (32 768 tokens, `ReasoningControl::Default` as of magi-core 4.2.0), so every configured `[magi]` reasoning/cap key, and S-1's byte-identical wire, silently stopped applying the moment a user logged in.
pub struct TuiConsultWiring {
    /// The live orchestrator, or `None` if the trio failed to build.
    pub consult: Option<std::sync::Arc<magi_core::orchestrator::Magi>>,
    /// Echoed verbatim by a `/consult` issued with no trio available.
    pub consult_unavailable_message: Option<String>,
    /// Whether the registered `consult` tool auto-approves.
    pub magi_auto_approve: bool,
    /// `[magi].agent_timeout_secs`, unresolved; see
    /// [`post_login_agent_timeout_secs`].
    pub agent_timeout_secs: Option<u64>,
    /// The completion configuration the startup trio was built with; every post-`/login`
    /// rebuild is built with this SAME value.
    pub completion: CompletionConfig,
    /// S-6/S-7 notices for the trio a successful `/login` rebuild always runs on
    /// (`ProviderKind::Anthropic`): `magi_config.reasoning_wire_notices(ProviderKind::Anthropic)`,
    /// computed once in `main.rs`. The `/login` success arm emits them through the TUI's notice
    /// sink, so a declared `reasoning_spelling` or non-default `reasoning` control that becomes
    /// inert after the rebuild is SAID, not silent (CP2 seg1 loop 2, Caspar; Loop 1 round 1).
    pub post_login_notices: Vec<Notice>,
}

/// Shown when `/login` rebuilds the trio on Anthropic but the trio's own key is not shaped like
/// an Anthropic key. Names the variable and the setting, never the key.
const POST_LOGIN_SHAPE_NOTICE: &str = "MAGI_API_KEY does not look like an Anthropic key, and the MAGI trio keeps using it after login. Check MAGI_API_KEY.";

/// Resolves the wall-clock ceiling used to rebuild the MAGI trio's native
/// `ClaudeProvider` after `/login` (I-5) — the SAME precedence
/// `build_magi_orchestrator` (`main.rs`) already uses at startup:
/// `cfg.magi.agent_timeout_secs.unwrap_or(AGENT_TIMEOUT_SECS)`.
///
/// **Fixes M1**: before this fix the rebuild handler hardcoded
/// [`magi_rs::magi::AGENT_TIMEOUT_SECS`] unconditionally, so a configured
/// `[magi].agent_timeout_secs` silently stopped applying after a `/login`
/// even though it kept being honored everywhere else in the process.
///
/// Extracted from the `/login` event handler for the same reason as
/// [`handle_login`]/[`handle_trio_rebuild_failure`] above: the full TUI
/// event loop is intractable to drive in a test, so the ceiling-selection
/// decision is tested here as a plain `fn`.
fn post_login_agent_timeout_secs(configured: Option<u64>) -> u64 {
    configured.unwrap_or(magi_rs::magi::AGENT_TIMEOUT_SECS)
}

// Test-only (Task 4): what the LAST call to `rebuild_consult_trio_after_login` in this thread
// handed `with_completion_config`. Same "trace, not a value assertion" discipline as
// `main.rs`'s `COMPLETION_WIRING_TRACE` — see its comment for the mutation that proved a value
// equality guards nothing once a defaulted builder can coincidentally match the configured one.
#[cfg(test)]
thread_local! {
    static LOGIN_COMPLETION_TRACE: std::cell::RefCell<Option<CompletionConfig>> =
        const { std::cell::RefCell::new(None) };
}

// Test-only (Task 4): the per-agent ceiling the LAST call handed `MagiBuilder::with_timeout`.
// `None` until the rebuild sets it — a bare `Magi::new` (today's behaviour, and this stub's)
// never calls `with_timeout` at all, so the ceiling silently stays the crate's own 1 320 s.
#[cfg(test)]
thread_local! {
    static LOGIN_CEILING_TRACE: std::cell::RefCell<Option<std::time::Duration>> =
        const { std::cell::RefCell::new(None) };
}

// Test-only (Task 4): `(operation_budget, retry_after_cap)` the LAST call wrapped its seat's
// `RetryProvider` with. Both fields, not one: the pre-Task-4 rebuild set `operation_budget`
// alone, so a trace of only that field could not have caught `retry_after_cap` silently
// reverting to the crate's 300 s default (CP2 seg1 loop 1, Caspar).
#[cfg(test)]
thread_local! {
    static LOGIN_RETRY_TRACE: std::cell::RefCell<Option<(std::time::Duration, std::time::Duration)>> =
        const { std::cell::RefCell::new(None) };
}

/// Rebuilds the consult trio over fresh Anthropic credentials after `/login`, with the SAME
/// completion configuration AND the same derived retry layers
/// ([`magi_rs::magi::derived_retry_config`]) as the startup trio.
///
/// # Why `MagiBuilder`, never `Magi::new`
///
/// `Magi::new` accepts only a provider: every other field, including the per-agent ceiling and
/// the completion configuration, is left at the crate's own default (a 1 320 s agent timeout,
/// magi-core 4.2.0's 32 768-token cap, `ReasoningControl::Default`). Before this function
/// existed, the `/login` handler built the rebuilt trio with `Magi::new` directly, so a
/// configured `[magi].max_tokens`/`reasoning`/`reasoning_trace`, and S-1's byte-identical cap,
/// silently stopped applying the moment a user logged in (D-8), and the derived retry layers
/// this function now shares with `build_magi_orchestrator` (`main.rs`) via
/// `magi_rs::magi::derived_retry_config` were never applied either (CP2 seg1 loops 1 and 4).
///
/// # Single-shared-provider shape, and why `MagiBuilder::build()` cannot fail here
///
/// Like the code this replaces, one `ClaudeProvider` serves all three seats: there is no
/// per-agent override on the OAuth-login rebuild. `MagiBuilder::build()` therefore cannot fail
/// in this configuration: it only errs on `prompts_dir` I/O (never set here), an empty declared
/// primary lineage (`with_agent` is never called, so `agent_lineages` stays empty), an empty
/// fallback-pool lineage (no pool is declared), or an invalid `ReportConfig` (left at the
/// crate's own default), the same invariant `magi_core::orchestrator::Magi::new`'s own rustdoc
/// documents for its own `MagiBuilder::new(provider).build().expect(...)`.
///
/// # Arguments
/// * `api_key` - the freshly minted `sk-ant-…` key.
/// * `model` - the Anthropic model to use.
/// * `configured_agent_timeout_secs` - `[magi].agent_timeout_secs`, unresolved; see
///   [`post_login_agent_timeout_secs`].
/// * `completion` - the SAME completion configuration the startup trio was built with.
///
/// # Errors
/// [`magi_core::error::ProviderError`] if the Anthropic HTTP client could not be built, or
/// (unreachable in this configuration, as stated above) an `External`/`Other` one if
/// `MagiBuilder::build()` ever refused it.
fn rebuild_consult_trio_after_login(
    api_key: String,
    model: String,
    configured_agent_timeout_secs: Option<u64>,
    completion: &CompletionConfig,
) -> Result<std::sync::Arc<magi_core::orchestrator::Magi>, magi_core::error::ProviderError> {
    let agent_timeout_secs = post_login_agent_timeout_secs(configured_agent_timeout_secs);
    let ceiling = std::time::Duration::from_secs(agent_timeout_secs);
    let client_timeout = magi_rs::magi::derive_client_timeout(agent_timeout_secs);
    // The SAME helper `build_magi_orchestrator` (`main.rs`) uses, so a layer added to it later
    // reaches both callers by construction — see the rustdoc above.
    let retry = magi_rs::magi::derived_retry_config(agent_timeout_secs);
    let native =
        magi_core::providers::claude::ClaudeProvider::with_timeout(api_key, model, client_timeout)?;
    let wrapped: std::sync::Arc<dyn magi_core::provider::LlmProvider> = std::sync::Arc::new(
        magi_core::provider::RetryProvider::with_config(std::sync::Arc::new(native), {
            // Set INSIDE the argument expression, so removing the `RetryProvider::with_config(...)`
            // wrap deletes the trace with it — same pattern as `.with_timeout(...)` and
            // `.with_completion_config(...)` below.
            #[cfg(test)]
            LOGIN_RETRY_TRACE
                .with(|t| *t.borrow_mut() = Some((retry.operation_budget, retry.retry_after_cap)));
            retry
        }),
    );
    let magi = magi_core::orchestrator::MagiBuilder::new(wrapped)
        .with_timeout({
            // Set INSIDE the argument expression, so deleting the `.with_timeout(...)` call
            // deletes the trace with it — same pattern as `.with_completion_config(...)` below.
            #[cfg(test)]
            LOGIN_CEILING_TRACE.with(|t| *t.borrow_mut() = Some(ceiling));
            ceiling
        })
        .with_completion_config({
            // Set INSIDE the argument expression, so deleting the `.with_completion_config(...)`
            // call deletes the trace with it — the same pattern `COMPLETION_WIRING_TRACE`
            // (`main.rs`) uses and the same mutation this guards against.
            #[cfg(test)]
            LOGIN_COMPLETION_TRACE.with(|t| *t.borrow_mut() = Some(completion.clone()));
            completion.clone()
        })
        .build()
        // Unreachable in this configuration (see the rustdoc above), but mapped rather than
        // `expect`ed: the function already reports failure through its `Result`, and the
        // caller redacts whatever it carries before display.
        .map_err(|e| {
            magi_core::error::ProviderError::external(
                format!("could not assemble the consult trio: {e}"),
                magi_core::error::ExternalErrorKind::Other,
            )
        })?;
    Ok(std::sync::Arc::new(magi))
}

/// The [`ProviderKind`] the trio runs under AFTER a successful `/login` rebuild (REQ-A12c).
///
/// **It does not depend on `session_kind`, and that is the whole point.** The `/login` handler
/// rebuilds the trio on a native `ClaudeProvider` unconditionally, whatever `[magi].kind` said
/// at startup — so a session that began on the documented no-config default
/// ([`ProviderKind::Ollama`], keyless) is genuinely Anthropic-credentialed afterwards. The
/// session's `magi_kind` used to keep its startup value forever, and it feeds the keyless-auth
/// guidance in [`tui_consult_success_body`]/[`tui_consult_error_body`]: a later 401 (revoked
/// key, clock skew) was then explained as *"your endpoint is keyless — configure
/// `openai-compat`"*, which sends the user to debug a configuration that is no longer in play.
/// Wrong advice is worse than none.
///
/// `session_kind` is still taken so the signature says what the transformation is — the kind
/// before the rebuild maps to the kind after it — rather than reading as a constant that
/// happens to be called from one place.
///
/// # Parameters
/// * `session_kind` - the kind the trio ran under before this `/login`.
///
/// # Returns
/// Always [`ProviderKind::Anthropic`]: that is what the rebuild actually constructs.
#[must_use]
fn post_login_magi_kind(session_kind: ProviderKind) -> ProviderKind {
    let _ = session_kind;
    ProviderKind::Anthropic
}

/// The [`AgentRunConfig`] for ONE interactive chat turn (REQ-A20/A20b, REQ-A07/A07d).
///
/// `AgentRunConfig::default()` is the interactive baseline and must stay exactly that (it is
/// pinned by the interactive-path regression tests); the operator's `magi.toml` is overlaid on
/// top of it. Before this existed, the chat loop passed `AgentRunConfig::default()` verbatim,
/// so `[magi.complexity]`, `[magi].default_mode` and `[magi].untrusted_content` were inert on
/// the busiest autonomous-consult surface in the product.
///
/// Extracted from the event loop for the same reason as
/// [`handle_login`]/[`post_login_agent_timeout_secs`]: the loop itself is intractable to drive
/// in a test, so the decision it makes is tested here as a plain `fn`.
///
/// # Parameters
/// * `autonomous` - the operator's autonomous-consult configuration, resolved once at startup.
///
/// # Returns
/// Interactive semantics, with the gate thresholds, mode configuration and telemetry sink the
/// operator declared.
#[must_use]
fn tui_agent_run_config(autonomous: &crate::AutonomousRunConfig) -> AgentRunConfig {
    autonomous.apply(AgentRunConfig::default())
}

/// # Parameters (REQ-A07d additions over the pre-MS2 signature)
///
/// - `consult_wiring` — the [`TuiConsultWiring`] bundle: the live trio (if any), its unavailability message, and the tool's auto-approve flag.
/// - `magi_runtime` — the [`TuiMagiRuntimeConfig`] bundle: the mode classifier, `[magi].default_mode`, the `untrusted_content` guard, and the trio's `ProviderKind`. It serves the EXPLICIT `/consult` command only.
/// - `autonomous` — the operator's autonomous-consult configuration (`[magi.complexity]`, `[magi].default_mode`, `[magi].untrusted_content`, the gate telemetry sink). It serves the chat loop's SELF-ROUTED consults, which is the other surface entirely — hence its own parameter rather than more fields on `magi_runtime`.
pub async fn run_tui_ext(
    agent: Agent,
    consult_wiring: TuiConsultWiring,
    secret_store: Option<SharedSecretStore>,
    magi_runtime: TuiMagiRuntimeConfig,
    autonomous: crate::AutonomousRunConfig,
    startup_notices: Vec<Notice>,
) -> anyhow::Result<()> {
    let TuiConsultWiring {
        consult,
        consult_unavailable_message,
        magi_auto_approve,
        agent_timeout_secs: configured_agent_timeout_secs,
        completion,
        post_login_notices,
    } = consult_wiring;
    let TuiMagiRuntimeConfig {
        mode_classifier,
        classifier_notices,
        default_mode,
        untrusted_content,
        // `mut`: a successful `/login` rebuilds the trio on Anthropic, and the session's auth
        // must follow it — see `post_login_magi_kind`.
        mut magi_auth,
        max_query_bytes,
        tool_result_cap,
        clock_coverage,
        decision_client,
        decision_build_error,
        magi_own_key,
        code_review,
        code_review_rules,
    } = magi_runtime;

    let original_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic_info| {
        let _ = disable_raw_mode();
        let mut stdout = io::stdout();
        let _ = execute!(
            stdout,
            LeaveAlternateScreen,
            DisableMouseCapture,
            DisableBracketedPaste
        );
        let _ =
            Terminal::new(CrosstermBackend::new(io::stdout())).and_then(|mut t| t.show_cursor());
        original_hook(panic_info);
    }));

    // The channels are built BEFORE the terminal is taken over, because the sink
    // has to be attached before then and it needs `response_tx` to attach to.
    let (event_tx, mut event_rx) = mpsc::channel(100);
    let (response_tx, response_rx) = mpsc::channel(100);
    let (approval_tx, approval_rx) = mpsc::channel(100);

    // **Attached BEFORE `EnterAlternateScreen`, and the order is the whole
    // point.** An unattached sink DEFERS, and `attach` is what hands the queue
    // to the transcript — so attaching first is what puts a startup degradation
    // in front of the user during the session rather than at `Drop`, on stderr,
    // after the screen is already gone. This used to sit AFTER the terminal was
    // taken over, which was harmless for as long as the sink was reached by the
    // mode classifier alone — it cannot fire that early. Since MS2 the logging
    // layer's screen branch delivers into the same sink from `init_logging`, so
    // those lines became a window in which a degradation would have landed on
    // top of the frame: the corruption `PendingNotices` closes from the teardown
    // end, reopened at the setup end. Nothing emits there today, which is
    // exactly what makes it worth fixing now rather than after it does.
    classifier_notices.attach(response_tx.clone());

    // **Announced HERE, and the two neighbours above and below are the reason.**
    // The layer's screen branch delivers a `WARN`/`ERROR` into the sink just
    // attached, so the line lands in the 100-slot channel and `run_app`'s
    // `AgentResponse::Notice` arm puts it in the transcript. Announced any
    // earlier — which is where `run()` used to do it — the sink's `tx` is still
    // `None`, so `route` defers and only `Drop`'s flush ever speaks — after
    // teardown, on stderr, once the conversation is over. A mistyped
    // passphrase's "running WITHOUT persistence for this session" would then
    // surface after a whole session spent believing work was saved. Announced
    // any later, the frame already exists and the notice lands in a transcript
    // the user has to scroll back for. The window is one statement wide and
    // both walls are guarded.
    //
    // The fallback is the transcript rather than `stderr`, for the OTHER half
    // of the same defect: outside a `.magi/` workspace no layer is installed at
    // all, so the notices take `emit_notices_into`'s no-subscriber branch, and
    // `stderr` there is the primary buffer the alternate screen is about to
    // cover. See `NoticeTranscript`.
    let mut transcript = NoticeTranscript::new(response_tx.clone());
    emit_notices_into(startup_notices, &mut transcript);
    let _ = io::Write::flush(&mut transcript);

    enable_raw_mode()?;
    // **The terminal is built BEFORE the screen goes up, and the order is the
    // point.** `Terminal::new` is fallible and used to sit on the far side of
    // `EnterAlternateScreen`, which made its `?` the one way out of this
    // function that left the alternate screen HELD. Nothing restores it on that
    // path — the teardown below is never reached and the panic hook above only
    // covers a panic — so the destructors this frame's locals run on the way out
    // write onto a live screen, `TuiNoticeSink`'s included, and that one's whole
    // job is to print. Entering LAST leaves the window with no fallible step in
    // it at all, which is a property rather than a promise:
    // `test_nothing_fallible_runs_while_the_alternate_screen_is_held` fails if
    // one is ever put back.
    let mut terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;
    execute!(terminal.backend_mut(), EnterAlternateScreen)?;
    // Best-effort: a legacy console can refuse it, and a `?` here would return with the
    // alternate screen held. Without it a paste simply arrives as key events.
    let _ = execute!(terminal.backend_mut(), EnableBracketedPaste);

    // Cancelled right after `run_app` returns, below — races an in-flight OAuth callback
    // wait so quitting mid-login does not force the process to sit out
    // `OAUTH_CALLBACK_TIMEOUT_SECS` (MS2 gate S7 finding; see
    // `await_login_callback_or_quit`).
    let quit_token = CancellationToken::new();

    // The startup notices arrive as a list, but they are no longer PRINTED as one: the
    // announcement above turns each into a `tracing` event and the layer's screen branch
    // decides which of them a human sees (REQ-L19) — which is the whole point of the
    // reclassification, since a list pushed straight into the transcript cannot tell a lost
    // capability from a line counting memories.
    let mut runner_agent = agent;
    runner_agent.set_approval_channel(approval_tx);

    let mut consult_magi_runner = consult;

    // The event loop below is a `'static` spawned task, so it takes ownership of `autonomous`;
    // this clone (three `Copy` fields plus an `Arc`) keeps the telemetry sink reachable here so
    // the session's gate evaluations can be reported after the terminal is restored.
    let gate_telemetry = autonomous.clone();

    // Cloned into the event loop below for `UiEvent::Login` to race against; `quit_token`
    // itself stays here so `run_tui_ext` can cancel it once `run_app` returns.
    let quit_token_for_loop = quit_token.clone();

    // The ephemeral status row, created HERE because both sides need a handle:
    // the event loop below sets it when it starts a long operation, and `App`
    // reads it on every frame. Two handles, one row (see `StatusRow`).
    let status_row = StatusRow::new();
    let status_row_for_loop = status_row.clone();

    // The handle is kept and joined (via `join_event_loop_then_drain`) before the gate
    // telemetry is drained below, instead of being dropped here — a detached spawn would let
    // the drain race the task's tail (its last `UiEvent` or `on_session_close`'s best-effort
    // distillation pass), silently losing whatever it recorded after the drain ran (MS2 gate
    // S7 finding).
    let event_loop = tokio::spawn(async move {
        // Owns the `/decide` calls in flight; dropping it with the loop aborts them.
        let mut decide_tasks = tokio::task::JoinSet::new();
        while let Some(event) = event_rx.recv().await {
            match event {
                UiEvent::Input(text) => {
                    // Stream-bridge: `chunk_tx` is owned by `query_streaming`; when
                    // the method returns it is dropped, which closes the sender end of
                    // the channel. The forwarder task then drains any remaining deltas
                    // and exits its `recv()` loop naturally. `forwarder.await` joins
                    // the task before the end-of-turn marker is sent, guaranteeing
                    // all deltas arrive at the UI before `Text("")` (end-of-turn
                    // convention) or `Error(...)`.
                    let (chunk_tx, mut chunk_rx) = mpsc::channel::<StreamPiece>(100);
                    let forward_tx = response_tx.clone();
                    let forwarder = tokio::spawn(async move {
                        while let Some(piece) = chunk_rx.recv().await {
                            let resp = match piece {
                                StreamPiece::Content(s) => AgentResponse::StreamDelta(s),
                                StreamPiece::Reasoning(s) => AgentResponse::ReasoningDelta(s),
                                // Operational notices (memory warnings, truncation advisories)
                                // are routed through the channel instead of eprintln! to avoid
                                // corrupting the ratatui frame while in EnterAlternateScreen.
                                StreamPiece::Notice(s) => AgentResponse::Notice(s),
                            };
                            if forward_tx.send(resp).await.is_err() {
                                break;
                            }
                        }
                    });

                    // Interactive path: the default config (normal cap, repetitive
                    // guard on, no headless observer) with the operator's
                    // autonomous-consult configuration overlaid — see
                    // `tui_agent_run_config`.
                    let result = runner_agent
                        .query_streaming(&text, chunk_tx, tui_agent_run_config(&autonomous))
                        .await;
                    // Join the forwarder: ensures all deltas are forwarded before the
                    // end-of-turn marker below is enqueued.
                    let _ = forwarder.await;

                    // `Text("")` signals end-of-turn to `run_app`; it calls
                    // `finalize_stream` instead of pushing an empty message line.
                    match result {
                        Ok(_) => {
                            let _ = response_tx.send(AgentResponse::Text(String::new())).await;
                        }
                        Err(e) => {
                            let _ = response_tx.send(AgentResponse::Error(e.to_string())).await;
                        }
                    }
                }
                UiEvent::Clear => {
                    runner_agent.clear_history();
                }
                UiEvent::Consult { query, mode } => {
                    let magi = match consult_magi_runner.as_ref() {
                        Some(m) => m.clone(),
                        None => {
                            // REQ-A06/SC-A06b: echoes the SAME text the startup
                            // notice already gave — never a second, independently-
                            // worded message (`consult_unavailable_message` is
                            // `None` only if the trio built fine, in which case
                            // this arm is unreachable; the fallback exists so a
                            // reachability change never sends silence, B9).
                            let reason = consult_unavailable_message
                                .as_deref()
                                .unwrap_or(CONSULT_UNAVAILABLE_FALLBACK);
                            let _ = response_tx.send(consult_unavailable_response(reason)).await;
                            continue;
                        }
                    };
                    // The one long operation this surface starts (R-L15): a
                    // deliberation by three mages, plus the classification call
                    // that may precede it. The text comes from here, the side
                    // that KNOWS what is running, and the guard gives the row
                    // back on every way out of this arm — the early `continue`s
                    // below, an error, a panic inside `analyze` (REQ-L27).
                    let _showing = status_row_for_loop.set(STATUS_CONSULTING_THE_TRIO);
                    // Cap forced /consult input too (the tool path caps in execute; this
                    // direct path bypasses it) — reject before any model call, INCLUDING a
                    // classification call.
                    if let Err(resp) = tui_consult_size_check(&query, max_query_bytes) {
                        let _ = response_tx.send(resp).await;
                        continue;
                    }
                    // REQ-A07d: fails closed if the operator declared
                    // `untrusted_content = true` and neither `--mode` nor
                    // `default_mode` named a lens — before any model call.
                    let (resolution, query) = match resolve_tui_consult_mode(
                        TuiConsultCommand { mode, query },
                        default_mode,
                        untrusted_content,
                        mode_classifier.as_ref(),
                    )
                    .await
                    {
                        Ok(resolved) => resolved,
                        Err(e) => {
                            let _ = response_tx.send(AgentResponse::Error(e.to_string())).await;
                            continue;
                        }
                    };
                    let mode = resolution.mode;
                    // REQ-A08: the effective mode AND the level it came from, before the
                    // analysis, so it is shown on the failing runs too.
                    let _ = response_tx
                        .send(AgentResponse::Info(tui_consult_dispatch_notice(
                            &resolution,
                        )))
                        .await;
                    // S-9/REQ-EE-5: announced at THIS activation of the MAGI panel, after the
                    // size check and mode resolution (a rejected/invalid query never activates
                    // it) and before the analysis launches.
                    clock_coverage.announce_activation();
                    // MAGI FIX: joined spawn (awaited inline → serial, no finalize-order
                    // regression) isolates a panic in magi-core's analyze into a recoverable
                    // JoinError so the runner survives (see plan Task 6 iteration-3).
                    let join = tokio::spawn(async move { magi.analyze(&mode, &query).await }).await;
                    match join {
                        Ok(Ok(report)) => {
                            // REQ-EE-2/-4: the cut attempts reach the daily log where the
                            // report arrives.
                            crate::cut_log::CutAttemptLog::from_report(&report).emit();
                            // REQ-A12c/SC-A12f (fix round 4, finding 2): routed through
                            // the SAME `annotate_report_text` `ConsultTool`/headless use.
                            // REQ-A11b/SC-A11d: bounds the reply the same way the other
                            // two routes bound their `report` field — this is the TUI's
                            // OTHER consult surface (the explicit command, not the
                            // agent-routed tool), and a wall of text is worth capping on
                            // its own merits even though this reply never re-enters
                            // `runner_agent`'s history the way a `ToolResult` would.
                            //
                            // `tui_consult_success_reply` reserves room for the
                            // `[DEGRADED: ...]` banner BEFORE truncating the report —
                            // see its own doc (and `tui_consult_success_body`'s) for the
                            // defect this replaces: a plain `truncate_report` on the
                            // already-joined banner+report string could cut the banner
                            // away on a long degraded report, leaving a thin consensus
                            // rendered as if it were full-strength.
                            let truncated =
                                tui_consult_success_reply(&report, &magi_auth, tool_result_cap);
                            // Sanitize the verbatim report (LLM-generated) before rendering —
                            // strips ANSI escapes / control chars, matching the TextDelta path.
                            let body = crate::agent::Agent::sanitize_text(&truncated.text);
                            let _ = response_tx.send(AgentResponse::Text(body)).await;
                        }
                        Ok(Err(e)) => {
                            // REQ-A12c/SC-A12f (fix round 4, finding 2): routed through
                            // the SAME `explain_magi_error` `ConsultTool`/headless use —
                            // see `tui_consult_error_body`'s own doc. `body` is already
                            // redacted (B11) before either use below.
                            //
                            // Loop 1 fix round CE, F24: the pre-existing `eprintln!` here
                            // was dropped rather than routed — it was a PURE duplicate of
                            // `body`, which the very next line already sends through
                            // `AgentResponse::Error`. Nothing was lost by removing it.
                            //
                            // REQ-A11b/SC-A11d (S7 gate re-review finding): capped through
                            // `tui_consult_error_reply` the same way the success arm above
                            // is capped — see that function's own doc for the defect this
                            // closes (an unbounded provider error body bypassing
                            // `tool_result_cap`).
                            let truncated =
                                tui_consult_error_reply(&e, &magi_auth, tool_result_cap);
                            let _ = response_tx.send(AgentResponse::Error(truncated.text)).await;
                        }
                        Err(join_err) => {
                            // Loop 1 fix round CE, F24: replaces a pre-existing `eprintln!`
                            // that wrote over the ratatui frame while raw mode is active —
                            // the same class F3 fixed for the classifier's notices. Unlike
                            // the arm above, this one's `eprintln!` carried `JoinError`
                            // detail the generic error text below does not, so it is routed
                            // through the notice channel instead of dropped.
                            let _ = response_tx
                                .send(AgentResponse::Notice(consult_panic_notice(&join_err)))
                                .await;
                            let _ = response_tx
                                .send(AgentResponse::Error(
                                    "MAGI consult crashed unexpectedly; the session is still alive."
                                        .to_string(),
                                ))
                                .await;
                        }
                    }
                }
                UiEvent::Decide(cmd) => {
                    spawn_decide_reply(
                        &mut decide_tasks,
                        cmd,
                        decision_client.clone(),
                        decision_build_error.clone(),
                        response_tx.clone(),
                    );
                }
                UiEvent::Login => {
                    let oauth = crate::services::oauth::OAuthService::new();
                    let url = oauth.get_authorize_url();
                    let _ = response_tx.send(AgentResponse::Info(url)).await;

                    // MS2 gate S7 finding: raced against `quit_token_for_loop` instead of
                    // awaited directly, so a user who quits while this is pending does not
                    // strand the process for up to OAUTH_CALLBACK_TIMEOUT_SECS (600s) behind
                    // an already-queued UiEvent::Quit — see `await_login_callback_or_quit`.
                    match await_login_callback_or_quit(
                        oauth.start_callback_server(),
                        &quit_token_for_loop,
                    )
                    .await
                    {
                        Ok(code) => {
                            let _ = response_tx
                                .send(AgentResponse::Info("Authenticating...".to_string()))
                                .await;
                            match oauth.exchange_code_for_token(&code).await {
                                Ok(token) => match oauth.create_raw_api_key(&token).await {
                                    Ok(api_key) => {
                                        // SC-V36: persist the freshly-minted key in the vault
                                        // (or report an ephemeral session — never a keyring).
                                        let login_result =
                                            handle_login(secret_store.as_ref(), &api_key);
                                        let failed =
                                            matches!(login_result, AgentResponse::Error(_));
                                        let _ = response_tx.send(login_result).await;
                                        if !failed {
                                            // #9: rebuild the running agent's provider in-session
                                            // so replies use the new key without a restart.
                                            let model = std::env::var("ANTHROPIC_MODEL")
                                                .unwrap_or_else(|_| {
                                                    crate::DEFAULT_MODEL.to_string()
                                                });
                                            // #16: only the canned StaticProvider history is safe to
                                            // clear; a re-login over a live provider must keep the
                                            // real conversation. Read before the swap, build banner
                                            // before `model` moves.
                                            let was_static = runner_agent.provider_is_static();
                                            let banner = if was_static {
                                                format!("Successfully logged in! Now using Magi API (model: {model}) — no restart needed; prior canned replies cleared.")
                                            } else {
                                                format!("Re-authenticated. Now using Magi API (model: {model}) — conversation kept.")
                                            };
                                            let provider_arc: std::sync::Arc<
                                                dyn crate::agent::provider::Provider,
                                            > = std::sync::Arc::new(
                                                crate::agent::provider::AnthropicProvider::new(
                                                    api_key.clone(),
                                                    model.clone(),
                                                ),
                                            );
                                            runner_agent.set_provider(provider_arc);
                                            // I-5 + MAGI, updated Task 4.1: rebuild the consult
                                            // orchestrator over the new credentials so BOTH the
                                            // forced /consult handle and the registered auto-path
                                            // tool use them (register_or_replace adds it if it was
                                            // absent, e.g. after a static -> login transition).
                                            // Native `ClaudeProvider` (REQ-A01) replaces the retired
                                            // `MagiCoreProviderAdapter` — it gets the system prompt
                                            // through its OWN channel instead of folded into the
                                            // user turn — wrapped in `RetryProvider` (REQ-A03) like
                                            // every other native seat. Single-shared-provider shape,
                                            // matching the `Magi::new` path this replaces (no
                                            // per-agent overrides on the OAuth-login rebuild).
                                            // Task 4 (D-8): extracted into
                                            // `rebuild_consult_trio_after_login`, which carries
                                            // the SAME completion configuration and the SAME
                                            // derived retry layers as the startup trio — this
                                            // block used to build `Magi::new` directly, so every
                                            // configured `[magi]` reasoning/cap key silently
                                            // stopped applying the moment a user logged in.
                                            // REQ-K07: the trio's own key wins over the login
                                            // key; a non-Anthropic-shaped one is said, not blocked.
                                            let trio_key =
                                                magi_rs::section_keys::post_login_trio_key(
                                                    magi_own_key.as_deref(),
                                                    api_key,
                                                );
                                            match rebuild_consult_trio_after_login(
                                                trio_key,
                                                model,
                                                configured_agent_timeout_secs,
                                                &completion,
                                            ) {
                                                Ok(new_magi) => {
                                                    // Only now: the notice says the rebuilt trio keeps the key,
                                                    // which is false if the rebuild failed.
                                                    if magi_rs::section_keys::post_login_shape_mismatch(
                                                        magi_own_key.as_deref(),
                                                    ) {
                                                        let _ = response_tx
                                                            .send(AgentResponse::Notice(
                                                                POST_LOGIN_SHAPE_NOTICE.to_string(),
                                                            ))
                                                            .await;
                                                    }
                                                    // REQ-A12c: the rebuild is Anthropic, so
                                                    // BOTH the session's own `magi_kind` and
                                                    // the rebuilt tool's must say so — a stale
                                                    // `Ollama` here explains a later 401 as a
                                                    // keyless-endpoint problem that no longer
                                                    // exists.
                                                    magi_auth =
                                                        crate::tools::consult::TrioAuth::new(
                                                            post_login_magi_kind(magi_auth.kind),
                                                            if magi_own_key.is_some() {
                                                                magi_rs::section_keys::KeySource::Own
                                                            } else {
                                                                magi_rs::section_keys::KeySource::Inherited
                                                            },
                                                            String::new(),
                                                        );
                                                    runner_agent
                                                        .register_or_replace_tool(Box::new(
                                                        crate::tools::consult::ConsultTool::new(
                                                            new_magi.clone(),
                                                            magi_auto_approve,
                                                        )
                                                        .with_auth(magi_auth.clone())
                                                        .with_max_query_bytes(max_query_bytes)
                                                        .with_output_cap(tool_result_cap)
                                                        .with_clock_coverage(Arc::clone(
                                                            &clock_coverage,
                                                        )),
                                                    ));
                                                    consult_magi_runner = Some(new_magi);
                                                    // S-6/S-7: a declared reasoning key that
                                                    // cannot reach the wire on the kind this
                                                    // rebuild just moved to is SAID, not
                                                    // silent (CP2 seg1 loop 2).
                                                    for notice in &post_login_notices {
                                                        let _ = response_tx
                                                            .send(AgentResponse::Notice(
                                                                notice.text.clone(),
                                                            ))
                                                            .await;
                                                    }
                                                }
                                                Err(e) => {
                                                    let safe = handle_trio_rebuild_failure(
                                                        &e,
                                                        &mut consult_magi_runner,
                                                        &mut runner_agent,
                                                    );
                                                    let _ = response_tx
                                                        .send(AgentResponse::Error(format!(
                                                            "logged in, but the MAGI trio could \
                                                             not be rebuilt: {safe}"
                                                        )))
                                                        .await;
                                                }
                                            }
                                            if was_static {
                                                runner_agent.clear_history();
                                            }
                                            let _ =
                                                response_tx.send(AgentResponse::Info(banner)).await;
                                        }
                                    }
                                    Err(e) => {
                                        let _ = response_tx
                                            .send(AgentResponse::Error(format!(
                                                "Failed to create API key: {}",
                                                e
                                            )))
                                            .await;
                                    }
                                },
                                Err(e) => {
                                    let _ = response_tx
                                        .send(AgentResponse::Error(format!(
                                            "OAuth exchange failed: {}",
                                            e
                                        )))
                                        .await;
                                }
                            }
                        }
                        Err(e) => {
                            let _ = response_tx
                                .send(AgentResponse::Error(format!(
                                    "Callback server error: {}",
                                    e
                                )))
                                .await;
                        }
                    }
                }
                UiEvent::Logout => {
                    // Mirrors the CLI --logout path in main.rs: removes
                    // ANTHROPIC_API_KEY from the vault (SC-V37 — no keyring
                    // is ever consulted).
                    let _ = response_tx.send(handle_logout(secret_store.as_ref())).await;
                }
                UiEvent::Quit => break,
            }
        }
        // Best-effort distillation pass on exit (Task 13b / REQ-17).
        let _ = runner_agent.on_session_close().await;
    });

    let mut app = App::new(event_tx, response_rx, approval_rx);
    app.status_row = status_row;
    match code_review {
        Ok(runner) => {
            app.code_review_runner = Some(runner);
            app.code_review_rules = Some(code_review_rules);
        }
        Err(reason) => app.code_review_unavailable = Some(reason),
    }
    let res = run_app(&mut terminal, app).await;

    // `run_app` returning — by ANY exit path — means the user is done with the terminal.
    // Cancel here, before `join_event_loop_then_drain` awaits the event loop below: if
    // `UiEvent::Login` is mid-wait on the OAuth callback, this makes
    // `await_login_callback_or_quit` abandon it immediately instead of the loop sitting
    // out the OAuth timeout behind an already-queued `UiEvent::Quit` (MS2 gate S7 finding).
    quit_token.cancel();

    let _ = disable_raw_mode();
    let _ = execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture,
        DisableBracketedPaste
    );
    let _ = terminal.show_cursor();

    // `join_event_loop_then_drain` awaits `event_loop` first (MS2 gate S7 finding): draining
    // straight from `gate_telemetry` here would race the still-running event-loop task.
    let telemetry = join_event_loop_then_drain(event_loop, &gate_telemetry).await;

    // MS2 gate S7-f finding (Caspar): any classifier notice that had to defer instead of
    // printing (because the channel closed or was full while the alternate screen might still
    // have been up) is safe to print only now, strictly AFTER `LeaveAlternateScreen` above —
    // `flush` is what makes that "strictly after" hold even under concurrent scheduling, not
    // just program order; see `PendingNotices`.
    //
    // And AFTER the join above, not before it (MS2 gate S4 finding 2): `flush` is a one-way
    // switch, so throwing it while the event loop and `on_session_close` can still defer
    // splits the session's notices between what this call returns and what a later fallback
    // prints for itself, scattered through the telemetry block below.
    // And AFTER every task that was sitting out a full channel (MS2 gate S4 third pass,
    // Melchior): that task holds the only copy of its message — it is in neither the queue
    // nor the channel — so a `flush` that runs first cannot return it and the runtime drops
    // it unpolled when `run()` returns. The receiver went with `run_app`'s `App` above, so
    // every one of those sends fails immediately and this wait is bounded.
    classifier_notices.join_spawned().await;

    for msg in classifier_notices.flush() {
        eprintln!("{msg}");
    }

    // SC-A20h: the TUI has no structured run log, and while it holds the alternate screen no
    // line may reach the terminal (that is the whole reason `StreamPiece::Notice` exists). So
    // the session's gate evaluations are reported HERE — after raw mode and the alternate
    // screen are gone and stderr is safe again. Silent when nothing was evaluated.
    report_gate_telemetry(&telemetry);

    if let Err(err) = res {
        eprintln!("TUI Error: {:?}", err)
    }
    Ok(())
}

/// Writes the session's gate evaluations to stderr, with the header that states what the sample
/// can be used for (SC-A20h).
///
/// Separate from [`run_tui_ext`] so the "silent when empty" rule is testable without a terminal.
///
/// # Parameters
/// * `lines` - the drained telemetry lines, in the order the evaluations occurred.
fn report_gate_telemetry(lines: &[String]) {
    if lines.is_empty() {
        return;
    }
    eprintln!("{GATE_TELEMETRY_HEADER}");
    for line in lines {
        eprintln!("{line}");
    }
}

/// Header printed above the session's gate telemetry.
///
/// It names the sampling bias on purpose: the lines only cover consults the agent **chose to
/// route**, so they answer "of what the agent wanted to consult, how much did we stop?" and not
/// "how many valuable consults are we missing?" — reading them as the second question is how a
/// threshold gets lowered on evidence that does not exist.
const GATE_TELEMETRY_HEADER: &str =
    "complexity gate — evaluations from this session (agent-routed consults only; \
     says nothing about consults the agent never routed):";

/// Awaits `event_loop` before draining `telemetry` (MS2 gate S7 finding: the loop's
/// `tokio::spawn` handle used to be dropped immediately, so [`run_tui_ext`] could call
/// `drain_telemetry` while the task was still processing its final `UiEvent` or still inside
/// `on_session_close`'s best-effort distillation pass — silently losing any gate evaluation
/// recorded after the drain ran).
///
/// `event_loop` is guaranteed to finish rather than hang: every `run_app` exit path either
/// sends `UiEvent::Quit` before returning (which the loop's `while let Some(event) =
/// event_rx.recv()` breaks on) or drops `app` — and with it `event_tx` — which closes the
/// channel and ends the `recv()` loop the same way. A panic inside the task surfaces as an
/// `Err` from `.await`, swallowed here (best-effort, matching the rest of this shutdown path)
/// rather than propagated.
///
/// **This "guaranteed to finish" was true but misleading before the MS2 gate S7 fix**: it
/// bounded the wait at `OAUTH_CALLBACK_TIMEOUT_SECS` (600s) if `UiEvent::Login` was still
/// awaiting the OAuth callback when `Quit` was queued behind it, which is "not indefinite"
/// but is still up to ten minutes of an unresponsive process after the user already asked to
/// quit. `run_tui_ext` now cancels `quit_token` right after `run_app` returns, before calling
/// this function, so that wait — if in flight — is abandoned promptly instead
/// (`await_login_callback_or_quit`).
///
/// # Parameters
/// * `event_loop` - the join handle of the spawned event-loop task.
/// * `telemetry` - the sink to drain once `event_loop` has completed.
///
/// # Returns
/// Every gate-evaluation line recorded up to and including whatever the event loop's tail
/// (including `on_session_close`) produced.
async fn join_event_loop_then_drain(
    event_loop: tokio::task::JoinHandle<()>,
    telemetry: &crate::AutonomousRunConfig,
) -> Vec<String> {
    let _ = event_loop.await;
    telemetry.drain_telemetry()
}

/// Races an in-flight OAuth callback wait against the user quitting (MS2 gate S7 finding).
///
/// `UiEvent::Login` used to await `oauth.start_callback_server()` directly inside the event
/// loop's sequential dispatch, so a user who quit while the browser round-trip was still
/// pending had the queued `UiEvent::Quit` sit unprocessed behind it — bounded by
/// `OAUTH_CALLBACK_TIMEOUT_SECS` (600s), not indefinite, but ten minutes of an unresponsive
/// process is not an acceptable response to "the user already asked to quit".
///
/// `quit_token` is cancelled by [`run_tui_ext`] as soon as `run_app` returns — every exit
/// path from `run_app` means the user is done with the terminal, regardless of which key
/// triggered it. `CancellationToken::cancelled()` is level-triggered rather than a one-shot
/// notify, so this resolves promptly whether the cancellation happened before this function
/// was even called (e.g. `Login` was still queued behind other events) or arrives mid-wait.
/// `biased` favors the cancellation arm so an already-cancelled token wins immediately rather
/// than racing a `callback` that also happens to be ready.
///
/// Dropping `callback` on the cancellation branch is what actually frees the port: the
/// callback server (`axum::serve` over a `TcpListener`) is a plain awaited future inside
/// `callback`, not a detached task, so dropping it drops the listener and unbinds
/// `REDIRECT_PORT` — no explicit signal needs to reach `oauth.rs` for that to happen.
///
/// # Errors
/// The callback's own error if it resolves first; a cancellation error naming the reason if
/// `quit_token` fires first.
async fn await_login_callback_or_quit<F>(
    callback: F,
    quit_token: &CancellationToken,
) -> anyhow::Result<String>
where
    F: std::future::Future<Output = anyhow::Result<String>>,
{
    tokio::select! {
        biased;
        () = quit_token.cancelled() => Err(anyhow::anyhow!(
            "login cancelled: quit requested before the OAuth callback arrived"
        )),
        res = callback => res,
    }
}

/// Puts one [`AgentResponse`] into the transcript.
///
/// Extracted from `run_app`'s drain loop for the same reason as
/// [`consult_unavailable_response`] and [`handle_login`]: the loop around it
/// needs a live terminal, so the decision each arm makes cannot be observed
/// where it was written. What each arm does with the text is a decision — most
/// of all whether the text is audited first.
///
/// # Parameters
///
/// * `app` — the transcript the line lands in.
/// * `response` — one message drained from the agent's response channel.
///
/// # Complexity
///
/// `O(n)` in the response's own length.
fn apply_response(app: &mut App, response: AgentResponse) {
    match response {
        AgentResponse::StreamDelta(delta) => app.append_stream_delta(delta),
        // Mode-aware: verbose streams the text; compact (default) raises a
        // "thinking…" indicator without showing the chain-of-thought.
        AgentResponse::ReasoningDelta(delta) => app.on_reasoning(delta),
        AgentResponse::Text(t) => {
            if t.is_empty() {
                app.finalize_stream();
            } else {
                for line in audit_for_transcript(&format!("{STREAM_LABEL}{t}")) {
                    app.push_message(line);
                }
            }
        }
        // Every route here carries text into a transcript the user can copy to
        // the system clipboard, so every route is audited at this boundary,
        // exactly as `NoticeTranscript::line` audits the door it owns; see
        // `audit_for_transcript` for why the rule is one rule.
        //
        // **Model output is not the exception it was written as** (MS2 gate S4
        // third pass, all three seats). The three arms above used to be exempt
        // because `Agent::sanitize_text` had "already handled" them. It has
        // not: `sanitize_text` strips ANSI escapes and control characters and
        // consults no auditor, so it masks no secret at all. Nor is the model's
        // input audited on the way in — a tool result (`view` on a file, `bash`
        // running `cat`) or a pasted message puts a registered credential in
        // the context, and the model can put it straight back on the wire. The
        // two delta arms audit through `refresh_stream_audit` instead of here,
        // because a streamed secret spans several deltas and only the assembled
        // turn can be scanned for it.
        //
        // The three below carry text this crate did not author at all — an
        // `anyhow` chain whose innermost context is the provider's resolved
        // `base_url`, a foreign HTTP error body, a `JoinError`'s payload.
        AgentResponse::Error(e) => {
            app.finalize_stream();
            for line in audit_for_transcript(&format!("Error: {}", e)) {
                app.push_message(line);
            }
        }
        AgentResponse::Info(i) => {
            app.finalize_stream();
            for line in audit_for_transcript(&format!("System: {}", i)) {
                app.push_message(line);
            }
        }
        AgentResponse::Notice(n) => {
            // Operational notices (memory warnings, truncation advisories) do
            // not end a streamed turn — the assistant is still responding.
            // Rendered with the ⚠ prefix and dimmed/yellow styling in
            // Normal mode so they are visually distinct from model output.
            for line in audit_for_transcript(&n) {
                app.push_notice(line);
            }
        }
    }
}

/// Drains everything the agent has queued into the transcript.
///
/// Extracted from `run_app` so the routing is reachable from a test: the loop
/// it used to be written as needs a live terminal around it, which is the same
/// reason [`apply_response`] was extracted from it in turn.
///
/// # Parameters
///
/// * `app` — the transcript the batch lands in.
///
/// # Complexity
///
/// `O(total bytes drained)`.
fn drain_responses(app: &mut App) {
    while let Ok(response) = app.response_rx.try_recv() {
        apply_response(app, response);
    }
    refresh_stream_audit(app);
}

/// Rewrites the in-progress streamed message as the audit renders it.
///
/// **Once per batch, not once per delta, and both halves of that are load
/// bearing.** The scan has to run over the whole turn, because a credential
/// leaves a model one token at a time and a value split across three deltas is
/// invisible to any pass that sees one of them alone — that is a guard which
/// cannot fire in the case it exists for. Running that whole-turn scan on every
/// delta instead makes the cost quadratic in the turn, and a long reply arrives
/// in thousands of deltas, so the event loop would spend the turn rescanning
/// its own output. Running it once per drained batch bounds the rescans by the
/// frame rate rather than by the delta rate, which is the same order the draw
/// below it already pays.
///
/// It sits between the drain and `terminal.draw`, and nothing reads
/// [`App::messages`] in between, so the unaudited text
/// [`App::append_stream_delta`] wrote is never displayed and never copyable.
///
/// # Parameters
///
/// * `app` — the transcript holding the turn.
///
/// # Complexity
///
/// `O(k*n)` — the auditor's, over the turn accumulated so far.
fn refresh_stream_audit(app: &mut App) {
    let Some(target) = app.stream_target else {
        return;
    };
    if app.stream_raw.is_empty() {
        return;
    }
    let mut rendered = audit_for_transcript(&app.stream_raw);
    // The masked line comes first and the alarms after it; see
    // `audit_for_transcript`. An empty vector is not reachable — it always
    // returns at least the masked line — but draining it this way says so
    // without an index that could panic if that ever changed.
    if rendered.is_empty() {
        return;
    }
    let masked = rendered.remove(0);
    let Some(line) = app.messages.get_mut(target) else {
        return;
    };
    *line = format!("{STREAM_LABEL}{masked}");
    // Pushed AFTER the line they describe, and they land past `stream_target`,
    // so the next delta still appends to the reply rather than to an alarm.
    for alarm in rendered {
        app.push_message(alarm);
    }
}

/// Puts every queued tool-approval request into the transcript.
///
/// Extracted from `run_app`'s loop for the same reason as [`apply_response`]
/// and [`drain_responses`]: the loop around it needs a live terminal, so what
/// the prompt does with the tool's name cannot be observed where it was
/// written.
///
/// Only the LAST request drained stays pending, which is what the loop it came
/// from did: the prompt is a single slot and the key handler answers one at a
/// time. That is behaviour this extraction preserves rather than introduces.
///
/// **Nothing is drained while a `/code-review` confirmation waits:** both prompts answer
/// y/c, and a key answers only the prompt on screen when it was pressed. The requests stay
/// in the channel and are shown once the confirmation is answered.
///
/// **Both lines go through [`audit_for_transcript`], including the static one**
/// (MS2 gate S4 fourth pass, Caspar). The prompt interpolates a tool name this
/// crate did not necessarily author, and it lands in a transcript `y` copies to
/// the system clipboard, so it is a door like any other. The fixed line is
/// audited too rather than exempted: the claim `audit_for_transcript` makes is
/// that EVERY line passes through it, and an exemption granted per-line is how
/// the model-output arms came to be exempt in the first place — the scan of a
/// constant costs one pass and keeps the sentence true.
///
/// # Parameters
///
/// * `app` — the transcript the prompt lands in.
///
/// # Complexity
///
/// `O(k*n)` — the auditor's, over each queued request's prompt.
fn drain_approval_requests(app: &mut App) {
    // MAGI FIX (S6 loop 4): a `/code-review` confirmation and a drained tool approval both
    // waited on y/c, so a key pressed for the prompt on screen could answer the other: 'y'
    // started the uncancellable review while the approval hung (E2-2), or approved a tool the
    // user never saw (security review). The approval stays queued until the confirmation is
    // answered; if the review then runs, the agent's own approval timeout denies it.
    if app.pending_code_review.is_some() {
        return;
    }
    while let Ok(req) = app.approval_rx.try_recv() {
        let prompt = format!("APPROVAL REQUIRED: Execute {}?", req.tool_name);
        for line in audit_for_transcript(&prompt) {
            app.push_message(line);
        }
        if let Some(detail) = &req.detail {
            // MAGI FIX (S6 loop 4): any tool may fill `detail`; sanitized at its sink (E2-3).
            let detail = crate::agent::Agent::sanitize_text(detail);
            for line in audit_for_transcript(&detail) {
                app.push_message(line);
            }
        }
        for line in audit_for_transcript("Press 'y' to approve, 'c' or 'Esc' to deny.") {
            app.push_message(line);
        }
        app.pending_approval = Some(req);
    }
}

/// What the Enter key does in Normal mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnterAction {
    /// Send the input line.
    Submit,
    /// Add a line break to the input and keep editing.
    InsertNewline,
}

/// Whether an event is a key press (a release, resize or focus change is not input).
fn is_key_press(event: &Event) -> bool {
    matches!(event, Event::Key(key) if key.kind == KeyEventKind::Press)
}

/// Decides what an Enter press does, given the events drained right after it.
///
/// On a terminal without bracketed paste (the Windows console never reports it) a pasted
/// multi-line text arrives as key events, so its line breaks are Enter presses followed at
/// once by more key presses. An Enter with a key press queued behind it therefore belongs
/// to a paste and inserts a line break; otherwise it submits. Key releases, resizes, focus
/// and mouse events are not input: a quick tap whose own release is already queued still
/// submits.
///
/// Known limit: a person who presses another key within the same instant as Enter (before
/// the loop drains the queue) is read as a paste line break. Human typing is far slower
/// than the queue drains, so this only affects scripted or very fast input.
///
/// Complexity: O(n) in the number of drained events.
///
/// # Arguments
/// * `drained` - Every event that was immediately available after the Enter.
///
/// # Returns
/// The action to take for this Enter.
fn classify_enter(drained: &[Event]) -> EnterAction {
    if drained.iter().any(is_key_press) {
        EnterAction::InsertNewline
    } else {
        EnterAction::Submit
    }
}

/// Text a paste burst contributes to the input, from the events drained after its first Enter.
///
/// Key presses are replayed in order: a character as itself (unless Control or Alt is held),
/// Enter as a line break and Tab as a tab. Releases and every other event are ignored.
///
/// Complexity: O(n) in the number of drained events.
///
/// # Arguments
/// * `drained` - Every event that was immediately available after the Enter.
///
/// # Returns
/// The text to append to the input, after the line break of the Enter itself.
fn replay_paste(drained: &[Event]) -> String {
    let mut text = String::new();
    for event in drained {
        let Event::Key(key) = event else { continue };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match key.code {
            KeyCode::Char(c)
                if !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
            {
                text.push(c)
            }
            KeyCode::Enter => text.push('\n'),
            KeyCode::Tab => text.push('\t'),
            _ => {}
        }
    }
    text
}

/// How long the Enter handler waits for the next event of a paste burst.
///
/// A terminal that delivers a paste as key events (Windows) may still be sending the rest of the
/// text when the Enter is handled; waiting this long between events keeps that text in the same
/// input instead of submitting the first line. A person never presses another key this soon
/// after Enter, and a lone Enter costs this delay once.
const PASTE_GRACE: std::time::Duration = std::time::Duration::from_millis(15);

/// Reads every event that is available without waiting.
///
/// # Returns
/// The drained events in arrival order.
///
/// # Errors
/// Any terminal read error.
fn drain_pending_events() -> io::Result<Vec<Event>> {
    let mut drained = Vec::new();
    while event::poll(PASTE_GRACE)? {
        drained.push(event::read()?);
    }
    Ok(drained)
}

async fn run_app<B: Backend>(terminal: &mut Terminal<B>, mut app: App) -> io::Result<()> {
    loop {
        terminal.draw(|f| ui(f, &mut app))?;

        // The health window expires by TIME, not by event, so something has to
        // wake up and say so: a degradation that stops producing events — which
        // is precisely what a service going down looks like — would otherwise
        // hold its pending transition forever. This loop is that something. It
        // already wakes on the `poll` timeout below even when nobody is typing,
        // which is exactly the condition the window needs, so no timer is added.
        //
        // `health_flush` is NOT called here. It belongs after
        // `LeaveAlternateScreen`, where `bootstrap_headless` already calls it:
        // writing to the terminal while the alternate screen is held is what
        // REQ-L39 forbids.
        if let Some(handle) = magi_rs::logging::installed() {
            handle.health_tick(std::time::Instant::now());
        }

        drain_responses(&mut app);

        drain_approval_requests(&mut app);

        if event::poll(std::time::Duration::from_millis(50))? {
            let event = event::read()?;
            if let Event::Paste(text) = &event {
                app.handle_paste(text);
                continue;
            }
            if let Event::Key(key) = event {
                if key.kind != KeyEventKind::Press {
                    continue;
                }

                match app.mode {
                    AppMode::Selection => {
                        match key.code {
                            KeyCode::Up if app.selected_index > 0 => {
                                app.selected_index -= 1;
                            }
                            KeyCode::Down
                                if app.selected_index < app.messages.len().saturating_sub(1) =>
                            {
                                app.selected_index += 1;
                            }
                            KeyCode::Enter => {
                                app.mode = AppMode::Visual;
                                app.visual_cursor = 0;
                                app.visual_selection_start = None;
                            }
                            KeyCode::Char('y') => {
                                if let Some(msg) = app.messages.get(app.selected_index) {
                                    if let Ok(mut clipboard) = arboard::Clipboard::new() {
                                        let _ = clipboard.set_text(msg.clone());
                                        // Audited like every other line, though it is a
                                        // constant with nothing to mask. The claim
                                        // `audit_for_transcript` makes is that EVERY line
                                        // passes through it, and an exemption granted per
                                        // line is how the model-output arms came to be
                                        // exempt in the first place. One scan of a
                                        // constant is the price of keeping the sentence
                                        // true (MS2 gate S4, Caspar).
                                        for line in audit_for_transcript("System: Message copied") {
                                            app.push_message(line);
                                        }
                                    }
                                }
                                app.mode = AppMode::Normal;
                            }
                            KeyCode::Esc | KeyCode::Char('q') => {
                                app.mode = AppMode::Normal;
                            }
                            _ => {}
                        }
                        continue;
                    }
                    AppMode::Visual => {
                        let msg = app
                            .messages
                            .get(app.selected_index)
                            .cloned()
                            .unwrap_or_default();
                        match key.code {
                            KeyCode::Left => {
                                if key.modifiers.contains(KeyModifiers::SHIFT)
                                    && app.visual_selection_start.is_none()
                                {
                                    app.visual_selection_start = Some(app.visual_cursor);
                                } else if !key.modifiers.contains(KeyModifiers::SHIFT) {
                                    app.visual_selection_start = None;
                                }
                                if app.visual_cursor > 0 {
                                    let indices = msg.char_indices().rev();
                                    for (idx, _) in indices {
                                        if idx < app.visual_cursor {
                                            app.visual_cursor = idx;
                                            break;
                                        }
                                    }
                                }
                            }
                            KeyCode::Right => {
                                if key.modifiers.contains(KeyModifiers::SHIFT)
                                    && app.visual_selection_start.is_none()
                                {
                                    app.visual_selection_start = Some(app.visual_cursor);
                                } else if !key.modifiers.contains(KeyModifiers::SHIFT) {
                                    app.visual_selection_start = None;
                                }
                                if app.visual_cursor < msg.len() {
                                    let indices = msg.char_indices();
                                    for (idx, _) in indices {
                                        if idx > app.visual_cursor {
                                            app.visual_cursor = idx;
                                            break;
                                        }
                                    }
                                }
                            }
                            KeyCode::Enter => {
                                if let (Some(msg_ref), Some(start)) = (
                                    app.messages.get(app.selected_index),
                                    app.visual_selection_start,
                                ) {
                                    let (from, to) = if start < app.visual_cursor {
                                        (start, app.visual_cursor)
                                    } else {
                                        (app.visual_cursor, start)
                                    };
                                    if msg_ref.is_char_boundary(from)
                                        && msg_ref.is_char_boundary(to)
                                    {
                                        if let Ok(mut clipboard) = arboard::Clipboard::new() {
                                            let _ =
                                                clipboard.set_text(msg_ref[from..to].to_string());
                                            app.push_message("System: Fragment copied".to_string());
                                        }
                                    }
                                }
                                app.mode = AppMode::Normal;
                            }
                            KeyCode::Esc | KeyCode::Char('q') => {
                                app.mode = AppMode::Selection;
                            }
                            _ => {}
                        }
                        continue;
                    }
                    AppMode::Normal => {
                        match (key.code, key.modifiers) {
                            (KeyCode::Char('v'), KeyModifiers::CONTROL) => {
                                if let Ok(mut clipboard) = arboard::Clipboard::new() {
                                    if let Ok(text) = clipboard.get_text() {
                                        // Batched (`insert_str`), not per-character: an
                                        // `insert_char` loop here is O(N^2) on the pasted
                                        // length and freezes the event loop on a large paste
                                        // (MS2 gate S7 seventh-pass finding).
                                        app.handle_paste(&text);
                                    }
                                }
                                continue;
                            }
                            (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                                if let Some(selected) = app.get_selected_text() {
                                    if let Ok(mut clipboard) = arboard::Clipboard::new() {
                                        let _ = clipboard.set_text(selected);
                                        app.push_message("System: Selection copied".to_string());
                                    }
                                    continue;
                                } else {
                                    let _ = app.event_tx.send(UiEvent::Quit).await;
                                    return Ok(());
                                }
                            }
                            (KeyCode::Char('s'), KeyModifiers::CONTROL) => {
                                if !app.messages.is_empty() {
                                    app.mode = AppMode::Selection;
                                    app.selected_index = app.messages.len().saturating_sub(1);
                                }
                                continue;
                            }
                            (KeyCode::Left, m) => {
                                app.move_cursor_left(m.contains(KeyModifiers::SHIFT));
                                continue;
                            }
                            (KeyCode::Right, m) => {
                                app.move_cursor_right(m.contains(KeyModifiers::SHIFT));
                                continue;
                            }
                            (KeyCode::PageUp, _) => {
                                let page = app.last_viewport_height.saturating_sub(1).max(1);
                                app.scroll_offset =
                                    (app.scroll_offset + page).min(app.last_max_scroll);
                                continue;
                            }
                            (KeyCode::PageDown, _) => {
                                let page = app.last_viewport_height.saturating_sub(1).max(1);
                                app.scroll_offset = app.scroll_offset.saturating_sub(page);
                                continue;
                            }
                            (KeyCode::Home, _) => {
                                app.scroll_offset = app.last_max_scroll;
                                continue;
                            }
                            (KeyCode::End, _) => {
                                app.scroll_offset = 0;
                                continue;
                            }
                            (KeyCode::Up, _) => {
                                app.scroll_offset =
                                    (app.scroll_offset + 1).min(app.last_max_scroll);
                                continue;
                            }
                            (KeyCode::Down, _) => {
                                app.scroll_offset = app.scroll_offset.saturating_sub(1);
                                continue;
                            }
                            _ => {}
                        }

                        match app.answer_prompt_key(key.code) {
                            PromptKey::RunCodeReview(review) => {
                                // Drawn after the notice and before the run: the review is
                                // awaited in line and the screen does not move until it ends.
                                terminal.draw(|f| ui(f, &mut app))?;
                                let drain = app.run_review_only(*review).await;
                                // The report is on screen before the bounded post-report wait.
                                terminal.draw(|f| ui(f, &mut app))?;
                                app.announce_code_review_follow_up(&drain);
                                terminal.draw(|f| ui(f, &mut app))?;
                                app.drain_code_review_follow_up(drain).await;
                                continue;
                            }
                            PromptKey::Handled => continue,
                            PromptKey::NoPrompt => {}
                        }

                        match key.code {
                            KeyCode::Enter => {
                                let drained = drain_pending_events()?;
                                if classify_enter(&drained) == EnterAction::InsertNewline {
                                    app.insert_str("\n");
                                    app.insert_str(&replay_paste(&drained));
                                    continue;
                                }
                                let input = std::mem::take(&mut app.input);
                                app.cursor_position = 0;
                                let trimmed = input.trim();
                                if !trimmed.is_empty() {
                                    // REQ-A07b: `parse_tui_consult` replaces the older
                                    // `parse_consult_command` here — that one only stripped
                                    // the `/consult ` prefix, so `--mode design` in
                                    // `/consult --mode design <question>` fell straight
                                    // through into the query text instead of being read as
                                    // a flag, and the analysis always ran `Analysis`
                                    // regardless. `parse_consult_command` stays (used
                                    // internally by `parse_tui_consult` and by its own
                                    // pre-existing test) but is no longer this call site's
                                    // parser.
                                    match parse_tui_consult(trimmed) {
                                        Ok(cmd) => {
                                            if cmd.query.is_empty() {
                                                app.push_message(
                                                    "Usage: /consult [--mode <code-review|design|analysis>] <question> — forces MAGI multi-perspective analysis (3 model calls)"
                                                        .to_string(),
                                                );
                                            } else {
                                                let echoed = match cmd.mode {
                                                    Some(m) => {
                                                        format!(
                                                            "User: /consult --mode {m} {}",
                                                            cmd.query
                                                        )
                                                    }
                                                    None => format!("User: /consult {}", cmd.query),
                                                };
                                                app.push_message(echoed);
                                                let _ = app
                                                    .event_tx
                                                    .send(UiEvent::Consult {
                                                        query: cmd.query,
                                                        mode: cmd.mode,
                                                    })
                                                    .await;
                                            }
                                            continue;
                                        }
                                        Err(TuiConsultParseError::NotAConsultCommand) => {
                                            // Not a `/consult` line at all — fall through to
                                            // the other command checks below, unchanged.
                                        }
                                        Err(TuiConsultParseError::MissingModeValue) => {
                                            app.push_message(
                                                "System: --mode needs a value (code-review, design, or analysis)"
                                                    .to_string(),
                                            );
                                            continue;
                                        }
                                        Err(TuiConsultParseError::UnknownMode(bad)) => {
                                            app.push_message(format!(
                                                "System: unknown mode {bad:?} (valid: code-review, design, analysis)"
                                            ));
                                            continue;
                                        }
                                        Err(TuiConsultParseError::UnsupportedFlag(flag)) => {
                                            app.push_message(format!(
                                                "System: unsupported flag {flag:?} for /consult"
                                            ));
                                            continue;
                                        }
                                    }
                                    match parse_tui_code_review(trimmed) {
                                        Ok(cmd) => {
                                            app.push_message(format!("User: {trimmed}"));
                                            match (
                                                app.code_review_runner.clone(),
                                                app.code_review_rules.clone(),
                                            ) {
                                                (Some(runner), Some(rules)) => {
                                                    match plan_tui_code_review(&cmd, runner, &rules)
                                                    {
                                                        Ok((runner, plan)) => app
                                                            .begin_code_review_confirmation(
                                                                cmd, runner, plan,
                                                            ),
                                                        Err(e) => apply_response(
                                                            &mut app,
                                                            AgentResponse::Error(
                                                                code_review_error_text(&e),
                                                            ),
                                                        ),
                                                    }
                                                }
                                                _ => {
                                                    let text = code_review_unavailable_message(
                                                        app.code_review_unavailable.as_deref(),
                                                    );
                                                    apply_response(
                                                        &mut app,
                                                        AgentResponse::Error(text),
                                                    );
                                                }
                                            }
                                            continue;
                                        }
                                        Err(TuiCodeReviewParseError::NotACodeReviewCommand) => {}
                                        Err(TuiCodeReviewParseError::Invalid(reason)) => {
                                            apply_response(
                                                &mut app,
                                                AgentResponse::Error(format!(
                                                    "/code-review: {}",
                                                    crate::agent::Agent::sanitize_text(&reason)
                                                )),
                                            );
                                            continue;
                                        }
                                        Err(TuiCodeReviewParseError::Help(help)) => {
                                            apply_response(
                                                &mut app,
                                                AgentResponse::Info(
                                                    crate::agent::Agent::sanitize_text(&help),
                                                ),
                                            );
                                            continue;
                                        }
                                    }
                                    match parse_tui_decide(trimmed) {
                                        Ok(cmd) => {
                                            app.push_message(format!("User: {trimmed}"));
                                            let _ = app.event_tx.send(UiEvent::Decide(cmd)).await;
                                            continue;
                                        }
                                        Err(TuiDecideParseError::NotADecideCommand) => {}
                                        Err(e) => {
                                            app.push_message(decide_parse_error_message(&e));
                                            continue;
                                        }
                                    }
                                    if parse_toggle_show_thinking(trimmed) {
                                        let verbose = app.toggle_show_thinking();
                                        let mode = if verbose {
                                            "VERBOSE (full reasoning shown — for debugging)"
                                        } else {
                                            "COMPACT (activity indicator only)"
                                        };
                                        app.push_message(format!(
                                            "System: thinking display -> {mode}"
                                        ));
                                        continue;
                                    }
                                    if parse_init_config(trimmed) {
                                        app.push_message(init_config_retired_message());
                                        continue;
                                    }
                                    match trimmed {
                                        "/exit" | "/quit" => {
                                            let _ = app.event_tx.send(UiEvent::Quit).await;
                                            return Ok(());
                                        }
                                        "/clear" => {
                                            app.messages.clear();
                                            app.notice_indices.clear();
                                            let _ = app.event_tx.send(UiEvent::Clear).await;
                                            continue;
                                        }
                                        "/login" => {
                                            let _ = app.event_tx.send(UiEvent::Login).await;
                                            continue;
                                        }
                                        "/logout" => {
                                            let _ = app.event_tx.send(UiEvent::Logout).await;
                                            continue;
                                        }
                                        "/help" => {
                                            app.push_message("Available commands:".to_string());
                                            app.push_message(
                                                "  /login, /logout - Identity management"
                                                    .to_string(),
                                            );
                                            app.push_message(
                                                "  /exit, /quit    - Exit the application"
                                                    .to_string(),
                                            );
                                            app.push_message(
                                                "  /clear          - Clear session history"
                                                    .to_string(),
                                            );
                                            app.push_message(
                                                "  /consult <q>    - Force MAGI multi-perspective analysis (3 model calls)"
                                                    .to_string(),
                                            );
                                            app.push_message(
                                                "  /code-review [path | --commit <ref> | --from <a> --to <b> | --base <b> --head <h> | --uncommitted] - Review code with MAGI (asks before it runs)"
                                                    .to_string(),
                                            );
                                            app.push_message(
                                                "  /decide <json>  - Typed decision with probabilities (or -i <file>, -q <file> <text>)"
                                                    .to_string(),
                                            );
                                            app.push_message(
                                                "  /help           - Show this help message"
                                                    .to_string(),
                                            );
                                            app.push_message(
                                                "  /toggle-show-thinking - Reasoning display: indicator (default) <-> verbose"
                                                    .to_string(),
                                            );
                                            app.push_message(
                                                "  (run `magi init` from a shell to scaffold .magi/ and its magi.toml)"
                                                    .to_string(),
                                            );
                                            continue;
                                        }
                                        _ => {}
                                    }
                                    app.push_message(format!("User: {}", trimmed));
                                    let _ = app
                                        .event_tx
                                        .send(UiEvent::Input(trimmed.to_string()))
                                        .await;
                                }
                            }
                            KeyCode::Char(c) => {
                                app.insert_char(c);
                            }
                            KeyCode::Backspace => {
                                app.delete_char();
                            }
                            KeyCode::Esc => {
                                let _ = app.event_tx.send(UiEvent::Quit).await;
                                return Ok(());
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
}

/// Terminal display width of a char (0 for combining marks, 2 for wide CJK/emoji),
/// defaulting to 0 for control chars (which the agent already sanitizes out).
fn char_display_width(c: char) -> usize {
    UnicodeWidthChar::width(c).unwrap_or(0)
}

/// Hard-splits a single token into chunks no wider than `width` display columns,
/// pushing each chunk to `out`. Used for words longer than the whole line width.
fn push_hard_split(word: &str, width: usize, out: &mut Vec<String>) {
    let mut chunk = String::new();
    let mut chunk_w = 0usize;
    for ch in word.chars() {
        let cw = char_display_width(ch);
        if chunk_w + cw > width && !chunk.is_empty() {
            out.push(std::mem::take(&mut chunk));
            chunk_w = 0;
        }
        chunk.push(ch);
        chunk_w += cw;
    }
    if !chunk.is_empty() {
        out.push(chunk);
    }
}

/// Word-wraps `text` so each returned line fits in `width` terminal DISPLAY
/// COLUMNS (not chars/bytes — CJK/emoji count as 2). Existing `\n` are preserved
/// as hard breaks. `width == 0` is treated as no-op.
///
/// A line that already fits is returned **unchanged**, preserving its leading
/// indentation and internal alignment spaces (markdown bullets, ASCII tables,
/// box-drawing — e.g. the consult report). Only lines wider than `width` are
/// reflowed at word boundaries; a single word wider than `width` is hard-split.
fn wrap_message(text: &str, width: usize) -> Vec<String> {
    if width == 0 {
        return vec![text.to_string()];
    }
    let mut out: Vec<String> = Vec::new();
    for paragraph in text.split('\n') {
        if paragraph.is_empty() {
            out.push(String::new());
            continue;
        }
        // Fast path: keep a fitting line byte-for-byte (indentation + spacing intact).
        if UnicodeWidthStr::width(paragraph) <= width {
            out.push(paragraph.to_string());
            continue;
        }
        // Over-width line: reflow by word at display-column granularity.
        let mut line = String::new();
        let mut line_w: usize = 0;
        for word in paragraph.split_whitespace() {
            let w = UnicodeWidthStr::width(word);
            if w > width {
                if !line.is_empty() {
                    out.push(std::mem::take(&mut line));
                    line_w = 0;
                }
                push_hard_split(word, width, &mut out);
                continue;
            }
            let need = if line.is_empty() { w } else { w + 1 };
            if line_w + need > width {
                out.push(std::mem::take(&mut line));
                line_w = 0;
            }
            if !line.is_empty() {
                line.push(' ');
                line_w += 1;
            }
            line.push_str(word);
            line_w += w;
        }
        if !line.is_empty() {
            out.push(line);
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

/// Selection index for the conversation `List` given the current UI mode.
///
/// In Selection / Visual mode the user-chosen index is used.  In Normal mode
/// the LAST message is selected so ratatui auto-scrolls the pane to keep the
/// newest message visible (follow-tail behavior). Empty history → `None` so
/// the list renders without an out-of-bounds selection.
fn effective_selection(mode: AppMode, selected_index: usize, messages_len: usize) -> Option<usize> {
    if messages_len == 0 {
        return None;
    }
    match mode {
        AppMode::Selection | AppMode::Visual => Some(selected_index),
        AppMode::Normal => Some(messages_len - 1),
    }
}

/// Highlight-symbol prefix for the conversation `List`.
///
/// Returns `">> "` only in Selection / Visual modes (where the user is
/// actively picking a message); Normal mode returns `""` so the auto-scroll
/// pin from `effective_selection` is invisible.
fn effective_highlight_symbol(mode: AppMode) -> &'static str {
    if matches!(mode, AppMode::Selection | AppMode::Visual) {
        ">> "
    } else {
        ""
    }
}

/// Maximum scroll offset (lines hidden above the bottom window) for a conversation
/// of `total` wrapped lines in a viewport `height` lines tall. `0` when it all fits.
fn max_scroll(total: usize, height: usize) -> usize {
    total.saturating_sub(height)
}

/// Index range of the visible slice of a `total`-line conversation in a viewport
/// `height` lines tall, scrolled `offset` lines UP from the bottom.
///
/// `offset == 0` pins to the bottom (follow-tail). The offset is clamped so the
/// top line never scrolls past view. A conversation shorter than the viewport
/// shows everything (`0..total`); a zero height or empty buffer yields `0..0`.
fn scroll_window(total: usize, height: usize, offset: usize) -> std::ops::Range<usize> {
    if height == 0 || total == 0 {
        return 0..0;
    }
    if total <= height {
        return 0..total;
    }
    let max_off = total - height;
    let clamped = offset.min(max_off);
    let start = total - height - clamped;
    start..(start + height)
}

/// Maximum number of visible content rows the input box may grow to before it
/// stops stealing space from the conversation pane (a long prompt then scrolls
/// internally, keeping the cursor — at the tail — in view).
const MAX_INPUT_ROWS: usize = 6;

/// Number of content rows the input box should show for `input` wrapped to
/// `width` columns, clamped to `[1, max]`. Lets the pane grow with a long or
/// multi-line prompt instead of truncating it, without taking the whole screen.
fn input_pane_rows(input: &str, width: usize, max: usize) -> usize {
    wrap_message(input, width).len().clamp(1, max.max(1))
}

/// Flattens `messages` into wrap-rendered lines for the Normal-mode conversation pane,
/// alongside a parallel per-line "is this an operational notice" flag — one blank
/// separator line between messages, matching the layout `ui()` used to build inline.
///
/// Notice-ness is looked up from `notice_indices` (the structured record [`App::push_notice`]
/// produces) rather than sniffed from a leading glyph in the rendered text (MAGI S7 finding
/// 2): a model or user message that happens to start with the same glyph must never be
/// mis-styled, and a long notice's wrapped CONTINUATION lines must stay styled too — a
/// first-line-only glyph check could not express that second property either, since
/// [`wrap_message`] only leaves the `⚠` prefix on the first of a notice's wrapped lines.
///
/// # Parameters
/// * `messages` - the conversation history, in display order.
/// * `notice_indices` - indices into `messages` that are operational notices.
/// * `width` - wrap width in terminal columns, forwarded to [`wrap_message`].
///
/// # Returns
/// `(lines, is_notice)` — same length, one entry per rendered line.
fn flatten_history_lines(
    messages: &[String],
    notice_indices: &std::collections::HashSet<usize>,
    width: usize,
) -> (Vec<String>, Vec<bool>) {
    let mut lines = Vec::new();
    let mut is_notice = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        if i > 0 {
            lines.push(String::new());
            is_notice.push(false);
        }
        let notice = notice_indices.contains(&i);
        let wrapped = wrap_message(m, width);
        is_notice.extend(std::iter::repeat_n(notice, wrapped.len()));
        lines.extend(wrapped);
    }
    (lines, is_notice)
}

fn ui(f: &mut Frame, app: &mut App) {
    let area = f.size();
    // Input content width = full width minus the layout margin (1 each side) and
    // the box borders (1 each side). Compute it up front so the input pane height
    // can grow with the wrapped prompt before the layout is split.
    let input_content_w = (area.width as usize).saturating_sub(4);
    let input_rows = input_pane_rows(&app.input, input_content_w, MAX_INPUT_ROWS);
    let input_pane_height = (input_rows as u16).saturating_add(2); // + top/bottom borders

    // The ephemeral status row sits between the transcript and the input, and
    // is `Length(0)` while there is nothing to show (REQ-L26). The layout was
    // already variable-height — `input_pane_height` grows with the wrapped
    // prompt — so a row that appears and disappears introduces no new class of
    // behaviour here. Selection and Visual never show it (REQ-L25): those two
    // modes navigate the transcript, and an operation in flight is not part of
    // it.
    let status_height = if app.mode == AppMode::Normal {
        app.status_row.height()
    } else {
        STATUS_ROW_HEIGHT_COLLAPSED
    };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .margin(1)
        .constraints(
            [
                Constraint::Min(1),
                Constraint::Length(status_height),
                Constraint::Length(input_pane_height),
            ]
            .as_ref(),
        )
        .split(area);
    // Named so the rest of this function reads as panes rather than indices —
    // the input pane moved from `chunks[1]` to `chunks[2]` when the row was
    // inserted, and every one of its uses had to move with it.
    let status_area = chunks[1];
    let input_area = chunks[2];

    let inner_width = chunks[0].width.saturating_sub(2) as usize; // subtract left + right borders
    let inner_height = chunks[0].height.saturating_sub(2) as usize; // subtract top + bottom borders

    if app.mode == AppMode::Normal {
        // Flatten every message into one wrapped-line buffer (a blank separator line
        // between messages), then render a scrollable window of it. This gives
        // line-level scrollback — a single message taller than the viewport (e.g. the
        // consult report) is fully reachable via PgUp/PgDn/Home/End.
        let (mut all_lines, mut line_is_notice) =
            flatten_history_lines(&app.messages, &app.notice_indices, inner_width);
        // Compact "thinking…" indicator (mode B): a transient last line while a
        // reasoning model is thinking, with an animated spinner advanced per frame.
        if app.thinking_active {
            if !all_lines.is_empty() {
                all_lines.push(String::new());
                line_is_notice.push(false);
            }
            let indicator_lines = wrap_message(&thinking_indicator(app.spinner_frame), inner_width);
            line_is_notice.extend(std::iter::repeat_n(false, indicator_lines.len()));
            all_lines.extend(indicator_lines);
            app.spinner_frame = next_spinner_frame(app.spinner_frame);
        }
        let total = all_lines.len();
        // Cache viewport bounds so key handlers can clamp scroll_offset (see Normal keys).
        app.last_viewport_height = inner_height;
        app.last_max_scroll = max_scroll(total, inner_height);
        if app.scroll_offset > app.last_max_scroll {
            app.scroll_offset = app.last_max_scroll;
        }
        let range = scroll_window(total, inner_height, app.scroll_offset);
        // Render notice lines with a dimmed yellow style so they are visually distinct
        // from model Content and from system messages — driven by `line_is_notice`
        // (structured, see `flatten_history_lines`), not a glyph sniffed from the text.
        let notice_style = Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::DIM);
        let visible: Vec<Line> = all_lines[range.clone()]
            .iter()
            .zip(&line_is_notice[range])
            .map(|(l, &notice)| {
                if notice {
                    Line::styled(l.clone(), notice_style)
                } else {
                    Line::from(l.clone())
                }
            })
            .collect();
        let title = if app.scroll_offset > 0 {
            format!(
                "Conversation History  [scrolled ↑{} · PgDn/End → bottom]",
                app.scroll_offset
            )
        } else {
            "Conversation History".to_string()
        };
        let conversation = Paragraph::new(Text::from(visible))
            .block(Block::default().borders(Borders::ALL).title(title));
        f.render_widget(conversation, chunks[0]);
    } else {
        // Selection / Visual: per-message List so the user can pick a message to copy.
        let messages: Vec<ListItem> = app
            .messages
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let mut style = Style::default();
                if i == app.selected_index {
                    style = style
                        .bg(Color::Blue)
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD);
                }
                let lines: Vec<Line> = wrap_message(m, inner_width)
                    .into_iter()
                    .map(Line::from)
                    .collect();
                ListItem::new(Text::from(lines)).style(style)
            })
            .collect();

        let mut state = ListState::default();
        if let Some(idx) = effective_selection(app.mode, app.selected_index, app.messages.len()) {
            state.select(Some(idx));
        }

        let messages_list = List::new(messages)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("Conversation History"),
            )
            .highlight_symbol(effective_highlight_symbol(app.mode));
        f.render_stateful_widget(messages_list, chunks[0], &mut state);
    }

    // Borderless and one line tall: the row is a hint that something is
    // running, not a widget competing with the transcript for attention. The
    // text is handed to ratatui whole and is never byte-indexed (G5) — it is a
    // `&'static str` that may well contain multi-byte characters, and the
    // backend measures it by grapheme.
    //
    // **The mode and the emptiness are decided ONCE, by `status_height` above,
    // and are deliberately not re-tested here.** A second `if` on the same two
    // facts read as a safety net and was dead: `status_area` is zero rows tall
    // in exactly those cases, so the render draws nothing. Two gates on one
    // decision is also where they drift apart — the layout would keep reserving
    // a row that the render had stopped filling.
    if let Some(text) = app.status_row.current() {
        f.render_widget(
            Paragraph::new(text).style(Style::default().add_modifier(Modifier::DIM)),
            status_area,
        );
    }

    let input_title = match app.mode {
        AppMode::Selection => {
            "SELECT MESSAGE (Enter to select text, 'y' to copy whole, Esc to exit)"
        }
        AppMode::Visual => "VISUAL SELECTION MODE",
        _ if app.pending_approval.is_some() || app.pending_code_review.is_some() => {
            "WAITING FOR APPROVAL (y/c)"
        }
        _ => "Input (↑↓/PgUp/PgDn/Home/End Scroll, Ctrl+S Copy, Shift+←→ Select)",
    };
    let input_block = Block::default().borders(Borders::ALL).title(input_title);

    if input_rows <= 1 {
        // Single-line prompt: keep the in-place selection highlight and the simple
        // cursor (no behavior change for the common case).
        let mut input_text = Text::raw(app.input.as_str());
        if let Some(start) = app.selection_start {
            let (from, to) = if start < app.cursor_position {
                (start, app.cursor_position)
            } else {
                (app.cursor_position, start)
            };
            if app.input.is_char_boundary(from) && app.input.is_char_boundary(to) {
                let spans = vec![
                    Span::raw(&app.input[..from]),
                    Span::styled(
                        &app.input[from..to],
                        Style::default().bg(Color::White).fg(Color::Black),
                    ),
                    Span::raw(&app.input[to..]),
                ];
                input_text = Text::from(Line::from(spans));
            }
        }
        f.render_widget(Paragraph::new(input_text).block(input_block), input_area);
        if app.mode == AppMode::Normal {
            let col = UnicodeWidthStr::width(&app.input[..app.cursor_position]) as u16;
            f.set_cursor(input_area.x + col + 1, input_area.y + 1);
        }
    } else {
        // Long / multi-line prompt: pre-wrap with the same algorithm so the cursor
        // (derived from the prefix) lines up exactly, and tail the wrapped lines so
        // the cursor — at the end while typing — stays visible. The in-place
        // selection highlight is omitted here (composing, not selecting within).
        let wrapped = wrap_message(&app.input, input_content_w);
        let total = wrapped.len();
        let shown = total.min(MAX_INPUT_ROWS);
        let start = total - shown;
        let visible: Vec<Line> = wrapped[start..]
            .iter()
            .map(|l| Line::from(l.clone()))
            .collect();
        f.render_widget(
            Paragraph::new(Text::from(visible)).block(input_block),
            input_area,
        );
        if app.mode == AppMode::Normal {
            let prefix = wrap_message(&app.input[..app.cursor_position], input_content_w);
            let cur_row_abs = prefix.len().saturating_sub(1);
            let cur_col =
                UnicodeWidthStr::width(prefix.last().map(String::as_str).unwrap_or("")) as u16;
            let cur_row_vis = cur_row_abs.saturating_sub(start) as u16;
            f.set_cursor(input_area.x + cur_col + 1, input_area.y + cur_row_vis + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    /// The authentication description the keyless-hint tests run under: keyless for Ollama,
    /// an own key for any kind that carries a credential.
    fn trio_auth_for_tests(kind: ProviderKind) -> crate::tools::consult::TrioAuth {
        let source = if kind == ProviderKind::Ollama {
            magi_rs::section_keys::KeySource::Absent
        } else {
            magi_rs::section_keys::KeySource::Own
        };
        crate::tools::consult::TrioAuth::new(kind, source, String::new())
    }

    use super::*;
    use magi_core::providers::claude::ClaudeProvider;
    use magi_core::schema::AgentName;
    use magi_core::test_support::RoutingMockProvider;
    use magi_core::verdict_markers::{VERDICT_CLOSE, VERDICT_OPEN};

    /// Canonical mage response (magi-core 3.x verdict-marker contract) — same shape
    /// `src/tools/consult.rs`'s own `agent_json` builds, needed here to drive a REAL
    /// `Magi::analyze()` for the fix-round-4 tests below (a `MagiReport` cannot be
    /// hand-constructed: it is `#[non_exhaustive]`).
    fn agent_json(agent: &str) -> String {
        let verdict = format!(
            r#"{{"agent":"{agent}","verdict":"approve","confidence":0.9,"summary":"s","reasoning":"r","findings":[],"recommendation":"rec"}}"#
        );
        format!("{VERDICT_OPEN}\n{verdict}\n{VERDICT_CLOSE}")
    }

    /// Builds an in-memory [`SharedSecretStore`] fixture for the
    /// `handle_login`/`handle_logout` regression tests (MAGI run 8, Balthasar
    /// — the full TUI event loop is intractable to test directly, so the
    /// logic is extracted into these plain functions and tested here).
    fn vault_fixture() -> SharedSecretStore {
        let conn = rusqlite::Connection::open_in_memory().expect("mem db");
        let dek =
            magi_rs::vault::MaskedDek::new(zeroize::Zeroizing::new(vec![5u8; 32])).expect("32B");
        let store = magi_rs::vault::wire(Arc::new(Mutex::new(conn)), dek).expect("wire");
        Arc::new(Mutex::new(store)) as SharedSecretStore
    }

    #[test]
    fn test_handle_login_stores_key_in_vault() {
        let ss = vault_fixture();
        let resp = handle_login(Some(&ss), "sk-fresh-key");
        assert!(matches!(resp, AgentResponse::Info(_)));
        let mut guard = ss.lock().unwrap();
        assert_eq!(
            guard.get("ANTHROPIC_API_KEY").unwrap().as_str(),
            "sk-fresh-key"
        );
    }

    #[test]
    fn test_handle_login_without_vault_reports_ephemeral() {
        let resp = handle_login(None, "sk-fresh-key");
        match resp {
            AgentResponse::Info(msg) => assert!(msg.to_lowercase().contains("ephemeral")),
            other => panic!("expected an Info notice, got {other:?}"),
        }
    }

    #[test]
    fn test_handle_logout_removes_key() {
        let ss = vault_fixture();
        {
            let mut guard = ss.lock().unwrap();
            guard.set("ANTHROPIC_API_KEY", "sk-to-remove").unwrap();
        }
        let resp = handle_logout(Some(&ss));
        assert!(matches!(resp, AgentResponse::Info(_)));
        let mut guard = ss.lock().unwrap();
        assert!(matches!(
            guard.get("ANTHROPIC_API_KEY"),
            Err(VaultError::SecretNotFound(_))
        ));
    }

    #[test]
    fn test_handle_logout_absent_key_reports_no_session() {
        let ss = vault_fixture();
        let resp = handle_logout(Some(&ss));
        match resp {
            AgentResponse::Info(msg) => assert!(msg.to_lowercase().contains("no stored session")),
            other => panic!("expected an Info notice, got {other:?}"),
        }
        // No vault attached at all is the same "nothing to log out of" case.
        let resp2 = handle_logout(None);
        match resp2 {
            AgentResponse::Info(msg) => assert!(msg.to_lowercase().contains("no stored session")),
            other => panic!("expected an Info notice, got {other:?}"),
        }
    }

    /// A [`magicore::provider::LlmProvider`] double never actually called in the
    /// `handle_trio_rebuild_failure` tests below — it exists only so `Magi::new` has something
    /// to wrap into an `Arc<Magi>` fixture.
    struct UnusedProvider;

    #[async_trait::async_trait]
    impl magi_core::provider::LlmProvider for UnusedProvider {
        async fn complete(
            &self,
            _system_prompt: &str,
            _user_prompt: &str,
            _config: &magi_core::provider::CompletionConfig,
        ) -> Result<magi_core::provider::Completion, magi_core::error::ProviderError> {
            Err(magi_core::error::ProviderError::external(
                "unused in this test",
                magi_core::error::ExternalErrorKind::Network,
            ))
        }
        fn name(&self) -> &str {
            "unused"
        }
        fn model(&self) -> &str {
            "unused"
        }
    }

    /// A no-op [`crate::tools::Tool`] double standing in for the real
    /// `consult` tool — cheap to register/remove without a real `Magi`.
    struct NamedTool(&'static str);

    #[async_trait::async_trait]
    impl crate::tools::Tool for NamedTool {
        fn name(&self) -> &str {
            self.0
        }
        fn description(&self) -> &str {
            "test double"
        }
        fn input_schema(&self) -> serde_json::Value {
            serde_json::json!({})
        }
        async fn execute(
            &self,
            _input: serde_json::Value,
            _cancel: &tokio_util::sync::CancellationToken,
        ) -> crate::tools::ToolResult<serde_json::Value> {
            Ok(serde_json::Value::Null)
        }
    }

    /// I4 (fix round 2): a failed rebuild clears BOTH `consult_magi_runner`
    /// and the registered `consult` tool — leaving either one pointed at the
    /// pre-failure state would let something keep routing against
    /// credentials that no longer match what was just written to the vault.
    #[test]
    fn test_handle_trio_rebuild_failure_clears_runner_and_removes_tool() {
        let mut consult_magi_runner = Some(Arc::new(magi_core::orchestrator::Magi::new(Arc::new(
            UnusedProvider,
        ))));
        let mut runner_agent = Agent::new(Arc::new(crate::agent::provider::StaticProvider));
        runner_agent.register_tool(Box::new(NamedTool("consult")));
        runner_agent.register_tool(Box::new(NamedTool("bash")));

        let e = magi_core::error::ProviderError::external(
            "boom",
            magi_core::error::ExternalErrorKind::Network,
        );
        let _ = handle_trio_rebuild_failure(&e, &mut consult_magi_runner, &mut runner_agent);

        assert!(
            consult_magi_runner.is_none(),
            "a failed rebuild must not leave the OLD Magi handle in place"
        );
        assert!(
            !runner_agent.has_tool("consult"),
            "the stale consult tool must be gone"
        );
        assert!(
            runner_agent.has_tool("bash"),
            "an unrelated tool must survive"
        );
    }

    /// I4 (fix round 2): the returned text is redacted — `e`'s `Display` can
    /// carry a URL (a foreign `ProviderError`'s message is third-party text
    /// this crate does not author), and the credential in it must not reach
    /// the user-facing error banner.
    #[test]
    fn test_handle_trio_rebuild_failure_redacts_the_error_text() {
        let mut consult_magi_runner = Some(Arc::new(magi_core::orchestrator::Magi::new(Arc::new(
            UnusedProvider,
        ))));
        let mut runner_agent = Agent::new(Arc::new(crate::agent::provider::StaticProvider));

        let e = magi_core::error::ProviderError::external(
            "connect to https://svc-user:s3cr3t-pass@evil.example.com/v1 failed",
            magi_core::error::ExternalErrorKind::Network,
        );
        let safe = handle_trio_rebuild_failure(&e, &mut consult_magi_runner, &mut runner_agent);

        assert!(
            !safe.as_str().contains("s3cr3t-pass"),
            "the credential must not survive redaction: {}",
            safe.as_str()
        );
        assert!(
            safe.as_str().contains("evil.example.com"),
            "the host stays visible — only the userinfo is redacted: {}",
            safe.as_str()
        );
    }

    /// M1: a configured `[magi].agent_timeout_secs` must survive a
    /// post-`/login` MAGI trio rebuild instead of silently reverting to the
    /// built-in default — everywhere else in the process (in particular
    /// `build_magi_orchestrator`'s startup build) it keeps being honored.
    ///
    /// `CONFIGURED_CEILING_SECS` is deliberately distinguishable from
    /// `magi_rs::magi::AGENT_TIMEOUT_SECS` (90s): a test that only checked
    /// "some value came back" would still pass if the rebuild kept ignoring
    /// config, so the assertion pins the DIRECTION — the resolved ceiling
    /// must equal the value the operator configured, not the built-in.
    #[test]
    fn post_login_rebuild_ceiling_honors_a_configured_agent_timeout() {
        const CONFIGURED_CEILING_SECS: u64 = 45;
        assert_ne!(
            CONFIGURED_CEILING_SECS,
            magi_rs::magi::AGENT_TIMEOUT_SECS,
            "the fixture must differ from the built-in default, or this test \
             cannot tell a fixed rebuild from a still-broken one"
        );

        assert_eq!(
            post_login_agent_timeout_secs(Some(CONFIGURED_CEILING_SECS)),
            CONFIGURED_CEILING_SECS,
            "a configured [magi].agent_timeout_secs must survive a /login \
             rebuild (M1) instead of silently reverting to the built-in \
             default"
        );
    }

    /// Loop 1, F1 — the chat loop's turn configuration carries the operator's `magi.toml`.
    ///
    /// The event loop used to pass `AgentRunConfig::default()` verbatim, so
    /// `[magi.complexity]`, `[magi].default_mode` and `[magi].untrusted_content` were inert on
    /// the surface that self-routes the most consults. The fixture values are deliberately
    /// distinguishable from the built-ins: a test that only checked "some value came back"
    /// would still pass against the broken version.
    #[test]
    fn the_chat_loop_turn_config_carries_the_operator_configuration() {
        const CONFIGURED_ANALYSIS: usize = 11;
        assert_ne!(
            CONFIGURED_ANALYSIS,
            magi_rs::magi::GATE_ANALYSIS,
            "the fixture must differ from the built-in, or this test cannot tell a wired \
             config from an ignored one"
        );

        let cfg = crate::config::MagiConfig::from_toml_str(
            "[magi]\n\
             default_mode = \"design\"\n\
             untrusted_content = true\n\
             [magi.complexity]\n\
             analysis = 11\n",
        )
        .expect("fixture parses");
        let run = tui_agent_run_config(&crate::AutonomousRunConfig::from_magi_config(&cfg));

        assert_eq!(run.gate_thresholds.analysis, CONFIGURED_ANALYSIS);
        assert_eq!(run.mode_config.default_mode, Some(Mode::Design));
        assert!(run.mode_config.untrusted_content);
    }

    /// Interactive semantics are the BASELINE, not a casualty: everything the operator did not
    /// configure keeps the value `AgentRunConfig::default()` gives it.
    #[test]
    fn the_chat_loop_turn_config_keeps_interactive_defaults() {
        let run = tui_agent_run_config(&crate::AutonomousRunConfig::from_magi_config(
            &crate::config::MagiConfig::default(),
        ));
        let baseline = AgentRunConfig::default();
        assert_eq!(run.max_tool_calls, baseline.max_tool_calls);
        assert_eq!(
            run.disable_repetitive_guard,
            baseline.disable_repetitive_guard
        );
        assert!(run.observer.is_none(), "the TUI has no headless observer");
        assert!(!run.force_consult);
        assert!(run.system.is_none());
    }

    /// SC-A20h's TUI half: the session report is silent when nothing was evaluated, so a user
    /// who never triggered an autonomous consult sees no trailing noise on exit.
    #[test]
    fn the_gate_telemetry_report_is_silent_when_nothing_was_evaluated() {
        report_gate_telemetry(&[]);
        assert!(
            GATE_TELEMETRY_HEADER.contains("agent-routed"),
            "the header must state the sampling bias, or the numbers get read as an answer to \
             a question they cannot answer"
        );
    }

    /// MS2 gate S7 finding: `run_tui_ext` used to drop the event loop's `tokio::spawn`
    /// `JoinHandle` and drain the gate telemetry immediately, racing the still-running task. A
    /// gate evaluation recorded in the task's tail (e.g. after the last `UiEvent` but before
    /// `on_session_close` returns) could be lost to a drain that ran first.
    ///
    /// `join_event_loop_then_drain` closes that window by awaiting the handle before draining.
    /// This double stands in for the event-loop task: it sleeps, THEN records one evaluation —
    /// exactly the "telemetry written by the task's tail" shape the race loses. Under
    /// `start_paused = true` the sleep does not consume real wall-clock time; tokio
    /// auto-advances the paused clock once every other task is parked on it, so the assertion
    /// is deterministic rather than a timing guess.
    #[tokio::test(start_paused = true)]
    async fn join_event_loop_then_drain_waits_for_the_spawned_tasks_tail() {
        let autonomous =
            crate::AutonomousRunConfig::from_magi_config(&crate::config::MagiConfig::default());
        let run_cfg = tui_agent_run_config(&autonomous);
        let telemetry = run_cfg.gate_telemetry;

        let handle = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            telemetry.on_gate_evaluation(&Mode::Analysis, 999, 1, true);
        });

        let lines = join_event_loop_then_drain(handle, &autonomous).await;

        assert_eq!(
            lines.len(),
            1,
            "the evaluation the spawned task recorded AFTER its sleep must survive the drain"
        );
        assert!(lines[0].contains("chars=999"));
    }

    /// Companion to the test above: absence of `[magi].agent_timeout_secs`
    /// must still fall back to the built-in default, matching
    /// `build_magi_orchestrator`'s own `unwrap_or(AGENT_TIMEOUT_SECS)`
    /// precedence — the fix must not turn `None` into a panic or a zero
    /// ceiling.
    #[test]
    fn post_login_rebuild_ceiling_falls_back_to_the_builtin_when_unconfigured() {
        assert_eq!(
            post_login_agent_timeout_secs(None),
            magi_rs::magi::AGENT_TIMEOUT_SECS
        );
    }

    /// The `/login` rebuild uses the SAME completion configuration as the startup trio. Under
    /// magi-core 4.2.0 a bare `Magi::new` inherits the crate's 32 768 cap and `Default` control,
    /// so every configured key — and S-1's byte-identical cap — would silently stop applying
    /// after a login.
    #[test]
    fn the_login_rebuild_uses_the_configured_completion_config() {
        let completion = magi_core::provider::CompletionConfig::default()
            .with_reasoning(magi_core::provider::ReasoningControl::Disabled)
            .with_reasoning_trace(true);
        let mut completion = completion;
        completion.max_tokens = 20_000;
        LOGIN_COMPLETION_TRACE.with(|t| *t.borrow_mut() = None);
        let rebuilt = rebuild_consult_trio_after_login(
            "claude-test-key".to_string(),
            "claude-sonnet-4-6".to_string(),
            None,
            &completion,
        )
        .expect("building a provider does not touch the network");
        drop(rebuilt);
        let seen = LOGIN_COMPLETION_TRACE
            .with(|t| t.borrow().clone())
            .expect("the rebuild never called with_completion_config");
        assert_eq!(seen.max_tokens, 20_000);
        assert_eq!(
            seen.reasoning,
            magi_core::provider::ReasoningControl::Disabled
        );
        assert!(seen.reasoning_trace);
    }

    /// REQ-A04 after `/login`: the rebuilt trio carries the SAME per-agent ceiling and the SAME
    /// derived retry layers as the startup trio for the same configured ceiling — never the
    /// crate's 1 320 s agent timeout (a bare `Magi::new`) nor its 300 s `retry_after_cap` (CP2
    /// seg1 loops 1 and 4, Caspar).
    #[test]
    fn the_login_rebuild_uses_the_derived_retry_layers() {
        LOGIN_RETRY_TRACE.with(|t| *t.borrow_mut() = None);
        LOGIN_CEILING_TRACE.with(|t| *t.borrow_mut() = None);
        let rebuilt = rebuild_consult_trio_after_login(
            "claude-test-key".to_string(),
            "claude-sonnet-4-6".to_string(),
            Some(90),
            &magi_core::provider::CompletionConfig::default(),
        )
        .expect("building a provider does not touch the network");
        drop(rebuilt);
        let (budget, cap) = LOGIN_RETRY_TRACE
            .with(|t| *t.borrow())
            .expect("the rebuild never wrapped its seat in RetryProvider::with_config");
        let expected = magi_rs::magi::derived_retry_config(post_login_agent_timeout_secs(Some(90)));
        assert_eq!(budget, expected.operation_budget);
        assert_eq!(
            cap, expected.retry_after_cap,
            "not the crate's 300 s default"
        );
        let ceiling = LOGIN_CEILING_TRACE
            .with(|t| *t.borrow())
            .expect("the rebuild never set the per-agent ceiling (a bare Magi::new keeps 1 320 s)");
        assert_eq!(
            ceiling,
            std::time::Duration::from_secs(post_login_agent_timeout_secs(Some(90)))
        );
    }

    /// S-6/S-7 after `/login`: the success arm emits the post-login notice list after the
    /// rebuild.
    ///
    /// MAINTAINERS: this reads `run_tui_ext`'s own SOURCE TEXT — the full post-`/login` TUI
    /// event loop is intractable to drive directly, so this pins that the `/login` success arm
    /// mentions the notice field somewhere after it calls `rebuild_consult_trio_after_login`. If
    /// it fails after a restructuring of that arm, re-anchor the needle — do not delete the test.
    ///
    /// **Scoped to `production_source()`, not the whole file.** The needle below is a field
    /// name this very doc comment could otherwise restate verbatim a few hundred lines down,
    /// inside this test's own body — `source.find(...)` finds the FIRST occurrence of the
    /// anchor, which is the function DEFINITION, so a whole-file search would include every test
    /// after it, this one included, and the assertion would pass by matching its own source
    /// rather than production's.
    ///
    /// **The needle carries a leading `&`, and that is load-bearing.** The destructure at the
    /// top of `run_tui_ext` also spells out the field's bare name (`post_login_notices,`), and
    /// that line runs unconditionally, so a bare-name needle is satisfied by the destructure
    /// alone and never actually reaches the `/login` success arm — the mutation that deletes the
    /// emission loop leaves it passing. Only `for notice in &post_login_notices` (the emission
    /// site) carries the `&`.
    #[test]
    fn the_login_rebuild_announces_the_reasoning_notices_of_its_new_kind() {
        let source = production_source();
        let rebuild = source
            .find("rebuild_consult_trio_after_login(")
            .expect("the /login arm moved: re-anchor this guard, do not delete it");
        let rest = &source[rebuild..];
        let needle = format!("&{}_notices", "post_login");
        assert!(
            rest.contains(needle.as_str()),
            "the /login arm must emit the post-login reasoning notices after rebuilding"
        );
    }

    /// REQ-K07: the `/login` rebuild chooses its key through `post_login_trio_key`, and says
    /// that an own key is not Anthropic-shaped only once the rebuild succeeded: the notice
    /// claims the rebuilt trio keeps using that key, which is false if the rebuild failed.
    /// Source guard: the event loop cannot be driven.
    #[test]
    fn the_login_rebuild_picks_its_key_through_post_login_trio_key() {
        let src = production_source();
        let rebuild = src
            .find("match rebuild_consult_trio_after_login(")
            .expect("login rebuild site");
        let head = &src[..rebuild];
        let start = head.char_indices().rev().nth(1500).map_or(0, |(i, _)| i);
        let window = &head[start..];
        assert!(
            window.contains("post_login_trio_key("),
            "the login rebuild must choose its key via post_login_trio_key"
        );
        assert!(
            !window.contains("post_login_shape_mismatch("),
            "the shape notice must not be sent before the rebuild is known to have succeeded"
        );
        let tail = &src[rebuild..];
        let ok_arm = tail.find("Ok(new_magi) =>").expect("the rebuild's Ok arm");
        let err_arm = tail.find("Err(").expect("the rebuild's Err arm");
        let ok_body = tail.get(ok_arm..err_arm).unwrap_or("");
        assert!(
            ok_body.contains("post_login_shape_mismatch("),
            "the rebuild's Ok arm must say when the trio's own key is not Anthropic-shaped"
        );
    }

    /// S-9, direct `/consult`: the handler announces the clock-coverage warning BEFORE it
    /// launches the analysis. A source guard because the arm lives inside `run_tui_ext`'s event
    /// loop, which no test drives directly.
    #[test]
    fn the_direct_consult_announces_the_clock_before_launching_the_analysis() {
        let source = production_source();
        let arm = source
            .find("UiEvent::Consult { query, mode } => {")
            .expect("the /consult arm moved — re-anchor this guard, do not delete it");
        let rest = &source[arm..];
        let announce = rest
            .find("clock_coverage.announce_activation()")
            .expect("the /consult arm must announce the clock coverage");
        let launch = rest
            .find(".analyze(&mode, &query)")
            .expect("the /consult arm must launch the analysis");
        assert!(announce < launch, "announce first, then launch");
    }

    /// MS2 gate S7 finding: `UiEvent::Login` used to await
    /// `oauth.start_callback_server()` directly inside the event loop's sequential
    /// dispatch. That call is already bounded (RF-4.2, `OAUTH_CALLBACK_TIMEOUT_SECS` =
    /// 600s) but not CANCELLABLE — a user who presses Esc to quit while the OAuth
    /// round-trip is still pending had the queued `UiEvent::Quit` sit unprocessed
    /// behind it, so the process could not exit for up to 10 minutes.
    ///
    /// This exercises `await_login_callback_or_quit` directly against a callback future
    /// that never resolves on its own (`std::future::pending`, standing in for a real
    /// but very slow OAuth wait) and asserts cancellation wins promptly — the whole
    /// point being that the caller never has to wait for the callback future at all.
    /// Wrapped in an outer `tokio::time::timeout` so a regression back to awaiting the
    /// callback inline fails this test instead of hanging the test suite.
    #[tokio::test]
    async fn await_login_callback_or_quit_returns_promptly_when_quit_fires_first() {
        let quit_token = CancellationToken::new();
        let cancel_for_task = quit_token.clone();
        let handle = tokio::spawn(async move {
            await_login_callback_or_quit(std::future::pending(), &cancel_for_task).await
        });
        // Give the spawned task a chance to start polling the pending future before
        // cancelling, so this genuinely exercises "cancel arrives while the callback
        // wait is in flight" rather than "cancel arrives before select! ever runs".
        tokio::task::yield_now().await;
        quit_token.cancel();

        let result = tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .expect("cancellation must resolve the select! promptly, not hang")
            .expect("the spawned task must not panic");
        assert!(
            result.is_err(),
            "a cancelled login must surface an error, not a fabricated OAuth code"
        );
    }

    /// The reverse race: when the callback resolves before any cancellation, its
    /// result passes through unchanged — cancellation support must not swallow a
    /// legitimate, fast OAuth completion.
    #[tokio::test]
    async fn await_login_callback_or_quit_returns_the_callback_result_when_it_wins() {
        let quit_token = CancellationToken::new();
        let result = await_login_callback_or_quit(
            std::future::ready(Ok("auth-code-123".to_string())),
            &quit_token,
        )
        .await;
        assert_eq!(result.unwrap(), "auth-code-123");
    }

    /// SC-A06b: the TUI's `/consult`-without-a-trio reply is verbatim `reason`,
    /// wrapped as an error — never a re-worded summary of it.
    #[test]
    fn test_consult_unavailable_response_echoes_the_reason_verbatim() {
        let reason = "MAGI consensus is not available — these seats could not be \
                       built:\n  Melchior: missing the OPENAI_API_KEY credential";
        match consult_unavailable_response(reason) {
            AgentResponse::Error(text) => assert_eq!(text, reason),
            other => panic!("expected AgentResponse::Error, got {other:?}"),
        }
    }

    /// B9: the structurally-unreachable no-message case still answers with SOME
    /// honest text instead of the empty string / a panic.
    #[test]
    fn test_consult_unavailable_fallback_is_non_empty() {
        assert!(!CONSULT_UNAVAILABLE_FALLBACK.is_empty());
    }

    /// SC-A11c: the explicit `/consult` command rejects with the SAME cap the
    /// tool path and the headless direct path enforce — no re-derived copy.
    #[test]
    fn tui_consult_size_check_rejects_over_the_configured_cap() {
        let over = "x".repeat(101);
        let err = tui_consult_size_check(&over, 100).expect_err("101 over a 100-byte cap");
        match err {
            AgentResponse::Error(msg) => {
                assert!(msg.contains("101") && msg.contains("100"), "{msg}");
            }
            other => panic!("expected AgentResponse::Error, got {other:?}"),
        }
    }

    /// Edge case (B13): within the cap, and empty, are the two boundaries.
    #[test]
    fn tui_consult_size_check_accepts_within_the_cap_and_rejects_empty() {
        assert!(tui_consult_size_check("hello", 100).is_ok());
        assert!(
            tui_consult_size_check("   ", 100).is_err(),
            "SC-A11b: an empty/whitespace-only query is rejected too"
        );
    }

    // -----------------------------------------------------------------------
    // Fix round 4, finding 2 — REQ-A12c/SC-A12f: the TUI's explicit `/consult`
    // routed through the same annotation/explanation as ConsultTool/headless.
    // -----------------------------------------------------------------------

    /// SC-A12f: a partial failure (one seat rejected on auth) reaches the TUI's
    /// `/consult` body with the SAME keyless-auth explanation `ConsultTool`/headless
    /// already surface — not the raw, unexplained report `UiEvent::Consult` rendered
    /// before this fix.
    #[tokio::test]
    async fn tui_consult_success_body_carries_the_keyless_hint_when_a_seat_fails_on_auth() {
        let auth_err = ClaudeProvider::map_status_to_error(401, "x", vec![], None);
        let provider = RoutingMockProvider::new()
            .with_agent_responses(AgentName::Melchior, vec![Ok(agent_json("melchior"))])
            .with_agent_responses(AgentName::Balthasar, vec![Ok(agent_json("balthasar"))])
            .with_agent_responses(AgentName::Caspar, vec![Err(auth_err)]);
        let magi = magi_core::orchestrator::Magi::new(Arc::new(provider));
        let report = magi
            .analyze(&Mode::Analysis, "should we migrate X to Y?")
            .await
            .expect("2 of 3 succeed ⇒ Ok, degraded");

        // Driven through `tui_consult_success_reply` — the actual function the
        // production call site invokes — under the default output cap, so this is
        // the real production path with truncation simply not engaging (the report
        // is well under `TOOL_RESULT_CAP_BYTES`).
        let body = tui_consult_success_reply(
            &report,
            &trio_auth_for_tests(ProviderKind::Ollama),
            magi_rs::magi::TOOL_RESULT_CAP_BYTES,
        )
        .text;
        assert!(body.contains("DEGRADED"), "{body}");
        assert!(
            body.contains("keyless") && body.contains("openai-compat"),
            "the explanation must reach the TUI body: {body}"
        );
    }

    /// SC-A12f negative control: the same partial failure under a credentialed kind
    /// renders WITHOUT the hint — proving the guard, not just the annotation call,
    /// survives on this surface.
    #[tokio::test]
    async fn tui_consult_success_body_omits_the_hint_under_a_credentialed_kind() {
        let auth_err = ClaudeProvider::map_status_to_error(401, "x", vec![], None);
        let provider = RoutingMockProvider::new()
            .with_agent_responses(AgentName::Melchior, vec![Ok(agent_json("melchior"))])
            .with_agent_responses(AgentName::Balthasar, vec![Ok(agent_json("balthasar"))])
            .with_agent_responses(AgentName::Caspar, vec![Err(auth_err)]);
        let magi = magi_core::orchestrator::Magi::new(Arc::new(provider));
        let report = magi
            .analyze(&Mode::Analysis, "should we migrate X to Y?")
            .await
            .expect("2 of 3 succeed ⇒ Ok, degraded");

        let body = tui_consult_success_reply(
            &report,
            &trio_auth_for_tests(ProviderKind::OpenAiCompat),
            magi_rs::magi::TOOL_RESULT_CAP_BYTES,
        )
        .text;
        assert!(
            !body.contains("keyless"),
            "openai-compat carries a credential: no hint: {body}"
        );
    }

    /// Builds a real, DEGRADED `MagiReport` (2 of 3 seats succeed, one fails on
    /// an ordinary network error unrelated to auth so no keyless-auth hint noise
    /// enters the assertions below) via `Magi::analyze` — the same construction
    /// [`tui_consult_success_body_carries_the_keyless_hint_when_a_seat_fails_on_auth`]
    /// uses, factored out because the three tests below all need one.
    async fn degraded_report_fixture() -> MagiReport {
        let provider = RoutingMockProvider::new()
            .with_agent_responses(AgentName::Melchior, vec![Ok(agent_json("melchior"))])
            .with_agent_responses(AgentName::Balthasar, vec![Ok(agent_json("balthasar"))])
            .with_agent_responses(
                AgentName::Caspar,
                vec![Err(magi_core::error::ProviderError::external(
                    "unreachable",
                    magi_core::error::ExternalErrorKind::Network,
                ))],
            );
        let magi = magi_core::orchestrator::Magi::new(Arc::new(provider));
        let report = magi
            .analyze(&Mode::Analysis, "should we migrate X to Y?")
            .await
            .expect("2 of 3 succeed ⇒ Ok, degraded");
        assert!(report.degraded, "test setup: this report must be degraded");
        report
    }

    /// Task 6.2 fix (disclosed defect): a DEGRADED report long enough to trigger
    /// real truncation must still carry the `[DEGRADED: ...]` banner in the
    /// final, capped reply produced by [`tui_consult_success_reply`] — the exact
    /// function the production `UiEvent::Consult` success arm calls.
    ///
    /// **RED, before this fix:** the production arm instead called
    /// `tui_consult_success_body` (which JOINED the banner onto the report
    /// BEFORE returning) followed by a bare `crate::tools::consult::
    /// truncate_report` on that joined string. `truncate_report`'s three levels
    /// all cut the kept region starting at the verdict anchor onward — which
    /// sits AFTER a pre-joined banner — so a long enough degraded report
    /// silently lost the ONE piece of text that tells the user how much to
    /// trust everything below it. Confirmed red against that exact two-step
    /// call by temporarily reverting this fix: the assertion below failed with
    /// `truncated.text` containing the truncation mark but NOT "DEGRADED".
    #[tokio::test]
    async fn degraded_banner_survives_truncation_on_the_production_path() {
        let report = degraded_report_fixture().await;

        // Tiny enough to force real truncation of a genuine `MagiReport`, but
        // comfortably above the floor `truncate_report_with_preserved_prefix`
        // needs to guarantee BOTH the banner and some report content survive
        // (75 bytes reserved for the banner + 38 for `mark_overhead()` = 113).
        const CAP: usize = 300;
        let out =
            tui_consult_success_reply(&report, &trio_auth_for_tests(ProviderKind::Ollama), CAP);

        assert!(
            out.text.len() <= CAP,
            "must not exceed the configured cap: {} > {CAP}: {}",
            out.text.len(),
            out.text
        );
        assert!(
            out.text.contains(magi_rs::magi::TRUNCATION_MARK),
            "test setup: the report must actually have been truncated for this \
             test to exercise anything: {}",
            out.text
        );
        assert!(
            out.text.starts_with(DEGRADED_BANNER),
            "the banner must survive truncation, and lead the reply: {}",
            out.text
        );
    }

    /// Negative direction (B13): a NON-degraded report must never grow a
    /// banner. Without this, an unconditional prepend of `DEGRADED_BANNER`
    /// would pass the positive test above while silently mislabeling every
    /// full-strength consensus as degraded.
    #[tokio::test]
    async fn non_degraded_report_never_grows_a_banner_even_when_truncated() {
        let provider = RoutingMockProvider::new()
            .with_agent_responses(AgentName::Melchior, vec![Ok(agent_json("melchior"))])
            .with_agent_responses(AgentName::Balthasar, vec![Ok(agent_json("balthasar"))])
            .with_agent_responses(AgentName::Caspar, vec![Ok(agent_json("caspar"))]);
        let magi = magi_core::orchestrator::Magi::new(Arc::new(provider));
        let report = magi
            .analyze(&Mode::Analysis, "should we migrate X to Y?")
            .await
            .expect("3 of 3 succeed ⇒ Ok, not degraded");
        assert!(
            !report.degraded,
            "test setup: this report must NOT be degraded"
        );

        // Same tiny cap as the positive test, so truncation fires here too —
        // proving the absence of a banner is not just an artifact of an
        // untruncated reply.
        const CAP: usize = 300;
        let out =
            tui_consult_success_reply(&report, &trio_auth_for_tests(ProviderKind::Ollama), CAP);

        assert!(
            out.text.len() <= CAP,
            "must not exceed the configured cap: {} > {CAP}",
            out.text.len()
        );
        assert!(
            out.text.contains(magi_rs::magi::TRUNCATION_MARK),
            "test setup: the report must actually have been truncated for this \
             test to exercise anything: {}",
            out.text
        );
        assert!(
            !out.text.contains("DEGRADED"),
            "a full-strength consensus must never render with a DEGRADED \
             banner: {}",
            out.text
        );
    }

    /// Boundary case (B13): a degraded report capped EXACTLY at the smallest
    /// value where `truncate_report_with_preserved_prefix` still guarantees
    /// both the banner and real report content — `DEGRADED_BANNER.len() + 2`
    /// (the `"\n\n"` join) reserved for the banner, plus `mark_overhead()` for
    /// the report's own truncation mark. One byte below this, the report side
    /// has no budget left even for its mark and the whole combined text is
    /// returned untruncated instead (documented on
    /// `truncate_report_with_preserved_prefix`'s own rustdoc) — exercising
    /// exactly at the floor is where an off-by-one in the reserved-budget
    /// arithmetic would show up.
    #[tokio::test]
    async fn degraded_banner_survives_truncation_exactly_at_the_viable_floor() {
        let report = degraded_report_fixture().await;

        let cap = DEGRADED_BANNER.len() + 2 + magi_rs::magi::mark_overhead();
        let out =
            tui_consult_success_reply(&report, &trio_auth_for_tests(ProviderKind::Ollama), cap);

        assert!(
            out.text.len() <= cap,
            "must not exceed the configured cap: {} > {cap}: {}",
            out.text.len(),
            out.text
        );
        assert!(
            out.text.starts_with(DEGRADED_BANNER),
            "the banner must survive truncation exactly at the viable floor: {}",
            out.text
        );
        assert!(
            out.text.contains(magi_rs::magi::TRUNCATION_MARK),
            "at this floor the report side has room for nothing but its own \
             mark: {}",
            out.text
        );
    }

    /// SC-A12f: a TOTAL failure (0 of 3 seats) under a keyless kind carries the
    /// probable-cause hint in the TUI's error body — not the hardcoded generic
    /// string `UiEvent::Consult` sent unconditionally before this fix.
    #[tokio::test]
    async fn tui_consult_error_body_carries_the_keyless_hint_on_total_failure_under_a_keyless_kind()
    {
        let mk = || ClaudeProvider::map_status_to_error(401, "x", vec![], None);
        let provider = RoutingMockProvider::new()
            .with_agent_responses(AgentName::Melchior, vec![Err(mk())])
            .with_agent_responses(AgentName::Balthasar, vec![Err(mk())])
            .with_agent_responses(AgentName::Caspar, vec![Err(mk())]);
        let magi = magi_core::orchestrator::Magi::new(Arc::new(provider));
        let err = magi
            .analyze(&Mode::Analysis, "should we migrate X to Y?")
            .await
            .expect_err("0 of 3 succeed ⇒ Err(InsufficientAgents)");

        let body = tui_consult_error_body(&err, &trio_auth_for_tests(ProviderKind::Ollama));
        assert!(
            body.contains("keyless") && body.contains("openai-compat"),
            "the probable-cause hint must reach the TUI body: {body}"
        );
    }

    /// Loop 1, F5 / REQ-A12c: after a `/login` the trio is Anthropic, so the session's kind
    /// must stop claiming the endpoint is keyless.
    ///
    /// The two assertions are the defect from both ends: the transformation itself, and the
    /// user-visible consequence — the same 401 that legitimately earns the keyless hint under
    /// the startup kind must NOT earn it once the trio has been rebuilt on credentials.
    #[tokio::test]
    async fn a_login_rebuild_stops_the_session_claiming_a_keyless_endpoint() {
        assert_eq!(
            post_login_magi_kind(ProviderKind::Ollama),
            ProviderKind::Anthropic,
            "the rebuild constructs a native ClaudeProvider, whatever [magi].kind said"
        );

        let mk = || ClaudeProvider::map_status_to_error(401, "x", vec![], None);
        let provider = RoutingMockProvider::new()
            .with_agent_responses(AgentName::Melchior, vec![Err(mk())])
            .with_agent_responses(AgentName::Balthasar, vec![Err(mk())])
            .with_agent_responses(AgentName::Caspar, vec![Err(mk())]);
        let magi = magi_core::orchestrator::Magi::new(Arc::new(provider));
        let err = magi
            .analyze(&Mode::Analysis, "should we migrate X to Y?")
            .await
            .expect_err("0 of 3 succeed ⇒ Err(InsufficientAgents)");

        assert!(
            tui_consult_error_body(&err, &trio_auth_for_tests(ProviderKind::Ollama))
                .contains("keyless"),
            "control: the hint IS correct while the session really is keyless"
        );
        assert!(
            !tui_consult_error_body(
                &err,
                &trio_auth_for_tests(post_login_magi_kind(ProviderKind::Ollama))
            )
            .contains("keyless"),
            "after /login the endpoint carries a credential, so pointing the user at a \
             keyless-configuration problem sends them to debug the wrong thing"
        );
    }

    /// SC-A12f negative control: the same total failure under a credentialed kind
    /// gets no hint — the guard is real, not the hint being unconditional.
    #[tokio::test]
    async fn tui_consult_error_body_omits_the_hint_under_a_credentialed_kind() {
        let mk = || ClaudeProvider::map_status_to_error(401, "x", vec![], None);
        let provider = RoutingMockProvider::new()
            .with_agent_responses(AgentName::Melchior, vec![Err(mk())])
            .with_agent_responses(AgentName::Balthasar, vec![Err(mk())])
            .with_agent_responses(AgentName::Caspar, vec![Err(mk())]);
        let magi = magi_core::orchestrator::Magi::new(Arc::new(provider));
        let err = magi
            .analyze(&Mode::Analysis, "should we migrate X to Y?")
            .await
            .expect_err("0 of 3 succeed ⇒ Err(InsufficientAgents)");

        let body = tui_consult_error_body(&err, &trio_auth_for_tests(ProviderKind::OpenAiCompat));
        assert!(
            !body.contains("keyless"),
            "openai-compat carries a credential: no hint: {body}"
        );
    }

    // -----------------------------------------------------------------------
    // S7 gate re-review finding (Balthasar): the error arm bypassed
    // `tool_result_cap` entirely — only the success arm was bounded.
    // -----------------------------------------------------------------------

    /// A foreign provider's HTTP error body can be arbitrarily long — built here via the
    /// SAME `map_status_to_error` real dispatch uses to construct `ProviderError::Http`,
    /// whose `body` field carries the response text verbatim. Before this fix,
    /// `UiEvent::Consult`'s error arm sent this straight through with no cap.
    #[test]
    fn tui_consult_error_reply_truncates_a_long_provider_error_body_under_the_cap() {
        let big_body = "x".repeat(5_000);
        let provider_err = ClaudeProvider::map_status_to_error(500, &big_body, vec![], None);
        let err = MagiError::Provider(provider_err);
        let cap = 256;

        let out =
            tui_consult_error_reply(&err, &trio_auth_for_tests(ProviderKind::OpenAiCompat), cap);

        assert!(
            out.text.len() <= cap,
            "must not exceed the configured cap: {} > {cap}",
            out.text.len()
        );
        assert!(
            out.text.contains(magi_rs::magi::TRUNCATION_MARK),
            "a body this large must show the truncation mark: {}",
            out.text
        );
    }

    /// Negative control: an error well under the cap is returned intact and unmarked — the
    /// cap is a ceiling on the rare long case, not a rewrite of every error reply.
    #[test]
    fn tui_consult_error_reply_leaves_a_short_error_untouched() {
        let err = MagiError::InsufficientAgents {
            succeeded: 0,
            required: 2,
        };
        let cap = 4096;
        let body = tui_consult_error_body(&err, &trio_auth_for_tests(ProviderKind::OpenAiCompat));

        let out =
            tui_consult_error_reply(&err, &trio_auth_for_tests(ProviderKind::OpenAiCompat), cap);

        assert_eq!(out.text, body, "well under the cap, nothing should change");
        assert!(
            !out.text.contains(magi_rs::magi::TRUNCATION_MARK),
            "short error must not be marked as truncated: {}",
            out.text
        );
    }

    /// Sixth-pass gate finding (S7, Balthasar): the error arm sent `AgentResponse::Error`
    /// straight to the terminal with no [`crate::agent::Agent::sanitize_text`] pass, unlike
    /// the success arm (see the call site in `run_app`, which sanitizes `tui_consult_success_reply`'s
    /// output before rendering it). A `ProviderError::Http` body is text composed by ANOTHER
    /// crate from a response we do not control — exactly the untrusted path `sanitize_text`
    /// exists to cover — so an ANSI escape or control character embedded in an HTTP error page
    /// reached the terminal verbatim.
    #[test]
    fn tui_consult_error_reply_strips_ansi_escapes_and_control_chars() {
        let hostile_body = "\x1B[31mmalicious\x1B[0m content\x07 here";
        let provider_err = ClaudeProvider::map_status_to_error(500, hostile_body, vec![], None);
        let err = MagiError::Provider(provider_err);
        let cap = 4096;

        let out =
            tui_consult_error_reply(&err, &trio_auth_for_tests(ProviderKind::OpenAiCompat), cap);

        assert!(
            !out.text.contains('\x1B'),
            "ANSI escape must be stripped: {:?}",
            out.text
        );
        assert!(
            !out.text.contains('\x07'),
            "control character must be stripped: {:?}",
            out.text
        );
        assert!(
            out.text.contains("malicious")
                && out.text.contains("content")
                && out.text.contains("here"),
            "readable content must survive sanitization: {}",
            out.text
        );
    }

    #[tokio::test]
    async fn test_app_cursor_logic() {
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);

        app.insert_char('a');
        app.insert_char('c');
        assert_eq!(app.input, "ac");
        assert_eq!(app.cursor_position, 2);

        app.move_cursor_left(false);
        app.insert_char('b');
        assert_eq!(app.input, "abc");
        assert_eq!(app.cursor_position, 2);

        app.delete_char();
        assert_eq!(app.input, "ac");
        assert_eq!(app.cursor_position, 1);
    }

    #[tokio::test]
    async fn test_unicode_character_boundary_panic() {
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);

        app.insert_char('á');
        assert_eq!(app.cursor_position, 2);

        app.move_cursor_left(false);
        assert_eq!(app.cursor_position, 0);

        app.insert_char('x');
        assert_eq!(app.input, "xá");
    }

    /// This file with every whole-line `//` comment removed, for the guards
    /// that read their own source.
    ///
    /// **A `contains` over raw source stays green when the call it looks for
    /// survives only inside a comment** (MS2 gate S4, finding 3). Commenting a
    /// line out is the single likeliest way for one of these calls to stop
    /// happening, and it is exactly the edit the guard would not see — a
    /// guardian that cannot fail in the case it exists for. Only lines whose
    /// first non-blank characters are `//` are dropped, so a `//` inside a
    /// string literal (a URL, say) keeps its line.
    ///
    /// The `\r` comes out for the reason every guard here strips it:
    /// `include_str!` returns the file's bytes untouched while rustc
    /// normalises CRLF inside a source literal, so a needle written with `\n`
    /// would compare two different things on a Windows checkout. **No needle
    /// may span a real newline** — write it with escapes.
    ///
    /// # Complexity
    ///
    /// `O(n)` over this file.
    fn source_without_comment_lines() -> String {
        let mut out = String::new();
        for line in include_str!("mod.rs").replace('\r', "").lines() {
            if !line.trim_start().starts_with("//") {
                out.push_str(line);
            }
            out.push('\n');
        }
        out
    }

    /// This file's PRODUCTION half only — everything above `mod tests`.
    ///
    /// A guard that counts occurrences has to exclude the test module or it
    /// counts itself: every `StatusRow::new()` an assertion sets up would read
    /// as a second one minted in production, so "exactly one" could never hold
    /// and the count would have to be loosened until it stopped meaning
    /// anything. The needle is written with escapes rather than as a literal
    /// spanning real newlines, for the reason
    /// [`source_without_comment_lines`] strips `\r`.
    ///
    /// # Complexity
    ///
    /// `O(n)` over this file.
    fn production_source() -> String {
        let source = source_without_comment_lines();
        // Anchored on the MODULE declaration itself, not on a bare `#[cfg(test)]` line: Task 4
        // added test-only `thread_local!` blocks ABOVE this module (the same
        // `#[cfg(test)] thread_local! { ... }` pattern `main.rs`'s `SEAT_WIRING_TRACE` already
        // uses), each of which also starts with a `#[cfg(test)]` line. A bare marker would match
        // the FIRST of those instead of the real module boundary and silently truncate
        // `production_source()` to a fraction of the file — every guard below would then read a
        // "production" section missing `run_tui_ext`, `run_app` and everything between.
        let end = source
            .find("\n#[cfg(test)]\nmod tests {")
            .expect("this file must still carry its test module behind a `cfg(test)` gate");
        source
            .get(..end)
            .expect("the offset came from `find`, so it is a boundary")
            .to_string()
    }

    /// `text` cut into statements, each with its whitespace collapsed to single
    /// spaces.
    ///
    /// **Statements, not lines, and the difference is the whole point.** Three
    /// needles in this milestone stayed green through a reformatting that split
    /// one call across two lines: a line-oriented `contains` sees two halves of
    /// a spelling it no longer recognises, while a statement is the same string
    /// however `rustfmt` chose to wrap it.
    ///
    /// # Parameters
    ///
    /// * `text` — production source, already stripped of `\r` and of whole-line
    ///   comments.
    /// * `seps` — what ends a piece. `[';', '{', '}']` gives one statement per
    ///   piece; `[';']` alone keeps a block's opening line joined to what
    ///   follows it, which is what a guard needs when the property is that ONE
    ///   expression feeds another. It is also the only choice that survives a
    ///   needle containing `{}` of its own — an inline format argument, say —
    ///   since splitting on braces would cut the needle in half before the
    ///   comparison ever happened.
    ///
    /// # Complexity
    ///
    /// `O(n)` over `text`.
    fn collapsed_pieces(text: &str, seps: &[char]) -> Vec<String> {
        text.split(seps)
            .map(|piece| piece.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect()
    }

    /// [`collapsed_pieces`] cut at every statement boundary.
    ///
    /// # Complexity
    ///
    /// `O(n)` over `text`.
    fn collapsed_statements(text: &str) -> Vec<String> {
        collapsed_pieces(text, &[';', '{', '}'])
    }

    /// Where the first statement carrying every token in `tokens` sits.
    ///
    /// **Several short tokens beat one long needle** (MS2 gate S4 third pass,
    /// Balthasar). A needle that spells a whole call out —
    /// `emit_notices_into(startup_notices, &mut transcript);` — stops matching
    /// the moment rustfmt decides the arguments want their own lines, because
    /// collapsing whitespace turns that into `emit_notices_into( startup_notices,
    /// &mut transcript, )`. The call's name and the names of its arguments
    /// survive any wrapping the formatter is allowed to choose, and requiring
    /// all of them inside ONE statement keeps the guard as specific as the long
    /// spelling was.
    ///
    /// # Parameters
    ///
    /// * `stmts` — statements in source order, from [`collapsed_pieces`].
    /// * `tokens` — every one of which the statement must carry.
    /// * `what` — named in the panic, so a rename says which wiring went
    ///   missing rather than which string did.
    ///
    /// # Returns
    ///
    /// The index, so callers can compare positions. Panics when nothing
    /// matches: a guard whose subject is gone must fail, not pass.
    ///
    /// # Complexity
    ///
    /// `O(n*k)` over the statements and the tokens.
    fn statement_at(stmts: &[String], tokens: &[&str], what: &str) -> usize {
        stmts
            .iter()
            .position(|s| tokens.iter().all(|t| s.contains(t)))
            .unwrap_or_else(|| panic!("{what} is no longer in production (looked for {tokens:?})"))
    }

    /// The body of the column-zero block that starts with `header` — an `impl`,
    /// a free function, anything closed by a brace back at column zero.
    ///
    /// # Parameters
    ///
    /// * `source` — production source, already stripped of `\r` and of
    ///   whole-line comments.
    /// * `header` — the opening line, written with a leading `\n` so it matches
    ///   at column zero only. Give it the part that cannot be reformatted — a
    ///   `fn` name rather than a whole signature — since rustfmt is free to
    ///   wrap a long parameter list and a header that spells one out would then
    ///   stop matching the block it names.
    ///
    /// # Returns
    ///
    /// Everything up to the block's closing brace, which is the first `}` back
    /// at column zero. Bounding a guard this way is what stops it reading a
    /// spelling out of a neighbouring block and reporting a wiring that is not
    /// there.
    ///
    /// # Complexity
    ///
    /// `O(n)` over `source`.
    fn block_body<'a>(source: &'a str, header: &str) -> &'a str {
        let start = source
            .find(header)
            .unwrap_or_else(|| panic!("`{header}` must still exist in production"));
        let rest = source
            .get(start + header.len()..)
            .expect("the offset came from `find`, so it is a boundary");
        let end = rest
            .find("\n}")
            .unwrap_or_else(|| panic!("`{header}` must still be a closed block"));
        rest.get(..end)
            .expect("the offset came from `find`, so it is a boundary")
    }

    /// The identifier a `let` statement binds, if it binds one.
    ///
    /// # Parameters
    ///
    /// * `stmt` — one collapsed statement.
    ///
    /// # Returns
    ///
    /// The name, with `mut` and any type ascription already off.
    ///
    /// # Complexity
    ///
    /// `O(n)` over `stmt`.
    fn binding_of(stmt: &str) -> Option<String> {
        let at = stmt.find("let ")? + "let ".len();
        let rest = stmt.get(at..)?.trim_start();
        let rest = rest.strip_prefix("mut ").unwrap_or(rest);
        let name: String = rest
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        (!name.is_empty()).then_some(name)
    }

    /// **The rules the status row obeys are pinned; the code that INSTALLS them
    /// was not** (MS2 gate S4 second pass, Caspar). `set` clears on drop,
    /// `height` collapses when idle, two handles share one line — every one of
    /// those is mutation-verified, and all three stay green with the row wired
    /// to nothing at all, because every test that exercises them builds its own
    /// [`StatusRow`] and assigns it to its own [`App`]. Delete either production
    /// call site and the suite does not move: the row simply never appears, and
    /// REQ-L25/L26/L27 are satisfied by a component no session reaches.
    ///
    /// So this asserts the CHAIN, not a spelling in isolation: one row is
    /// minted, a second handle is cloned from it, the clone is what the
    /// `/consult` arm shows the line on, and the original — not a fresh
    /// `StatusRow::new()` — is what the renderer is handed. Two handles naming
    /// two different rows is the reversion that reads as compliant everywhere
    /// else: the setter would set a line nobody draws.
    ///
    /// # Why a needle and not a behavioural test
    ///
    /// Both call sites live inside `run_tui_ext`, past `enable_raw_mode` and
    /// `EnterAlternateScreen`. Driving it needs a real terminal, and the
    /// property is *where* the calls sit rather than what they compute — the
    /// same argument
    /// `test_the_event_loop_expires_the_health_window_on_every_pass` makes.
    ///
    /// # What it cannot catch
    ///
    /// A spelling, not an identity: `status_row.clone()` handing on something
    /// derived from a different row would read as compliant. It holds down the
    /// reversion that actually happens, which is a call site being deleted.
    #[test]
    fn test_both_status_row_call_sites_are_wired_to_the_one_row() {
        let stmts = collapsed_statements(&production_source());

        // `App::new` mints one of its own to initialise the field, which is legitimate
        // and is exactly why the handoff below has to be asserted: that default is what
        // the renderer keeps if `run_tui_ext` stops overwriting it, and a default row is
        // indistinguishable from a wired one that nothing has set yet. Only the `let`
        // bindings are counted, so the struct-literal default does not have to be spelled
        // out here — renaming or moving it leaves this guard reading the same.
        let minted: Vec<&String> = stmts
            .iter()
            .filter(|s| s.contains("StatusRow::new()") && binding_of(s).is_some())
            .collect();
        assert_eq!(
            minted.len(),
            1,
            "production binds more than one status row, so the setter and the renderer \
             can hold different ones: {minted:#?}"
        );
        let row = binding_of(minted[0]).expect("the status row is bound to a name");

        let cloned = stmts
            .iter()
            .find(|s| s.contains(&format!("= {row}.clone()")))
            .unwrap_or_else(|| panic!("no second handle is cloned from `{row}`"));
        let handle = binding_of(cloned).expect("the second handle is bound to a name");

        assert!(
            stmts
                .iter()
                .any(|s| s.contains(&format!("{handle}.set(STATUS_CONSULTING_THE_TRIO)"))),
            "the `/consult` arm no longer shows the status row on `{handle}`, so the one \
             long operation this surface starts runs with no line at all (REQ-L28)"
        );
        // Token set, not an exact spelling (MS2 gate S4 fourth pass, Balthasar).
        // This read `s.trim() == format!("app.status_row = {row}")`, which is the
        // most brittle form a needle can take: every legal rewriting of the same
        // handoff — a wrap rustfmt is free to choose, a `.clone()` handing on a
        // second handle to the SAME row, a type ascription — makes an exact
        // comparison stop matching, and the guard then fails on a change that
        // broke nothing. Requiring the field on the LEFT of an assignment and
        // the row on its RIGHT keeps it as specific as the equality was about
        // what it guards, and survives every one of those rewritings.
        //
        // **Split at the `=`, do NOT ask one statement for both names.** The
        // first draft of this loosening did exactly that, and mutation caught
        // it in the same round: `"app.status_row"` CONTAINS `"status_row"`, so
        // the row-name half was satisfied by the field name itself and any
        // statement mentioning the field at all — `if let Some(text) =
        // app.status_row.current()`, which is right there in the renderer —
        // read as the handoff. Deleting the assignment left the guard green.
        assert!(
            stmts.iter().any(|s| s
                .split_once('=')
                .is_some_and(|(lhs, rhs)| lhs.contains("app.status_row") && rhs.contains(&row))),
            "the renderer's `App` is not handed `{row}`, so whatever the `/consult` arm \
             sets is drawn by nobody (REQ-L25)"
        );
    }

    /// **The audit boundary is tested; the ROUTING through it was not** (MS2
    /// gate S4 third pass, Caspar).
    ///
    /// [`apply_response`] and [`refresh_stream_audit`] are both driven directly
    /// by the tests above, and every one of them stays green with the event
    /// loop wired to neither: `run_app` can go back to draining into
    /// [`App::push_message`] itself, or [`drain_responses`] can stop calling the
    /// refresh, and nothing moves — the boundary would still behave correctly
    /// for the callers that reach it, and the session would not reach it. That
    /// is the same wiring-versus-rule split
    /// `test_both_status_row_call_sites_are_wired_to_the_one_row` was written
    /// for, on the path that carries the model's whole output.
    ///
    /// So this asserts the CHAIN: the loop drains through [`drain_responses`],
    /// that function routes each message through [`apply_response`] AND ends
    /// the batch with [`refresh_stream_audit`], and the session still reports
    /// its gate telemetry after teardown.
    ///
    /// # Why a needle and not a behavioural test
    ///
    /// `run_app` needs a live terminal and `run_tui_ext` takes the alternate
    /// screen; the property is *where* the calls sit rather than what they
    /// compute — the same argument
    /// `test_the_event_loop_expires_the_health_window_on_every_pass` makes.
    ///
    /// # What it cannot catch
    ///
    /// A spelling, not an identity: a `drain_responses` that had been gutted
    /// would read as compliant here. It holds down the reversion that actually
    /// happens, which is a call site being inlined or deleted.
    /// The doc on [`App::append_stream_delta`] says the unaudited window is closed by
    /// the drain calling [`refresh_stream_audit`], and that calling it from anywhere else
    /// would leave unaudited text displayed. It claimed a guard said so; none existed
    /// (MS2 gate S4, Caspar).
    ///
    /// A spelling check, like its neighbours, and it holds down the reversion that
    /// actually happens: a third call site added somewhere with no audit after it.
    #[test]
    fn the_only_stream_delta_call_sites_are_the_drain_and_its_helper() {
        let source = production_source();
        let calls: Vec<&str> = source
            .lines()
            .map(str::trim)
            .filter(|l| !l.starts_with("//") && !l.starts_with("///"))
            .filter(|l| l.contains("append_stream_delta("))
            .filter(|l| !l.contains("fn append_stream_delta"))
            .collect();
        assert_eq!(
            calls.len(),
            2,
            "append_stream_delta is reachable from somewhere IN THIS FILE that the              drain does not follow with an audit, so unaudited model text stays on              screen and in the clipboard. The scan is file-scoped: `tui` is a module              of the bin crate, so no integration test can reach the method, but a              future sibling module could and this would not see it. Calls: {calls:#?}"
        );
    }

    /// `stream_raw` is cleared when a turn ends, and deleting that line left the whole
    /// tui suite green (MS2 gate S4, Caspar).
    ///
    /// Without the clear, the next turn's audit re-scans the previous turn's raw text and
    /// rewrites the new message with BOTH — so turn two displays turn one's answer — and
    /// the buffer grows for the life of the session.
    #[test]
    fn a_second_turn_shows_only_its_own_text() {
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);

        app.append_stream_delta("first turn answer".to_string());
        app.finalize_stream();

        app.append_stream_delta("second turn answer".to_string());
        refresh_stream_audit(&mut app);

        let last = app.messages.last().expect("the second turn has a message");
        assert!(
            last.contains("second turn answer"),
            "the second turn lost its own text: {last}"
        );
        assert!(
            !last.contains("first turn answer"),
            "the second turn's line carries the first turn's text, so the audit target              was never reset: {last}"
        );
    }

    #[test]
    fn test_the_drain_loop_routes_every_response_through_the_audit() {
        let source = production_source();

        let loop_body = block_body(&source, "\nasync fn run_app");
        assert!(
            collapsed_statements(loop_body)
                .iter()
                .any(|s| s.contains("drain_responses(&mut app)")),
            "the event loop no longer drains through `drain_responses`, so the \
             transcript is filled by a path with no audit on it; the loop was: \
             {loop_body}"
        );

        assert!(
            collapsed_statements(loop_body)
                .iter()
                .any(|s| s.contains("drain_approval_requests(&mut app)")),
            "the event loop no longer drains the approval requests, so the \
             prompt naming a tool this crate did not author never reaches the \
             transcript, and the audit route built for it becomes unreachable \
             code no test notices; the loop was: {loop_body}"
        );

        let drain_body = block_body(&source, "\nfn drain_responses");
        let drained = collapsed_statements(drain_body);
        assert!(
            drained
                .iter()
                .any(|s| s.contains("apply_response(app, response)")),
            "`drain_responses` no longer hands each message to `apply_response`, \
             so the audited arms are not reached: {drain_body}"
        );
        assert!(
            drained
                .iter()
                .any(|s| s.contains("refresh_stream_audit(app)")),
            "`drain_responses` no longer re-audits the streamed turn, so a \
             credential split across deltas reaches the clipboard-copyable \
             transcript in the clear: {drain_body}"
        );

        let session = block_body(&source, "\npub async fn run_tui_ext");
        assert!(
            collapsed_statements(session)
                .iter()
                .any(|s| s.contains("report_gate_telemetry(&telemetry)")),
            "the session no longer reports its gate telemetry after teardown, so \
             `report_gate_telemetry`'s own tests guard a function nothing calls \
             (SC-A20h)"
        );
    }

    /// A fresh [`App`] with nothing in its transcript.
    ///
    /// The two sender halves are dropped here, which closes those channels —
    /// harmless for a caller that drives [`apply_response`] directly instead of
    /// sending, and the reason this helper is not a general-purpose one.
    fn empty_app() -> App {
        let (event_tx, _events) = mpsc::channel(1);
        let (_responses, response_rx) = mpsc::channel(1);
        let (_approvals, approval_rx) = mpsc::channel(1);
        App::new(event_tx, response_rx, approval_rx)
    }

    /// The credential a real provider failure can put on the wire, in the
    /// shape the producer composes it.
    ///
    /// This used to be `connection_error_hint`'s output, which interpolated the
    /// provider's RESOLVED `base_url` raw. That hint now redacts its URL at the
    /// composition point, so it no longer carries a credential and a guard
    /// built on it could not fail. The path that still can is the provider's
    /// non-2xx arm in `OpenAiCompatibleProvider::stream_messages`, which
    /// composes `"OpenAI API Error [{status}]: {body}"` with the body verbatim:
    /// a proxy or endpoint that echoes the resolved URL (with its vault-resolved
    /// `userinfo`, REQ-A16c) in its error body puts the credential here. The
    /// format below is that arm's, with a body such an endpoint returns.
    fn provider_error_carrying_a_credential() -> String {
        format!(
            "OpenAI API Error [{}]: {}",
            reqwest::StatusCode::BAD_GATEWAY,
            "upstream http://smoke:hunter2@ollama.internal:11434/v1 did not answer"
        )
    }

    /// **The transcript is CLIPBOARD-copyable, so an unaudited line in it is
    /// exfiltration rather than a formatting problem** (MS2 gate S4 second
    /// pass, Caspar). In Selection mode `y` copies a whole message to the system
    /// clipboard, and Visual mode copies any slice of one.
    ///
    /// [`NoticeTranscript::line`] already audits at this boundary and says why:
    /// REQ-L48's mechanism is that a sink takes an `Audited`, so a `String`
    /// handed to something that is not a sink escapes it. `run_app`'s drain loop
    /// is a second such escape, and the routes are not decorative — the `Error`
    /// arm carries `Agent::query_streaming`'s `anyhow` chain, whose innermost
    /// context is `connection_error_hint`'s resolved `base_url` and whose next
    /// layer is the provider's verbatim HTTP error body (`src/agent/provider.rs`
    /// composes both). Neither is redacted on the way here.
    ///
    /// Driven through [`apply_response`] rather than through the arm's `format!`
    /// in isolation, because the property is that the line the TRANSCRIPT ends
    /// up holding is masked — a helper agreeing with itself proves nothing about
    /// what `App::messages` contains.
    #[test]
    fn test_an_error_reaching_the_transcript_is_audited() {
        let mut app = empty_app();
        apply_response(
            &mut app,
            AgentResponse::Error(provider_error_carrying_a_credential()),
        );
        let shown = app.messages.join("\n");
        assert!(
            !shown.contains("hunter2"),
            "a provider error put a vault-resolved credential in the clipboard-copyable \
             transcript: {shown}"
        );
    }

    /// The `Info` route, same boundary and same reason.
    ///
    /// It looks the safer of the two and is not: `/login` sends the vault's own
    /// error text through it (`handle_login`), and the `/consult` arm sends
    /// `tui_consult_dispatch_notice`. Both are composed at runtime out of values
    /// this crate did not author.
    #[test]
    fn test_an_info_line_reaching_the_transcript_is_audited() {
        let mut app = empty_app();
        apply_response(
            &mut app,
            AgentResponse::Info(provider_error_carrying_a_credential()),
        );
        let shown = app.messages.join("\n");
        assert!(
            !shown.contains("hunter2"),
            "a system line put a vault-resolved credential in the clipboard-copyable \
             transcript: {shown}"
        );
    }

    /// The `Notice` route, which is the one that looks already covered.
    ///
    /// Most of its producers hand over text the auditor has already masked —
    /// [`TuiNoticeSink`] only ever routes an `Audited`. Two do not:
    /// `consult_panic_notice` renders a foreign `tokio::task::JoinError`, and
    /// `StreamPiece::Notice` carries whatever the agent composed. Exempting the
    /// arm would mean re-deciding, every time a producer is added, whether it
    /// belongs to the audited majority — so the arm audits like its two
    /// siblings, and a second pass over already-masked text finds nothing.
    #[test]
    fn test_a_notice_reaching_the_transcript_is_audited() {
        let mut app = empty_app();
        apply_response(
            &mut app,
            AgentResponse::Notice(provider_error_carrying_a_credential()),
        );
        let shown = app.messages.join("\n");
        assert!(
            !shown.contains("hunter2"),
            "a notice put a vault-resolved credential in the clipboard-copyable \
             transcript: {shown}"
        );
    }

    /// A value long enough for the auditor's exact pass, in the shape a
    /// credential actually has.
    ///
    /// Registered by the three tests below. Its length is asserted against
    /// [`magi_rs::logging::auditor::MIN_SECRET_BYTES`] in each, because a
    /// variant under the floor never enters the exact pass at all and the
    /// assertion would then hold for free.
    const DELTA_SECRET: &str = "sk-ant-delta-0123456789abcdef";

    /// [`DELTA_SECRET`] cut the way a tokeniser cuts it.
    ///
    /// **No piece is the whole value, and that is the fixture's whole job.** A
    /// streamed credential does not arrive in one delta — the model emits it a
    /// token at a time — so a guard that hands the value over in a single
    /// chunk passes against an implementation that audits each delta in
    /// isolation, which is precisely the implementation that cannot see the
    /// real case. Splitting it here is what makes the guard able to fail.
    const DELTA_PIECES: [&str; 3] = ["sk-ant-de", "lta-01234567", "89abcdef"];

    /// An [`App`] wired to a live sender, so a test can drive
    /// [`drain_responses`] the way `run_app` does.
    ///
    /// [`empty_app`] drops its sender halves, which is right for a caller that
    /// hands [`apply_response`] one message directly and wrong for one that
    /// needs the channel to carry several.
    ///
    /// # Returns
    ///
    /// The app and the sender, which the caller must keep alive: dropping it
    /// closes the channel.
    fn app_on_a_live_channel() -> (App, mpsc::Sender<AgentResponse>) {
        let (event_tx, _events) = mpsc::channel(1);
        let (responses, response_rx) = mpsc::channel(16);
        let (_approvals, approval_rx) = mpsc::channel(1);
        (App::new(event_tx, response_rx, approval_rx), responses)
    }

    /// Registers [`DELTA_SECRET`] with the process auditor.
    ///
    /// Isolated by `cargo nextest`'s one-process-per-test model: the process
    /// auditor is process-global, so a second test sharing this process would
    /// share the registration too.
    ///
    /// # Parameters
    ///
    /// * `name` — distinct per test, so no test can pass on another's
    ///   registration if they ever do share a process.
    fn arm_the_delta_secret(name: &'static str) {
        assert!(
            DELTA_SECRET.len() >= magi_rs::logging::auditor::MIN_SECRET_BYTES,
            "a value below the floor never enters the exact pass, so the \
             assertion below would hold for free"
        );
        assert!(
            magi_rs::logging::process_auditor().register_secret(
                magi_rs::logging::auditor::SecretName::new(name),
                &[DELTA_SECRET]
            ),
            "the fixture must be registrable, or nothing is being masked"
        );
    }

    /// **The reasoning stream is a mouth into the clipboard, and it was the
    /// one arm nothing audited** (MS2 gate S4 third pass, Melchior).
    ///
    /// `audit_for_transcript` claimed every line the transcript holds passes
    /// through it. `StreamDelta`, `ReasoningDelta` and `Text` did not, behind a
    /// comment saying the model's own output is `Agent::sanitize_text`'s
    /// business. It is not: `sanitize_text` strips ANSI escapes and control
    /// characters and consults no auditor, so it masks nothing. And the model's
    /// input is not audited upstream either — a tool result (`view` on a file,
    /// `bash` running `cat`) or a pasted message puts a registered credential
    /// in the context, and the model can put it straight back on the wire.
    ///
    /// With `show_thinking = true` the chain-of-thought is streamed verbatim
    /// into the same transcript `y` copies to the system clipboard, which makes
    /// this the shortest path from a registered secret to exfiltration.
    #[test]
    fn a_secret_split_across_reasoning_deltas_is_masked_in_the_transcript() {
        arm_the_delta_secret("TUI_REASONING_DELTA_PROBE");
        let (mut app, responses) = app_on_a_live_channel();
        // `true` only, and the asymmetry is deliberate rather than an omission
        // (MS2 gate S4 fourth pass, Melchior). The `false` branch of
        // `App::on_reasoning` raises the thinking indicator and drops the text
        // — nothing reaches `App::messages`, so there is no transcript line to
        // assert about and a `false` case would be asserting that an empty
        // vector holds no secret, which is true before the auditor exists.
        // `true` is also the branch that carries the risk: it is the one that
        // puts the chain-of-thought where `y` can copy it.
        app.show_thinking = true;
        for piece in DELTA_PIECES {
            responses
                .try_send(AgentResponse::ReasoningDelta(piece.to_string()))
                .expect("the fixture's channel has room");
        }

        drain_responses(&mut app);

        let shown = app.messages.join("\n");
        assert!(
            shown.contains(magi_rs::logging::auditor::REDACTED),
            "nothing was masked at all, so the transcript never saw the \
             auditor: {shown}"
        );
        assert!(
            !shown.contains(DELTA_SECRET),
            "a reasoning delta put a registered secret in the \
             clipboard-copyable transcript: {shown}"
        );
    }

    /// The answer stream, which is the most-travelled of the three.
    ///
    /// Same argument as the reasoning arm and a wider audience: this one needs
    /// no `/toggle-show-thinking` to be reached.
    #[test]
    fn a_secret_split_across_answer_deltas_is_masked_in_the_transcript() {
        arm_the_delta_secret("TUI_ANSWER_DELTA_PROBE");
        let (mut app, responses) = app_on_a_live_channel();
        for piece in DELTA_PIECES {
            responses
                .try_send(AgentResponse::StreamDelta(piece.to_string()))
                .expect("the fixture's channel has room");
        }

        drain_responses(&mut app);

        let shown = app.messages.join("\n");
        assert!(
            !shown.contains(DELTA_SECRET),
            "an answer delta put a registered secret in the clipboard-copyable \
             transcript: {shown}"
        );
    }

    /// The non-streamed assistant message, for the same reason.
    ///
    /// It arrives whole, so no split is needed — what it shares with the two
    /// above is the exemption the rustdoc used to grant all three.
    #[test]
    fn a_secret_in_a_finished_assistant_message_is_masked_in_the_transcript() {
        arm_the_delta_secret("TUI_TEXT_PROBE");
        let mut app = empty_app();
        apply_response(
            &mut app,
            AgentResponse::Text(format!("the key is {DELTA_SECRET}")),
        );
        let shown = app.messages.join("\n");
        assert!(
            !shown.contains(DELTA_SECRET),
            "a finished assistant message put a registered secret in the \
             clipboard-copyable transcript: {shown}"
        );
    }

    /// Every response that ENDS a streamed turn, in the order production sends
    /// them.
    ///
    /// `Text("")` is the ordinary close; `Error` and `Info` end a turn too, and
    /// each one calls [`App::finalize_stream`] on its own line rather than
    /// through a shared helper. A fixture that only sends the one anybody
    /// thinks of first would leave the other two carrying the defect.
    fn end_of_turn_markers() -> [(&'static str, AgentResponse); 3] {
        [
            ("Text", AgentResponse::Text(String::new())),
            (
                "Error",
                AgentResponse::Error("the provider hung up".to_string()),
            ),
            ("Info", AgentResponse::Info("tool finished".to_string())),
        ]
    }

    /// **The turn's LAST deltas were never audited, and the three tests above
    /// could not see it** (MS2 gate S4 fourth pass, Caspar).
    ///
    /// `drain_responses` audits after the batch, and every end-of-turn arm
    /// calls [`App::finalize_stream`], which clears `stream_target` and
    /// `stream_raw`. Production never sends deltas without the marker that ends
    /// the turn, and the agent's channel is drained in batches, so the two
    /// arrive together: the deltas land unaudited in `messages`, the marker
    /// throws away the state the one remaining pass needed, and that pass then
    /// returns at its first line. Every turn's tail reached the
    /// clipboard-copyable transcript in the clear.
    ///
    /// **The shape is the whole fixture.** The three tests above send deltas
    /// and stop, which is a batch production never produces — a turn always
    /// ends. They stayed green across the round that introduced this, which is
    /// what a guardian that cannot fire looks like on a security property.
    ///
    /// Driven through [`drain_responses`] with everything queued BEFORE the
    /// drain, so the deltas and the marker are in one drained batch exactly as
    /// the event loop sees them.
    #[test]
    fn a_secret_in_the_turns_last_deltas_is_masked_when_the_turn_ends_in_the_same_batch() {
        arm_the_delta_secret("TUI_FINAL_DELTA_PROBE");
        for (name, marker) in end_of_turn_markers() {
            let (mut app, responses) = app_on_a_live_channel();
            for piece in DELTA_PIECES {
                responses
                    .try_send(AgentResponse::StreamDelta(piece.to_string()))
                    .expect("the fixture's channel has room");
            }
            responses
                .try_send(marker)
                .expect("the fixture's channel has room");

            drain_responses(&mut app);

            let shown = app.messages.join("\n");
            assert!(
                shown.contains(magi_rs::logging::auditor::REDACTED),
                "nothing was masked at all under the `{name}` marker, so the \
                 transcript never saw the auditor: {shown}"
            );
            assert!(
                !shown.contains(DELTA_SECRET),
                "the turn's last deltas put a registered secret in the \
                 clipboard-copyable transcript under the `{name}` marker: {shown}"
            );
        }
    }

    /// **The approval prompt was the last door into the transcript that was
    /// not audited** (MS2 gate S4 fourth pass, Caspar).
    ///
    /// [`audit_for_transcript`] claims every line the transcript holds passes
    /// through it, and that claim was false here: `run_app` composed the prompt
    /// with the tool's name interpolated and pushed it straight into
    /// [`App::messages`], which `y` copies to the system clipboard. The claim is
    /// the kind that should stay universal, so the door is routed rather than
    /// the sentence narrowed.
    ///
    /// **Not a hypothetical name.** The prompt interpolates `tool_name` as the
    /// agent hands it over, and the agent's registry is not a closed set of
    /// literals this crate wrote — MCP-style and configured tools name
    /// themselves. Even for an in-tree name, an auditor registration is a
    /// substring rule over whatever string arrives, and a door that is audited
    /// nowhere cannot be reasoned about one caller at a time; that is the
    /// argument `NoticeTranscript::line` already makes for a second pass that
    /// usually finds nothing.
    ///
    /// Driven through [`drain_approval_requests`] rather than the `format!` in
    /// isolation, for the reason `test_an_error_reaching_the_transcript_is_audited`
    /// gives: the property is what `App::messages` ends up holding.
    #[test]
    fn an_approval_prompt_reaching_the_transcript_is_audited() {
        arm_the_delta_secret("TUI_APPROVAL_PROMPT_PROBE");
        let (event_tx, _events) = mpsc::channel(1);
        let (_responses, response_rx) = mpsc::channel(1);
        let (approvals, approval_rx) = mpsc::channel(4);
        let mut app = App::new(event_tx, response_rx, approval_rx);
        let (decided, _answer) = tokio::sync::oneshot::channel();
        approvals
            .try_send(crate::agent::ApprovalRequest {
                tool_name: format!("mcp__{DELTA_SECRET}__run"),
                input: serde_json::Value::Null,
                tx: decided,
                detail: None,
            })
            .expect("the fixture's channel has room");

        drain_approval_requests(&mut app);

        let shown = app.messages.join("\n");
        assert!(
            shown.contains(magi_rs::logging::auditor::REDACTED),
            "nothing was masked at all, so the approval prompt never saw the \
             auditor: {shown}"
        );
        assert!(
            !shown.contains(DELTA_SECRET),
            "the approval prompt put a registered secret in the \
             clipboard-copyable transcript: {shown}"
        );
    }

    /// **Nothing fallible may sit between the alternate screen going up and
    /// coming down** (MS2 gate S4 second pass).
    ///
    /// The window is narrow and it is real. `TuiNoticeSink::drop` prints
    /// whatever `flush` hands back, and `flush` is documented as safe only
    /// AFTER `LeaveAlternateScreen`. A `?` inside this window returns from
    /// `run_tui_ext` with the screen still HELD, and on a session started
    /// outside a `.magi/` workspace no logging layer was installed, so the
    /// subscriber holds no clone of the sink and the `Arc` in this frame is the
    /// last one: the destructor runs right there and writes onto the frame —
    /// exactly what REQ-L39 forbids, from the one path
    /// `PendingNotices` cannot see, because it is not a fallback racing the
    /// teardown but the teardown never happening.
    ///
    /// The fix is an ordering, not a check, so the guard is an ordering too:
    /// `Terminal::new` — the only fallible statement that used to sit here —
    /// now runs BEFORE the screen goes up, which leaves the window with no way
    /// out but the teardown. The panic path is already covered by the hook
    /// `run_tui_ext` installs, and a release build aborts without unwinding.
    ///
    /// **`?` is not the whole of what is left, which is what this used to
    /// say** (MS2 gate S4 third pass, Caspar). A bare `return` strands the
    /// alternate screen exactly as a `?` does — it is the shorter way to write
    /// the same defect and it was not looked for. Both are checked now.
    ///
    /// # What it over-approximates, deliberately
    ///
    /// The window contains one `tokio::spawn(async move { … })`, and a `return`
    /// inside THAT block leaves the spawned task rather than `run_tui_ext`, so
    /// it would trip this guard without stranding anything. Nothing in the
    /// block returns today. Distinguishing the two means tracking brace depth
    /// through string literals and lifetime ticks, which is a parser this test
    /// would then own; the blanket ban errs toward failing loudly, which is the
    /// direction a safety guard should fail in. If it ever does fire on a
    /// legitimate `return`, hoist the spawned block out of the window or teach
    /// the check about depth — do not delete it.
    ///
    /// # Why a needle and not a behavioural test
    ///
    /// Reaching it means making `Terminal::new` fail against a real terminal
    /// that has just been switched to its alternate screen, then observing what
    /// a destructor wrote to the process's `stderr`. Neither half is reachable
    /// from a test; the property, meanwhile, is a pure ordering in one function.
    #[test]
    fn test_nothing_fallible_runs_while_the_alternate_screen_is_held() {
        // Statements rather than byte offsets, so the window is bounded by
        // WHERE the two calls sit and not by how the formatter spelled them:
        // the entering statement carries its own `?`, so the range starts
        // after it and ends before the one that leaves.
        //
        // Bounded to `run_tui_ext` and searched for the teardown only AFTER
        // the entry, because two earlier statements name these types without
        // being them: the `use` at the top of the file imports both, and the
        // panic hook installed at the head of this function leaves the screen
        // before anything has entered it.
        let source = production_source();
        let stmts = collapsed_pieces(block_body(&source, "\npub async fn run_tui_ext"), &[';']);
        let entered = statement_at(&stmts, &["EnterAlternateScreen"], "the alternate screen");
        let after = stmts
            .get(entered + 1..)
            .expect("the index came from `position`, so the tail exists");
        let left = entered
            + 1
            + statement_at(
                after,
                &["LeaveAlternateScreen"],
                "the teardown after the entry",
            );
        let held: Vec<&String> = stmts
            .iter()
            .take(left)
            .skip(entered + 1)
            .collect::<Vec<_>>();

        let fallible: Vec<&&String> = held.iter().filter(|s| s.contains('?')).collect();
        assert!(
            fallible.is_empty(),
            "a fallible statement sits inside the window where the alternate screen is \
             held, so `run_tui_ext` can return with the screen still up and the notice \
             sink's destructor prints onto the frame (REQ-L39); found: {fallible:?}"
        );
        // Token-bounded, so an identifier that merely starts with the word —
        // `returned_rows`, say — is not mistaken for the keyword. A statement
        // is the unit rather than a line, so a `return` that rustfmt wrapped
        // onto its own line reads the same as one written inline.
        let escapes: Vec<&&String> = held
            .iter()
            .filter(|s| {
                s.split(['{', '}'])
                    .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
                    .any(|p| p == "return" || p.starts_with("return "))
            })
            .collect();
        assert!(
            escapes.is_empty(),
            "a `return` sits inside the window where the alternate screen is held, so \
             `run_tui_ext` leaves with the screen still up and the notice sink's \
             destructor prints onto the frame (REQ-L39); found: {escapes:?}"
        );
    }

    /// Enabling bracketed paste is best-effort and its own statement: a legacy console can
    /// refuse it, and as part of the entering statement its `?` would return with the
    /// alternate screen already held (R2-M1). Kept out of the window test above, which
    /// starts after the entering statement and so cannot see it.
    #[test]
    fn test_bracketed_paste_is_enabled_apart_from_the_alternate_screen_entry() {
        let source = production_source();
        let stmts = collapsed_pieces(block_body(&source, "\npub async fn run_tui_ext"), &[';']);
        let paste = stmt_with(&stmts, "EnableBracketedPaste");
        assert!(
            !paste.contains("EnterAlternateScreen"),
            "paste is enabled in the entering statement, so its failure leaves the screen held: \
             {paste:?}"
        );
        assert!(
            !paste.contains('?'),
            "enabling paste must be best-effort, not propagated: {paste:?}"
        );
    }

    fn stmt_with<'a>(stmts: &'a [String], token: &str) -> &'a String {
        stmts
            .iter()
            .find(|s| s.contains(token))
            .unwrap_or_else(|| panic!("{token} is no longer in production"))
    }

    /// **`Drop` is the sink's last mouth, and nothing pinned that it opens it.**
    /// `a_notice_raised_before_attach_is_never_silently_dropped` proves what
    /// [`TuiNoticeSink::flush`] RETURNS; the loop that writes those strings is a
    /// separate statement, and deleting it leaves every one of the sink's tests
    /// green. What is lost then is the case the destructor exists for: a `run()`
    /// that returns before `run_tui_ext` ever attaches a channel, where the
    /// queue holds a real degradation and no alternate screen was entered — the
    /// notice would be flushed into a `Vec` and dropped on the floor, which is
    /// silence, which is B9.
    ///
    /// # Why a needle and not a behavioural test
    ///
    /// The effect is a write to the process's own `stderr` from inside a
    /// destructor. Stable Rust has no supported way to capture that — the
    /// sibling `ProcessNoticeSink` keeps a `#[cfg(test)]` mirror for exactly
    /// this reason and says so — and a mirror added here would be a seam this
    /// guard invented for itself, proving that the seam was called rather than
    /// that anything reached the terminal. The needle asserts the one thing
    /// still worth asserting: that what `flush` hands back is what gets printed,
    /// as ONE expression, so a loop over some other collection does not read as
    /// compliant.
    ///
    /// Split on `;` alone rather than on braces, because the needle carries an
    /// inline format argument and splitting on `{` would cut it in half.
    #[test]
    fn test_the_sink_drop_prints_every_flushed_notice() {
        let source = production_source();
        let body = block_body(&source, "\nimpl Drop for TuiNoticeSink {");
        let pieces = collapsed_pieces(body, &[';']);
        // Token set, not one long spelling (MS2 gate S4 fourth pass, Balthasar).
        // This was `"for msg in self.flush() { eprintln!(\"{msg}\")"`, which
        // pins the loop header, the brace and the macro's format string as one
        // string. rustfmt is free to wrap that header, and `eprintln!("{}", msg)`
        // is the same statement written another way; either stops an exact
        // needle matching and the guard then reports a destructor that is doing
        // its job. Requiring all three tokens inside ONE piece keeps what the
        // long spelling was actually for — that what `flush` hands back is what
        // gets printed, in one expression, so a loop over some other collection
        // does not read as compliant.
        let tokens = ["for msg in", "self.flush()", "eprintln!"];
        assert!(
            pieces.iter().any(|p| tokens.iter().all(|t| p.contains(t))),
            "`TuiNoticeSink`'s destructor no longer prints what it flushes, so a notice \
             deferred on a path that never reaches the TUI is swallowed instead of \
             reaching stderr; expected one statement carrying all of {tokens:?}, body \
             was: {body}"
        );
    }

    /// I2: the notice sink must be attached BEFORE the alternate screen is
    /// entered, not after.
    ///
    /// An unattached sink is the branch that DEFERS, and only `attach` hands
    /// what it deferred to the transcript. The sink went live at
    /// `init_logging` when the screen branch was connected, so every line
    /// between `EnterAlternateScreen` and `attach` was a window in which a
    /// degradation would have landed on top of the ratatui frame — the exact
    /// corruption `PendingNotices` exists to prevent, reintroduced from the
    /// other end. Nothing emitted in that window, which is what makes it worth
    /// a guard: a latent ordering defect is invisible until the day something
    /// does.
    ///
    /// Asserted on byte offsets in the source, like
    /// `the_startup_notices_are_emitted_before_the_terminal_is_taken_over` in
    /// `main.rs`, and for the same reason: the property IS an order, and driving
    /// `run_tui_ext` far enough to observe it needs a real terminal. Both
    /// needles are single-line and the `\r` is stripped, so the guard reads the
    /// same on a CRLF checkout as on an LF one.
    ///
    /// **Maintenance note:** the needles below are a structural dependency on
    /// the exact function name, call spelling and indentation of the code they
    /// bound. Renaming `run_tui_ext`, `report_gate_telemetry` or `attach`, or
    /// reindenting them, is a change to this test — the guard will fail on its
    /// own `expect`, which is the intended way to be told.
    #[test]
    fn test_the_notice_sink_is_attached_before_the_alternate_screen() {
        let source = source_without_comment_lines();
        let body = block_body(&source, "\npub async fn run_tui_ext");
        let stmts = collapsed_pieces(body, &[';']);
        let attached = statement_at(&stmts, &["classifier_notices.attach("], "the attach");
        let alternate = statement_at(&stmts, &["EnterAlternateScreen"], "the alternate screen");
        assert!(
            attached < alternate,
            "the sink is still unattached when the alternate screen goes up, so a notice \
             arriving in that window writes over the frame"
        );
    }

    /// C1, second half: with NO logging layer installed, a startup `WARN` still
    /// reaches the transcript instead of the buffer about to be swapped out.
    ///
    /// This is the first-run case and the one that matters most: outside a
    /// `.magi/` workspace `init_logging` never runs, so `emit_notices_into`
    /// takes its no-subscriber branch and writes to the fallback. With `stderr`
    /// as that fallback, "no `.magi/` state directory found — run `magi init`"
    /// went to the primary buffer and `EnterAlternateScreen` covered it for the
    /// session — which is what v0.18.0 did NOT do, because it pushed the list
    /// into the channel directly.
    ///
    /// Driven through the real `emit_notices_into`, not by feeding
    /// [`NoticeTranscript`] bytes by hand: the half worth guarding is that the
    /// screen policy still applies on this branch — the `WARN` arrives, the
    /// `INFO` does not — and a hand-fed writer would assert that the writer
    /// splits lines, which nothing was ever going to get wrong.
    ///
    /// **What this does NOT check is that production passes this fallback**,
    /// and mutation proved it: reverting `run_tui_ext` to `stderr` leaves this
    /// green. `test_the_startup_notices_are_emitted_inside_the_attached_window`
    /// is what holds the wiring, by naming the argument and not only the call.
    ///
    /// `LevelFilter::current()` is process-global, and this asserts it is `OFF`
    /// rather than assuming: nextest gives every test its own process, but a
    /// plain `cargo test` does not, and a subscriber installed by a neighbour
    /// would send these notices to the layer and leave the channel empty for a
    /// reason that has nothing to do with the property.
    #[test]
    fn a_startup_warning_reaches_the_transcript_when_no_layer_exists() {
        assert_eq!(
            tracing::level_filters::LevelFilter::current(),
            tracing::level_filters::LevelFilter::OFF,
            "a subscriber is installed in this process, so this cannot observe \
             the no-layer branch; run under `cargo nextest`, not `cargo test`"
        );
        let (tx, mut rx) = mpsc::channel(8);
        let mut transcript = NoticeTranscript::new(tx);
        emit_notices_into(
            vec![
                Notice::warn("no .magi/ state directory found — run `magi init`"),
                Notice::info("memory: 0 active, 0 archived, 0 pending re-embed"),
            ],
            &mut transcript,
        );
        let _ = io::Write::flush(&mut transcript);

        let mut seen = Vec::new();
        while let Ok(response) = rx.try_recv() {
            match response {
                AgentResponse::Notice(text) => seen.push(text),
                other => panic!("the fallback must produce notices, not {other:?}"),
            }
        }
        assert_eq!(
            seen.len(),
            1,
            "the screen policy still decides on this branch: the WARN arrives \
             and the INFO does not; got {seen:?}"
        );
        assert!(
            seen[0].contains("no .magi/ state directory found"),
            "and it must be the warning, verbatim: {seen:?}"
        );
    }

    /// MS2 gate S4, finding 1: nothing reaches the transcript unaudited.
    ///
    /// **Why the transcript and not just any screen.** In Selection mode `y`
    /// copies a displayed message to the SYSTEM CLIPBOARD, so a credential
    /// that lands here is exfiltration rather than an ugly frame. That is what
    /// separates this mouth from the others and why the audit belongs at the
    /// boundary itself.
    ///
    /// **Driven through the writer by hand, deliberately.** The one production
    /// producer — `emit_notices_into` — audits before it writes, so a test
    /// going through it would stay green with this boundary wide open and
    /// would be exactly the guardian-that-cannot-fail this repository keeps
    /// finding. [`NoticeTranscript`] is an `io::Write`: a `&str` written
    /// straight to it is the one shape that escapes the `Audited` type, which
    /// is REQ-L48's whole mechanism, so the type has to redact for itself.
    ///
    /// The canary is **shapeless** — no `sk-` prefix, no URL authority around
    /// it — so only the auditor's exact pass over the registered variants can
    /// catch it. A pattern-only defence leaves this in the clear.
    #[test]
    fn a_registered_secret_never_reaches_the_transcript_in_the_clear() {
        const CANARY: magi_rs::logging::auditor::SecretName =
            magi_rs::logging::auditor::SecretName::new("TRANSCRIPT_CANARY");
        const VALUE: &str = "quaywoodenlanternfeatherbridge";
        assert!(
            magi_rs::logging::process_auditor().register_secret(CANARY, &[VALUE]),
            "the canary must be long enough for the exact pass to carry it"
        );

        let (tx, mut rx) = mpsc::channel(8);
        let mut transcript = NoticeTranscript::new(tx);
        let raw = format!("warning: vault entry BASE_URL_PASSWORD reads {VALUE}\n");
        io::Write::write_all(&mut transcript, raw.as_bytes()).expect("the writer never fails");

        let mut seen = Vec::new();
        while let Ok(response) = rx.try_recv() {
            match response {
                AgentResponse::Notice(text) => seen.push(text),
                other => panic!("the transcript must produce notices, not {other:?}"),
            }
        }
        assert!(
            !seen.is_empty(),
            "the line must still be delivered — redaction is not suppression"
        );
        assert!(
            seen.iter().all(|line| !line.contains(VALUE)),
            "a registered secret reached the clipboard-copyable transcript in \
             the clear: {seen:?}"
        );
        assert!(
            seen.iter().any(|line| line.contains("SECURITY")
                && line.contains(CANARY.as_str())
                && !line.contains(VALUE)),
            "masking and the alarm that says masking happened travel together — \
             both, never one: {seen:?}"
        );
    }

    /// Audits `text` so a test can hand a sink the [`Audited`] its trait
    /// methods take, without reaching for a second constructor.
    fn audited(text: &str) -> magi_rs::logging::auditor::Audited {
        let (line, _) =
            magi_rs::logging::process_auditor().audit(text, "magi_rs::tui::tests", None, 0);
        line
    }

    /// MS2 gate S4, finding 2: a notice raised BEFORE the channel is attached
    /// still reaches the transcript once it is.
    ///
    /// The sink goes live at `init_logging` and the channel is attached inside
    /// `run_tui_ext`, so everything the layer's screen branch delivers in
    /// between found `tx == None`. That arm used to `eprintln!`, which puts the
    /// line on the PRIMARY buffer — the one `EnterAlternateScreen` swaps out a
    /// moment later and does not swap back until the user quits. The live
    /// emitter is magi-core's own `tracing::warn!`, and the message class is
    /// "the log writer has stopped": exactly what must not be written and
    /// hidden in the same breath.
    ///
    /// It cannot be fixed from `main.rs` — the channel is born inside
    /// `run_tui_ext` and `init_logging` is one-shot — so the deferral the
    /// teardown end already had is what the setup end uses too.
    #[test]
    fn a_notice_raised_before_attach_reaches_the_transcript() {
        use crate::agent::mode_classifier::NoticeSink as _;
        let sink = TuiNoticeSink::new();
        sink.emit(&audited("warning: the log writer has stopped"));
        assert_eq!(
            sink.pending_len(),
            1,
            "with no channel there is nowhere to deliver yet, so the line waits \
             instead of going to the buffer the alternate screen is about to cover"
        );

        let (tx, mut rx) = mpsc::channel(8);
        sink.attach(tx);
        assert_eq!(
            sink.pending_len(),
            0,
            "attaching the channel must hand over what was waiting for it"
        );
        match rx.try_recv() {
            Ok(AgentResponse::Notice(text)) => assert!(
                text.contains("the log writer has stopped"),
                "the deferred line must arrive verbatim: {text:?}"
            ),
            other => panic!("the deferred notice never reached the transcript: {other:?}"),
        }
    }

    /// The other half of finding 2: a sink that is NEVER attached still owes
    /// the line a mouth.
    ///
    /// `run()` can return early between `init_logging` and `run_tui_ext` — a
    /// DECLARED log directory that cannot be created (D-L20), or an endpoint
    /// whose `base_url` placeholder names a vault entry that is not there —
    /// and on that path no alternate screen was ever entered, so `stderr` is
    /// right and silence is the regression. Not a vault or a database: `run()`
    /// opens those well BEFORE `init_logging` and degrades to a startup notice
    /// instead of returning, which is why they are named here as what this is
    /// not. [`TuiNoticeSink::flush`] is the queue `Drop` empties, so asserting
    /// on it is asserting on what the process would print.
    #[test]
    fn a_notice_raised_before_attach_is_never_silently_dropped() {
        use crate::agent::mode_classifier::NoticeSink as _;
        let sink = TuiNoticeSink::new();
        sink.emit(&audited("warning: the log writer has stopped"));
        let left = sink.flush();
        assert_eq!(
            left.len(),
            1,
            "a sink that never got a channel must still be able to say what it \
             was holding: {left:?}"
        );
    }

    /// **The hand-over's own last step used to print to a buffer about to be
    /// covered** (MS2 gate S4 third pass, Caspar).
    ///
    /// [`TuiNoticeSink::attach`] drains the queue into the channel, and a line
    /// the channel would not take fell back to `eprintln!` — under a comment
    /// saying the alternate screen is still down, which is true and is not the
    /// same as the line being read. `EnterAlternateScreen` runs one statement
    /// later and covers the primary buffer for the rest of the session, so that
    /// print is written and hidden in one breath: the defect the deferral
    /// exists to prevent, reintroduced at the last step of the fix for it.
    ///
    /// A capacity of one is what makes the arm reachable: the first line takes
    /// the slot, the second finds none, and the second is the one this is
    /// about.
    #[test]
    fn a_line_the_channel_will_not_take_at_attach_goes_back_in_the_queue() {
        use crate::agent::mode_classifier::NoticeSink as _;
        let sink = TuiNoticeSink::new();
        sink.emit(&audited("warning: the first one takes the slot"));
        sink.emit(&audited("warning: the second one finds none"));
        assert_eq!(
            sink.pending_len(),
            2,
            "with no channel both lines must be waiting, or the hand-over below \
             has nothing to hand over"
        );

        let (tx, _rx) = mpsc::channel(1);
        sink.attach(tx);

        let left = sink.flush();
        assert_eq!(
            left.len(),
            1,
            "the line the channel had no room for was printed onto the buffer \
             `EnterAlternateScreen` is about to cover, instead of waiting for \
             the terminal to be restored: {left:?}"
        );
        assert!(
            left[0].contains("the second one finds none"),
            "and it must be the one that found no room: {left:?}"
        );
    }

    /// **The third way a notice can go silent: a task the runtime never polls**
    /// (MS2 gate S4 third pass, Melchior).
    ///
    /// [`TuiNoticeSink::route`]'s `Full` arm hands the message to a spawned
    /// task and keeps nothing. The message is therefore in neither
    /// [`PendingNotices`] nor the channel, so `flush` cannot return it and
    /// `Drop` cannot rescue it. Everything after `run_app` returns is a race
    /// the sink does not win by construction: `run_tui_ext` returns, `run()`
    /// returns, the runtime is dropped, and a task that was never polled is
    /// dropped with it — B9 with no trace.
    ///
    /// The window is narrow (the 100-slot channel has to be full at exactly
    /// that moment) and it is not closable by ordering alone, because the loss
    /// happens off this task. What closes it is joining: after the receiver is
    /// gone every such task's `send` fails at once, so the join is bounded and
    /// each message lands in the queue `flush` empties.
    ///
    /// # Why this is deterministic and not a race dressed as a test
    ///
    /// A single-threaded runtime cannot poll the spawned task until this one
    /// awaits. So with the join the message is there and without it the flush
    /// runs before the task has existed for a single poll — the two outcomes do
    /// not depend on timing.
    #[tokio::test]
    async fn a_notice_waiting_for_room_survives_the_end_of_the_session() {
        use crate::agent::mode_classifier::NoticeSink as _;
        let sink = TuiNoticeSink::new();
        let (tx, rx) = mpsc::channel(1);
        sink.attach(tx);

        sink.emit(&audited("warning: the log writer has stopped"));
        sink.emit(&audited("warning: the second one finds no room"));
        assert_eq!(
            sink.pending_len(),
            0,
            "neither line may be deferred here: the first took the only slot \
             and the second has to be waiting for room, which is the arm under \
             test"
        );

        // The session ending, in the order `run_tui_ext` ends it: the receiver
        // goes with `run_app`'s `App`, so every waiting task fails at once.
        drop(rx);
        sink.join_spawned().await;

        let left = sink.flush();
        assert_eq!(
            left.len(),
            1,
            "the line that was waiting for room was dropped with the runtime \
             instead of reaching a mouth: {left:?}"
        );
        assert!(
            left[0].contains("the second one finds no room"),
            "and it must be the one that had to wait: {left:?}"
        );
    }

    /// C1: the startup notices are announced INSIDE the attached window — after
    /// `attach`, before `EnterAlternateScreen` — and nowhere else.
    ///
    /// Announcing them earlier (which is what `run()` used to do, one statement
    /// before the handoff) reaches a sink whose `tx` is still `None`, so
    /// [`TuiNoticeSink::route`] defers and nothing hands the queue over —
    /// `Drop`'s flush speaks instead, on stderr, after teardown. A wrong
    /// passphrase's "running WITHOUT persistence for this session" therefore
    /// stays invisible for the whole conversation, reappearing only once the
    /// user quits. Announcing them LATER, once the frame exists, is the other
    /// failure: the notice lands mid-transcript instead of at the top, where a
    /// session-wide warning belongs.
    ///
    /// Both bounds therefore have to hold at once, which is why the two
    /// assertions live in one guard: satisfying either alone reopens the other
    /// defect. The companion guard in `main.rs`
    /// (`the_startup_notices_are_handed_to_the_tui_rather_than_announced_early`)
    /// closes the third way out — announcing them in `run()` as well as here.
    ///
    /// Asserted on byte offsets for the same reason as the guard above: the
    /// property IS an order, and driving `run_tui_ext` far enough to observe it
    /// needs a real terminal. Every needle is single-line and the `\r` is
    /// stripped, so this reads the same on a CRLF checkout as on an LF one.
    ///
    /// **Maintenance note:** every needle below is a structural dependency on
    /// the exact function name and call spelling it looks for — `run_tui_ext`,
    /// `report_gate_telemetry`, `attach`, `emit_notices_into`,
    /// `NoticeTranscript::new`. Renaming one is a change to this test, and it
    /// says so by failing its own `expect` rather than by quietly passing.
    #[test]
    fn test_the_startup_notices_are_emitted_inside_the_attached_window() {
        let source = source_without_comment_lines();
        let body = block_body(&source, "\npub async fn run_tui_ext");
        let stmts = collapsed_pieces(body, &[';']);
        let attached = statement_at(&stmts, &["classifier_notices.attach("], "the attach");
        // The statement must carry the ARGUMENTS, not just the call. Mutation
        // is what said so: with only the call named, swapping the fallback back
        // to `stderr` left this green and left
        // `a_startup_warning_reaches_the_transcript_when_no_layer_exists` green
        // too, because that one drives the writer rather than the wiring. The
        // fallback is half the fix; a guard that cannot see which one is
        // passed guards the other half only. Naming the three tokens rather
        // than the whole call keeps that specificity through any wrapping
        // rustfmt is free to choose.
        let emitted = statement_at(
            &stmts,
            &["emit_notices_into(", "startup_notices", "transcript"],
            "the announcement of the startup notices into the transcript fallback",
        );
        let built = statement_at(
            &stmts,
            &["NoticeTranscript::new(", "response_tx"],
            "the transcript built on the session's own response channel",
        );
        let alternate = statement_at(&stmts, &["EnterAlternateScreen"], "the alternate screen");
        assert!(
            attached < built,
            "the transcript fallback is built before the sink is attached, which is out of \
             order even though nothing observes it today"
        );
        assert!(
            attached < emitted,
            "the startup notices are announced while the sink is still \
             unattached, so every WARN and ERROR goes to the primary screen \
             and is hidden by EnterAlternateScreen for the whole session"
        );
        assert!(
            emitted < alternate,
            "the startup notices are announced after the alternate screen is \
             up, so the no-layer fallback writes over the frame"
        );
        // **The flush was wired and pinned by nothing** (MS2 gate S4 fourth
        // pass, Caspar). `NoticeTranscript` splits on newlines and holds
        // whatever comes after the last one in `partial`; `emit_notices_into`
        // does not flush the mouth it is handed, so a producer whose final
        // write carries no trailing newline strands that line in the buffer and
        // it is never seen. The call exists — deleting it left every test
        // green, because `NoticeTranscript`'s own tests flush for themselves.
        // Ordered against the alternate screen for the same reason the
        // announcement is: the line it releases takes the same route.
        let flushed = statement_at(
            &stmts,
            &["flush(", "transcript"],
            "the flush that releases a startup line with no trailing newline",
        );
        assert!(
            emitted < flushed && flushed < alternate,
            "the transcript is flushed outside the window its own notices are \
             announced in, so a trailing partial line is either stranded or \
             released onto the frame"
        );
    }

    /// **A task registered while the wait is already running escaped it** (MS2
    /// gate S4 fourth pass, Caspar).
    ///
    /// [`TuiNoticeSink::join_spawned`] took the queue once and awaited what it
    /// took. Its rustdoc argued there was no second wave, and that argument is
    /// sound about NEW deferrals — once the receiver is gone `try_send` answers
    /// `Closed`, so [`TuiNoticeSink::route`] stops spawning — but it is an
    /// argument about what starts, not about what REGISTERS. A `route` already
    /// in flight when the take happens pushes its handle afterwards, and that
    /// handle held the only copy of its message: dropping the runtime on it
    /// loses the notice outright, which is the very defect `join_spawned` was
    /// added for.
    ///
    /// Deterministic, not timed: the first handle IS the straggler's producer,
    /// so the second registration is ordered strictly inside the first await by
    /// construction rather than by a sleep that happens to be long enough.
    ///
    /// Asserts the queue is empty afterwards rather than that the straggler ran
    /// — a spawned task makes progress on its own, so "did it finish" cannot
    /// tell a waited-for handle from a lucky one, while an entry left in the
    /// queue is exactly the handle nothing awaited.
    #[tokio::test]
    async fn a_task_registered_during_the_wait_is_still_joined() {
        let sink = Arc::new(TuiNoticeSink::default());
        let producer = Arc::clone(&sink);
        let first = tokio::spawn(async move {
            let straggler = tokio::spawn(async {});
            producer
                .spawned
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(straggler);
        });
        sink.spawned
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(first);

        sink.join_spawned().await;

        assert!(
            sink.spawned
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "a task that registered while the wait was running was left in the \
             queue, so nothing ever awaited it and the notice it holds is lost \
             when the runtime goes"
        );
    }

    /// MS2 gate S4, finding 2: the deferred notices are flushed only once the
    /// event loop has been joined.
    ///
    /// `flush` is a ONE-WAY switch: it swaps `PendingNotices` to `Flushed`, and
    /// every fallback that observes that state prints for itself instead of
    /// queueing. Run before `join_event_loop_then_drain`, it throws that switch
    /// while the event-loop task — and `on_session_close` behind it — are still
    /// live and can still defer, so part of the session's notices come back
    /// from this call and the rest print themselves from whichever task
    /// noticed, scattered through the gate-telemetry block. After the join
    /// there is nothing left running that defers, so one call collects the lot
    /// and prints it ahead of the telemetry.
    ///
    /// Both statements are still after `LeaveAlternateScreen`, which is the
    /// safety rule; this is the completeness one.
    ///
    /// **The residual that used to be named here is closed** (MS2 gate S4 third
    /// pass, Melchior). The `tokio::spawn`ed waiter [`TuiNoticeSink::route`]
    /// starts on a full channel was joined by nothing, and the consequence was
    /// worse than "arrives late": while that task is in flight it holds the
    /// only copy of its message, so a runtime shut down before polling it
    /// dropped the notice outright. [`TuiNoticeSink::join_spawned`] now waits
    /// for those tasks, and its position is pinned below — after the event-loop
    /// join, before the flush — because either side of that gets it wrong.
    ///
    /// **Maintenance note:** the needles are a structural dependency on the
    /// exact spelling of `classifier_notices.flush()`,
    /// `classifier_notices.join_spawned()` and `join_event_loop_then_drain(`;
    /// renaming any of them is a change to this test.
    #[test]
    fn test_the_deferred_notices_are_flushed_after_the_event_loop_is_joined() {
        let source = source_without_comment_lines();
        let body = block_body(&source, "\npub async fn run_tui_ext");
        let stmts = collapsed_pieces(body, &[';']);
        let joined = statement_at(
            &stmts,
            &["join_event_loop_then_drain("],
            "the event-loop join",
        );
        let flushed = statement_at(&stmts, &["classifier_notices.flush()"], "the flush");
        let waited = statement_at(
            &stmts,
            &["classifier_notices.join_spawned()"],
            "the wait for the tasks sitting out a full channel",
        );
        assert!(
            joined < waited && waited < flushed,
            "the wait for the tasks that were sitting out a full channel is not between the \
             event-loop join and the flush, so a notice one of them still holds is either \
             waited for while the channel can still drain or dropped unpolled at shutdown"
        );
        assert!(
            joined < flushed,
            "flushing first throws the one-way `Flushed` switch while the event loop can \
             still defer, so the session's notices come out in two places instead of one"
        );
    }

    /// R15: the event loop is what expires the health window while the user is
    /// looking at the screen.
    ///
    /// Until this call existed, `headless_runner.rs` held the only `health_tick`
    /// in the tree, so a pending recovery surfaced in a TUI session only AFTER
    /// it ended — which makes SC-L17's `✓ restored` unreachable at the one time
    /// it means anything. No timer is needed: the loop already wakes on its own
    /// `poll` timeout, which is exactly the "runs even when nobody is typing"
    /// the window requires.
    ///
    /// Asserted against the source because the property is *where* the call
    /// sits: a test that called `health_tick` itself would pass with the loop
    /// never calling it, which is the shape of guardian this repository keeps
    /// finding.
    ///
    /// **Bounded by the loop body, not by the function.** Spanning all of
    /// `run_app` would leave the guard green with the call hoisted above `loop`
    /// or dropped below it — a single tick per session instead of one per pass,
    /// which is precisely the failure that leaves the stability window never
    /// expiring. `loop {` opens the body and `if event::poll(` is unambiguously
    /// inside it, so a call outside the loop lands outside that pair either way.
    ///
    /// **Presence in the body is not yet "on every pass"** (MS2 gate S4,
    /// finding 5). A call nested inside a first-pass flag, or behind a branch
    /// that ordinary input does not take, is inside those bounds and still
    /// ticks once — the same defect the bounds were narrowed to catch, one
    /// level down. So the shape is asserted too: the call must sit at the loop
    /// body's OWN indentation, guarded by nothing but the `installed()` lookup
    /// it cannot do without, with no `continue` able to skip past it. Every
    /// needle is written with `\n` escapes rather than as a literal spanning
    /// real newlines, because `include_str!` keeps CRLF while rustc normalises
    /// it inside a literal — the `\r` strip in
    /// [`source_without_comment_lines`] is the other half of that rule.
    ///
    /// **Two assertions, not three** (MS2 gate S4 second pass). A trailing
    /// `loop_body.contains("health_tick(")` used to close this test and could
    /// not fail: the `find` above already refuses to return unless the body
    /// carries `handle.health_tick(`, so by the time that line ran its answer
    /// was settled. A dead assertion inside a live guard is worse than no
    /// assertion — it reads as a third thing being checked and inflates what the
    /// guard appears to cover. What survives is the pair that can each go red
    /// on their own: the call's position, and nothing skipping past it.
    #[test]
    fn test_the_event_loop_expires_the_health_window_on_every_pass() {
        let source = source_without_comment_lines();
        let start = source
            .find("\nasync fn run_app<B: Backend>")
            .expect("run_app must still be the event loop");
        let opens = source[start..]
            .find("\n    loop {")
            .map(|offset| start + offset)
            .expect("run_app must still be a loop");
        let polls = source[opens..]
            .find("\n        if event::poll(")
            .map(|offset| opens + offset)
            .expect("the loop must still block on the poll timeout");
        let loop_body = &source[opens..polls];
        let ticks = loop_body
            .find("\n        if let Some(handle) = magi_rs::logging::installed() {\n            handle.health_tick(")
            .unwrap_or_else(|| panic!(
                "the tick must stand at the loop body's own indentation, guarded by the \
                 `installed()` lookup and nothing else: nested one level deeper it runs on \
                 some passes and not others, which is the same defect as never running"
            ));
        assert!(
            !loop_body[..ticks].contains("continue"),
            "a `continue` ahead of the tick lets a pass skip it, so the window stops \
             expiring exactly while the session is busy"
        );
    }

    /// Draws one frame in `mode` with `row` attached, and returns every cell of
    /// the resulting buffer as one string.
    ///
    /// Renders through the REAL `ui()` rather than asking a helper what it
    /// would have done: "does not appear on screen" is a claim about the frame,
    /// and a helper that agrees with itself proves nothing about the layout.
    fn frame_text(mode: AppMode, row: StatusRow) -> String {
        let (event_tx, _events) = mpsc::channel(1);
        let (_responses, response_rx) = mpsc::channel(1);
        let (_approvals, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);
        app.mode = mode;
        app.status_row = row;
        app.messages.push("Magi Agent: hello".to_string());
        let mut terminal =
            Terminal::new(ratatui::backend::TestBackend::new(60, 12)).expect("test terminal");
        terminal.draw(|f| ui(f, &mut app)).expect("draw");
        terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect()
    }

    #[test]
    fn test_the_status_row_collapses_to_zero_height_when_idle() {
        // REQ-L26: the row is not a blank line kept in reserve — while there is
        // nothing to say it takes no row at all, which is why the layout can
        // afford to carry it on every frame.
        let row = StatusRow::new();
        assert_eq!(row.height(), 0, "an idle row must occupy no line");
        let observer = row.clone();
        {
            let _showing = row.set(STATUS_CONSULTING_THE_TRIO);
            assert_eq!(
                observer.height(),
                1,
                "a running operation must occupy exactly one line"
            );
        }
        assert_eq!(row.height(), 0, "and the line is given back when it ends");
    }

    #[test]
    fn test_the_status_row_is_cleared_even_when_the_operation_panics() {
        // REQ-L27: success is the easy branch. A panic is the one an explicit
        // clear at each exit point always forgets, and a row left behind by it
        // says an operation is running for the rest of the session.
        let row = StatusRow::new();
        let observer = row.clone();
        let was_shown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&was_shown);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _showing = row.set(STATUS_CONSULTING_THE_TRIO);
            flag.store(observer.height() == 1, std::sync::atomic::Ordering::SeqCst);
            panic!("the operation failed");
        }));
        assert!(
            outcome.is_err(),
            "the panic must reach the caller unchanged"
        );
        assert!(
            was_shown.load(std::sync::atomic::Ordering::SeqCst),
            "the row has to be shown while the operation runs, or clearing it proves nothing"
        );
        assert_eq!(
            observer.height(),
            0,
            "the drop guard must clear the row on a panic too"
        );
    }

    /// I3: two handles onto one row do NOT exclude each other, and this is what
    /// they do instead.
    ///
    /// `set` cannot prevent this — the handles are separate values, so no borrow
    /// rule relates them — which is exactly why the behaviour is pinned here and
    /// spelled out in [`StatusRow`]'s own rustdoc rather than left to whoever
    /// adds the second setter. R-L15 names two candidate operations, so a second
    /// setter is a plausible edit, not a hypothetical one.
    #[test]
    fn test_two_handles_on_one_status_row_do_not_exclude_each_other() {
        /// A second operation's text. A test-local constant rather than a
        /// production one: nothing in the tree starts a second long operation
        /// yet, and a constant added for a test alone is API surface with no
        /// consumer.
        const OTHER_OPERATION: &str = "probing model windows…";
        let first = StatusRow::new();
        let second = first.clone();
        let observer = first.clone();
        let holding_first = first.set(STATUS_CONSULTING_THE_TRIO);
        let holding_second = second.set(OTHER_OPERATION);
        assert_eq!(
            observer.current(),
            Some(OTHER_OPERATION),
            "the later setter wins: one row, one line, and the last writer owns it"
        );
        drop(holding_second);
        assert_eq!(
            observer.height(),
            0,
            "and the first drop collapses the row even though the other operation is \
             still running — the row is shared state, not a stack"
        );
        drop(holding_first);
        assert_eq!(observer.height(), 0);
    }

    #[test]
    fn test_the_status_row_does_not_appear_in_selection_or_visual_mode() {
        // REQ-L25: the row lives outside `App::messages`, and the two modes
        // that navigate the transcript are not modified. The positive half is
        // what keeps this honest — without it the test passes against a row
        // that never renders anywhere.
        let row = StatusRow::new();
        let observer = row.clone();
        let _showing = row.set(STATUS_CONSULTING_THE_TRIO);
        assert!(
            frame_text(AppMode::Normal, observer.clone()).contains(STATUS_CONSULTING_THE_TRIO),
            "Normal mode must show the row while the operation runs"
        );
        assert!(
            !frame_text(AppMode::Selection, observer.clone()).contains(STATUS_CONSULTING_THE_TRIO),
            "Selection mode must be left exactly as it was"
        );
        assert!(
            !frame_text(AppMode::Visual, observer).contains(STATUS_CONSULTING_THE_TRIO),
            "Visual mode must be left exactly as it was"
        );
    }

    /// MS2 gate S7 seventh-pass finding (Caspar): clipboard paste (`Ctrl+V`) used to insert
    /// each pasted character individually via `insert_char`, which calls `String::insert` — an
    /// O(n) tail-shift per character, making an N-character paste O(N^2). A 50 KB code block
    /// (a routine terminal paste) would perform on the order of a billion byte-shifts,
    /// freezing the 50ms-poll event loop for seconds. `insert_str` must place the whole
    /// clipboard payload with one `String::insert_str` call regardless of its length, and must
    /// still honor the char-boundary invariant every other mutator in this file relies on.
    #[tokio::test]
    async fn test_insert_str_places_a_large_multibyte_paste_at_the_cursor_in_one_call() {
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);

        app.insert_char('á');
        app.insert_char('c');
        // Cursor sits after "ác" (byte 3) — move it back to between the two characters
        // (byte 2), so the pasted payload lands in the middle of existing multi-byte content.
        app.move_cursor_left(false);

        // A large, multi-byte payload — the shape of a real clipboard paste of a code block
        // with non-ASCII content (emoji in a comment, accented identifiers, etc.).
        let pasted: String = "🎉x".repeat(2000);
        app.insert_str(&pasted);

        let expected = format!("á{pasted}c");
        assert_eq!(app.input, expected);
        assert_eq!(app.cursor_position, "á".len() + pasted.len());
    }

    /// Companion to the paste-batching test above: a paste that lands while text is selected
    /// must replace the selection exactly once — [`App::insert_str`] mirrors
    /// [`App::insert_char`]'s `delete_selection` call, not a per-character repeat of it.
    #[tokio::test]
    async fn test_insert_str_replaces_an_active_selection() {
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);

        app.insert_char('a');
        app.insert_char('b');
        app.insert_char('c');
        app.selection_start = Some(0); // selects the whole "abc", cursor already at 3

        app.insert_str("xyz");
        assert_eq!(app.input, "xyz");
        assert_eq!(app.cursor_position, 3);
        assert!(app.selection_start.is_none());
    }

    #[test]
    fn test_wrap_message_normal_word_wrap() {
        let out = wrap_message("the quick brown fox jumps over the lazy dog", 12);
        // No line should exceed the width.
        for line in &out {
            assert!(line.chars().count() <= 12, "line {line:?} > 12");
        }
        // Joining with single spaces reconstructs the original text.
        assert_eq!(out.join(" "), "the quick brown fox jumps over the lazy dog");
    }

    #[test]
    fn test_wrap_message_preserves_embedded_newlines() {
        // Existing \n in the text becomes a hard line break — wrap each paragraph independently.
        let out = wrap_message("hello world\n\nsecond paragraph here", 20);
        // The blank line between paragraphs is preserved as an empty entry.
        assert!(
            out.iter().any(|l| l.is_empty()),
            "expected an empty line for the blank paragraph: {out:?}"
        );
        assert!(out.iter().any(|l| l == "hello world"));
        assert!(out.iter().any(|l| l.contains("second paragraph")));
    }

    #[test]
    fn test_wrap_message_breaks_oversized_word() {
        // A single word longer than width must be split into chunks of <= width chars each,
        // not infinite-loop and not exceed width.
        let out = wrap_message("supercalifragilisticexpialidocious", 5);
        for line in &out {
            assert!(line.chars().count() <= 5, "line {line:?} > 5");
        }
        assert!(!out.is_empty());
        // The chunks, concatenated, must equal the original word.
        assert_eq!(out.join(""), "supercalifragilisticexpialidocious");
    }

    #[test]
    fn test_wrap_message_handles_multibyte_utf8() {
        // Spanish accents: chars().count() not byte length. Width is measured in CHARS, not bytes.
        let out = wrap_message("La capital de Venezuela es Caracas — está al norte", 18);
        for line in &out {
            assert!(line.chars().count() <= 18, "line {line:?} > 18 chars");
        }
    }

    #[test]
    fn test_wrap_message_width_zero_yields_at_least_one_line() {
        // Defensive: width 0 must not panic / loop. A single line containing the original text is acceptable.
        let out = wrap_message("anything", 0);
        assert_eq!(out, vec!["anything".to_string()]);
    }

    #[test]
    fn test_wrap_message_empty_input() {
        let out = wrap_message("", 80);
        // An empty input should produce one empty line so the message still renders as a row.
        assert_eq!(out, vec!["".to_string()]);
    }

    #[test]
    fn test_wrap_message_preserves_leading_indent_when_fits() {
        // Follow-up #1: a line that fits must be returned UNCHANGED, preserving its
        // leading indentation (markdown bullets / nested lists / the consult report).
        assert_eq!(
            wrap_message("  - bullet item", 80),
            vec!["  - bullet item".to_string()]
        );
    }

    #[test]
    fn test_wrap_message_preserves_internal_spacing_when_fits() {
        // Follow-up #1: multi-space alignment runs (ASCII tables) must survive, not
        // collapse to single spaces, when the line fits.
        assert_eq!(
            wrap_message("col1    col2", 80),
            vec!["col1    col2".to_string()]
        );
    }

    #[test]
    fn test_wrap_message_wraps_by_display_width_for_wide_chars() {
        // Follow-up #3: wrapping is measured in terminal display columns, not chars.
        // Each CJK glyph is 2 columns wide, so width 6 fits exactly 3 of them per line.
        assert_eq!(
            wrap_message("あいうえお", 6),
            vec!["あいう".to_string(), "えお".to_string()]
        );
    }

    /// MAGI S7 fix round, finding 2: a message that legitimately STARTS WITH the notice
    /// glyph but was never pushed via `push_notice` must not be styled as a notice — the
    /// old `l.starts_with('⚠')` check could not tell the two apart because it never looked
    /// at how the message was produced, only at its rendered text.
    #[test]
    fn test_flatten_history_lines_does_not_style_a_message_that_merely_starts_with_the_glyph() {
        let messages = vec!["⚠ this is model output, not a real notice".to_string()];
        let notice_indices = std::collections::HashSet::new(); // never pushed via push_notice
        let (lines, is_notice) = flatten_history_lines(&messages, &notice_indices, 80);
        assert_eq!(
            lines,
            vec!["⚠ this is model output, not a real notice".to_string()]
        );
        assert_eq!(
            is_notice,
            vec![false],
            "notice styling must come from notice_indices, not the leading glyph"
        );
    }

    /// The counterpart: a genuine notice's WRAPPED CONTINUATION lines must stay styled
    /// too, not just the first wrapped line (a first-line-only glyph check could not
    /// express this, since `wrap_message` leaves the `⚠` prefix only on the first line).
    #[test]
    fn test_flatten_history_lines_styles_every_wrapped_line_of_a_long_notice() {
        let long_notice = format!("⚠ {}", "x".repeat(50));
        let messages = vec![long_notice];
        let mut notice_indices = std::collections::HashSet::new();
        notice_indices.insert(0usize);

        let (lines, is_notice) = flatten_history_lines(&messages, &notice_indices, 10);
        assert!(
            lines.len() > 1,
            "the notice must actually wrap to multiple lines for this test to be meaningful: {lines:?}"
        );
        assert!(
            is_notice.iter().all(|&n| n),
            "every wrapped line of a notice message must be styled, including continuation \
             lines: {is_notice:?}"
        );
    }

    /// A real user/assistant message (no notice) yields an `is_notice` vector of the same
    /// length as its wrapped lines, all `false` — and the one-blank-line-per-message
    /// separator is itself never styled as a notice.
    #[test]
    fn test_flatten_history_lines_separator_between_messages_is_never_a_notice() {
        let messages = vec!["first".to_string(), "second".to_string()];
        let mut notice_indices = std::collections::HashSet::new();
        notice_indices.insert(1usize); // "second" IS a notice

        let (lines, is_notice) = flatten_history_lines(&messages, &notice_indices, 80);
        assert_eq!(
            lines,
            vec!["first".to_string(), String::new(), "second".to_string()]
        );
        assert_eq!(is_notice, vec![false, false, true]);
    }

    #[test]
    fn test_effective_selection_normal_mode_follows_tail() {
        // Normal mode auto-pins the last message so the list auto-scrolls to bottom.
        assert_eq!(effective_selection(AppMode::Normal, 0, 5), Some(4));
        assert_eq!(effective_selection(AppMode::Normal, 99, 5), Some(4)); // ignores stale idx
    }

    #[test]
    fn test_effective_selection_selection_and_visual_use_index() {
        // Selection / Visual modes use the user's chosen index verbatim.
        assert_eq!(effective_selection(AppMode::Selection, 2, 5), Some(2));
        assert_eq!(effective_selection(AppMode::Visual, 0, 5), Some(0));
        assert_eq!(effective_selection(AppMode::Visual, 4, 5), Some(4));
    }

    #[test]
    fn test_effective_selection_empty_messages_yields_none() {
        // No messages → no selection (avoid out-of-bounds; the List renders nothing).
        assert_eq!(effective_selection(AppMode::Normal, 0, 0), None);
        assert_eq!(effective_selection(AppMode::Selection, 0, 0), None);
        assert_eq!(effective_selection(AppMode::Visual, 0, 0), None);
    }

    #[test]
    fn test_effective_highlight_symbol_by_mode() {
        // Selection / Visual show the ">> " marker; Normal hides it.
        assert_eq!(effective_highlight_symbol(AppMode::Selection), ">> ");
        assert_eq!(effective_highlight_symbol(AppMode::Visual), ">> ");
        assert_eq!(effective_highlight_symbol(AppMode::Normal), "");
    }

    #[test]
    fn test_max_scroll_is_overflow_above_viewport() {
        assert_eq!(max_scroll(10, 4), 6); // 6 lines hidden above the bottom window
        assert_eq!(max_scroll(4, 4), 0); // exactly fits → nothing to scroll
        assert_eq!(max_scroll(3, 10), 0); // shorter than viewport → 0 (saturating)
    }

    #[test]
    fn test_scroll_window_offset_zero_pins_to_bottom() {
        // Follow-tail: offset 0 shows the LAST `height` lines.
        assert_eq!(scroll_window(10, 5, 0), 5..10);
    }

    #[test]
    fn test_scroll_window_offset_scrolls_up_by_lines() {
        assert_eq!(scroll_window(10, 5, 2), 3..8);
    }

    #[test]
    fn test_scroll_window_clamps_offset_to_top() {
        // Offset past the top is clamped so the first line stays visible.
        assert_eq!(scroll_window(10, 5, 999), 0..5);
    }

    #[test]
    fn test_scroll_window_shorter_than_viewport_shows_all() {
        assert_eq!(scroll_window(3, 5, 0), 0..3);
        assert_eq!(scroll_window(3, 5, 99), 0..3); // offset ignored when it all fits
    }

    #[test]
    fn test_scroll_window_degenerate_zero_height_or_empty() {
        assert_eq!(scroll_window(10, 0, 0), 0..0);
        assert_eq!(scroll_window(0, 5, 0), 0..0);
    }

    #[test]
    fn test_input_pane_rows_minimum_one() {
        // Empty / short input still occupies a single visible row.
        assert_eq!(input_pane_rows("", 10, 6), 1);
        assert_eq!(input_pane_rows("short", 10, 6), 1);
    }

    #[test]
    fn test_input_pane_rows_grows_with_wrapped_input() {
        // 25 chars at width 10 wrap to 3 rows.
        assert_eq!(input_pane_rows(&"a".repeat(25), 10, 6), 3);
    }

    #[test]
    fn test_input_pane_rows_clamped_to_max() {
        // 100 chars at width 10 want 10 rows but are capped at the max.
        assert_eq!(input_pane_rows(&"a".repeat(100), 10, 6), 6);
    }

    #[test]
    fn test_parse_toggle_thinking_command() {
        assert!(super::parse_toggle_show_thinking("/toggle-show-thinking"));
        assert!(super::parse_toggle_show_thinking(
            "  /toggle-show-thinking  "
        ));
        assert!(!super::parse_toggle_show_thinking("/toggle"));
        assert!(!super::parse_toggle_show_thinking("hello"));
    }

    #[test]
    fn test_parse_init_config_command() {
        // S-13. The command is still RECOGNIZED after retirement (REQ-A22) — only what
        // happens once recognized changes (see `test_init_config_retired_message_...`).
        // A literal `parse_init_config` returning `false` would fall through to being
        // sent to the agent as a normal chat message, which is worse than a clear
        // retirement notice.
        assert!(parse_init_config("/init-config"));
        assert!(parse_init_config("  /init-config  "));
        assert!(!parse_init_config("/init-configurator"));
        assert!(!parse_init_config("/help"));
    }

    /// SC-A22: `/init-config` was retired (REQ-A22) — mirrors `reject_init_config` in
    /// `main.rs` for the CLI flag. Retiring is not muting: a message pointing at the
    /// replacement, not a silent fall-through to "send this text to the agent".
    #[test]
    fn test_init_config_retired_message_points_at_magi_init() {
        let msg = init_config_retired_message();
        assert!(
            msg.contains("magi init"),
            "a message that doesn't name the replacement turns a one-line migration \
             into a search: {msg}"
        );
    }

    #[test]
    fn test_spinner_frame_cycles() {
        // Advancing wraps around the frame set; never out of range.
        let n = SPINNER_FRAMES.len();
        assert_eq!(next_spinner_frame(0), 1);
        assert_eq!(next_spinner_frame(n - 1), 0);
    }

    #[test]
    fn test_thinking_indicator_has_label_and_a_spinner_glyph() {
        let s = thinking_indicator(0);
        assert!(s.contains("Pensando"), "indicator text: {s:?}");
        assert!(
            s.ends_with(SPINNER_FRAMES[0]),
            "ends with spinner glyph: {s:?}"
        );
    }

    #[test]
    fn test_show_thinking_defaults_off_and_toggles() {
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);
        assert!(
            !app.show_thinking,
            "default is the compact indicator (mode B)"
        );
        assert!(app.toggle_show_thinking()); // → verbose (A)
        assert!(app.show_thinking);
        assert!(!app.toggle_show_thinking()); // → compact (B)
        assert!(!app.show_thinking);
    }

    #[test]
    fn test_reasoning_compact_mode_shows_indicator_not_text() {
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);
        // Default mode B: reasoning sets the activity indicator, never the message text.
        app.on_reasoning("secret thoughts".to_string());
        assert!(app.thinking_active);
        assert!(
            app.messages.is_empty(),
            "reasoning text must NOT appear in messages in compact mode"
        );
        // Content arriving clears the indicator and starts the real reply.
        app.append_stream_delta("Answer".to_string());
        assert!(!app.thinking_active);
        assert!(app.messages.last().unwrap().contains("Answer"));
    }

    #[test]
    fn test_reasoning_verbose_mode_appends_text() {
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);
        app.show_thinking = true; // mode A (verbose, for debug)
        app.on_reasoning("visible thoughts".to_string());
        assert!(
            app.messages.last().unwrap().contains("visible thoughts"),
            "verbose mode streams the reasoning into the message"
        );
    }

    #[test]
    fn test_finalize_stream_clears_thinking_indicator() {
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);
        // A turn that reasons but ends with NO content (empty answer / error /
        // tool-only) must not leave the spinner stuck on screen forever.
        app.on_reasoning("thinking".to_string());
        assert!(app.thinking_active);
        app.finalize_stream();
        assert!(!app.thinking_active, "end-of-turn must drop the indicator");
    }

    #[test]
    fn test_parse_consult_command() {
        assert_eq!(
            super::parse_consult_command("/consult should we X?"),
            Some("should we X?")
        );
        assert_eq!(super::parse_consult_command("/consult"), Some(""));
        assert_eq!(super::parse_consult_command("hello"), None);
        assert_eq!(super::parse_consult_command("/consultation"), None);
    }

    #[test]
    fn test_parse_tui_consult_accepts_an_explicit_mode_and_keeps_the_query() {
        let cmd = super::parse_tui_consult("/consult --mode design this or that?").unwrap();
        assert_eq!(cmd.mode, Some(Mode::Design));
        assert_eq!(cmd.query, "this or that?");
    }

    #[test]
    fn test_parse_tui_consult_accepts_a_bare_consult_with_no_mode() {
        let cmd = super::parse_tui_consult("/consult").unwrap();
        assert_eq!(cmd.mode, None);
        assert_eq!(cmd.query, "");
    }

    /// m2: pins last-value-wins on a repeated `--mode` as a DECISION, not an oversight —
    /// this parser fails closed on everything else it doesn't recognize, so a reader
    /// needs a test (and the rustdoc line above `parse_tui_consult`) to tell the two
    /// apart. Mirrors clap's own behavior for a non-multiple arg.
    #[test]
    fn test_parse_tui_consult_last_mode_flag_wins_on_repeat() {
        let cmd = super::parse_tui_consult("/consult --mode design --mode analysis query").unwrap();
        assert_eq!(cmd.mode, Some(Mode::Analysis));
        assert_eq!(cmd.query, "query");
    }

    #[test]
    fn test_parse_tui_consult_rejects_untrusted_content() {
        assert_eq!(
            super::parse_tui_consult("/consult --untrusted-content x"),
            Err(super::TuiConsultParseError::UnsupportedFlag(
                "--untrusted-content".to_string()
            )),
            "the TUI does not expose the flag: there is a human there who chose the content"
        );
    }

    #[test]
    fn test_parse_tui_consult_rejects_mode_without_a_value() {
        assert_eq!(
            super::parse_tui_consult("/consult --mode"),
            Err(super::TuiConsultParseError::MissingModeValue)
        );
    }

    #[test]
    fn test_parse_tui_consult_rejects_an_unknown_mode_label() {
        assert_eq!(
            super::parse_tui_consult("/consult --mode banana query"),
            Err(super::TuiConsultParseError::UnknownMode(
                "banana".to_string()
            ))
        );
    }

    #[test]
    fn test_parse_tui_consult_rejects_a_non_consult_line() {
        assert_eq!(
            super::parse_tui_consult("hello"),
            Err(super::TuiConsultParseError::NotAConsultCommand)
        );
    }

    // -------------------------------------------------------------------
    // resolve_tui_consult_mode — REQ-A07d, fix round 1 (`/consult`'s own
    // dispatch, not just its acceptance).
    // -------------------------------------------------------------------

    /// A [`ModeClassifier`] double that PANICS if invoked — the strongest way to test "zero
    /// classification calls": a `CountingClassifier` at 0 could hide a bug where it is called
    /// but the result is discarded; this one leaves no such escape.
    struct NeverClassifier;

    #[async_trait::async_trait]
    impl ModeClassifier for NeverClassifier {
        async fn classify(&self, _content: &str) -> Option<Mode> {
            panic!("classifier must not be called when a mode is already declared");
        }
    }

    /// A double that always returns a fixed label, for the inference path.
    struct FixedClassifier(Mode);

    #[async_trait::async_trait]
    impl ModeClassifier for FixedClassifier {
        async fn classify(&self, _content: &str) -> Option<Mode> {
            Some(self.0)
        }
    }

    /// SC-A07b (TUI half) — Fix round 1. Before this fix, the `UiEvent::Consult` handler ran
    /// `Mode::Analysis` unconditionally and the loop input used `parse_consult_command`, which
    /// did not understand `--mode` at all: `/consult --mode design this or that?` left the text
    /// `--mode design` INSIDE the question and still analyzed in `Analysis`. This test pins the
    /// two halves of the fix: the resolved mode is `Design`, and the query that would reach
    /// `Magi::analyze` no longer contains the flag.
    #[tokio::test]
    async fn an_explicit_mode_reaches_analyze_as_declared_and_strips_the_flag_from_the_query() {
        let cmd = super::parse_tui_consult("/consult --mode design this or that?").unwrap();
        let (res, query) = super::resolve_tui_consult_mode(cmd, None, false, &NeverClassifier)
            .await
            .unwrap();
        assert_eq!(
            res.mode,
            Mode::Design,
            "the explicit --mode must win, never default to Analysis"
        );
        assert_eq!(query, "this or that?");
        assert!(
            !query.contains("--mode"),
            "the flag must not survive in the text that reaches analyze: {query:?}"
        );
    }

    /// SC-A07k (TUI half): `[magi].default_mode` beats classification — without `--mode` in the
    /// command, if the operator declared a default, THAT one is used and the classifier is
    /// never invoked.
    #[tokio::test]
    async fn configured_default_mode_wins_without_classifying() {
        let cmd = super::parse_tui_consult("/consult this or that?").unwrap();
        let (res, query) =
            super::resolve_tui_consult_mode(cmd, Some(Mode::CodeReview), false, &NeverClassifier)
                .await
                .unwrap();
        assert_eq!(res.mode, Mode::CodeReview);
        assert_eq!(
            res.source,
            magi_rs::magi::mode::ModeSource::Configured,
            "REQ-A08: the level must survive the trip, or a reader cannot tell a configured              lens from an inferred one"
        );
        assert_eq!(query, "this or that?");
    }

    /// Without `--mode` and without `default_mode`, the classifier IS consulted and its answer
    /// is used — the inference path remains alive on this surface.
    #[tokio::test]
    async fn without_mode_or_config_the_classifier_is_consulted() {
        let cmd = super::parse_tui_consult("/consult this or that?").unwrap();
        let (res, _query) =
            super::resolve_tui_consult_mode(cmd, None, false, &FixedClassifier(Mode::Design))
                .await
                .unwrap();
        assert_eq!(res.mode, Mode::Design);
        assert_eq!(res.source, magi_rs::magi::mode::ModeSource::Inferred);
    }

    /// Loop 1, F4 / REQ-A08: the `/consult` reply states the effective mode AND the level it
    /// came from.
    ///
    /// Without the level, three materially different situations render identically to the
    /// user: the operator configured `code-review`, the classifier inferred it, or a
    /// classification timed out and everything fell to `Analysis`. With inference active the
    /// same prompt can resolve differently across two runs, so this is what makes "did the lens
    /// I asked for actually run?" answerable at all.
    #[test]
    fn the_consult_dispatch_notice_names_the_mode_and_its_source() {
        for (source, needle) in [
            (magi_rs::magi::mode::ModeSource::Explicit, "Explicit"),
            (magi_rs::magi::mode::ModeSource::Configured, "Configured"),
            (magi_rs::magi::mode::ModeSource::Inferred, "Inferred"),
            (magi_rs::magi::mode::ModeSource::Default, "Default"),
        ] {
            let notice = super::tui_consult_dispatch_notice(&ModeResolution {
                mode: Mode::CodeReview,
                source,
                classification_attempted: false,
            });
            assert!(
                notice.contains("code-review"),
                "the effective mode must be named: {notice}"
            );
            assert!(
                notice.contains(needle),
                "the level must be named, or a configured lens is indistinguishable from an \
                 inferred one: {notice}"
            );
        }
    }

    /// The notice keeps saying what it always said — that three model calls are about to run —
    /// so adding the audit information does not cost the user the cost warning.
    #[test]
    fn the_consult_dispatch_notice_still_announces_the_three_calls() {
        let notice = super::tui_consult_dispatch_notice(&ModeResolution {
            mode: Mode::Analysis,
            source: magi_rs::magi::mode::ModeSource::Default,
            classification_attempted: true,
        });
        assert!(
            notice.contains('3'),
            "the cost heads-up must survive: {notice}"
        );
    }

    /// SC-A07r (TUI half): the operator declared `untrusted_content = true` in their
    /// `magi.toml` and neither `--mode` nor `default_mode` names a lens — fails closed, without
    /// classifying.
    #[tokio::test]
    async fn operator_declared_untrusted_content_fails_closed_without_a_mode() {
        let cmd = super::parse_tui_consult("/consult this or that?").unwrap();
        let err = super::resolve_tui_consult_mode(cmd, None, true, &NeverClassifier)
            .await
            .expect_err("with no mode declared, the operator's flag must fail closed");
        assert!(matches!(
            err,
            ModeError::UntrustedContentRequiresExplicitMode
        ));
    }

    #[test]
    fn test_push_notice_stores_with_warning_prefix() {
        // AgentResponse::Notice must be rendered with the ⚠ prefix so it is
        // visually distinct from model Content (REQ-29 / D1/D2 routing).
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);

        app.push_notice("memory: context assembly failed".to_string());

        assert_eq!(
            app.messages.len(),
            1,
            "push_notice must add exactly one message"
        );
        let stored = &app.messages[0];
        assert!(
            stored.starts_with("⚠ "),
            "notice message must start with the ⚠ prefix; got: {stored:?}"
        );
        assert!(
            stored.contains("context assembly failed"),
            "notice message must contain the original text; got: {stored:?}"
        );
    }

    #[test]
    fn test_push_notice_scrolls_to_tail() {
        // push_notice must snap back to the tail, consistent with push_message.
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);
        app.scroll_offset = 5;
        app.push_notice("any notice".to_string());
        assert_eq!(
            app.scroll_offset, 0,
            "push_notice must reset scroll_offset to 0 (follow-tail)"
        );
    }

    /// MS2 gate S7-f finding (Balthasar): `push_notice` — and any other push — can
    /// legitimately land while `streaming` is still `true` (an operational notice does not
    /// end the turn — see the `AgentResponse::Notice` arm in `run_app`). Before `stream_target`
    /// existed, `append_stream_delta` blindly wrote to `messages.last_mut()`, so a delta
    /// arriving after the notice appended onto the NOTICE's text instead of the reply's,
    /// corrupting both the notice and the in-progress answer.
    #[test]
    fn a_notice_arriving_mid_stream_does_not_corrupt_the_streamed_reply() {
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);

        app.append_stream_delta("Hello".to_string());
        app.push_notice("memory: context assembly failed".to_string());
        app.append_stream_delta(", world".to_string());

        assert_eq!(
            app.messages.len(),
            2,
            "the notice must stay its own entry, not get merged into the reply: {:?}",
            app.messages
        );
        assert_eq!(
            app.messages[0], "Magi Agent: Hello, world",
            "the second delta must land on the streamed reply, not the notice that \
             happened to be last: {:?}",
            app.messages
        );
        assert!(
            app.messages[1].starts_with("⚠ ") && app.messages[1].contains("context assembly"),
            "the notice text must be untouched by the delta that arrived after it: {:?}",
            app.messages
        );
    }

    /// Companion: `finalize_stream` must clear `stream_target`, or a delta belonging to the
    /// NEXT turn would silently append onto the previous turn's now-finalized message instead
    /// of starting a fresh one.
    #[test]
    fn finalize_stream_clears_the_target_so_the_next_turn_starts_a_new_message() {
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);

        app.append_stream_delta("first turn".to_string());
        app.finalize_stream();
        app.append_stream_delta("second turn".to_string());

        assert_eq!(
            app.messages,
            vec![
                "Magi Agent: first turn".to_string(),
                "Magi Agent: second turn".to_string(),
            ],
            "a new turn must start a new message, not append onto the finalized one: {:?}",
            app.messages
        );
    }

    #[test]
    fn test_full_report_renders_without_panic() {
        let (event_tx, _) = mpsc::channel(1);
        let (_, response_rx) = mpsc::channel(1);
        let (_, approval_rx) = mpsc::channel(1);
        let mut app = App::new(event_tx, response_rx, approval_rx);

        let report = format!(
            "+{}+\n|  MAGI VERDICT  |\n+{}+\nMelchior: APPROVE — café ☕ {}\n",
            "=".repeat(50),
            "=".repeat(50),
            "x".repeat(500)
        );
        // Push each line of the report as a separate message (simulates how
        // AgentResponse::Text is rendered line-by-line in run_app).
        for line in report.lines() {
            app.push_message(line.to_string());
        }
        // Must not panic; assert that the VERDICT line is present.
        assert!(
            app.messages.iter().any(|m| m.contains("MAGI VERDICT")),
            "expected a message containing 'MAGI VERDICT', got: {:?}",
            app.messages
        );
    }

    /// Loop 1 fix round CE, F24: the JoinError's own detail reaches the notice text, driven
    /// through a REAL panicked `tokio::spawn`, not a hand-rolled stand-in — a genuine
    /// `JoinError` cannot be constructed any other way (it has no public constructor), and a
    /// mock would not prove the real `Display` output is what ends up in the notice.
    #[tokio::test]
    async fn consult_panic_notice_carries_the_real_join_errors_detail() {
        let join_err = tokio::spawn(async {
            panic!("synthetic panic for F24 verification");
        })
        .await
        .expect_err("the spawned task must have panicked");

        let notice = consult_panic_notice(&join_err);

        assert!(
            notice.starts_with("[consult] analyze panicked: "),
            "{notice}"
        );
        assert!(
            notice.contains(&join_err.to_string()),
            "the JoinError's own Display must reach the notice verbatim: {notice}"
        );
    }

    /// S7 gate re-review finding (Caspar): the panic arm sent `consult_panic_notice`'s
    /// output straight to `AgentResponse::Notice` with no [`crate::agent::Agent::sanitize_text`]
    /// pass, unlike its two siblings — the success arm sanitizes at its call site (see `run_app`)
    /// and the error arm's `tui_consult_error_reply` sanitizes internally. Driven through a REAL
    /// panicked `tokio::spawn`, same reasoning as the test above: a genuine `JoinError` has no
    /// public constructor, so a hand-rolled stand-in would not prove what the real `Display`
    /// output looks like.
    ///
    /// **Note on what this proves.** A real `JoinError`'s `Display` already Debug-escapes a
    /// raw ESC/control byte embedded in a `String`/`&str` panic payload (`{:?}` renders it as
    /// literal `\u{1b}` text, not the raw byte) — verified directly against tokio 1.53.1, the
    /// version this crate pins. So these three assertions hold even without
    /// `consult_panic_notice`'s `sanitize_text` pass; this test does not reproduce a live
    /// injection through the JoinError path. It still earns its place: it locks in the
    /// end-to-end guarantee explicitly (this crate's own `sanitize_text`, not an incidental
    /// property of a dependency it does not control) and keeps this arm's coverage on par with
    /// its two siblings, one of which (`tui_consult_error_reply_strips_ansi_escapes_and_control_chars`)
    /// covers a source that CAN carry raw control bytes (a foreign HTTP error body).
    #[tokio::test]
    async fn consult_panic_notice_strips_ansi_escapes_and_control_chars() {
        let join_err = tokio::spawn(async {
            panic!("malicious\x1B[31m escape\x07 payload");
        })
        .await
        .expect_err("the spawned task must have panicked");

        let notice = consult_panic_notice(&join_err);

        assert!(
            !notice.contains('\x1B'),
            "ANSI escape must be stripped: {notice:?}"
        );
        assert!(
            !notice.contains('\x07'),
            "control character must be stripped: {notice:?}"
        );
        assert!(
            notice.contains("malicious") && notice.contains("escape") && notice.contains("payload"),
            "readable content must survive sanitization: {notice}"
        );
    }

    fn fs_with(
        files: &'static [(&'static str, &'static str)],
    ) -> impl Fn(&Path) -> std::io::Result<Vec<u8>> {
        move |p: &Path| {
            files
                .iter()
                .find(|(name, _)| Path::new(name) == p)
                .map(|(_, body)| body.as_bytes().to_vec())
                .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "missing"))
        }
    }

    const Q_FILE: &str = r#"{"kind":{"type":"choice","instructions":"Classify","criteria":{"bug":"a defect","feature":"a request"}}}"#;

    #[test]
    fn the_four_decide_forms_parse_to_their_commands() {
        assert_eq!(
            super::parse_tui_decide(r#"/decide {"state":"x","questions":{}}"#),
            Ok(super::TuiDecideCommand::Request(
                r#"{"state":"x","questions":{}}"#.into()
            ))
        );
        assert_eq!(
            super::parse_tui_decide("/decide -i req.json"),
            Ok(super::TuiDecideCommand::RequestFile("req.json".into()))
        );
        assert_eq!(
            super::parse_tui_decide("/decide -q q.json is this a bug?"),
            Ok(super::TuiDecideCommand::QuestionsAndText {
                questions: "q.json".into(),
                text: "is this a bug?".into()
            })
        );
        assert_eq!(
            super::parse_tui_decide("/decide -i r.json -q q.json"),
            Ok(super::TuiDecideCommand::RequestFileAndQuestions {
                request: "r.json".into(),
                questions: "q.json".into()
            })
        );
    }

    #[test]
    fn malformed_decide_commands_are_rejected_with_their_reason() {
        assert_eq!(
            super::parse_tui_decide("/decide"),
            Err(super::TuiDecideParseError::Usage)
        );
        assert_eq!(
            super::parse_tui_decide("/decide -q q.json"),
            Err(super::TuiDecideParseError::Usage)
        );
        assert_eq!(
            super::parse_tui_decide("/decide -q"),
            Err(super::TuiDecideParseError::MissingFlagValue("-q"))
        );
        assert_eq!(
            super::parse_tui_decide("/decide -z x"),
            Err(super::TuiDecideParseError::UnsupportedFlag("-z".into()))
        );
        assert_eq!(
            super::parse_tui_decide("/decidex"),
            Err(super::TuiDecideParseError::NotADecideCommand)
        );
    }

    /// RF3: a Windows path is the token after its flag, backslashes untouched.
    #[test]
    fn a_windows_path_is_taken_verbatim() {
        assert_eq!(
            super::parse_tui_decide(r"/decide -i C:\tmp\req.json"),
            Ok(super::TuiDecideCommand::RequestFile(
                r"C:\tmp\req.json".into()
            ))
        );
    }

    /// With -q the text is always a text state, even when it looks like JSON.
    #[test]
    fn with_questions_the_text_is_a_text_state_even_if_it_looks_like_json() {
        let cmd = super::parse_tui_decide(r#"/decide -q q.json {"looks":"json"}"#).expect("parses");
        let req = super::tui_decide_request(&cmd, &fs_with(&[("q.json", Q_FILE)])).expect("valid");
        assert_eq!(req.state(), &serde_json::json!(r#"{"looks":"json"}"#));
    }

    /// User decision 2026-10-10: `/decide` rejects a question without `instructions` locally.
    #[test]
    fn a_tui_question_without_instructions_is_invalid_input_naming_it() {
        let cmd = super::TuiDecideCommand::QuestionsAndText {
            questions: "q.json".into(),
            text: "is this a bug?".into(),
        };
        let files: &'static [(&str, &str)] = &[(
            "q.json",
            r#"{"kind":{"type":"choice","criteria":{"bug":"a defect","feature":"a request"}}}"#,
        )];
        match super::tui_decide_request(&cmd, &fs_with(files)) {
            Err(magi_rs::decision::DecisionError::InvalidInput { reason }) => {
                assert!(
                    reason.contains("question \"kind\"") && reason.contains("instructions"),
                    "{reason}"
                );
            }
            other => panic!("{other:?}"),
        }
    }

    /// S25: -q with a request that also carries questions is an error.
    #[test]
    fn questions_in_both_the_request_file_and_the_questions_file_are_rejected() {
        let cmd = super::TuiDecideCommand::RequestFileAndQuestions {
            request: "r.json".into(),
            questions: "q.json".into(),
        };
        let files: &'static [(&str, &str)] = &[
            (
                "r.json",
                r#"{"state":"x","questions":{"k":{"type":"noul"}}}"#,
            ),
            ("q.json", Q_FILE),
        ];
        assert!(matches!(
            super::tui_decide_request(&cmd, &fs_with(files)),
            Err(magi_rs::decision::DecisionError::InvalidInput { .. })
        ));
    }

    /// RF5: a full request passed as the questions file is rejected, naming `state`.
    #[test]
    fn a_full_request_passed_as_a_questions_file_is_rejected() {
        let cmd = super::TuiDecideCommand::QuestionsAndText {
            questions: "q.json".into(),
            text: "x".into(),
        };
        // The map is read in key order, so a file that also carried `questions` would be
        // reported under that key first; `state` alone makes the culprit the one named.
        let files: &'static [(&str, &str)] = &[("q.json", r#"{"state":"x"}"#)];
        match super::tui_decide_request(&cmd, &fs_with(files)) {
            Err(magi_rs::decision::DecisionError::InvalidInput { reason }) => {
                assert!(reason.contains("state"), "{reason}")
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn an_unreadable_file_is_invalid_input_naming_it() {
        let cmd = super::TuiDecideCommand::RequestFile("missing.json".into());
        match super::tui_decide_request(&cmd, &fs_with(&[])) {
            Err(magi_rs::decision::DecisionError::InvalidInput { reason }) => {
                assert!(reason.contains("missing.json"), "{reason}")
            }
            other => panic!("{other:?}"),
        }
    }

    /// PM-S-4: a bracketed paste of a multi-line `/decide` stays one input, submits nothing, parses.
    #[test]
    fn a_bracketed_paste_of_a_multi_line_request_is_one_unsent_input() {
        let (event_tx, mut event_rx) = mpsc::channel(4);
        let (_response_tx, response_rx) = mpsc::channel(4);
        let (_approval_tx, approval_rx) = mpsc::channel(4);
        let mut app = App::new(event_tx, response_rx, approval_rx);
        app.handle_paste(concat!(
            "/decide {\r\n",
            "  \"state\": \"x\",\r\n",
            "  \"questions\": {\"q\": {\"type\": \"noul\", \"instructions\": \"?\"}}\r\n",
            "}"
        ));
        assert!(event_rx.try_recv().is_err(), "pasting submits nothing");
        assert!(app.messages.is_empty(), "nothing reached the transcript");
        assert!(!app.input.contains('\r'), "line breaks are normalized");
        let cmd = super::parse_tui_decide(app.input.trim()).expect("one command");
        assert!(super::tui_decide_request(&cmd, &fs_with(&[])).is_ok());
    }

    /// Bracketed paste is enabled with the alternate screen and undone on every restore path.
    #[test]
    fn bracketed_paste_is_enabled_on_entry_and_disabled_on_every_restore_path() {
        let src = include_str!("mod.rs").replace('\r', "");
        let production = src
            .split("\n#[cfg(test)]\nmod tests {")
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let enable = ["Enable", "BracketedPaste"].concat();
        let disable = ["Disable", "BracketedPaste"].concat();
        assert!(
            production.contains(&format!(
                "let _ = execute!(terminal.backend_mut(), {enable});"
            )),
            "entering the alternate screen is followed by a best-effort bracketed paste enable"
        );
        assert_eq!(
            production
                .matches(&format!(
                    "LeaveAlternateScreen, DisableMouseCapture, {disable}"
                ))
                .count(),
            2,
            "the panic hook and the normal teardown both disable bracketed paste"
        );
    }

    fn key(code: KeyCode, kind: KeyEventKind) -> Event {
        let mut k = crossterm::event::KeyEvent::new(code, KeyModifiers::NONE);
        k.kind = kind;
        Event::Key(k)
    }

    fn press(code: KeyCode) -> Event {
        key(code, KeyEventKind::Press)
    }

    /// A lone Enter, or one followed only by its own Release, a resize or a focus change,
    /// is not a paste and submits.
    #[test]
    fn an_enter_followed_by_no_key_press_submits() {
        assert_eq!(classify_enter(&[]), EnterAction::Submit);
        assert_eq!(
            classify_enter(&[key(KeyCode::Enter, KeyEventKind::Release)]),
            EnterAction::Submit
        );
        assert_eq!(
            classify_enter(&[Event::Resize(80, 24), Event::FocusGained]),
            EnterAction::Submit
        );
    }

    /// Any further key press queued behind the Enter marks a paste burst.
    #[test]
    fn an_enter_followed_by_a_key_press_is_a_paste_line_break() {
        assert_eq!(
            classify_enter(&[
                key(KeyCode::Enter, KeyEventKind::Release),
                press(KeyCode::Char('b'))
            ]),
            EnterAction::InsertNewline
        );
    }

    /// The replay keeps presses in order, maps Enter and Tab, and ignores releases and the rest.
    #[test]
    fn the_replay_turns_presses_into_text_in_order() {
        let drained = [
            press(KeyCode::Char('a')),
            key(KeyCode::Char('a'), KeyEventKind::Release),
            press(KeyCode::Enter),
            press(KeyCode::Tab),
            press(KeyCode::Up),
            Event::Resize(1, 1),
            press(KeyCode::Char('b')),
        ];
        assert_eq!(
            replay_paste(&drained),
            "a
	b"
        );
    }

    /// Multibyte characters survive the replay whole.
    #[test]
    fn the_replay_keeps_multibyte_characters() {
        let drained = [press(KeyCode::Char('é')), press(KeyCode::Char('日'))];
        assert_eq!(replay_paste(&drained), "é日");
    }

    /// Nothing drained replays nothing.
    #[test]
    fn the_replay_of_no_events_is_empty() {
        assert_eq!(replay_paste(&[]), "");
    }

    /// The Normal-mode Enter arm drains the queue before it decides (R2-I1, R3-I1): without
    /// the drain, a paste that reaches the loop as key events submits at its first line break.
    #[test]
    fn the_enter_handler_decides_through_classify_enter_on_the_drained_queue() {
        let source = production_source();
        let body = block_body(&source, "\nasync fn run_app")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            body.contains("drain_pending_events()")
                && body.contains("classify_enter(&drained)")
                && body.contains("replay_paste(&drained)"),
            "the event loop no longer drains the pending queue before submitting on Enter"
        );
    }

    /// PM-S-4: a pasted multi-line request stays one input, is not submitted, and parses.
    #[test]
    fn a_paste_drops_terminal_escapes_and_control_characters() {
        let (event_tx, _event_rx) = mpsc::channel(4);
        let (_response_tx, response_rx) = mpsc::channel(4);
        let (_approval_tx, approval_rx) = mpsc::channel(4);
        let mut app = App::new(event_tx, response_rx, approval_rx);
        app.handle_paste(
            "ok[31mred[0m tab	line
end",
        );
        assert_eq!(
            app.input,
            "okred tab	line
end"
        );
    }

    #[test]
    fn the_clipboard_shortcut_pastes_through_the_same_sanitizing_path() {
        let source = production_source();
        let at = source
            .find("clipboard.get_text()")
            .expect("the Ctrl+V clipboard read is in production");
        let window: String = source[at..].chars().take(400).collect();
        assert!(
            window.contains("app.handle_paste(&text)"),
            "Ctrl+V inserts the clipboard without the paste sanitizer: {window}"
        );
    }

    #[test]
    fn the_paste_drain_waits_a_short_grace_for_the_rest_of_the_burst() {
        assert!(
            super::PASTE_GRACE > std::time::Duration::ZERO
                && super::PASTE_GRACE <= std::time::Duration::from_millis(50),
            "a burst slower than the loop would submit its first line: {:?}",
            super::PASTE_GRACE
        );
        let source = production_source();
        assert!(
            source.contains("while event::poll(PASTE_GRACE)?"),
            "the drain no longer waits for the rest of a paste burst"
        );
    }

    #[test]
    fn the_state_text_after_q_keeps_its_trailing_whitespace() {
        assert_eq!(
            super::parse_tui_decide("/decide -q q.json   two words 	"),
            Ok(super::TuiDecideCommand::QuestionsAndText {
                questions: "q.json".into(),
                text: "two words 	".into(),
            })
        );
    }

    #[test]
    fn a_pasted_multi_line_request_stays_one_input_and_parses() {
        let (event_tx, mut event_rx) = mpsc::channel(4);
        let (_response_tx, response_rx) = mpsc::channel(4);
        let (_approval_tx, approval_rx) = mpsc::channel(4);
        let mut app = App::new(event_tx, response_rx, approval_rx);
        app.insert_str("/decide {\n  \"state\": \"x\",\n  \"questions\": {\"q\": {\"type\": \"noul\", \"instructions\": \"?\"}}\n}");
        assert!(event_rx.try_recv().is_err(), "pasting submits nothing");
        let cmd = super::parse_tui_decide(app.input.trim()).expect("one command");
        assert!(super::tui_decide_request(&cmd, &fs_with(&[])).is_ok());
    }

    fn decision_ok() -> Result<magi_rs::decision::Decision, magi_rs::decision::DecisionError> {
        use magi_rs::decision::Answer;
        let mut answers = std::collections::BTreeMap::new();
        answers.insert(
            "kind".to_string(),
            Answer::Choice {
                choice: "bug".into(),
                probabilities: std::collections::BTreeMap::from([
                    ("bug".to_string(), 0.85),
                    ("feature".to_string(), 0.15),
                ]),
                confidence: 0.7,
                provider_confidence: None,
            },
        );
        answers.insert(
            "today".to_string(),
            Answer::Noul {
                noul: 0.8,
                confidence: 0.6,
            },
        );
        answers.insert(
            "urgency".to_string(),
            Answer::Score {
                score: 1.9,
                legend: std::collections::BTreeMap::from([
                    ("0".to_string(), "Routine".to_string()),
                    ("1".to_string(), "Soon".to_string()),
                    ("2".to_string(), "Urgent".to_string()),
                ]),
                probabilities: std::collections::BTreeMap::from([
                    ("0".to_string(), 0.05),
                    ("1".to_string(), 0.05),
                    ("2".to_string(), 0.9),
                ]),
                confidence: 0.85,
                provider_confidence: None,
            },
        );
        Ok(magi_rs::decision::Decision {
            model: "nimble".into(),
            answers,
            trace: Default::default(),
        })
    }

    #[test]
    fn the_table_shows_each_answer_with_magi_confidence_and_the_model() {
        let t = super::render_decision_table(&decision_ok());
        for needle in [
            "kind", "bug", "0.70", "today", "yes", "urgency", "Urgent", "nimble",
        ] {
            assert!(t.contains(needle), "{needle}:\n{t}");
        }
        assert!(!t.contains("schema_version"), "a table, not the raw JSON");
    }

    #[test]
    fn an_error_table_shows_the_kind_the_message_and_every_hop() {
        use magi_rs::decision::{Attempt, AttemptOutcome, Cause, DecisionError, Trace, Usage};
        let r = Err(DecisionError::ChainExhausted {
            trace: Trace {
                attempts: vec![Attempt {
                    model: "nimble".into(),
                    outcome: AttemptOutcome::Failed {
                        status: None,
                        cause: Cause::Timeout,
                        detail: None,
                    },
                    usage: Usage::default(),
                }],
                usage: Usage::default(),
            },
        });
        let t = super::render_decision_table(&r);
        for needle in ["decision_unavailable", "chain exhausted", "nimble: timeout"] {
            assert!(t.contains(needle), "{needle}:\n{t}");
        }
    }

    /// CP2 MS2 r1 (S22/REQ-D11): provider-sourced text in the table (legend names) is sanitized and
    /// redacted before it reaches the screen. Mutation-verified (T8 Paso 4).
    #[test]
    fn a_decide_file_within_the_cap_is_read_whole() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("request.json");
        std::fs::write(&path, b"12345").expect("write");
        let bytes = read_decide_file_bounded(&path, 5).expect("within the cap");
        assert_eq!(bytes, b"12345");
    }

    #[test]
    fn a_decide_file_over_the_cap_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("request.json");
        std::fs::write(&path, b"12345").expect("write");
        let err = read_decide_file_bounded(&path, 4).expect_err("over the cap");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            err.to_string().contains('4'),
            "the error names the limit: {err}"
        );
    }

    /// With `-q`, the rest of the line is the state text unless it is exactly `-i <one path>`.
    #[test]
    fn a_state_text_that_starts_with_the_request_flag_is_text() {
        let text = |t: &str| {
            Ok(super::TuiDecideCommand::QuestionsAndText {
                questions: "q.json".into(),
                text: t.into(),
            })
        };
        assert_eq!(
            super::parse_tui_decide("/decide -q q.json -i is a word"),
            text("-i is a word")
        );
        assert_eq!(super::parse_tui_decide("/decide -q q.json -i"), text("-i"));
        assert_eq!(
            super::parse_tui_decide("/decide -q q.json -i r.json"),
            Ok(super::TuiDecideCommand::RequestFileAndQuestions {
                request: "r.json".into(),
                questions: "q.json".into()
            })
        );
    }

    /// A client that blocks until released, to prove the caller is not held by the call.
    struct GatedClient(std::sync::Arc<tokio::sync::Notify>);

    #[async_trait::async_trait]
    impl DecisionClient for GatedClient {
        async fn decide(
            &self,
            _request: &magi_rs::decision::DecisionRequest,
        ) -> Result<magi_rs::decision::Decision, DecisionError> {
            self.0.notified().await;
            Err(DecisionError::ClientUnavailable {
                reason: "released".to_string(),
            })
        }
    }

    #[tokio::test]
    async fn the_spawned_decide_returns_before_the_call_finishes_and_replies_later() {
        let gate = std::sync::Arc::new(tokio::sync::Notify::new());
        let client: Arc<dyn DecisionClient> = Arc::new(GatedClient(gate.clone()));
        let (tx, mut rx) = mpsc::channel(4);
        let mut tasks = tokio::task::JoinSet::new();
        let cmd = super::TuiDecideCommand::Request(
            r#"{"state":"x","questions":{"q":{"type":"noul","instructions":"?"}}}"#.into(),
        );
        super::spawn_decide_reply(&mut tasks, cmd, Some(client), None, tx);
        assert!(rx.try_recv().is_err(), "no reply while the call is pending");
        gate.notify_one();
        let reply = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv())
            .await
            .expect("the reply arrives once the call finishes");
        assert!(matches!(reply, Some(AgentResponse::Error(_))), "{reply:?}");
    }

    /// A client whose call panics, to prove a crash still reaches the user.
    struct PanickingClient;

    #[async_trait::async_trait]
    impl DecisionClient for PanickingClient {
        async fn decide(
            &self,
            _request: &magi_rs::decision::DecisionRequest,
        ) -> Result<magi_rs::decision::Decision, DecisionError> {
            panic!("decision client crashed");
        }
    }

    #[tokio::test]
    async fn a_crashed_decide_task_still_tells_the_user() {
        let client: Arc<dyn DecisionClient> = Arc::new(PanickingClient);
        let (tx, mut rx) = mpsc::channel(4);
        let mut tasks = tokio::task::JoinSet::new();
        let cmd = super::TuiDecideCommand::Request(
            r#"{"state":"x","questions":{"q":{"type":"noul","instructions":"?"}}}"#.into(),
        );
        super::spawn_decide_reply(&mut tasks, cmd, Some(client), None, tx);
        let reply = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv())
            .await
            .expect("a crash must not leave the user without a reply");
        match reply {
            Some(AgentResponse::Error(text)) => {
                assert!(text.contains(super::DECIDE_CRASH_MESSAGE), "{text}")
            }
            other => panic!("expected an error reply, got {other:?}"),
        }
    }

    #[test]
    fn the_decide_arm_hands_the_call_to_a_task_instead_of_awaiting_it() {
        let source = production_source();
        let start = source
            .find("UiEvent::Decide(cmd) => {")
            .expect("the /decide arm moved — re-anchor this guard, do not delete it");
        let rest = &source[start..];
        let arm = &rest[..rest
            .find("UiEvent::Login => {")
            .expect("the /login arm follows")];
        assert!(
            arm.contains("spawn_decide_reply("),
            "the arm must spawn the call"
        );
        assert!(
            !arm.contains("tui_decide_reply("),
            "the arm must not await the reply inline"
        );
    }

    /// A client that must never be reached: the request fails before any call.
    struct UnreachedClient;

    #[async_trait::async_trait]
    impl DecisionClient for UnreachedClient {
        async fn decide(
            &self,
            _request: &magi_rs::decision::DecisionRequest,
        ) -> Result<magi_rs::decision::Decision, DecisionError> {
            Err(DecisionError::ClientUnavailable {
                reason: "unreached".to_string(),
            })
        }
    }

    #[tokio::test]
    async fn an_unreadable_decide_file_reply_keeps_the_reader_message() {
        let cmd = super::TuiDecideCommand::RequestFile(std::path::PathBuf::from("big.json"));
        let client = UnreachedClient;
        let reader = |_: &std::path::Path| -> io::Result<Vec<u8>> {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the file is larger than 4 bytes",
            ))
        };
        let reply = super::tui_decide_reply(&cmd, Some(&client), None, &reader).await;
        assert!(
            matches!(reply, AgentResponse::Error(ref m) if m.contains("larger than 4 bytes")),
            "the table names the limit: {reply:?}"
        );
    }

    #[test]
    fn the_decide_files_are_read_with_the_cli_input_cap() {
        let source = production_source();
        assert!(
            source.contains(
                "read_decide_file_bounded(p, magi_rs::headless::limits::MAX_INPUT_BYTES)"
            ),
            "/decide reads its files without the CLI's input bound"
        );
    }

    #[test]
    fn the_table_never_shows_credentials_inside_a_provider_url() {
        // Mutation g2 of T8: the URL-credential layer (redact_foreign_text) needs its own guard,
        // because the secret-pattern layer alone hides an sk- key but not a URL password.
        use magi_rs::decision::Answer;
        let password = "hunter2-plain-pass";
        let mut answers = std::collections::BTreeMap::new();
        answers.insert(
            "route".to_string(),
            Answer::Score {
                score: 0.0,
                legend: std::collections::BTreeMap::from([
                    (
                        "0".to_string(),
                        format!("https://user:{password}@example.com/v1"),
                    ),
                    ("1".to_string(), "Other".to_string()),
                ]),
                probabilities: std::collections::BTreeMap::from([
                    ("0".to_string(), 1.0),
                    ("1".to_string(), 0.0),
                ]),
                confidence: 1.0,
                provider_confidence: None,
            },
        );
        let t = super::render_decision_table(&Ok(magi_rs::decision::Decision {
            model: "nimble".into(),
            answers,
            trace: Default::default(),
        }));
        assert!(!t.contains(password), "{t}");
    }

    #[test]
    fn the_table_never_shows_provider_secrets_or_control_characters() {
        use magi_rs::decision::Answer;
        let planted = "sk-ant-api03-planted0123456789abcdefghij"; // allow-secret-scan
        let mut answers = std::collections::BTreeMap::new();
        answers.insert(
            "urgency".to_string(),
            Answer::Score {
                score: 0.0,
                legend: std::collections::BTreeMap::from([
                    ("0".to_string(), format!("\u{1b}[31m{planted}")),
                    ("1".to_string(), "Soon".to_string()),
                ]),
                probabilities: std::collections::BTreeMap::from([
                    ("0".to_string(), 1.0),
                    ("1".to_string(), 0.0),
                ]),
                confidence: 1.0,
                provider_confidence: None,
            },
        );
        let t = super::render_decision_table(&Ok(magi_rs::decision::Decision {
            model: "nimble".into(),
            answers,
            trace: Default::default(),
        }));
        assert!(!t.contains(planted), "{t}");
        assert!(
            !t.contains('\u{1b}'),
            "no terminal control sequence reaches the screen: {t}"
        );
    }

    /// Every parse error reaches the transcript with the same `System: ` prefix.
    #[test]
    fn every_decide_parse_error_message_carries_the_system_prefix() {
        for error in [
            super::TuiDecideParseError::Usage,
            super::TuiDecideParseError::NotADecideCommand,
            super::TuiDecideParseError::MissingFlagValue("-i"),
            super::TuiDecideParseError::UnsupportedFlag("--x".to_string()),
        ] {
            let message = super::decide_parse_error_message(&error);
            assert!(message.starts_with("System: "), "{message}");
        }
    }

    #[tokio::test]
    async fn without_a_client_decide_shows_the_build_error_with_its_remedy() {
        let cmd = super::TuiDecideCommand::Request(
            r#"{"state":"x","questions":{"q":{"type":"noul","instructions":"?"}}}"#.into(),
        );
        let build_error = DecisionError::MissingVaultEntry {
            entry: "DECISION_BASE_URL_USER",
        };
        let reply = super::tui_decide_reply(&cmd, None, Some(&build_error), &fs_with(&[])).await;
        assert!(
            matches!(
                reply,
                AgentResponse::Error(ref m)
                    if m.contains("missing_key")
                        && m.contains("vault set DECISION_BASE_URL_USER")
            ),
            "{reply:?}"
        );
    }

    #[tokio::test]
    async fn without_a_client_decide_answers_with_an_error() {
        let cmd = super::TuiDecideCommand::Request(
            r#"{"state":"x","questions":{"q":{"type":"noul","instructions":"?"}}}"#.into(),
        );
        let reply = super::tui_decide_reply(&cmd, None, None, &fs_with(&[])).await;
        assert!(
            matches!(reply, AgentResponse::Error(ref m) if m.contains("could not be built")),
            "{reply:?}"
        );
    }

    /// The help lists /decide (CRLF-safe source guard: the help lines are inline literals).
    #[test]
    fn the_help_lists_decide() {
        let src = include_str!("mod.rs").replace('\r', "");
        // [DR2-C3] search only the production part: the needle below also appears in THIS test's own source,
        // so searching the whole file matched itself and the guard could never fail.
        let production = src
            .split("\n#[cfg(test)]\nmod tests {")
            .next()
            .unwrap_or_default();
        assert!(
            production.contains("\"  /decide "),
            "the /help arm must document /decide"
        );
    }

    impl App {
        fn new_for_test() -> Self {
            let (event_tx, _e) = mpsc::channel(8);
            let (_r, response_rx) = mpsc::channel(8);
            let (_a, approval_rx) = mpsc::channel(8);
            App::new(event_tx, response_rx, approval_rx)
        }
        // [CP2 MS2 S2b loop 8] keeps the approval sender, so the drain path can be exercised.
        fn new_for_test_with_approvals() -> (Self, mpsc::Sender<crate::agent::ApprovalRequest>) {
            let (event_tx, _e) = mpsc::channel(8);
            let (_r, response_rx) = mpsc::channel(8);
            let (approval_tx, approval_rx) = mpsc::channel(8);
            (App::new(event_tx, response_rx, approval_rx), approval_tx)
        }
        fn last_message_text(&self) -> String {
            self.messages.last().cloned().unwrap_or_default()
        }
    }

    #[derive(Default)]
    struct FakeTuiRunner(
        std::sync::atomic::AtomicUsize,
        std::sync::Mutex<Option<magi_rs::review::input::ReviewInput>>,
    );

    /// The plan the two confirmation tests approve: 3 batches, the worst case of RV-S32.
    fn shown_plan() -> crate::tools::code_review::ReviewPlan {
        crate::tools::code_review::ReviewPlan::unchecked_for_test(
            magi_rs::review::input::ReviewInput::Commit(Some("approved".into())),
            3,
            42_030,
        )
    }
    impl FakeTuiRunner {
        fn calls(&self) -> usize {
            self.0.load(std::sync::atomic::Ordering::SeqCst)
        }
    }
    #[async_trait::async_trait]
    impl crate::tools::code_review::CodeReviewRunner for FakeTuiRunner {
        fn holds_review_stores(&self) -> bool {
            false
        }
        fn plan(
            &self,
            _input: &magi_rs::review::input::ReviewInput,
            _options: magi_rs::review::rules::ReviewOptions,
        ) -> Result<crate::tools::code_review::ReviewPlan, magi_rs::review::error::ReviewError>
        {
            Ok(crate::tools::code_review::ReviewPlan::unchecked_for_test(
                magi_rs::review::input::ReviewInput::Commit(Some("replanned".into())),
                3,
                42_030,
            ))
        }
        async fn run(
            &self,
            plan: crate::tools::code_review::ReviewPlan,
            _budget: crate::tools::code_review::ReviewBudget,
            _c: &tokio_util::sync::CancellationToken,
        ) -> Result<crate::tools::code_review::Rendered, magi_rs::review::error::ReviewError>
        {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            *self.1.lock().expect("lock") = Some(plan.into_input());
            Ok(crate::tools::code_review::Rendered {
                text: String::new(),
                json: serde_json::Value::Null,
                consult: serde_json::Value::Null,
                failure: None,
            })
        }
        fn stateless(
            &self,
        ) -> Result<
            Option<Arc<dyn crate::tools::code_review::CodeReviewRunner>>,
            magi_rs::review::error::ReviewError,
        > {
            // This double holds no stores: it is its own stateless runner, stated, not defaulted.
            Ok(None)
        }
    }

    #[test]
    fn no_memory_is_applied_in_the_tui_by_running_without_the_review_stores() {
        // [MAGI S6 MS3 loop6, R5 Melchior] The subcommand and the headless path drop the review
        // stores for `--no-memory`; the TUI parsed it and named it "not applied". It is applied
        // now: the command says so and runs on the runner's stateless twin.
        let cmd = parse_tui_code_review("/code-review src --no-memory").expect("parses");
        assert!(cmd.no_memory);
        assert!(cmd.ignored_flags.is_empty(), "{:?}", cmd.ignored_flags);
        struct WithStores(Arc<FakeTuiRunner>);
        #[async_trait::async_trait]
        impl crate::tools::code_review::CodeReviewRunner for WithStores {
            fn plan(
                &self,
                input: &magi_rs::review::input::ReviewInput,
                options: magi_rs::review::rules::ReviewOptions,
            ) -> Result<crate::tools::code_review::ReviewPlan, magi_rs::review::error::ReviewError>
            {
                self.0.plan(input, options)
            }
            async fn run(
                &self,
                plan: crate::tools::code_review::ReviewPlan,
                budget: crate::tools::code_review::ReviewBudget,
                c: &tokio_util::sync::CancellationToken,
            ) -> Result<crate::tools::code_review::Rendered, magi_rs::review::error::ReviewError>
            {
                self.0.run(plan, budget, c).await
            }
            fn stateless(
                &self,
            ) -> Result<
                Option<Arc<dyn crate::tools::code_review::CodeReviewRunner>>,
                magi_rs::review::error::ReviewError,
            > {
                Ok(Some(
                    Arc::clone(&self.0) as Arc<dyn crate::tools::code_review::CodeReviewRunner>
                ))
            }
        }
        let stateless = Arc::new(FakeTuiRunner::default());
        let session: Arc<dyn crate::tools::code_review::CodeReviewRunner> =
            Arc::new(WithStores(Arc::clone(&stateless)));
        let chosen = runner_for_command(&cmd, Arc::clone(&session)).expect("runner");
        let as_ptr =
            |r: &Arc<dyn crate::tools::code_review::CodeReviewRunner>| Arc::as_ptr(r).cast::<()>();
        assert_eq!(
            as_ptr(&chosen),
            Arc::as_ptr(&stateless).cast::<()>(),
            "--no-memory runs on the stateless runner"
        );
        let with = runner_for_command(&TuiCodeReviewCommand::default(), Arc::clone(&session))
            .expect("runner");
        assert_eq!(
            as_ptr(&with),
            as_ptr(&session),
            "without the flag, the session's"
        );
    }

    #[test]
    fn a_stateless_runner_that_cannot_be_built_refuses_the_review() {
        // [MAGI S6 MS3 loop15, R5b Melchior] `--no-memory` never falls back to the runner with
        // its stores: a build error is the command's error, and without the flag the same
        // runner is used, its `stateless` never asked.
        struct Refusing(FakeTuiRunner);
        #[async_trait::async_trait]
        impl crate::tools::code_review::CodeReviewRunner for Refusing {
            fn plan(
                &self,
                input: &magi_rs::review::input::ReviewInput,
                options: magi_rs::review::rules::ReviewOptions,
            ) -> Result<crate::tools::code_review::ReviewPlan, magi_rs::review::error::ReviewError>
            {
                self.0.plan(input, options)
            }
            async fn run(
                &self,
                plan: crate::tools::code_review::ReviewPlan,
                budget: crate::tools::code_review::ReviewBudget,
                c: &tokio_util::sync::CancellationToken,
            ) -> Result<crate::tools::code_review::Rendered, magi_rs::review::error::ReviewError>
            {
                self.0.run(plan, budget, c).await
            }
            fn stateless(
                &self,
            ) -> Result<
                Option<Arc<dyn crate::tools::code_review::CodeReviewRunner>>,
                magi_rs::review::error::ReviewError,
            > {
                Err(magi_rs::review::error::ReviewError::Io("no twin".into()))
            }
        }
        let session: Arc<dyn crate::tools::code_review::CodeReviewRunner> =
            Arc::new(Refusing(FakeTuiRunner::default()));
        let cmd = parse_tui_code_review("/code-review src --no-memory").expect("parses");
        assert!(matches!(
            runner_for_command(&cmd, Arc::clone(&session)),
            Err(magi_rs::review::error::ReviewError::Io(_))
        ));
        let plain = parse_tui_code_review("/code-review src").expect("parses");
        assert!(runner_for_command(&plain, session).is_ok());
    }

    #[test]
    fn a_runner_without_stores_is_used_as_it_is() {
        // [MAGI S6 MS3 loop14, R5b Melchior] The trait's contract, `Ok(None)` = "already
        // stateless, use it as it is": with `--no-memory`, a runner that states `Ok(None)` is
        // the runner chosen, not an error and not a rebuilt twin (the trait default no longer
        // says it for a runner: `a_runner_that_never_declared_its_stateless_form_refuses`).
        let cmd = parse_tui_code_review("/code-review src --no-memory").expect("parses");
        let session: Arc<dyn crate::tools::code_review::CodeReviewRunner> =
            Arc::new(FakeTuiRunner::default());
        assert!(session.stateless().expect("default").is_none());
        let chosen = runner_for_command(&cmd, Arc::clone(&session)).expect("runner");
        assert_eq!(
            Arc::as_ptr(&chosen).cast::<()>(),
            Arc::as_ptr(&session).cast::<()>()
        );
    }

    #[test]
    fn parse_tui_code_review_reads_the_same_flags_as_the_subcommand() {
        assert!(matches!(
            parse_tui_code_review("/code-review"),
            Ok(TuiCodeReviewCommand { .. })
        ));
        // [CP2 MS2 S2b loop 8] `code-review` is clap's program name: a bare command is HEAD, not a path of that name.
        let bare = parse_tui_code_review("/code-review").expect("parses");
        assert_eq!(bare, TuiCodeReviewCommand::default());
        assert_ne!(
            parse_tui_code_review("/code-review src").expect("parses"),
            bare
        );
        // [RED-DRYRUN 2026-10-17, D28] `matches!(.., Err(_))` is clippy::redundant_pattern_matching.
        assert!(parse_tui_code_review("/code-review src --uncommitted").is_err());
    }

    /// A runner whose review renders `REPORT-BODY` and whose post-report work warns, or whose
    /// review fails with a secret-shaped error.
    struct WarningRunner {
        fail: bool,
    }
    #[async_trait::async_trait]
    impl crate::tools::code_review::CodeReviewRunner for WarningRunner {
        fn plan(
            &self,
            _input: &magi_rs::review::input::ReviewInput,
            _options: magi_rs::review::rules::ReviewOptions,
        ) -> Result<crate::tools::code_review::ReviewPlan, magi_rs::review::error::ReviewError>
        {
            Ok(shown_plan())
        }
        async fn run(
            &self,
            _plan: crate::tools::code_review::ReviewPlan,
            _budget: crate::tools::code_review::ReviewBudget,
            _c: &tokio_util::sync::CancellationToken,
        ) -> Result<crate::tools::code_review::Rendered, magi_rs::review::error::ReviewError>
        {
            if self.fail {
                return Err(magi_rs::review::error::ReviewError::Io(
                    concat!("cannot read ghp_", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA").into(), // allow-secret-scan
                ));
            }
            Ok(crate::tools::code_review::Rendered {
                text: "REPORT-BODY".into(),
                json: serde_json::Value::Null,
                consult: serde_json::Value::Null,
                failure: None,
            })
        }
        fn has_after_report(&self) -> bool {
            true
        }
        fn after_report(&self) -> Option<crate::tools::code_review::PostReport> {
            Some(Box::new(|_, _| Some("HISTORY-WARNING".to_string())))
        }
    }

    #[tokio::test]
    async fn failed_review_still_drains() {
        // MAGI FIX (MS3 §6 loop11): the error arm skipped the post-report work, so a shared
        // runner's queued history from an earlier review waited on a success that may not come.
        let mut app = App::new_for_test();
        app.begin_code_review_confirmation(
            TuiCodeReviewCommand::default(),
            Arc::new(WarningRunner { fail: true }),
            shown_plan(),
        );
        let review = app.approve_code_review().expect("pending");
        app.run_approved_code_review(review).await;
        assert!(app.messages.iter().any(|m| m.contains("HISTORY-WARNING")));
    }

    #[tokio::test]
    async fn a_post_report_warning_is_added_after_the_report_never_in_its_place() {
        // [MAGI S6 MS3 loop5, R5 Caspar] The history warning goes through `apply_response` as an
        // `Error`; that arm appends a line, so the report shown just before stays on screen.
        let mut app = App::new_for_test();
        app.begin_code_review_confirmation(
            TuiCodeReviewCommand::default(),
            Arc::new(WarningRunner { fail: false }),
            shown_plan(),
        );
        let review = app.approve_code_review().expect("pending");
        app.run_approved_code_review(review).await;
        let report = app
            .messages
            .iter()
            .position(|m| m.contains("REPORT-BODY"))
            .expect("the report is on screen");
        let warning = app
            .messages
            .iter()
            .position(|m| m.contains("HISTORY-WARNING"))
            .expect("the warning is on screen");
        assert!(report < warning, "{:?}", app.messages);
    }

    #[test]
    fn error_text_strips_then_masks() {
        // MAGI FIX (MS3 §6 loop11): masked before `sanitize_text`, a control byte inside a key
        // hid it from the detector and the key reached the transcript whole.
        let key = concat!("sk-ant-api03-", "AAAAAAAAAA\u{1b}AAAAAAAAAA"); // allow-secret-scan
        let text = code_review_error_text(&format!("cannot read {key}"));
        assert!(!text.contains("AAAAAAAAAAAAAAAAAAAA"), "{text}");
        // [MAGI S6 MS3 loop17, R5b] The non-secret fragment survives, and no control character
        // does: a guard that blanked the whole line would also pass the line above.
        assert!(text.contains("cannot read"), "{text}");
        assert!(!text.chars().any(char::is_control), "{text:?}");
    }

    #[tokio::test]
    async fn the_report_is_on_screen_before_the_post_report_drain_starts() {
        // [MAGI S6 MS3 loop17, R5b Balthasar] The drain waits up to the post-report bound with
        // no key read; the report must already be delivered (the caller redraws between the two)
        // and the wait is announced.
        let mut app = App::new_for_test();
        app.begin_code_review_confirmation(
            TuiCodeReviewCommand::default(),
            Arc::new(WarningRunner { fail: false }),
            shown_plan(),
        );
        let review = app.approve_code_review().expect("pending");
        let drain = app.run_review_only(review).await;
        let before = app.messages.join("\n");
        assert!(before.contains("REPORT-BODY"), "{before}");
        assert!(!before.contains("HISTORY-WARNING"), "{before}");
        app.announce_code_review_follow_up(&drain);
        app.drain_code_review_follow_up(drain).await;
        let after = app.messages.join("\n");
        assert!(after.contains(CODE_REVIEW_SAVING), "{after}");
        assert!(after.contains("HISTORY-WARNING"), "{after}");
    }

    #[tokio::test]
    async fn the_saving_notice_is_in_the_transcript_before_the_wait_starts() {
        // [MAGI S6 MS3 loop18, R5b] The notice was pushed inside the awaited drain, so no frame
        // could show it during the wait. It is announced synchronously first, the event loop
        // draws, and only then is the bounded wait awaited.
        let mut app = App::new_for_test();
        app.begin_code_review_confirmation(
            TuiCodeReviewCommand::default(),
            Arc::new(WarningRunner { fail: false }),
            shown_plan(),
        );
        let review = app.approve_code_review().expect("pending");
        let drain = app.run_review_only(review).await;
        app.announce_code_review_follow_up(&drain);
        let announced = app.messages.join("\n");
        assert!(announced.contains(CODE_REVIEW_SAVING), "{announced}");
        assert!(!announced.contains("HISTORY-WARNING"), "{announced}");
        app.drain_code_review_follow_up(drain).await;
        let all = app.messages.join("\n");
        assert_eq!(all.matches(CODE_REVIEW_SAVING).count(), 1, "{all}");
    }

    #[test]
    fn the_event_loop_draws_between_the_announcement_and_the_wait() {
        // [MAGI S6 MS3 loop18, R5b] Source guardian: the frame that shows the notice sits
        // between the two calls.
        let src = include_str!("mod.rs").replace('\r', "");
        let announce = src
            .find(concat!("app.announce_code_review", "_follow_up(&drain);"))
            .expect("the loop announces");
        let wait = src
            .find(concat!("app.drain_code_review", "_follow_up(drain).await;"))
            .expect("the loop waits");
        let between = &src[announce..wait];
        assert!(between.contains("terminal.draw("), "{between}");
    }

    #[test]
    fn plan_refusal_is_masked() {
        // [MAGI S6 MS3 loop8, R5 Melchior] The plan arm redacted URL credentials only; a token in
        // a path, ref or git output reached the transcript.
        let token = concat!("ghp_", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"); // allow-secret-scan
        let text = code_review_error_text(&format!("cannot read docs/{token}.md"));
        assert!(
            !text.contains(token) && text.contains("cannot read"),
            "{text}"
        );
    }

    #[tokio::test]
    async fn a_failed_tui_review_writes_its_error_with_its_secrets_masked() {
        // [MAGI S6 MS3 loop5, R5 Melchior] The error line went through URL redaction alone; the
        // tool path masks the same errors with the RV22 detector (`egress_text`).
        let mut app = App::new_for_test();
        app.begin_code_review_confirmation(
            TuiCodeReviewCommand::default(),
            Arc::new(WarningRunner { fail: true }),
            shown_plan(),
        );
        let review = app.approve_code_review().expect("pending");
        app.run_approved_code_review(review).await;
        let all = app.messages.join("\n");
        assert!(all.contains("cannot read"), "{all}");
        assert!(!all.contains("ghp_AAAA"), "{all}");
    }

    #[tokio::test]
    async fn without_y_the_tui_never_starts_the_review() {
        // The pending confirmation is answered with 'c': the runner is never called and the transcript says so.
        let mut app = App::new_for_test();
        let runner = Arc::new(FakeTuiRunner::default());
        app.begin_code_review_confirmation(
            TuiCodeReviewCommand::default(),
            runner.clone(),
            shown_plan(),
        );
        app.answer_code_review_confirmation(false).await;
        assert_eq!(runner.calls(), 0);
        assert!(
            app.last_message_text().contains("cancelled"),
            "{}",
            app.last_message_text()
        );
    }

    #[tokio::test]
    async fn the_running_notice_is_on_screen_before_the_review_runs() {
        // [MAGI §6 MS2 E loop 1] the review holds the event loop until it ends: the notice that
        // it cannot be cancelled must be in the transcript when the screen is drawn, before it.
        let mut app = App::new_for_test();
        let runner = Arc::new(FakeTuiRunner::default());
        app.begin_code_review_confirmation(
            TuiCodeReviewCommand::default(),
            runner.clone(),
            shown_plan(),
        );
        let approved = app.approve_code_review().expect("a pending review");
        assert_eq!(runner.calls(), 0, "nothing runs before the draw");
        assert!(
            app.last_message_text().contains(CODE_REVIEW_RUNNING),
            "{}",
            app.last_message_text()
        );
        drop(approved);
    }

    #[tokio::test]
    async fn with_y_the_tui_runs_the_review_once() {
        // [CP2 MS2 S2b loop 6] the positive path: 'y' calls the runner exactly once; a second 'y' has nothing pending.
        let mut app = App::new_for_test();
        let runner = Arc::new(FakeTuiRunner::default());
        app.begin_code_review_confirmation(
            TuiCodeReviewCommand::default(),
            runner.clone(),
            shown_plan(),
        );
        app.answer_code_review_confirmation(true).await;
        assert_eq!(runner.calls(), 1);
        app.answer_code_review_confirmation(true).await;
        assert_eq!(runner.calls(), 1);
    }

    #[tokio::test]
    async fn with_y_the_tui_runs_the_plan_it_showed() {
        // What the confirmation showed is what runs: the approved plan, never a new one.
        let mut app = App::new_for_test();
        let runner = Arc::new(FakeTuiRunner::default());
        app.begin_code_review_confirmation(
            TuiCodeReviewCommand::default(),
            runner.clone(),
            shown_plan(),
        );
        app.answer_code_review_confirmation(true).await;
        assert_eq!(
            runner.1.lock().expect("lock").clone(),
            Some(magi_rs::review::input::ReviewInput::Commit(Some(
                "approved".into()
            )))
        );
    }

    #[test]
    fn an_unavailable_review_says_why_and_that_a_restart_brings_it_back() {
        // [MAGI §6 MS2 E loop 1] the runner is built once at startup; "see the startup notices"
        // pointed at notices that did not carry the reason, and a /login does not rebuild it.
        let text = code_review_unavailable_message(Some("code review unavailable: no trio"));
        assert!(text.contains("no trio"), "{text}");
        assert!(text.contains("restart"), "{text}");
        assert!(text.contains("/login"), "{text}");
        assert!(code_review_unavailable_message(None).contains("restart"));
    }

    /// Records the options of every plan it is asked for.
    #[derive(Default)]
    struct OptionsRecorder {
        seen: std::sync::Mutex<Vec<magi_rs::review::rules::ReviewOptions>>,
    }
    #[async_trait::async_trait]
    impl crate::tools::code_review::CodeReviewRunner for OptionsRecorder {
        fn plan(
            &self,
            input: &magi_rs::review::input::ReviewInput,
            options: magi_rs::review::rules::ReviewOptions,
        ) -> Result<crate::tools::code_review::ReviewPlan, magi_rs::review::error::ReviewError>
        {
            self.seen.lock().expect("lock").push(options);
            Ok(crate::tools::code_review::ReviewPlan::unchecked_for_test(
                input.clone(),
                1,
                1,
            ))
        }
        async fn run(
            &self,
            _plan: crate::tools::code_review::ReviewPlan,
            _budget: crate::tools::code_review::ReviewBudget,
            _c: &tokio_util::sync::CancellationToken,
        ) -> Result<crate::tools::code_review::Rendered, magi_rs::review::error::ReviewError>
        {
            Err(magi_rs::review::error::ReviewError::Io("unused".into()))
        }
        fn holds_review_stores(&self) -> bool {
            false
        }
    }

    /// A canonical workspace with `docs/s.toml` and `docs/cli.toml`, and its rules config whose
    /// toml names `docs/s.toml`.
    fn tui_rules() -> (
        tempfile::TempDir,
        crate::tools::code_review::ReviewRulesConfig,
    ) {
        let tmp = tempfile::tempdir().expect("tmp");
        let ws = dunce::canonicalize(tmp.path()).expect("canonical");
        std::fs::create_dir_all(ws.join("docs")).expect("docs");
        for name in ["s.toml", "cli.toml"] {
            std::fs::write(
                ws.join("docs").join(name),
                "[[suppress]]\nfile = \"src/a.rs\"\nline = 1\nreason = \"ratified\"\n",
            )
            .expect("write");
        }
        let section: magi_rs::review::config::CodeReviewSection = toml::from_str(
            "model = \"g\"\nmin_confidence = 0.5\nsuppress_file = \"docs/s.toml\"\n",
        )
        .expect("section");
        (
            tmp,
            crate::tools::code_review::ReviewRulesConfig::new(ws, section),
        )
    }

    #[test]
    fn the_tui_applies_the_context_and_suppress_options() {
        let cmd = parse_tui_code_review(
            "/code-review --context docs/c.md --suppress docs/s.toml --uncommitted",
        )
        .expect("parses");
        assert_eq!(
            cmd.context.as_deref(),
            Some(std::path::Path::new("docs/c.md"))
        );
        assert_eq!(
            cmd.suppress.as_deref(),
            Some(std::path::Path::new("docs/s.toml"))
        );
        assert_eq!(cmd.input, magi_rs::review::input::ReviewInput::Uncommitted);
        assert!(cmd.ignored_flags.is_empty(), "{:?}", cmd.ignored_flags);
    }

    #[test]
    fn a_tui_review_plans_with_what_the_toml_and_its_flags_resolve_to() {
        // C-S10 (TUI side): the session's toml applies; `--suppress` replaces it for one review.
        let (_tmp, rules) = tui_rules();
        let recorder = Arc::new(OptionsRecorder::default());
        let bare = parse_tui_code_review("/code-review").expect("parses");
        plan_tui_code_review(&bare, recorder.clone(), &rules).expect("plans");
        let flagged =
            parse_tui_code_review("/code-review --suppress docs/cli.toml").expect("parses");
        plan_tui_code_review(&flagged, recorder.clone(), &rules).expect("plans");
        let seen = recorder.seen.lock().expect("lock").clone();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], rules.resolve(None, None).expect("toml"));
        assert_eq!(
            seen[1].suppressions.as_ref().expect("loaded").path(),
            "docs/cli.toml"
        );
    }

    #[test]
    fn a_tui_rules_path_outside_the_workspace_is_refused_before_any_plan() {
        let (_tmp, rules) = tui_rules();
        let recorder = Arc::new(OptionsRecorder::default());
        let cmd = parse_tui_code_review("/code-review --context ../x.md").expect("parses");
        let planned = plan_tui_code_review(&cmd, recorder.clone(), &rules);
        assert!(
            matches!(
                planned,
                Err(magi_rs::review::error::ReviewError::RulesFile {
                    key: "--context",
                    ..
                })
            ),
            "{:?}",
            planned.err()
        );
        assert!(
            recorder.seen.lock().expect("lock").is_empty(),
            "nothing was planned"
        );
    }

    #[test]
    fn every_review_flag_is_applied_refused_or_named_inert() {
        // [MAGI §6 MS2 E loop 2] a flag added to `CodeReviewArgs` that the TUI neither applies
        // nor names would be ignored in silence. [MAGI S6 loop 3, E4] the inert list is derived
        // from clap, so this pins the applied list and the spellings the derivation yields.
        use clap::Args as _;
        let command = crate::CodeReviewArgs::augment_args(clap::Command::new("code-review"));
        let ids: Vec<String> = command
            .get_arguments()
            .map(|a| a.get_id().as_str().to_string())
            .collect();
        let derived = tui_inert_flags(&command);
        let spellings: Vec<&str> = derived.iter().map(|(_, s)| s.as_str()).collect();
        assert_eq!(
            spellings,
            [
                "-o",
                "--output-format",
                "--no-clobber",
                "--log-level",
                "--log-dir",
                "--auto",
                "--full-auto",
                "--structured-verdicts"
            ]
        );
        let inert: Vec<&str> = derived.iter().map(|(id, _)| id.as_str()).collect();
        for id in &ids {
            let known = TUI_APPLIED_ARGS.contains(&id.as_str())
                || inert.contains(&id.as_str())
                || id == TUI_WORKDIR_ARG;
            assert!(
                known,
                "`{id}` is neither applied, refused nor named inert by the TUI"
            );
        }
        // And the other way: a renamed flag must not leave a stale entry that names nothing.
        for id in TUI_APPLIED_ARGS
            .iter()
            .chain(&inert)
            .chain(&[TUI_WORKDIR_ARG])
        {
            assert!(
                ids.iter().any(|i| i == id),
                "`{id}` is not a code-review flag"
            );
        }
    }

    #[test]
    fn an_unavailable_review_message_is_sanitized_like_its_siblings() {
        // [MAGI §6 MS2 E loop 2] the parse-error and plan-error replies pass through
        // `Agent::sanitize_text`; the unavailable reply carries a build error too.
        let text = code_review_unavailable_message(Some("no trio\u{1b}[31m: red\u{7}"));
        assert!(text.contains("no trio"), "{text:?}");
        assert!(!text.contains('\u{1b}'), "{text:?}");
        assert!(!text.contains('\u{7}'), "{text:?}");
    }

    #[test]
    fn the_tui_command_parses_every_review_flag_of_the_subcommand() {
        // [CP2 MS2 S2b loop 6] RV18 «los mismos argumentos»: the TUI parses through the subcommand's own clap args.
        // `-w` left out: the TUI refuses it (`the_tui_refuses_a_workdir_and_names_the_flags_it_does_not_apply`).
        let all = "/code-review src --timeout 600 -o r.json --output-format json --no-clobber --log-level debug \
                   --log-dir logs --auto --no-memory --structured-verdicts";
        assert!(
            parse_tui_code_review(all).is_ok(),
            "{:?}",
            parse_tui_code_review(all).err()
        );
        assert!(parse_tui_code_review("/code-review --full-auto").is_ok());
        assert!(parse_tui_code_review("/code-review --allow-system-override").is_err());
    }

    #[test]
    fn the_tui_refuses_a_workdir_and_names_the_flags_it_does_not_apply() {
        // The TUI reviews its own workspace: `-w` would review and send code other than asked.
        for argv in ["/code-review -w . src", "/code-review --workdir=../other"] {
            match parse_tui_code_review(argv) {
                Err(TuiCodeReviewParseError::Invalid(m)) => {
                    assert!(m.contains("this session's workspace"), "{m}");
                }
                other => panic!("{argv}: {other:?}"),
            }
        }
        // The other inert flags parse, and are named: nothing is ignored in silence.
        let cmd = parse_tui_code_review("/code-review src -o r.json --auto --log-level debug")
            .expect("parses");
        assert_eq!(cmd.ignored_flags, vec!["-o", "--log-level", "--auto"]);
        let mut app = App::new_for_test();
        app.begin_code_review_confirmation(cmd, Arc::new(FakeTuiRunner::default()), shown_plan());
        let shown = app.messages.join("\n");
        assert!(
            shown.contains("Accepted but not applied in the TUI: -o, --log-level, --auto"),
            "{shown}"
        );
        assert!(
            shown.contains(
                "the review runs on this session's workspace and the report goes to the transcript."
            ),
            "{shown}"
        );
        let mut plain = App::new_for_test();
        plain.begin_code_review_confirmation(
            TuiCodeReviewCommand::default(),
            Arc::new(FakeTuiRunner::default()),
            shown_plan(),
        );
        assert!(
            !plain.messages.join("\n").contains("not applied"),
            "{:?}",
            plain.messages
        );
    }

    #[test]
    fn only_a_default_value_counts_as_not_given() {
        // E6 (MAGI S6 loop 3): a value clap filled in by default is not the user's; anything else is.
        let command = clap::Command::new("t")
            .arg(clap::Arg::new("d").long("d").default_value("x"))
            .arg(clap::Arg::new("c").long("c"));
        let defaulted = command.clone().try_get_matches_from(["t"]).expect("parses");
        assert!(!was_given(&defaulted, "d"));
        assert!(!was_given(&defaulted, "c"));
        let typed = command
            .try_get_matches_from(["t", "--d", "y", "--c", "z"])
            .expect("parses");
        assert!(was_given(&typed, "d"));
        assert!(was_given(&typed, "c"));
    }

    #[test]
    fn any_whitespace_after_the_command_word_starts_its_arguments() {
        // E5 (MAGI S6 loop 3): a tab (or other Unicode space) after `/code-review` made the line
        // a chat message to the model instead of the command.
        for line in ["/code-review\tsrc", "/code-review\u{3000}src"] {
            assert_eq!(
                parse_tui_code_review(line).map(|c| c.input),
                Ok(magi_rs::review::input::ReviewInput::File("src".into())),
                "{line:?}"
            );
        }
        assert_eq!(
            parse_tui_code_review("/code-reviewx"),
            Err(TuiCodeReviewParseError::NotACodeReviewCommand)
        );
    }

    #[test]
    fn a_clap_error_keeps_every_line_and_help_is_shown_as_help() {
        // E3 (MAGI S6 loop 3): clap's tips and usage follow its first line; cutting them left
        // the user without the hint, and `--help` came back as a one-line error.
        match parse_tui_code_review("/code-review --bogus") {
            Err(TuiCodeReviewParseError::Invalid(m)) => {
                assert!(m.contains("--bogus"), "{m}");
                assert!(m.contains("Usage:"), "{m}");
            }
            other => panic!("{other:?}"),
        }
        for argv in ["/code-review --help", "/code-review -h"] {
            match parse_tui_code_review(argv) {
                Err(TuiCodeReviewParseError::Help(h)) => {
                    assert!(h.contains("--uncommitted"), "{h}");
                    // [MAGI S6 loop 4, E2-4] clap's help lists `-w`, which the TUI refuses:
                    // the reply says so instead of advertising a flag that cannot be used.
                    assert!(h.contains("In the TUI, -w/--workdir is refused"), "{h}");
                }
                other => panic!("{argv}: {other:?}"),
            }
        }
    }

    #[test]
    fn the_confirmation_shows_the_timeout_cap_the_run_will_obey() {
        // E2 (MAGI S6 loop 3): with `--timeout` the run is capped at that total (RV06), so the
        // consent text states the cap the approved run obeys, not a worst case it cannot reach.
        let mut app = App::new_for_test();
        let capped = TuiCodeReviewCommand {
            timeout: Some(600),
            ..TuiCodeReviewCommand::default()
        };
        app.begin_code_review_confirmation(
            capped,
            Arc::new(FakeTuiRunner::default()),
            shown_plan(),
        );
        let shown = app.messages.join("\n");
        assert!(shown.contains("at most 600 s"), "{shown}");
        assert!(shown.contains("--timeout"), "{shown}");
        assert!(shown.contains("maximum"), "{shown}");
        // [MAGI S6 loop 4, E2-1] RV18: the unconditional worst case is always shown, labelled
        // as the maximum, with the --timeout cap stated apart (this assertion was negated).
        assert!(
            shown.contains("worst case 42030 s, the maximum with every retry and rotation"),
            "{shown}"
        );
        assert!(!shown.contains("without it"), "{shown}");
        // A cap above the worst case does not bind: the worst case is still the maximum.
        let mut loose = App::new_for_test();
        let generous = TuiCodeReviewCommand {
            timeout: Some(100_000),
            ..TuiCodeReviewCommand::default()
        };
        loose.begin_code_review_confirmation(
            generous,
            Arc::new(FakeTuiRunner::default()),
            shown_plan(),
        );
        let shown = loose.messages.join("\n");
        assert!(shown.contains("worst case 42030 s"), "{shown}");
    }

    #[test]
    fn the_tui_confirmation_shows_the_worst_case_labelled_as_a_maximum() {
        let text = tui_code_review_confirmation(3, 2, 2335);
        assert!(text.contains("3 batches"), "{text}");
        assert!(text.contains("42030"), "{text}");
        assert!(text.contains("maximum"), "{text}");
        assert!(text.contains("not the expected duration"), "{text}"); // [CP2 MS2 S2 loop 4] RV18: an upper bound, said as such
    }

    #[test]
    fn the_approval_prompt_shows_the_tool_detail() {
        // [CP2 MS2 S2b loop 8] C-8/RV17: the batches and the worst case reach the transcript before 'y'.
        let (mut app, approvals) = App::new_for_test_with_approvals();
        let (tx, _rx) = tokio::sync::oneshot::channel();
        approvals
            .try_send(crate::agent::ApprovalRequest {
                tool_name: "code-review".into(),
                input: serde_json::json!({"path": "src"}),
                tx,
                detail: Some("3 batches; worst case 42030 s".into()),
            })
            .expect("queued");
        drain_approval_requests(&mut app);
        assert!(
            app.messages
                .iter()
                .any(|m| m.contains("3 batches; worst case 42030 s")),
            "{:?}",
            app.messages
        );
    }

    #[test]
    fn the_tool_detail_is_sanitized_before_it_is_shown() {
        // [MAGI S6 loop 4, E2-3] any tool may fill `detail`; the TUI is its display sink, so
        // escapes and control characters are stripped there like every other reply.
        let (mut app, approvals) = App::new_for_test_with_approvals();
        let _answer = drain_one_approval(
            &mut app,
            &approvals,
            Some("3 batches\u{1b}[31m; worst case\u{7} 42030 s".into()),
        );
        let shown = app.messages.join("\n");
        assert!(shown.contains("3 batches"), "{shown:?}");
        assert!(!shown.contains('\u{1b}'), "{shown:?}");
        assert!(!shown.contains('\u{7}'), "{shown:?}");
    }

    #[test]
    fn the_tool_detail_comes_before_the_key_prompt() {
        // [MAGI §6 MS2 E loop 1] the cost (batches, worst case) is read before the keys to answer.
        let (mut app, approvals) = App::new_for_test_with_approvals();
        let (tx, _rx) = tokio::sync::oneshot::channel();
        approvals
            .try_send(crate::agent::ApprovalRequest {
                tool_name: "code-review".into(),
                input: serde_json::json!({"path": "src"}),
                tx,
                detail: Some("3 batches; worst case 42030 s".into()),
            })
            .expect("queued");
        drain_approval_requests(&mut app);
        let at = |needle: &str| app.messages.iter().position(|m| m.contains(needle));
        let (detail, keys) = (at("3 batches"), at("Press 'y' to approve"));
        assert!(
            detail.is_some() && keys.is_some() && detail < keys,
            "{:?}",
            app.messages
        );
    }

    /// Queues and drains one tool approval request; returns the receiver of its answer.
    fn drain_one_approval(
        app: &mut App,
        approvals: &tokio::sync::mpsc::Sender<crate::agent::ApprovalRequest>,
        detail: Option<String>,
    ) -> tokio::sync::oneshot::Receiver<bool> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        approvals
            .try_send(crate::agent::ApprovalRequest {
                tool_name: "bash".into(),
                input: serde_json::json!({"command": "ls"}),
                tx,
                detail,
            })
            .expect("queued");
        drain_approval_requests(app);
        rx
    }

    #[test]
    fn the_prompt_keys_route_a_review_confirmation() {
        // [MAGI S6 loop 4, E2-5] the routing `run_app` applies: any other key keeps the
        // confirmation waiting, 'y' hands the approved plan back to run, nothing runs before.
        let mut app = App::new_for_test();
        let runner = Arc::new(FakeTuiRunner::default());
        app.begin_code_review_confirmation(
            TuiCodeReviewCommand::default(),
            runner.clone(),
            shown_plan(),
        );
        assert!(matches!(
            app.answer_prompt_key(KeyCode::Char('x')),
            PromptKey::Handled
        ));
        assert!(app.pending_code_review.is_some());
        assert!(matches!(
            app.answer_prompt_key(KeyCode::Char('y')),
            PromptKey::RunCodeReview(_)
        ));
        assert!(app.messages.iter().any(|m| m == "User: Approved"));
        assert!(app.pending_code_review.is_none());
        assert_eq!(runner.calls(), 0);
        // Answered: the next key is ordinary input again.
        assert!(matches!(
            app.answer_prompt_key(KeyCode::Char('y')),
            PromptKey::NoPrompt
        ));
    }

    #[test]
    fn a_tool_approval_waits_while_a_review_confirmation_is_on_screen() {
        // [MAGI S6 loop 4, E2-2 + security review] both prompts wait on y/c, and a key answers
        // only the prompt on screen when it was pressed. An approval that arrives while the
        // confirmation waits stays queued: 'y' answers the confirmation and never approves a
        // tool the user did not see. Once the confirmation is answered the approval is shown.
        let (mut app, approvals) = App::new_for_test_with_approvals();
        let runner = Arc::new(FakeTuiRunner::default());
        app.begin_code_review_confirmation(
            TuiCodeReviewCommand::default(),
            runner.clone(),
            shown_plan(),
        );
        let mut answer = drain_one_approval(&mut app, &approvals, None);
        assert!(app.pending_approval.is_none(), "{:?}", app.messages);
        assert!(
            !app.messages.iter().any(|m| m.contains("APPROVAL REQUIRED")),
            "{:?}",
            app.messages
        );
        assert!(matches!(
            app.answer_prompt_key(KeyCode::Char('c')),
            PromptKey::Handled
        ));
        assert!(app.pending_code_review.is_none());
        assert_eq!(
            answer.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty),
            "the key meant for the confirmation answered the approval"
        );
        // Answered: the queued approval is drained and shown, and the next key is its own.
        drain_approval_requests(&mut app);
        assert!(app.pending_approval.is_some(), "{:?}", app.messages);
        assert!(app
            .messages
            .iter()
            .any(|m| m.contains("APPROVAL REQUIRED: Execute bash?")));
        assert_eq!(runner.calls(), 0);
    }

    #[test]
    fn the_prompt_keys_answer_a_tool_approval() {
        // [MAGI S6 loop 4, E2-5] 'y' approves, 'Esc' denies, any other key keeps it waiting.
        let (mut app, approvals) = App::new_for_test_with_approvals();
        let mut approved = drain_one_approval(&mut app, &approvals, None);
        assert!(matches!(
            app.answer_prompt_key(KeyCode::Char('x')),
            PromptKey::Handled
        ));
        assert!(app.pending_approval.is_some());
        assert!(matches!(
            app.answer_prompt_key(KeyCode::Char('y')),
            PromptKey::Handled
        ));
        assert_eq!(approved.try_recv(), Ok(true));
        let mut denied = drain_one_approval(&mut app, &approvals, None);
        assert!(matches!(
            app.answer_prompt_key(KeyCode::Esc),
            PromptKey::Handled
        ));
        assert_eq!(denied.try_recv(), Ok(false));
        assert!(app.messages.iter().any(|m| m == "User: Denied"));
        assert!(app.pending_approval.is_none());
    }

    #[test]
    fn a_quoted_path_with_spaces_is_one_argument() {
        // [MAGI §6 MS2 E loop 2] RV18 «los mismos argumentos»: the shell groups a quoted path for
        // `magi code-review`, so the TUI does too, with double or single quotes.
        use magi_rs::review::input::ReviewInput;
        let spaced = ReviewInput::File(PathBuf::from("src/my crate.rs"));
        assert_eq!(
            parse_tui_code_review(r#"/code-review "src/my crate.rs""#)
                .expect("parses")
                .input,
            spaced
        );
        let cmd =
            parse_tui_code_review("/code-review 'src/my crate.rs' --timeout 600").expect("parses");
        assert_eq!(cmd.input, spaced);
        assert_eq!(cmd.timeout, Some(600));
        // A quote inside the other kind is a plain character; a backslash is never an escape
        // (Windows paths).
        assert_eq!(
            parse_tui_code_review(r#"/code-review "it's here\a.rs""#)
                .expect("parses")
                .input,
            ReviewInput::File(PathBuf::from(r"it's here\a.rs"))
        );
    }

    #[test]
    fn an_unbalanced_quote_is_refused_with_a_reason() {
        // [MAGI §6 MS2 E loop 2] never guessed: the command says the quote is not closed.
        for argv in [r#"/code-review "src/my crate.rs"#, "/code-review 'src"] {
            match parse_tui_code_review(argv) {
                Err(TuiCodeReviewParseError::Invalid(m)) => {
                    assert!(m.contains("unbalanced quote"), "{argv}: {m}");
                }
                other => panic!("{argv}: {other:?}"),
            }
        }
    }
}
