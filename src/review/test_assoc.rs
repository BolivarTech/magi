// Author: Julian Bolivar
// Version: 0.27.0
// Date: 2026-12-06

//! Association of changed code units with the tests that exercise them.
//!
//! Built once per review, before the planner runs. Deterministic: no model, embedder or network is
//! involved (REQ-T05). Anything the search cannot resolve leaves the unit
//! `UnitTestState::Undetermined`, never `UnitTestState::Untested` (REQ-T14c).
//!
//! Everything the search builds lives in vectors created once per review and freed together when
//! `TestAssociation::associate` returns (DD3): files, test units and relations refer to each
//! other by index, never by a reference into a vector that still grows.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::batching::{new_side_added_lines, places_unit, BatchItem, ShowingItem};
use super::context::file_extension;
use super::filter::content_verdict;
use super::index::{definition_units, identifier_runs, LexicalIndex, MAX_DEFINITION_DEPTH};
use super::input::ReviewFile;
use super::languages::brace_family::UNNAMED_CONSTRUCT;
use super::languages::{
    rust_module_folder, ChangedLines, ExtractorKind, LanguageExtractor, LanguageRegistry,
    SemanticUnit, TestPathRole, UnitKind, BYTE_ORDER_MARK,
};
use super::rag::MAX_CALLERS_PER_NAME;
use super::source::{ContentSource, Face};
use super::window::estimate_tokens;

/// The search outcome for one changed unit (REQ-T14c, T16b, T16d).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnitTestState {
    /// At least one associated test is effective: a test unit, with an assertion, that calls the unit
    /// and carries no skip mark.
    Tested,
    /// Associated tests exist but no unmarked one has an assertion.
    NoAssertion,
    /// Associated tests exist and every one is marked skipped or disabled.
    AllSkipped,
    /// The search was complete and found no associated test, and no other unit of the same file
    /// and side has associated tests.
    Untested,
    /// The search could not complete (a cap, an unreadable or excluded candidate, an ambiguous path, a name
    /// cut as common, an incomplete index or range read, a file with no extractor, or a language that defines no
    /// candidate paths). A deleted
    /// (old-side) unit with no associated test is always here, never `Untested`: its search is
    /// incomplete by construction (the reference route skips the old side, and a test deleted with
    /// it has no new side to load and is never read as a candidate, being a range file). So is a
    /// unit with no associated test whose file, on the same side, has another unit that is
    /// `Tested`, `NoAssertion` or `AllSkipped` (U26): a helper exercised through a tested public
    /// unit has no direct association, and "no test found" would be false.
    Undetermined,
}

/// A changed unit, by where it lives (same key shape as `rag::dedup_key`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct UnitKey {
    /// Path of the file, relative to the workspace.
    pub(crate) file: String,
    /// First and last line of the unit.
    pub(crate) lines: (u32, u32),
    /// Whether the unit lives on the old side of the diff.
    pub(crate) old_side: bool,
}

/// One test associated with a unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssociatedTest {
    /// Path of the test file.
    pub file: String,
    /// Label of the test unit.
    pub label: String,
    /// First and last line of the test unit.
    pub lines: (u32, u32),
    /// The side the test was read from: a range test is read on its own file's side, so a changed
    /// test paired with a unit of a deleted file (old side) is still new-side. A test read with
    /// `read_old` is fetched, deduplicated and delivered on the old side, never mixed with a
    /// new-side test of the same path and lines.
    pub old_side: bool,
    /// Whether the test is in the range (reviewed as code) or not.
    pub(crate) changed: bool,
    /// The token cost of the test unit's text: the size of the REQ-T10b order.
    pub(crate) cost: usize,
    /// `"test:"` followed by the shape of `review_rag::companion_key` (length-prefixed file, `old:`
    /// marker for the old side, `first-last`): a namespace distinct from unit keys, and distinct
    /// between the two sides of one path and range.
    pub companion_key: String,
}

/// The association of every changed unit of a review with its tests (DD3: built once, freed
/// together).
pub struct TestAssociation {
    /// The units `associate` was given, in that order.
    units: Vec<UnitKey>,
    /// Each unit's position in `units`.
    lookup: BTreeMap<UnitKey, usize>,
    /// By unit position, its associated tests in the order of REQ-T10b.
    tests: Vec<Vec<AssociatedTest>>,
    /// By unit position, its state.
    states: Vec<UnitTestState>,
    /// By range file, its changed test units `(first, last, anchor unit)`, sorted by line.
    anchors: BTreeMap<String, Vec<(u32, u32, Option<usize>)>>,
    /// By unit position, the first line of the unit's item on its side, `None` when it has no item
    /// (`batching::unit_item_starts`); empty until [`Self::set_item_starts`].
    item_starts: Vec<Option<u32>>,
}

/// Maximum associated tests delivered per unit as context (REQ-T10). Starting point, not a
/// measurement.
pub(crate) const MAX_TESTS_PER_UNIT: usize = 3;

/// Most associated tests one batch carries as context, over all its units (REQ-T10). Starting
/// point, not a measurement.
pub(crate) const MAX_TESTS_TOTAL: usize = 12;

/// What one batch does with the tests associated to its units (REQ-T10, T10b, T10e, T12), as
/// `TestAssociation::select_for_batch` decides it.
#[derive(Debug)]
pub struct BatchTests<'s> {
    /// The survivors of the `MAX_TESTS_TOTAL` cut that the planner reserved: sent and charged,
    /// never trimmed for space.
    pub mandatory: Vec<&'s AssociatedTest>,
    /// The survivors the planner did not reserve: offered to `assemble`, which may trim them for
    /// space.
    pub optional: Vec<&'s AssociatedTest>,
    /// The tests a cap left out, each with the unit it was met under; declared as trimmed.
    pub left_out: Vec<(&'s UnitKey, &'s AssociatedTest)>,
}

/// REQ-T15 (c): candidate-path reads per review; every `read`/`read_old` call on a candidate path
/// counts, whether the file exists or not. Starting point, not a measurement: a review of hundreds
/// of files with a few candidates each. Reaching it leaves the units later in `changed_units`
/// order Undetermined (no line, no test context): about 100 to 170 code files, by language,
/// already pass it (three to five candidate paths each). Declared, not reported to the user (no
/// new telemetry).
const MAX_CANDIDATE_READS: usize = 512;

/// Relations (test unit, code unit) `associate` stores per review. Relations are not bounded by
/// the candidate bytes alone (one test unit can call several units, and a hostile range can
/// multiply them), so this caps the memory of the association. Refusing a relation past it ends the
/// search: the first new relation after this many are stored sets the search full, and until then
/// reads continue, still under [`MAX_CANDIDATE_READS`] and [`MAX_CANDIDATE_BYTES`]. Every
/// unit not yet resolved is Undetermined (REQ-T15 d), and one already Tested keeps that state with
/// the tests stored so far. Declared limit: one heavily tested unit can take most of the budget
/// and leave units later in `changed_units` order Undetermined; that is the safe side (silence,
/// never a false "no test"). Starting point, not a measurement (~16 k relations of a few hundred
/// bytes each: a few MiB).
const MAX_ASSOCIATIONS: usize = 16_384;

/// REQ-T15 (c): bytes returned by candidate reads per review, cumulative. Starting point, not a
/// measurement.
const MAX_CANDIDATE_BYTES: usize = 4 * 1024 * 1024;

/// The prefix of a test's companion key, a namespace apart from the keys of containing units.
const TEST_KEY_PREFIX: &str = "test:";

/// The marker of an old-side companion key, as in `review_rag::companion_key`.
const OLD_SIDE_KEY_MARKER: &str = "old:";

/// The Rust keyword that introduces the implementing type of a trait impl (`impl Trait for Type`),
/// read by [`rust_impl_self_type`].
const RUST_IMPL_FOR_KEYWORD: &str = "for";

/// Words that may precede the implementing type of a Rust trait impl and are not its name
/// (`impl Trait for &mut Type`, `impl Trait for dyn Other`), skipped by [`rust_impl_self_type`].
const RUST_SELF_TYPE_PREFIX_WORDS: [&str; 2] = ["mut", "dyn"];

/// The openers of an attribute or decorator line read by [`MarkRuns`]: Rust `#[`, and `@` for
/// Python decorators and Java or TypeScript annotations.
const MARK_LINE_OPENERS: [&str; 2] = ["#[", "@"];

/// The extensions of a C or C++ header: a header and an implementation with the same base name
/// are one module, never an ambiguity.
const HEADER_EXTENSIONS: [&str; 4] = ["h", "hh", "hpp", "hxx"];

/// Language ids that share modules across extensions, mapped to one group: a C++ test includes a
/// C header, a TypeScript test imports a JavaScript module.
const LANGUAGE_GROUPS: [(&str, &str); 4] = [
    ("c", "c"),
    ("cpp", "c"),
    ("javascript", "js"),
    ("typescript", "js"),
];

/// The opener of a Rust turbofish (`parse::<u32>(`), skipped before the call's `(`.
const TURBOFISH_OPENER: &str = "::<";

/// The bytes of a turbofish's type arguments scanned before giving up: a security bound, since the
/// text under review is untrusted and an unclosed `name::<` must not be scanned to the end of the
/// test for every occurrence. 256 bytes hold any type argument list a test realistically writes
/// (`Vec<HashMap<String, u32>>` is 25); a longer one is read as no call, the safe side for a single
/// test (its unit at worst reads as untested, never as falsely tested).
const MAX_TURBOFISH_BYTES: usize = 256;

/// Deepest nesting of `[`/`{` brackets [`skip_turbofish`] follows inside a turbofish: their kinds
/// fit one 64-bit word, so matching each closer with its opener needs no allocation. Real type
/// arguments nest a few levels (`[[u8; 2]; 3]` is 2); deeper reads as no call, the safe side.
const MAX_TURBOFISH_BRACKET_DEPTH: u32 = u64::BITS;

/// Characters a list of type arguments never holds outside brackets: the scan stops at the first
/// one (a statement end, a stray closer or a call's own `(`). Inside an array type (`[u8; 4]`) or a
/// const block (`{ N + 1 }`) only [`TURBOFISH_NESTED_STOPS`] apply. A line break is no stop:
/// rustfmt breaks a long turbofish over lines (`parse::<\n    u32,\n>()`), and
/// [`MAX_TURBOFISH_BYTES`] bounds the scan across lines as on one.
const TURBOFISH_STOPS: [char; 4] = [';', '}', ']', '('];

/// Characters that stop the scan even inside brackets: a call's own `(`.
const TURBOFISH_NESTED_STOPS: [char; 1] = ['('];

/// The prefix of a relative import, resolved against the test's folder only.
const RELATIVE_CURRENT: &str = "./";

/// The prefix of a relative import one folder up.
const RELATIVE_PARENT: &str = "../";

/// A test the window of a unit offers to a batch, before the [`MAX_TESTS_TOTAL`] cut.
struct WindowTest<'s> {
    /// The unit the test was first met under, in batch order.
    unit: &'s UnitKey,
    /// The test.
    test: &'s AssociatedTest,
    /// The position of `unit` among the batch's units.
    position: usize,
    /// Whether the planner reserved the test.
    mandatory: bool,
}

impl TestAssociation {
    /// Associates the changed units with their tests. Never fails (REQ-T07): anything it cannot
    /// resolve leaves the unit [`UnitTestState::Undetermined`].
    ///
    /// Four routes, summed without duplicates:
    ///
    /// * **Pairs of range files** (REQ-T02, T02b, T02c, T03): a test file pairs with a code file by
    ///   its exact base name ([`LanguageExtractor::test_base_name`]), by an import or include that
    ///   resolves to it (a relative import against the test's folder only; any other by suffix,
    ///   cutting segments from the right), or by being the same file. Within a pair each test unit
    ///   associates only with the units it calls (an identifier followed by `(`, read on the
    ///   code-only view); the common-name cut does not apply, since the name resolves in one file.
    ///   The one exception is a test unit of the code file itself that calls none of its code
    ///   units: it associates with the whole file (T-S33). A base name or a module that resolves to
    ///   two files pairs with neither and leaves both files' units Undetermined; a C or C++ header
    ///   and its implementation with the same base name are one module. A compound prefix
    ///   (`test_audit_fidelity` → `audit`) only ever pairs when the test imports that module, which
    ///   the import route already pairs, so it adds nothing of its own.
    /// * **Names**: a unit answers to the name of the narrowest definition holding its first line; a
    ///   Rust `impl` block, which is no definition, answers to its type's name and to each of its
    ///   methods' names, so every route below (a call in a paired test, a reference, the whole-file
    ///   clause) reaches it through any of them.
    /// * **Reference** (REQ-T04): a test unit of a range file that calls a changed unit, found
    ///   through the lexical index, one search per name of the unit. A name is common, and then
    ///   associates nothing by reference and leaves its unit Undetermined (never Untested, T-S25), when more than
    ///   [`MAX_CALLERS_PER_NAME`] units name it outside test files and test units (D1); the count
    ///   is read from the index once per distinct name and memorized.
    /// * **Candidate paths** (REQ-T15, D2): the conventional test paths of each unit's code file
    ///   ([`LanguageExtractor::candidate_test_paths`]), in `changed_units` order and then path
    ///   order, each `(path, side)` read at most once per review, from the unit's side (`read` or
    ///   `read_old`) with no fallback to the other side. A candidate that is a range file is no
    ///   candidate: it is skipped before reading and associated as a range file. A candidate pairs
    ///   only with its code file (the index covers range files only). A path `readable` refuses, a
    ///   read that fails (`Err` of any kind: a directory, a refused link, `TooLarge`), bytes the
    ///   filter's content verdict leaves out, or a path shared by two code files of the range that
    ///   exists (`Ok(Some)`) leave the unit Undetermined; `Ok(None)` is a complete answer ("does not
    ///   exist on that side"), so a shared path that does not exist is no ambiguity. Every
    ///   implementation of [`ContentSource`] must keep that contract.
    /// * **Caps** (REQ-T15 c/d): at most `MAX_CANDIDATE_READS` candidate reads and
    ///   `MAX_CANDIDATE_BYTES` candidate bytes per review (the read that would pass the byte cap
    ///   is discarded whole), and at most `MAX_ASSOCIATIONS` relations. Past a cap nothing more
    ///   is read or stored, and every unit not yet Tested is Undetermined. The candidate reads peak
    ///   at `MAX_CANDIDATE_BYTES` plus one file under the source's per-file cap, plus the candidates at
    ///   test-infrastructure paths, which are read only to learn whether they exist, are not charged to
    ///   `MAX_CANDIDATE_BYTES` and stay held until the search ends (at most `MAX_CANDIDATE_READS` of them,
    ///   within the source's `MAX_REVIEW_TOTAL_BYTES`); the range files'
    ///   code-only views, spans and definition units add O(bytes of the range) on top.
    ///
    /// A range file is identified by [`ReviewFile::path`], its new path; a rename's old path is
    /// never used. Every candidate read and not associated (left out, over a cap, or holding no
    /// test of its pair), and the old side of a code file read to name its old-side units, is
    /// released from the source on its side once the search ends, by a guard that also runs on
    /// unwinding; a candidate that associates stays held for delivery.
    ///
    /// Complexity: O(B·d + k·log k + u·c·log + t·(d + log) + p·log k + I·s·log f) for B the bytes
    /// of the range files and candidates read (extraction, with one more pass per code file for its
    /// `impl` blocks, code-only views, the calls of each test
    /// unit computed once in one pass, and each file's units named by line; blocks split to d
    /// levels), k the calls found, u changed units, c candidate paths per code file (a constant of
    /// the language), t index occurrences of the changed names (counted in the narrowest unit, d
    /// levels down, and each mapped to its test unit), p the (test unit, unit) pairs checked, each
    /// a binary search in the test unit's calls rather than a scan of its text, and I imports of s
    /// segments each, resolved through a module index of the f range code files built once per
    /// review. No term multiplies a test's text by the number of units it names. The call scan
    /// reads at most `MAX_TURBOFISH_BYTES` past an identifier followed by `::<`, a constant factor
    /// of the B term. At most `MAX_CANDIDATE_READS` path reads per review (PM-S-6).
    ///
    /// # Arguments
    ///
    /// * `files` - The files of the range, after the filter.
    /// * `changed_units` - The changed units, in range order.
    /// * `index` - The lexical index of the range files.
    /// * `source` - The review's content source.
    /// * `registry` - The language extractors.
    /// * `readable` - The filter's path rules for a candidate path (REQ-T15 b).
    ///
    /// # Returns
    ///
    /// The association; a unit's state and tests through [`Self::state`] and [`Self::tests_of`].
    pub(crate) fn associate(
        files: &[ReviewFile],
        changed_units: &[UnitKey],
        index: &LexicalIndex,
        source: &dyn ContentSource,
        registry: &LanguageRegistry,
        readable: &dyn Fn(&str) -> bool,
    ) -> Self {
        let mut search = Search::new(changed_units, index, source, registry, readable);
        search.load_range(files);
        search.resolve_names();
        search.pair_range();
        search.by_reference();
        search.by_candidates();
        search.finish()
    }

    /// The candidate paths [`Self::associate`] may read for `changed_units`: the conventional test
    /// paths of each unit's code file that are no file of `files`, deduplicated, in path order. The
    /// set a working-tree review asks git about before associating (REQ-T15 b). O(u·c·log) for u
    /// units and c candidate paths per code file.
    ///
    /// # Arguments
    ///
    /// * `files` - The files of the range, after the filter.
    /// * `changed_units` - The changed units.
    /// * `registry` - The language extractors.
    pub(crate) fn candidate_paths(
        files: &[ReviewFile],
        changed_units: &[UnitKey],
        registry: &LanguageRegistry,
    ) -> Vec<String> {
        let range: BTreeSet<&str> = files.iter().map(|f| f.path.as_str()).collect();
        let mut paths = BTreeSet::new();
        for unit in changed_units {
            if let Some(extractor) = registry.get(&unit.file) {
                paths.extend(
                    extractor
                        .candidate_test_paths(&unit.file)
                        .into_iter()
                        .filter(|p| !range.contains(p.as_str())),
                );
            }
        }
        paths.into_iter().collect()
    }

    /// An association that knows no unit: every state is `Undetermined`.
    pub(crate) fn empty() -> Self {
        Self {
            units: Vec::new(),
            lookup: BTreeMap::new(),
            tests: Vec::new(),
            states: Vec::new(),
            anchors: BTreeMap::new(),
            item_starts: Vec::new(),
        }
    }

    /// The `changed_units` `associate` was given, in that order (empty for [`Self::empty`]).
    pub(crate) fn changed_units(&self) -> &[UnitKey] {
        &self.units
    }

    /// Records where each changed unit's item starts, by position in [`Self::changed_units`]
    /// (`batching::unit_item_starts`, computed once per review with the plan): what
    /// [`Self::units_placed_on`] reads. A unit past the end of `starts` has no item.
    pub(crate) fn set_item_starts(&mut self, starts: Vec<Option<u32>>) {
        self.item_starts = starts;
    }

    /// The changed units `item` is the item of, under the unit-to-item rule (`batching::places_unit`
    /// with the starts of `Self::set_item_starts`), in key order. The one answer to "the units of
    /// this item" that the planner's companions, the pre-check and the delivery all read; a unit with
    /// no recorded start is no item's. O(log u + k) for k changed units of the item's file.
    pub fn units_placed_on(&self, item: &BatchItem) -> Vec<&UnitKey> {
        let file = item.file();
        let from = UnitKey {
            file: file.to_string(),
            lines: (0, 0),
            old_side: false,
        };
        self.lookup
            .range(from..)
            .take_while(|(unit, _)| unit.file == file)
            .filter(|(unit, &i)| {
                self.item_starts
                    .get(i)
                    .copied()
                    .flatten()
                    .is_some_and(|start| places_unit(item, unit, start))
            })
            .map(|(unit, _)| unit)
            .collect()
    }

    /// The state of a unit. A unit `associate` was not given (every unit, for [`Self::empty`]) is
    /// Undetermined, never Untested. O(log u).
    pub(crate) fn state(&self, unit: &UnitKey) -> UnitTestState {
        self.lookup
            .get(unit)
            .and_then(|&i| self.states.get(i))
            .copied()
            .unwrap_or(UnitTestState::Undetermined)
    }

    /// Whether any changed unit's state can give a fixed note (anything but Undetermined): every
    /// note, the test side of REQ-T09 included, names a unit in such a state, so without one a
    /// review writes no note and needs no room for notes (REQ-T08b). O(u).
    pub(crate) fn may_note(&self) -> bool {
        self.states
            .iter()
            .any(|state| *state != UnitTestState::Undetermined)
    }

    /// Every associated test of a unit, uncapped by the delivery caps, in the order of REQ-T10b:
    /// changed first, then unchanged; within each group the smaller token cost first; at equal
    /// cost, range order (the test file's place among the range files, then its first line; an
    /// unchanged test read at a candidate path goes after every range file, in read order). When
    /// `MAX_ASSOCIATIONS` ended the search the list holds the tests stored so far. Empty for a
    /// unit `associate` was not given. O(log u).
    pub(crate) fn tests_of(&self, unit: &UnitKey) -> &[AssociatedTest] {
        self.lookup
            .get(unit)
            .and_then(|&i| self.tests.get(i))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// The tests `unit` reserves when planning (REQ-T10e), in the order of `Self::tests_of`: the
    /// first `MAX_TESTS_PER_UNIT` associated tests (a changed test takes its slot whether or not
    /// it is sent, [PM-C9]), less every CHANGED test whose `Self::anchor_of` is `unit`. Such a
    /// test is reviewed as code with `unit` when the planner grouped them, and when the pair did
    /// not fit an empty batch it is optional context (REQ-T10e, T-S22), so it is never a mandatory
    /// companion.
    ///
    /// Independent of where batches fall and of the limit, so it never depends on the packing it
    /// feeds. O(`MAX_TESTS_PER_UNIT` · log t).
    pub fn reserved_tests(&self, unit: &UnitKey) -> Vec<&AssociatedTest> {
        self.tests_of(unit)
            .iter()
            .take(MAX_TESTS_PER_UNIT)
            .filter(|t| {
                !(t.changed && !t.old_side && self.anchor_of(&t.file, t.lines) == Some(unit))
            })
            .collect()
    }

    /// Whether `test` is a changed new-side test whose `anchor_of` is one of `units` (the
    /// changed units of one item, [`Self::units_placed_on`]): such a test is grouped with that item
    /// and reviewed as code with it, so no unit of the item reserves it as a companion (REQ-T06,
    /// T10e). O(log t + k + |units|).
    pub fn anchored_in(&self, test: &AssociatedTest, units: &[&UnitKey]) -> bool {
        test.changed
            && !test.old_side
            && self
                .anchor_of(&test.file, test.lines)
                .is_some_and(|anchor| units.contains(&anchor))
    }

    /// The one per-batch selection of tests (REQ-T10, T10b, T12): the only place
    /// [`MAX_TESTS_TOTAL`] and the REQ-T10b batch order are applied, shared by the planner (through
    /// `reserved`), the pre-check and the delivery.
    ///
    /// `units` are the batch's changed units, in batch order; `reserved` holds the distinct test
    /// companion keys the planner charged for the batch's items; `reviewed_here` says whether a
    /// test is reviewed as code in this batch. For each unit its first [`MAX_TESTS_PER_UNIT`] tests
    /// of [`Self::tests_of`] are its window. A test reviewed here is neither sent nor left out,
    /// inside the window or past it. Of the rest, a window test whose key is in `reserved` is
    /// mandatory, any other window test is optional, and every test past the window is left out.
    /// Mandatory and optional tests together are cut to [`MAX_TESTS_TOTAL`] in the REQ-T10b order
    /// (changed first, smaller cost, batch order of the first unit that met the test, file, first
    /// line), each keeping its class; the rest are left out. A test of several units counts once,
    /// and so does a unit repeated in `units`.
    ///
    /// `reserved` is borrowed for the call only: the result borrows `self` and `units`.
    ///
    /// Complexity: O(Σ|tests_of(unit)| + t log t) for t ≤ units × [`MAX_TESTS_PER_UNIT`]: each
    /// (unit, test) association is visited once, so a test of several units is visited once per
    /// unit, and `reviewed_here` is asked once per visit.
    pub(crate) fn select_for_batch<'s>(
        &'s self,
        units: &'s [UnitKey],
        reserved: &BTreeSet<&str>,
        reviewed_here: &dyn Fn(&AssociatedTest) -> bool,
    ) -> BatchTests<'s> {
        let mut seen_units: BTreeSet<&UnitKey> = BTreeSet::new();
        let mut windowed: BTreeSet<&str> = BTreeSet::new();
        let mut candidates: Vec<WindowTest<'s>> = Vec::new();
        let mut past: Vec<(&'s UnitKey, &'s AssociatedTest)> = Vec::new();
        for (position, unit) in units.iter().enumerate() {
            if !seen_units.insert(unit) {
                continue;
            }
            for (slot, test) in self.tests_of(unit).iter().enumerate() {
                if reviewed_here(test) {
                    continue;
                }
                if slot >= MAX_TESTS_PER_UNIT {
                    past.push((unit, test));
                } else if windowed.insert(test.companion_key.as_str()) {
                    candidates.push(WindowTest {
                        unit,
                        test,
                        position,
                        mandatory: reserved.contains(test.companion_key.as_str()),
                    });
                }
            }
        }
        let order = |w: &WindowTest<'s>| {
            (
                !w.test.changed,
                w.test.cost,
                w.position,
                w.test.file.as_str(),
                w.test.lines.0,
            )
        };
        candidates.sort_by(|a, b| order(a).cmp(&order(b)));
        let mut selected = BatchTests {
            mandatory: Vec::new(),
            optional: Vec::new(),
            left_out: Vec::new(),
        };
        // Window tests past MAX_TESTS_TOTAL are left out here; tests past a unit's window, below.
        for (
            rank,
            WindowTest {
                unit,
                test,
                mandatory,
                ..
            },
        ) in candidates.into_iter().enumerate()
        {
            match (rank < MAX_TESTS_TOTAL, mandatory) {
                (true, true) => selected.mandatory.push(test),
                (true, false) => selected.optional.push(test),
                (false, _) => selected.left_out.push((unit, test)),
            }
        }
        for (unit, test) in past {
            if windowed.insert(test.companion_key.as_str()) {
                selected.left_out.push((unit, test));
            }
        }
        selected
    }

    /// Every associated test, each once (by companion key), grouped by its file: what the planner
    /// asks to know which tests an item shows whole (`batching::ShowingItem::shows_test`, the rule
    /// [`Self::select_for_items`] reads), built once per plan. O(t log t) for t associations.
    pub(crate) fn tests_by_file(&self) -> BTreeMap<&str, Vec<&AssociatedTest>> {
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut by_file: BTreeMap<&str, Vec<&AssociatedTest>> = BTreeMap::new();
        for test in self.tests.iter().flatten() {
            if seen.insert(test.companion_key.as_str()) {
                by_file.entry(test.file.as_str()).or_default().push(test);
            }
        }
        by_file
    }

    /// The changed units of a batch's `items` ([`Self::units_placed_on`] of each item, in item
    /// order), each once: the `units` that [`Self::select_for_items`] takes. O(i · (log u + k)) for
    /// i items.
    pub fn units_of_batch(&self, items: &[BatchItem]) -> Vec<UnitKey> {
        let mut placed: BTreeSet<&UnitKey> = BTreeSet::new();
        items
            .iter()
            .flat_map(|item| self.units_placed_on(item))
            .filter(|unit| placed.insert(unit))
            .cloned()
            .collect()
    }

    /// `Self::select_for_batch` for the batch made of `items`, where a test is reviewed here when
    /// an item shows it whole (`ShowingItem::shows_test`: git's context lines do not). `units` are
    /// [`Self::units_of_batch`] of the same items. `reserved` only splits the survivors between
    /// mandatory and optional: which tests are sent and which are left out does not depend on it.
    /// O(i + `Self::select_for_batch`).
    pub fn select_for_items<'s>(
        &'s self,
        units: &'s [UnitKey],
        items: &[BatchItem],
        reserved: &BTreeSet<&str>,
    ) -> BatchTests<'s> {
        // Each item read once: a hunk is parsed here, not once per test it intersects.
        let mut by_file: BTreeMap<&str, Vec<ShowingItem>> = BTreeMap::new();
        for item in items {
            by_file
                .entry(item.file())
                .or_default()
                .push(ShowingItem::new(item));
        }
        let reviewed_here = |t: &AssociatedTest| {
            by_file.get(t.file.as_str()).is_some_and(|items| {
                items
                    .iter()
                    .any(|i| i.shows_test(&t.file, t.old_side, t.lines))
            })
        };
        self.select_for_batch(units, reserved, &reviewed_here)
    }

    /// The first associated unit, in range order, of the changed test unit a planned range
    /// intersects (REQ-T06).
    ///
    /// `test_lines` is a query, not a key: the new-side range of a planned item (a hunk, a whole
    /// file or a unit of a split file). It resolves through the changed test units of `test_file`
    /// (range files only, new side) whose lines intersect it: the first in line order that has an
    /// anchor gives the answer. A range that intersects no test unit, a file with no changed test
    /// unit, or a range with no new-side lines (`first > last`, a pure deletion) gives `None`.
    /// O(log t + k) for t changed test units of the file and k of them intersected.
    pub(crate) fn anchor_of(&self, test_file: &str, test_lines: (u32, u32)) -> Option<&UnitKey> {
        let (first, last) = test_lines;
        if first > last {
            return None;
        }
        let tests = self.anchors.get(test_file)?;
        let from = tests.partition_point(|&(_, end, _)| end < first);
        tests
            .iter()
            .skip(from)
            .take_while(|&&(start, _, _)| start <= last)
            .find_map(|&(_, _, anchor)| anchor)
            .and_then(|i| self.units.get(i))
    }
}

/// For each line of a file, the first line of the attribute or decorator run right above it.
///
/// A run is a sequence of contiguous lines that open with one of [`MARK_LINE_OPENERS`] (on the
/// code-only view, after leading spaces), crossing blank lines and lines that are only comment;
/// any other line, and a mark line that also opens a body ([`opens_body`]), ends it. Computed once
/// per file, O(F); each lookup is O(1).
struct MarkRuns {
    /// By line − 1, the first line of the run above it, or the line itself when there is none.
    first: Vec<u32>,
}

impl MarkRuns {
    /// The runs of a file, from its code-only view. O(bytes of `view`).
    fn new(view: &str) -> Self {
        let mut first = Vec::new();
        let mut run: Option<u32> = None;
        for (idx, line) in view.split('\n').enumerate() {
            let number = u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);
            first.push(run.unwrap_or(number));
            let code = line.trim();
            // [Loop2 iter13 L1] A mark line that also opens a body (`#[ignore] #[test] fn a() { … }`) holds a whole
            // definition: it is code, so it ends the run instead of lending its marks to the next test.
            if MARK_LINE_OPENERS.iter().any(|o| code.starts_with(o)) && !opens_body(code) {
                run.get_or_insert(number);
            } else if !code.is_empty() {
                run = None;
            }
        }
        Self { first }
    }

    /// The text a skip mark and an assertion are read from: `unit`'s text preceded by the run of
    /// attribute or decorator lines right above its first line. Borrowed from `unit` when there is
    /// no run above it (the usual case: extractors keep a unit's own attributes); built only when a
    /// run is prepended. O(length of the result) when built, O(1) otherwise.
    fn text<'u>(
        &self,
        file_text: &str,
        line_starts: &[usize],
        unit: &'u SemanticUnit,
    ) -> Cow<'u, str> {
        let start = unit.start_line;
        let first = self
            .first
            .get(start.saturating_sub(1) as usize)
            .copied()
            .unwrap_or(start);
        let byte = |line: u32| line_starts.get(line.saturating_sub(1) as usize).copied();
        let prefix = match (byte(first), byte(start)) {
            (Some(a), Some(b)) if a < b => file_text.get(a..b).unwrap_or(""),
            _ => "",
        };
        if prefix.is_empty() {
            return Cow::Borrowed(&unit.content);
        }
        let mut text = String::with_capacity(prefix.len().saturating_add(unit.content.len()));
        text.push_str(prefix);
        text.push_str(&unit.content);
        Cow::Owned(text)
    }
}

/// Whether a code-only mark line also opens a body: it holds a `{` outside every `(…)` and `[…]`,
/// the rule `rust_header` and `java_header` use to end a header. Braces inside an attribute or
/// annotation argument (`#[test_case(|x| { x })]`, `@ValueSource(ints = {1})`) do not count.
/// O(bytes of `code`).
fn opens_body(code: &str) -> bool {
    let mut depth = 0usize;
    for b in code.bytes() {
        match b {
            b'(' | b'[' => depth = depth.saturating_add(1),
            b')' | b']' => depth = depth.saturating_sub(1),
            b'{' if depth == 0 => return true,
            _ => {}
        }
    }
    false
}

/// The named units of one side of a file, with [`narrowest_by_line`] over them.
type NamedUnits = (Vec<SemanticUnit>, Vec<Option<u32>>, Vec<ContainerNames>);

/// The lines of a container unit of a file, the type names that confirm one of its method names
/// (U27: its own name, and for a Rust trait impl the implementing type too), and the names it
/// answers to ([`container_names`]).
type ContainerNames = ((u32, u32), Vec<String>, Vec<String>);

/// Each container unit of `text` with its names: its own name, then the names of its methods (the
/// functions [`LanguageExtractor::split_block`] cuts from it), each once, in that order (U25). A
/// container is a unit that holds methods ([`UnitKind::holds_methods`]): a top-level Rust `impl`,
/// which is no definition of its own ([`definition_units`] leaves it out, so its first line holds no
/// named unit), and every class, trait or interface among `units` (a Python, Java, JS/TS or C++
/// class, a Java interface), at any depth. A test reaches a container by calling its name
/// (`Class(`) or one of its methods (`obj.decide(`, REQ-T16 c); each name is subject to the D1
/// common-name cut like any other, and a method name counts only in a test file that also names
/// the container on a code line (U27, [`TestFile::names`]): its own name, or, for a Rust
/// `impl Trait for Type` (named after the trait), the implementing type as well
/// ([`rust_impl_self_type`]). A C or C++ `struct` and an enum never split at their members, so
/// they keep their own name only. O(bytes of `text`) for the extraction plus the bytes of the
/// containers for their split and their impl headers, and O(k log k) name comparisons for a
/// container of k methods ([`unique_in_order`], so a hostile class of many methods is not
/// quadratic).
fn container_names(
    extractor: &ExtractorKind,
    file: &str,
    text: &str,
    units: &[SemanticUnit],
) -> Vec<ContainerNames> {
    let top_level = extractor.extract_units(text, file, ChangedLines::All);
    top_level
        .iter()
        .filter(|unit| unit.kind == UnitKind::Impl)
        .chain(units.iter().filter(|unit| unit.kind.holds_methods()))
        .map(|unit| {
            let methods = extractor
                .split_block(unit)
                .into_iter()
                .filter(|piece| matches!(piece.kind, UnitKind::Function | UnitKind::Method))
                .map(|piece| piece.name);
            let names = unique_in_order(
                std::iter::once(unit.name.clone())
                    .chain(methods)
                    .filter(|name| !name.is_empty()),
            );
            let mut signals = vec![unit.name.clone()];
            if unit.kind == UnitKind::Impl {
                let view = extractor.code_only_view(&unit.content);
                if let Some(self_type) = rust_impl_self_type(&view) {
                    if self_type != unit.name {
                        signals.push(self_type.to_string());
                    }
                }
            }
            ((unit.start_line, unit.end_line), signals, names)
        })
        .collect()
}

/// `items` with every repeat after the first dropped, in first-seen order. Each item is stored once
/// (no copy kept in a set): positions are sorted by item, stably, so the first of each run of equal
/// items is its first occurrence, and only those are kept. O(k log k) comparisons and O(k) extra
/// words for k items, never a scan of the kept items per item.
fn unique_in_order<T: Ord>(items: impl IntoIterator<Item = T>) -> Vec<T> {
    let items: Vec<T> = items.into_iter().collect();
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| items.get(a).cmp(&items.get(b)));
    let mut first = vec![false; items.len()];
    let mut previous: Option<&T> = None;
    for &position in &order {
        let current = items.get(position);
        if previous.is_none() || previous != current {
            if let Some(slot) = first.get_mut(position) {
                *slot = true;
            }
        }
        previous = current;
    }
    items
        .into_iter()
        .zip(first)
        .filter_map(|(item, keep)| keep.then_some(item))
        .collect()
}

/// The implementing type of a Rust trait impl, read from the code-only view of its header (the
/// text before its first `{`): the path after the first `for` keyword at generic depth 0 (a later
/// one, such as a spaced `for <'b>` in a where clause, is not the separator), without a
/// leading `&`, lifetimes, `mut` or `dyn`, cut at its generics and reduced to its last `::`
/// segment (`impl<'a, T> Trait for a::Wrap<'a, T>` gives `Wrap`). `None` for an inherent impl
/// (no such `for`) or a header it cannot read. The `->` of an `Fn` bound is no closing `>`, and a
/// higher-ranked `for<'b>` is no keyword. O(bytes of the header).
fn rust_impl_self_type(view: &str) -> Option<&str> {
    let header = view.split('{').next().unwrap_or("");
    let mut depth = 0usize;
    let mut prev = ' ';
    let mut start = None;
    for (at, c) in header.char_indices() {
        match c {
            '<' => depth = depth.saturating_add(1),
            '>' if prev != '-' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if start.is_none()
            && depth == 0
            && c == 'f'
            && !prev.is_alphanumeric()
            && prev != '_'
            && header.get(at..).is_some_and(|rest| {
                rest.strip_prefix(RUST_IMPL_FOR_KEYWORD)
                    .and_then(|after| after.chars().next())
                    .is_some_and(char::is_whitespace)
            })
        {
            start = Some(at.saturating_add(RUST_IMPL_FOR_KEYWORD.len()));
        }
        prev = c;
    }
    let mut rest = header.get(start?..)?.trim_start();
    loop {
        let before = rest;
        rest = rest.trim_start_matches('&').trim_start();
        if rest.starts_with('\'') {
            rest = rest.trim_start_matches(|c: char| c == '\'' || c.is_alphanumeric() || c == '_');
            rest = rest.trim_start();
        }
        for word in RUST_SELF_TYPE_PREFIX_WORDS {
            if let Some(after) = rest.strip_prefix(word) {
                if after.starts_with(char::is_whitespace) {
                    rest = after.trim_start();
                }
            }
        }
        if rest == before {
            break;
        }
    }
    let path_end = rest
        .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':'))
        .unwrap_or(rest.len());
    let path = rest.get(..path_end)?;
    let name = path.rsplit("::").next().unwrap_or("");
    (!name.is_empty()).then_some(name)
}

/// Decodes a file the search reads (a range file, an old side, a candidate) as UTF-8, without a
/// leading [`BYTE_ORDER_MARK`]. Every reader of the text (construct detection, test-unit and mark
/// recognition, imports, identifiers) works on the result, so the mark is passed over once, here;
/// line numbers are unchanged, since it sits before the first line. O(n) to check the UTF-8, no
/// copy: the text is borrowed from `bytes`.
///
/// # Returns
///
/// The text, or `None` when `bytes` is not UTF-8.
// MAGI FIX (Loop2 iter14 U1): U+FEFF is no whitespace, so the brace family read no construct, test
// attribute or call on a first line that opened with it, and that file's first test was lost.
fn decode_text(bytes: &[u8]) -> Option<&str> {
    let text = std::str::from_utf8(bytes).ok()?;
    Some(text.strip_prefix(BYTE_ORDER_MARK).unwrap_or(text))
}

/// The named units of `text` ([`definition_units`]), their narrowest by line, and its container
/// units with their names ([`container_names`]), sorted stably by their lines so [`container_at`] can
/// search them; all empty when there is no text. O(bytes of `text`) plus O(C log C) for C containers.
fn named(extractor: &ExtractorKind, file: &str, text: Option<&str>) -> NamedUnits {
    let Some(text) = text else {
        return (Vec::new(), Vec::new(), Vec::new());
    };
    let units = definition_units(extractor, file, text);
    let by_line = narrowest_by_line(&units);
    let mut containers = container_names(extractor, file, text, &units);
    containers.sort_by_key(|(lines, _, _)| *lines);
    (units, by_line, containers)
}

/// For each line (1-based, at position line − 1), the position in `units` of the narrowest unit
/// that holds it; on a tie the first in `units`. Built once per file so naming a unit is a lookup,
/// not a scan of every unit: O(Σ unit spans + n log n), the spans summing to the file's lines times
/// the nesting depth.
fn narrowest_by_line(units: &[SemanticUnit]) -> Vec<Option<u32>> {
    let lines = units.iter().map(|u| u.end_line).max().unwrap_or(0) as usize;
    let mut by_line = vec![None; lines];
    let mut order: Vec<usize> = (0..units.len()).collect();
    // Widest first, and on equal width the later unit first, so the narrowest (then the first)
    // is written last.
    order.sort_by_key(|&i| {
        let width = units
            .get(i)
            .map_or(0, |u| u.end_line.saturating_sub(u.start_line));
        (std::cmp::Reverse(width), std::cmp::Reverse(i))
    });
    for i in order {
        let Some(unit) = units.get(i) else {
            continue;
        };
        let (from, to) = (
            unit.start_line.saturating_sub(1) as usize,
            unit.end_line as usize,
        );
        let position = u32::try_from(i).ok();
        for slot in by_line.iter_mut().take(to).skip(from) {
            *slot = position;
        }
    }
    by_line
}

/// The bytes of lines `first..=last` in a text whose line starts are `starts` ([`line_starts`]);
/// `(0, 0)` when the lines are out of range.
fn unit_bytes(starts: &[usize], (first, last): (u32, u32)) -> (usize, usize) {
    let from = starts.get(first.saturating_sub(1) as usize).copied();
    let to = starts.get(last as usize).copied();
    match (from, to) {
        (Some(a), Some(b)) if a <= b => (a, b),
        _ => (0, 0),
    }
}

/// The byte offset where each line of `text` starts, plus `text.len()` as a sentinel. O(bytes).
fn line_starts(text: &str) -> Vec<usize> {
    let mut starts = vec![0];
    starts.extend(text.match_indices('\n').map(|(at, _)| at.saturating_add(1)));
    if starts.last() != Some(&text.len()) {
        starts.push(text.len());
    }
    starts
}

/// The text a skip mark and an assertion are read from: `unit`'s text preceded by the attribute
/// or decorator lines right above it ([`MarkRuns`]), the file read with the extractor of
/// `unit.file` (raw when it has none). Builds the runs of the whole file: for one unit only.
#[cfg(test)]
fn mark_text(file_text: &str, unit: &SemanticUnit) -> String {
    let view = LanguageRegistry::new()
        .get(&unit.file)
        .map_or_else(|| file_text.to_string(), |e| e.code_only_view(file_text));
    MarkRuns::new(&view)
        .text(file_text, &line_starts(file_text), unit)
        .into_owned()
}

/// The identifiers `view[from..to]` calls, as byte ranges of `view`, sorted by their text and
/// without repeats, so a lookup is a binary search ([`TestFile::calls`]).
///
/// A call is a whole identifier (a maximal run of alphanumeric characters, `_` and `$`, so `.name(`
/// counts and `$name(` is a call of `$name`, not of `name`) immediately followed by `(`, or by a turbofish and then `(` (`name::<T>(`, the
/// turbofish scanned at most [`MAX_TURBOFISH_BYTES`], line breaks included, over the rest of the
/// range `from..to`, so a turbofish rustfmt broke over lines is still a call). Declared limits: a Java explicit type
/// argument (`Pay.<T>pay(`), a generic call written with angle brackets (`pay<T>(`, TypeScript or
/// Java), a space before `(`, and a turbofish holding `(` (`parse::<fn(u32)>(`) are not read as
/// calls. Computed once per test unit per review: O(n + k·log k) for n bytes and k distinct calls.
fn called_identifiers(view: &str, from: usize, to: usize) -> Vec<(usize, usize)> {
    identifiers_where(view, from, to, |rest| skip_turbofish(rest).starts_with('('))
}

/// Every identifier of `view` (the code-only view of a whole file: comments and strings are
/// blanked), as byte ranges sorted by their text and without repeats, so a lookup is a binary
/// search ([`TestFile::names`]). Computed once per test file per review: O(n + k·log k) for n
/// bytes and k distinct identifiers.
fn file_identifiers(view: &str) -> Vec<(usize, usize)> {
    identifiers_where(view, 0, view.len(), |_| true)
}

/// The identifiers of `view[from..to]` (maximal runs of alphanumeric characters, `_` and `$`, the
/// characters the brace-family extractor names units with) for which `keep` holds on the text
/// right after them, as byte ranges of `view` sorted by their text and without repeats. O(n +
/// k·log k) for n bytes and k identifiers kept, plus what `keep` costs.
fn identifiers_where(
    view: &str,
    from: usize,
    to: usize,
    keep: impl Fn(&str) -> bool,
) -> Vec<(usize, usize)> {
    // MAGI FIX (Loop2 iter10 L2): `$` split `$helper(` into `helper`, while the extractor names the unit `$helper`.
    let ident = |c: char| c.is_alphanumeric() || c == '_' || c == '$';
    let text = view.get(from..to).unwrap_or("");
    let mut kept = Vec::new();
    let mut start: Option<usize> = None;
    for (at, c) in text
        .char_indices()
        .chain(std::iter::once((text.len(), ' ')))
    {
        if ident(c) {
            start.get_or_insert(at);
            continue;
        }
        let Some(first) = start.take() else {
            continue;
        };
        if keep(text.get(at..).unwrap_or("")) {
            kept.push((from.saturating_add(first), from.saturating_add(at)));
        }
    }
    kept.sort_by(|&(a, b), &(c, d)| view.get(a..b).cmp(&view.get(c..d)));
    kept.dedup_by(|&mut (a, b), &mut (c, d)| view.get(a..b) == view.get(c..d));
    kept
}

/// The key the lexical index records `name` under: its first ASCII identifier run
/// ([`identifier_runs`]), the name itself for an ASCII identifier (`$helper` gives `helper`), or
/// `None` when it has none (`$`). Every line that holds `name` holds its key, so the key's places
/// are a superset of the name's: a call check on the exact name filters them
/// ([`TestFile::calls`]), and the common-name count may count in excess, the safe direction (a
/// name counted common leaves its unit Undetermined, never Untested). O(n) in the name.
fn index_key(name: &str) -> Option<&str> {
    identifier_runs(name).next()
}

/// Whether `view` calls `name` ([`called_identifiers`] over the whole view). For tests of the call
/// rule; the search looks calls up in each test unit's precomputed set.
#[cfg(test)]
fn calls(view: &str, name: &str) -> bool {
    called_identifiers(view, 0, view.len())
        .iter()
        .any(|&(a, b)| view.get(a..b) == Some(name))
}

/// `rest` past a leading turbofish (`::<…>`, nested angle brackets balanced), `rest` itself when
/// it opens with none, or `""` when the turbofish does not close within [`MAX_TURBOFISH_BYTES`] or
/// meets a stop first. Brackets nest: an array type (`[u8; 4]`, at any position) and a const block
/// (`{ 3 }`, only where a generic argument starts: after `<` or `,`) are skipped whole, so inside
/// them only [`TURBOFISH_NESTED_STOPS`] stop the scan and their `<`, `>` and `;` are not counted;
/// outside them [`TURBOFISH_STOPS`] and any other `{` stop it. A bracket closes only with its own
/// kind, and brackets nest at most [`MAX_TURBOFISH_BRACKET_DEPTH`] deep (their kinds kept in one
/// word, no allocation). A malformed or unterminated list reads as no call, a const block written
/// right after a closed array type (`::<[u8; 4]{N}>`) included; the scan stays bounded. The text
/// is untrusted, so the scan is bounded: each occurrence costs O([`MAX_TURBOFISH_BYTES`]),
/// whatever follows it.
fn skip_turbofish(rest: &str) -> &str {
    let Some(args) = rest.strip_prefix(TURBOFISH_OPENER) else {
        return rest;
    };
    let mut angles = 1usize;
    // The open brackets, innermost in the low bit (set for `[`, clear for `{`), and their count.
    let mut kinds = 0u64;
    let mut brackets = 0u32;
    let mut argument_start = true;
    for (at, c) in args.char_indices() {
        if at >= MAX_TURBOFISH_BYTES || TURBOFISH_NESTED_STOPS.contains(&c) {
            return "";
        }
        if brackets > 0 {
            match c {
                '[' | '{' if brackets >= MAX_TURBOFISH_BRACKET_DEPTH => return "",
                '[' | '{' => {
                    kinds = (kinds << 1) | u64::from(c == '[');
                    brackets = brackets.saturating_add(1);
                }
                // MAGI Loop 2 M4: a bracket closes only with its own kind; `[u8; 4}` is malformed.
                ']' | '}' if (kinds & 1 == 1) != (c == ']') => return "",
                ']' | '}' => {
                    kinds >>= 1;
                    brackets = brackets.saturating_sub(1);
                }
                _ => {}
            }
            continue;
        }
        match c {
            '[' | '{' if c == '[' || argument_start => {
                kinds = u64::from(c == '[');
                brackets = 1;
            }
            '{' => return "",
            c if TURBOFISH_STOPS.contains(&c) => return "",
            '<' => angles = angles.saturating_add(1),
            '>' => {
                angles = angles.saturating_sub(1);
                if angles == 0 {
                    return args.get(at.saturating_add(1)..).unwrap_or("");
                }
            }
            _ => {}
        }
        if !c.is_whitespace() {
            argument_start = matches!(c, '<' | ',');
        }
    }
    ""
}

/// The companion key of a test: [`TEST_KEY_PREFIX`] and the shape of `review_rag::companion_key`.
fn companion_key(file: &str, old_side: bool, (first, last): (u32, u32)) -> String {
    let side = if old_side { OLD_SIDE_KEY_MARKER } else { "" };
    format!(
        "{TEST_KEY_PREFIX}{}:{file}:{side}{first}-{last}",
        file.len()
    )
}

/// The module group of a language id ([`LANGUAGE_GROUPS`]), the id itself otherwise.
fn language_group(id: &str) -> &str {
    LANGUAGE_GROUPS
        .iter()
        .find(|(lang, _)| *lang == id)
        .map_or(id, |(_, group)| group)
}

/// Whether `path` is a C or C++ header.
fn is_header(path: &str) -> bool {
    file_extension(path)
        .is_some_and(|ext| HEADER_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
}

/// `path` without its last extension: `src/pkg/audit.py` gives `src/pkg/audit`. A Rust
/// `…/name/mod.rs` is keyed by its folder (`src/pay/mod.rs` gives `src/pay`,
/// [`rust_module_folder`]), as its candidate test paths name it. O(n).
fn module_key(path: &str) -> &str {
    if let Some(folder) = rust_module_folder(path) {
        return folder;
    }
    match file_extension(path) {
        Some(ext) => path
            .get(..path.len().saturating_sub(ext.len().saturating_add(1)))
            .unwrap_or(path),
        None => path,
    }
}

/// The units of one file and side with each of their names, as `(unit, position in its names)`,
/// sorted by name ([`Search::ensure_name_order`]).
type NameOrder = Vec<(usize, usize)>;

/// The range test units that call one name, as `(range position, test positions)` in position
/// order ([`Search::by_name`]).
type CallPlaces = Vec<(usize, Vec<usize>)>;

#[cfg(test)]
thread_local! {
    /// The candidate units the pairing visited on this thread ([`count_pair_visit`]): a deterministic
    /// measure of its work for the pairing-cost test, which reads it before and after a search.
    static PAIR_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Counts one candidate visited by the pairing: in [`Search::pairs_until_cap`] an entry of the
/// name order read for a test's call, or a unit it pairs with; in [`Search::by_name`] a range
/// file checked for a unit, and in [`Search::places_calling`] an occurrence of the name read. Test
/// builds only; nothing in a release build. O(1).
fn count_pair_visit() {
    #[cfg(test)]
    PAIR_VISITS.with(|visits| visits.set(visits.get().saturating_add(1)));
}

#[cfg(test)]
thread_local! {
    /// The container comparisons the name resolution made on this thread ([`count_container_compare`]): a
    /// deterministic measure of its work for the container-lookup cost test.
    static CONTAINER_COMPARES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Counts one comparison of a container's lines made by [`container_at`]. Test builds only; nothing in a
/// release build. O(1).
fn count_container_compare() {
    #[cfg(test)]
    CONTAINER_COMPARES.with(|compares| compares.set(compares.get().saturating_add(1)));
}

/// The first container of `containers` whose lines are exactly `lines`, if any. `containers` is sorted by
/// lines, stably ([`named`]), so the first of a run of equal lines is the first the extraction gave: a
/// binary search, O(log C) comparisons for C containers, never a scan of the file's containers per unit
/// (a generated file of many classes stays O(U log C) for U changed units).
fn container_at(containers: &[ContainerNames], lines: (u32, u32)) -> Option<&ContainerNames> {
    let first = containers.partition_point(|(at, _, _)| {
        count_container_compare();
        *at < lines
    });
    containers.get(first).filter(|(at, _, _)| {
        count_container_compare();
        *at == lines
    })
}

/// The name at `(unit, position)` of a name order ([`Search::ensure_name_order`]), or `""` for a
/// position that holds none. O(1).
fn name_at(names: &[Vec<String>], (unit, position): (usize, usize)) -> &str {
    names
        .get(unit)
        .and_then(|list| list.get(position))
        .map_or("", String::as_str)
}

/// The last `/`-segment of a module key.
fn last_segment(key: &str) -> &str {
    key.rsplit('/').next().unwrap_or(key)
}

/// Joins a relative import to the folder of `test_path`, resolving `.` and `..`; `None` when it
/// climbs above the root.
fn resolve_relative(test_path: &str, module: &str) -> Option<String> {
    let mut parts: Vec<&str> = test_path.split('/').collect();
    parts.pop();
    for segment in module.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            other => parts.push(other),
        }
    }
    Some(parts.join("/"))
}

/// A test unit of a loaded file, with what its state needs.
struct TestUnit {
    /// Its label.
    label: String,
    /// Its first and last line.
    lines: (u32, u32),
    /// The token cost of its text (REQ-T10b).
    cost: usize,
    /// Whether its mark text holds an assertion (REQ-T16 b).
    assertion: bool,
    /// Whether it is marked skipped, by itself or by an enclosing scope (REQ-T16d).
    skipped: bool,
    /// Whether a hunk of the range touches it (every unit, for a file reviewed whole).
    changed: bool,
    /// The identifiers it calls, as byte ranges of its file's view ([`called_identifiers`]).
    called: Vec<(usize, usize)>,
}

/// A named top-level unit of a range file, with its pieces, for the common-name count and the
/// REQ-T03 whole-file clause.
struct Span {
    /// Its first and last line.
    lines: (u32, u32),
    /// Its name.
    name: String,
    /// Whether it is a test unit or lies inside one.
    test: bool,
    /// Its pieces, when it is a block ([`is_block`]): sorted, covering its lines once.
    pieces: Vec<Span>,
}

impl Span {
    /// The span of `unit` and, for a block, of its pieces down to [`MAX_DEFINITION_DEPTH`] levels,
    /// as `rag::FileUnits::at` splits them. O(bytes of `unit` · depth).
    fn build(extractor: &ExtractorKind, unit: &SemanticUnit, in_test: bool, depth: usize) -> Self {
        let test = in_test || extractor.is_test_unit(unit);
        let pieces = if is_block(unit.kind) && depth < MAX_DEFINITION_DEPTH {
            extractor
                .split_block(unit)
                .iter()
                .map(|piece| Self::build(extractor, piece, test, depth.saturating_add(1)))
                .collect()
        } else {
            Vec::new()
        };
        Self {
            lines: (unit.start_line, unit.end_line),
            name: unit.name.clone(),
            test,
            pieces,
        }
    }

    /// Appends to `out` the names of every non-test span of `spans` at any depth: top-level units
    /// and their pieces (methods and associated functions of an impl or a class), so a call such as
    /// `Cfg::new()` counts as a reference to the file (REQ-T03 second clause). Test spans and their
    /// pieces are skipped. O(spans), depth at most [`MAX_DEFINITION_DEPTH`].
    fn names<'a>(spans: &'a [Span], out: &mut Vec<&'a str>) {
        for span in spans.iter().filter(|s| !s.test) {
            if !span.name.is_empty() {
                out.push(span.name.as_str());
            }
            Self::names(&span.pieces, out);
        }
    }

    /// The narrowest span of `spans` (sorted, disjoint) around `line`: the piece that holds it, again
    /// while that piece is strictly smaller, as `rag::FileUnits::at` does. O(depth · log s).
    fn narrowest(spans: &[Span], line: u32) -> Option<&Span> {
        fn around(list: &[Span], line: u32) -> Option<&Span> {
            let at = list.partition_point(|s| s.lines.1 < line);
            list.get(at).filter(|s| s.lines.0 <= line)
        }
        let mut span = around(spans, line)?;
        while let Some(piece) = around(&span.pieces, line) {
            let width = |s: &Span| s.lines.1.saturating_sub(s.lines.0);
            if width(piece) >= width(span) {
                break;
            }
            span = piece;
        }
        Some(span)
    }
}

/// Whether units of `kind` are blocks an extractor splits ([`LanguageExtractor::split_block`]).
fn is_block(kind: UnitKind) -> bool {
    matches!(
        kind,
        UnitKind::Impl | UnitKind::Class | UnitKind::Trait | UnitKind::Module
    )
}

/// The test units `unit` stands for: a test container (a `mod tests`, a `class Test*`, a Java test
/// class) is split into its test members, down to [`MAX_DEFINITION_DEPTH`] levels, so each member's
/// marks, assertions and calls are its own (REQ-T16d: one skipped member never skips the others); a
/// container with no test member found, or any other test unit, stands for itself. A block's header
/// pieces are never members. A piece that is a plain block (a `mod` or `class` that is no test unit)
/// gives the test members found inside it, and nothing when it holds none. O(bytes of `unit` · depth).
fn test_members(extractor: &ExtractorKind, unit: &SemanticUnit, depth: usize) -> Vec<SemanticUnit> {
    if !is_block(unit.kind) || depth >= MAX_DEFINITION_DEPTH {
        return vec![unit.clone()];
    }
    let members = block_test_members(extractor, unit, depth);
    if members.is_empty() {
        vec![unit.clone()]
    } else {
        members
    }
}

/// The test members of block `block`'s pieces ([`test_members`] of each piece that is a test unit),
/// descending into the pieces that are plain blocks, which never stand for themselves.
// MAGI FIX (Loop2 iter16 U1): a `mod tests` whose tests sit in nested plain modules had no test
// member, so the whole module was one test unit: a change in one nested test counted it shown while
// only that test reached the batch.
fn block_test_members(
    extractor: &ExtractorKind,
    block: &SemanticUnit,
    depth: usize,
) -> Vec<SemanticUnit> {
    if depth >= MAX_DEFINITION_DEPTH {
        return Vec::new();
    }
    let deeper = depth.saturating_add(1);
    extractor
        .split_block(block)
        .iter()
        .filter(|p| p.kind != block.kind || p.name != block.name)
        .flat_map(|p| {
            if extractor.is_test_unit(p) {
                test_members(extractor, p, deeper)
            } else if is_block(p.kind) {
                block_test_members(extractor, p, deeper)
            } else {
                Vec::new()
            }
        })
        .collect()
}

/// A file whose test units may associate: a range file (new side) or a candidate read.
struct TestFile {
    /// Its path.
    path: String,
    /// Its code-only view.
    view: String,
    /// Its test units, sorted by line.
    tests: Vec<TestUnit>,
    /// The test units of a test-infrastructure file, sorted by line: never paired (REQ-T01b), but a
    /// call from one leaves the search for the called unit incomplete ([`Search::by_name`]).
    unpaired: Vec<TestUnit>,
    /// Every identifier of its code-only view, as byte ranges of `view` ([`file_identifiers`]).
    identifiers: Vec<(usize, usize)>,
    /// The side it was read from.
    old_side: bool,
    /// Whether it is a range file.
    changed: bool,
}

impl TestFile {
    /// Loads `text`: its code-only view, its test units (test containers split into their test
    /// members, [`test_members`]) with their marks, its named units for the common-name count, and,
    /// when it has test units, every identifier of its view (U27, [`file_identifiers`]).
    /// O(bytes of `text` · depth + k·log k) for its k identifiers.
    ///
    /// # Arguments
    ///
    /// * `extractor` - The file's extractor.
    /// * `path` - The file's path.
    /// * `text` - Its content.
    /// * `hunks` - The new-side runs of lines the range adds ([`new_side_added_lines`]), `None` for a file
    ///   reviewed whole.
    /// * `old_side` - The side it was read from.
    /// * `changed` - Whether it is a range file.
    /// * `with_tests` - Whether its test units pair; for test infrastructure they go to `unpaired`.
    fn load(
        extractor: &ExtractorKind,
        path: &str,
        text: &str,
        hunks: Option<&[(u32, u32)]>,
        (old_side, changed, with_tests): (bool, bool, bool),
    ) -> (Self, Vec<Span>) {
        let units = extractor.extract_units(text, path, ChangedLines::All);
        let view = extractor.code_only_view(text);
        let starts = line_starts(text);
        let runs = MarkRuns::new(&view);
        let mut scopes: Option<Vec<(u32, u32)>> = None;
        let mut tests = Vec::new();
        let mut unpaired = Vec::new();
        let mut spans = Vec::new();
        for unit in &units {
            if unit.kind != UnitKind::TopLevel && changed {
                spans.push(Span::build(extractor, unit, false, 0));
            }
            if !extractor.is_test_unit(unit) {
                continue;
            }
            // [Loop2 iter16 L3] An infrastructure file's tests are read too, apart: they never pair, but one that
            // calls a unit means the search for that unit cannot finish (REQ-T14c).
            let into = if with_tests {
                &mut tests
            } else {
                &mut unpaired
            };
            for member in test_members(extractor, unit, 0) {
                let lines = (member.start_line, member.end_line);
                let mark = runs.text(text, &starts, &member);
                let scoped = scopes
                    .get_or_insert_with(|| extractor.skipped_scopes(text))
                    .iter()
                    .any(|&(a, b)| (a..=b).contains(&lines.0));
                let (from, to) = unit_bytes(&starts, lines);
                into.push(TestUnit {
                    called: called_identifiers(&view, from, to),
                    label: member.name.clone(),
                    lines,
                    cost: estimate_tokens(&member.content),
                    assertion: extractor.has_assertion(&mark),
                    skipped: scoped || extractor.is_skipped_test(&mark),
                    changed: hunks
                        .is_none_or(|hs| hs.iter().any(|&(a, b)| a <= lines.1 && lines.0 <= b)),
                });
            }
        }
        // Constructs come first and gap units (one-line calls) after them, so the documented order is restored
        // here; `test_at` and `anchor_of` binary-search it. Stable: equal lines keep extraction order.
        tests.sort_by_key(|t| t.lines);
        unpaired.sort_by_key(|t| t.lines);
        let identifiers = if tests.is_empty() && unpaired.is_empty() {
            Vec::new()
        } else {
            file_identifiers(&view)
        };
        let file = Self {
            path: path.to_string(),
            view,
            tests,
            unpaired,
            identifiers,
            old_side,
            changed,
        };
        (file, spans)
    }

    /// Whether test unit `test` calls `name`: a binary search in its precomputed calls. O(log k).
    fn calls(&self, test: &TestUnit, name: &str) -> bool {
        test.called
            .binary_search_by(|&(a, b)| self.view.get(a..b).unwrap_or("").cmp(name))
            .is_ok()
    }

    /// Whether `name` appears as a whole identifier on a code line of the file (comments and
    /// strings do not count): the second signal a container's method name needs (U27). A binary
    /// search in its precomputed identifiers. O(log k).
    fn names(&self, name: &str) -> bool {
        self.identifiers
            .binary_search_by(|&(a, b)| self.view.get(a..b).unwrap_or("").cmp(name))
            .is_ok()
    }

    /// The position of the test unit that holds `line`, if any. O(log t).
    fn test_at(&self, line: u32) -> Option<usize> {
        unit_at(&self.tests, line)
    }

    /// Whether the unpaired test unit that holds `line`, if any, calls `name`. O(log t + log k).
    fn unpaired_calls_at(&self, line: u32, name: &str) -> bool {
        unit_at(&self.unpaired, line)
            .and_then(|at| self.unpaired.get(at))
            .is_some_and(|test| self.calls(test, name))
    }
}

/// The position of the unit of `units` (sorted by line, disjoint) that holds `line`, if any.
/// O(log t).
fn unit_at(units: &[TestUnit], line: u32) -> Option<usize> {
    let at = units.partition_point(|t| t.lines.1 < line);
    units.get(at).filter(|t| t.lines.0 <= line).map(|_| at)
}

/// A range file of the review.
struct RangeFile<'r> {
    /// Its path (the new path of a rename).
    path: String,
    /// Its extractor, if its language has one.
    extractor: Option<&'r ExtractorKind>,
    /// Its role by its language's test convention.
    role: TestPathRole,
    /// Its new side, loaded; `None` when it has none (deleted) or no extractor.
    file: Option<TestFile>,
    /// Its named top-level units, sorted by line.
    spans: Vec<Span>,
    /// The modules its text imports (test files only).
    imports: Vec<String>,
    /// Its new-side text, kept until the unit names are resolved: UTF-8 bytes shared with the
    /// review's cache, read through [`decode_text`].
    text: Option<Arc<[u8]>>,
}

/// What a candidate read gave, per `(path, side)`.
#[derive(Clone, Copy)]
enum Candidate {
    /// The path does not exist on that side: a complete answer.
    Absent,
    /// The search through this path could not complete.
    Incomplete,
    /// Loaded and paired with its code file.
    Loaded,
}

/// Releases, when dropped, every read the search made and did not keep (also on unwinding), so
/// nothing it left out stays held against the source's total: candidate paths, and the old side of
/// a code file read to name its old-side units.
struct ReleaseGuard<'s> {
    /// The review's source.
    source: &'s dyn ContentSource,
    /// Each read, by side and path, with whether it is kept (a candidate whose test was
    /// associated); the old side read to name units is never kept.
    read: Vec<(Face, String, bool)>,
}

impl Drop for ReleaseGuard<'_> {
    fn drop(&mut self) {
        for (face, path, kept) in &self.read {
            if !kept {
                self.source.release(*face, path);
            }
        }
    }
}

/// One stored relation of a unit with a test.
struct Found {
    /// The test.
    test: AssociatedTest,
    /// Its token cost.
    cost: usize,
    /// Its file's place: range files first, then candidates in read order.
    origin: usize,
    /// Whether it has an assertion.
    assertion: bool,
    /// Whether it is marked skipped.
    skipped: bool,
}

/// The search of one review: the region every index points into (DD3).
struct Search<'a> {
    /// The changed units, in range order: every unit position below indexes this slice.
    units: &'a [UnitKey],
    /// The lexical index of the range files (reference route and common-name count).
    index: &'a LexicalIndex,
    /// The review's content source.
    source: &'a dyn ContentSource,
    /// The language extractors.
    registry: &'a LanguageRegistry,
    /// The filter's path rules for a candidate path (REQ-T15 b).
    readable: &'a dyn Fn(&str) -> bool,
    /// The range files, deduplicated, in range order.
    range: Vec<RangeFile<'a>>,
    /// Each range file's position.
    range_pos: BTreeMap<String, usize>,
    /// The candidate files loaded, in read order.
    candidates: Vec<TestFile>,
    /// What each `(path, side)` read gave.
    memo: BTreeMap<(String, bool), Candidate>,
    /// By unit, the names it answers to: one for a definition, its own name and its methods' for a
    /// container (an `impl`, a class, a trait: [`container_names`]); empty when none resolves.
    names: Vec<Vec<String>>,
    /// By unit, the type names that confirm a method name when its names come from a container
    /// (U27): its own name, and for a Rust trait impl the implementing type too; its other names
    /// are method names, which count only in a test file that names one of these
    /// ([`Search::name_counts`]). Empty for any other unit.
    owners: Vec<Vec<String>>,
    /// By unit, whether its search could not complete.
    incomplete: Vec<bool>,
    /// By unit, its relations.
    found: Vec<Vec<Found>>,
    /// Relations stored, by `(unit, origin, test position)`.
    seen: BTreeSet<(usize, usize, usize)>,
    /// The first unit each range test unit associates with, by `(range position, test position)`.
    anchors: BTreeMap<(usize, usize), usize>,
    /// The memorized common-name verdicts.
    common: BTreeMap<String, bool>,
    /// The range test units that call each name looked up by reference, by range position, then
    /// test position ([`Search::by_name`]): memorized per name, freed with the review.
    callers_by_file: BTreeMap<String, CallPlaces>,
    /// The range positions of the test-infrastructure files with an unpaired test unit that calls
    /// each name looked up by reference ([`Search::infrastructure_calling`]): memorized per name,
    /// freed with the review.
    infrastructure_callers: BTreeMap<String, Vec<usize>>,
    /// The code files of the range by language group and base name (the last segment of their
    /// path without extension), built once per review: a base name or an import is one lookup.
    modules: BTreeMap<String, BTreeMap<String, Vec<usize>>>,
    /// The positions of the units by file, new side then old side, built once per review and
    /// keyed by the paths `changed_units` already holds.
    unit_index: BTreeMap<&'a str, [Vec<usize>; 2]>,
    /// By file, new side then old side, its units with each of their names, as `(unit, name
    /// position in names[unit])` sorted by name: a test looks up the names it calls instead of
    /// checking every unit. Built on first use, at most once per file and side per review.
    name_order: BTreeMap<String, [Option<NameOrder>; 2]>,
    /// Whether [`MAX_ASSOCIATIONS`] ended the search.
    full: bool,
    /// Whether everything after this point is incomplete (a failed range read, an incomplete index).
    all_incomplete: bool,
    /// Candidate reads and bytes so far.
    reads: usize,
    bytes: usize,
    /// Whether a read cap stopped candidate reading.
    stopped: bool,
    /// The candidates to release.
    guard: ReleaseGuard<'a>,
}

impl<'a> Search<'a> {
    fn new(
        units: &'a [UnitKey],
        index: &'a LexicalIndex,
        source: &'a dyn ContentSource,
        registry: &'a LanguageRegistry,
        readable: &'a dyn Fn(&str) -> bool,
    ) -> Self {
        Self {
            units,
            index,
            source,
            registry,
            readable,
            range: Vec::new(),
            range_pos: BTreeMap::new(),
            candidates: Vec::new(),
            memo: BTreeMap::new(),
            names: vec![Vec::new(); units.len()],
            owners: vec![Vec::new(); units.len()],
            incomplete: vec![false; units.len()],
            found: units.iter().map(|_| Vec::new()).collect(),
            seen: BTreeSet::new(),
            anchors: BTreeMap::new(),
            common: BTreeMap::new(),
            callers_by_file: BTreeMap::new(),
            infrastructure_callers: BTreeMap::new(),
            modules: BTreeMap::new(),
            unit_index: units.iter().enumerate().fold(
                BTreeMap::new(),
                |mut index: BTreeMap<&str, [Vec<usize>; 2]>, (i, u)| {
                    let sides = index.entry(u.file.as_str()).or_default();
                    if let Some(side) = sides.get_mut(usize::from(u.old_side)) {
                        side.push(i);
                    }
                    index
                },
            ),
            name_order: BTreeMap::new(),
            full: false,
            all_incomplete: !index.callers_complete(),
            reads: 0,
            bytes: 0,
            stopped: false,
            guard: ReleaseGuard {
                source,
                read: Vec::new(),
            },
        }
    }

    /// Reads and loads each range file once, by its new path. A range file that cannot be read
    /// makes the whole search incomplete.
    fn load_range(&mut self, files: &[ReviewFile]) {
        for review_file in files {
            let path = review_file.path.as_str();
            if self.range_pos.contains_key(path) {
                continue;
            }
            let extractor = self.registry.get(path);
            let role = extractor.map_or(TestPathRole::Code, |e| e.test_path_role(path));
            // Shared with the review's cache, kept as read and decoded where it is used.
            let text = match self.source.read_shared(path) {
                Ok(Some(bytes)) => match decode_text(&bytes) {
                    Some(_) => Some(bytes),
                    None => {
                        self.all_incomplete = true;
                        None
                    }
                },
                Ok(None) => None,
                Err(_) => {
                    self.all_incomplete = true;
                    None
                }
            };
            // [Loop2 iter15 L1] The added lines, not the header ranges: a test reached only by git's context
            // lines is not changed, so it is reserved and sent whole as context.
            let hunks = review_file
                .diff
                .as_deref()
                .map(|diff| new_side_added_lines(path, diff));
            let (file, spans, imports) = match (extractor, text.as_deref().and_then(decode_text)) {
                (Some(e), Some(t)) => {
                    let with_tests = role != TestPathRole::Infrastructure;
                    let (file, spans) =
                        TestFile::load(e, path, t, hunks.as_deref(), (false, true, with_tests));
                    let imports = if role == TestPathRole::Test {
                        e.imported_modules(t)
                    } else {
                        Vec::new()
                    };
                    (Some(file), spans, imports)
                }
                _ => (None, Vec::new(), Vec::new()),
            };
            self.range_pos.insert(path.to_string(), self.range.len());
            self.range.push(RangeFile {
                path: path.to_string(),
                extractor,
                role,
                file,
                spans,
                imports,
                text,
            });
        }
        for (pos, range_file) in self.range.iter().enumerate() {
            let Some(extractor) = range_file.extractor else {
                continue;
            };
            if range_file.role != TestPathRole::Code {
                continue;
            }
            self.modules
                .entry(language_group(extractor.language_id()).to_string())
                .or_default()
                .entry(last_segment(module_key(&range_file.path)).to_string())
                .or_default()
                .push(pos);
        }
    }

    /// Resolves each unit's names: a unit with the lines of a container (an `impl` block, a class, a
    /// trait) answers to its own name and its methods' ([`container_names`]); any other unit to the
    /// narrowest named unit of its file, on its side, that holds its first line, or to that unit's
    /// container names when it is a container itself (a class's header piece). Unit keys are
    /// untouched: only the names searched change. An empty name and the [`UNNAMED_CONSTRUCT`]
    /// sentinel (`<anonymous>`, which no identifier can spell) are dropped, and a
    /// unit left with no name cannot be searched by call: it is incomplete; a container whose only
    /// confirming name is the sentinel cannot have a method call confirmed (U27): it is incomplete
    /// too. The old side read for an old-side unit is released when the search ends, like
    /// a candidate it does not keep. Each file and side is named once; a unit's container is found by
    /// binary search over the file's containers sorted by lines ([`container_at`]), so U changed units of
    /// a file of C containers cost O(U log C) comparisons, never U × C.
    fn resolve_names(&mut self) {
        let mut defs: BTreeMap<(&str, bool), NamedUnits> = BTreeMap::new();
        for (i, unit) in self.units.iter().enumerate() {
            let file = unit.file.as_str();
            let Some(extractor) = self.registry.get(file) else {
                continue;
            };
            let (source, range, range_pos) = (self.source, &self.range, &self.range_pos);
            let read = &mut self.guard.read;
            defs.entry((file, unit.old_side)).or_insert_with(|| {
                if unit.old_side {
                    let bytes = source.read_old(file).ok().flatten();
                    if bytes.is_some() {
                        read.push((Face::Old, file.to_string(), false));
                    }
                    let text = bytes.as_deref().and_then(decode_text);
                    named(extractor, file, text)
                } else {
                    let text = range_pos
                        .get(file)
                        .and_then(|&p| range.get(p))
                        .and_then(|r| r.text.as_deref())
                        .and_then(decode_text);
                    named(extractor, file, text)
                }
            });
            let line = unit.lines.0;
            let (owner, names) = defs
                .get(&(file, unit.old_side))
                .map(|(units, by_line, containers)| {
                    let names_at = |lines: (u32, u32)| {
                        container_at(containers, lines)
                            .map(|(_, signals, names)| (signals.clone(), names.clone()))
                    };
                    if let Some(found) = names_at(unit.lines) {
                        return found;
                    }
                    by_line
                        .get(line.saturating_sub(1) as usize)
                        .copied()
                        .flatten()
                        .and_then(|at| units.get(at as usize))
                        .map(|u| {
                            names_at((u.start_line, u.end_line))
                                .unwrap_or_else(|| (Vec::new(), vec![u.name.clone()]))
                        })
                        .unwrap_or_default()
                })
                .unwrap_or_default();
            if let Some(slot) = self.names.get_mut(i) {
                *slot = names;
            }
            if let Some(slot) = self.owners.get_mut(i) {
                *slot = owner;
            }
        }
        // MAGI FIX (Loop3 2A L2): an empty name or the `unnamed` sentinel was searched as `unnamed(`, found
        // nothing and read the unit as «none found»; neither is callable, so it is dropped before the emptiness check.
        // MAGI FIX (Loop2 iter14 L1): an anonymous class keeps its method names, but U27 confirms a method call
        // only by an owner signal, and a signal that is empty or the sentinel no test can write: such a unit is
        // never confirmable, so it is incomplete too, not «none found».
        let unnameable = |s: &String| s.is_empty() || s == UNNAMED_CONSTRUCT;
        for ((names, flag), signals) in self
            .names
            .iter_mut()
            .zip(self.incomplete.iter_mut())
            .zip(&self.owners)
        {
            names.retain(|name| !name.is_empty() && name != UNNAMED_CONSTRUCT);
            let unconfirmable = !signals.is_empty() && signals.iter().all(unnameable);
            if names.is_empty() || unconfirmable {
                *flag = true;
            }
        }
        for range_file in &mut self.range {
            range_file.text = None;
        }
    }

    /// Marks every unit of the range file at `pos` incomplete (an ambiguous pair).
    fn mark_file(&mut self, pos: usize) {
        let Some(range_file) = self.range.get(pos) else {
            return;
        };
        let units = self.unit_index.get(range_file.path.as_str());
        for &unit in units.into_iter().flatten().flatten() {
            if let Some(flag) = self.incomplete.get_mut(unit) {
                *flag = true;
            }
        }
    }

    /// Stores the relation of unit `unit` with test `t` of `file` (at `origin`); `false` once
    /// [`MAX_ASSOCIATIONS`] is reached.
    fn add(&mut self, unit: usize, origin: usize, t: usize) -> bool {
        if self.full {
            return false;
        }
        if self.seen.contains(&(unit, origin, t)) {
            return true;
        }
        if self.seen.len() >= MAX_ASSOCIATIONS {
            self.full = true;
            return false;
        }
        let Some(file) = self.origin_file(origin) else {
            return true;
        };
        let Some(test) = file.tests.get(t) else {
            return true;
        };
        if self.covers(unit, file, test) {
            return true;
        }
        let found = Found {
            test: AssociatedTest {
                file: file.path.clone(),
                label: test.label.clone(),
                lines: test.lines,
                old_side: file.old_side,
                changed: file.changed && test.changed,
                cost: test.cost,
                companion_key: companion_key(&file.path, file.old_side, test.lines),
            },
            cost: test.cost,
            origin,
            assertion: test.assertion,
            skipped: test.skipped,
        };
        let anchor = file.changed && test.changed;
        if let Some(list) = self.found.get_mut(unit) {
            list.push(found);
        }
        self.seen.insert((unit, origin, t));
        if anchor {
            let slot = self.anchors.entry((origin, t)).or_insert(unit);
            *slot = (*slot).min(unit);
        }
        true
    }

    /// Whether test unit `test` of `file` lies inside unit `unit` (overlapping lines of the same
    /// file and side): a unit is never its own test. O(1).
    fn covers(&self, unit: usize, file: &TestFile, test: &TestUnit) -> bool {
        self.units.get(unit).is_some_and(|k| {
            k.file == file.path
                && k.old_side == file.old_side
                && k.lines.0 <= test.lines.1
                && test.lines.0 <= k.lines.1
        })
    }

    /// The loaded test file at `origin`: a range file below the range length, a candidate past it.
    /// O(1).
    fn origin_file(&self, origin: usize) -> Option<&TestFile> {
        match origin.checked_sub(self.range.len()) {
            None => self.range.get(origin).and_then(|r| r.file.as_ref()),
            Some(c) => self.candidates.get(c),
        }
    }

    /// Builds, once per review, the name order of `code` on `old_side` ([`Search::name_order`]):
    /// its units with each of their names, sorted by name then position. O(n log n) for its n
    /// names; nothing on later calls.
    fn ensure_name_order(&mut self, code: &str, old_side: bool) {
        let side = usize::from(old_side);
        if self
            .name_order
            .get(code)
            .and_then(|sides| sides.get(side))
            .is_some_and(Option::is_some)
        {
            return;
        }
        let names = &self.names;
        let mut order: Vec<(usize, usize)> = self
            .unit_index
            .get(code)
            .and_then(|sides| sides.get(side))
            .into_iter()
            .flatten()
            .flat_map(|&unit| (0..names.get(unit).map_or(0, Vec::len)).map(move |n| (unit, n)))
            .collect();
        order.sort_by(|&a, &b| name_at(names, a).cmp(name_at(names, b)).then(a.cmp(&b)));
        if let Some(slot) = self
            .name_order
            .entry(code.to_string())
            .or_default()
            .get_mut(side)
        {
            *slot = Some(order);
        }
    }

    /// Associates the test units of `file` (at `origin`) with the units of `code` on `old_side`
    /// that they call; with `whole_file`, a test unit that calls none of `code`'s named units (at any
    /// depth: methods and associated functions included, [`Span::names`])
    /// associates with all of them (REQ-T03). `false` once the relation cap is reached.
    ///
    /// Each test looks up the names it calls in the file's name order ([`Search::ensure_name_order`])
    /// instead of checking every unit, and the pairs are produced only up to the one that reaches
    /// the relation cap ([`Search::pairs_until_cap`]). O(n log n) once per file and side for its n
    /// names; each distinct called name is decided once per test file, O(log n + m) for its m
    /// entries ([`Search::accepted_units`]); then O(k·log d + a) per test unit for its k calls, the
    /// d distinct names of the file and the a accepted units it pairs with, and at most
    /// [`MAX_ASSOCIATIONS`] pairs stored in all: a file of many units and many tests is no longer
    /// paired test by unit, even when U27 accepts none of the units a name reaches.
    fn pair(&mut self, origin: usize, code: &str, old_side: bool, whole_file: bool) -> bool {
        self.ensure_name_order(code, old_side);
        for (t, unit) in self.pairs_until_cap(origin, code, old_side, whole_file) {
            if !self.add(unit, origin, t) {
                return false;
            }
        }
        true
    }

    /// The pairs `(test position, unit)` [`Search::pair`] stores, in test then unit order, ending at
    /// the first one [`Search::add`] refuses for the relation cap: a pair not already stored when
    /// the cap is reached. Counts the stored relations as `add` would (a unit never pairs with a test
    /// inside it), so the pairs `add` sees and its answers are those of the full list. The
    /// whole-file fallback walks the file's units the same way. The units a called name accepts
    /// are decided on its first call and kept for the rest of this call (a region freed on return),
    /// so a name U27 rejects everywhere costs one walk, not one per test. Complexity as in
    /// [`Search::pair`].
    fn pairs_until_cap(
        &self,
        origin: usize,
        code: &str,
        old_side: bool,
        whole_file: bool,
    ) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        let order: &[(usize, usize)] = self
            .name_order
            .get(code)
            .and_then(|sides| sides.get(usize::from(old_side)))
            .and_then(Option::as_ref)
            .map_or(&[], Vec::as_slice);
        let Some(file) = self.origin_file(origin) else {
            return pairs;
        };
        if order.is_empty() {
            return pairs;
        }
        let file_names: BTreeSet<&str> = if whole_file {
            self.range_pos
                .get(code)
                .and_then(|&p| self.range.get(p))
                .map(|r| {
                    let mut names = Vec::new();
                    Span::names(&r.spans, &mut names);
                    names.into_iter().collect()
                })
                .unwrap_or_default()
        } else {
            BTreeSet::new()
        };
        let all_units: BTreeSet<usize> = if whole_file {
            order.iter().map(|&(unit, _)| unit).collect()
        } else {
            BTreeSet::new()
        };
        let mut stored = self.seen.len();
        // MAGI FIX (Loop2 iter6 L1): when U27 rejected every entry of a called name, no pair was stored
        // and the cap never stopped the walk, so each test read all the entries again (T × U). The
        // accepted units of a name depend only on the name and this file: decided once per name.
        let mut accepted: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (t, test) in file.tests.iter().enumerate() {
            let mut called: BTreeSet<usize> = BTreeSet::new();
            let mut names_file = false;
            for &(a, b) in &test.called {
                let name = file.view.get(a..b).unwrap_or("");
                let units = accepted
                    .entry(name)
                    .or_insert_with(|| self.accepted_units(order, name, file));
                called.extend(units.iter().copied());
                names_file = names_file || file_names.contains(name);
            }
            let units = if called.is_empty() && whole_file && !names_file {
                &all_units
            } else {
                &called
            };
            for &unit in units {
                count_pair_visit();
                pairs.push((t, unit));
                if self.seen.contains(&(unit, origin, t)) {
                    continue;
                }
                if stored >= MAX_ASSOCIATIONS {
                    return pairs;
                }
                if !self.covers(unit, file, test) {
                    stored = stored.saturating_add(1);
                }
            }
        }
        pairs
    }

    /// The units of `order` that a call of `name` in `file` may associate, in name order: the
    /// entries named `name`, found by one binary search and one walk, kept when U27 lets the call
    /// count ([`Search::name_counts`]). O(log n + m·s·log k) for the file's n names, the m entries
    /// named `name`, a unit's s confirming names and the file's k identifiers.
    fn accepted_units(&self, order: &[(usize, usize)], name: &str, file: &TestFile) -> Vec<usize> {
        let start = order.partition_point(|&e| name_at(&self.names, e) < name);
        order
            .get(start..)
            .unwrap_or(&[])
            .iter()
            .inspect(|_| count_pair_visit())
            .take_while(|&&e| name_at(&self.names, e) == name)
            .map(|&(unit, _)| unit)
            .filter(|&unit| self.name_counts(unit, name, file))
            .collect()
    }

    /// The range positions whose module key matches `module` (exactly, or as a `/`-suffix with
    /// `exact` false), among the code files of `group`: one lookup in the module index, then a
    /// check of each file with that base name. O(log f + m) for m files of that base name.
    fn modules(&self, module: &str, group: &str, exact: bool) -> Vec<usize> {
        self.by_stem(last_segment(module), group)
            .into_iter()
            .filter(|&pos| {
                let Some(r) = self.range.get(pos) else {
                    return false;
                };
                let key = module_key(&r.path);
                key == module
                    || (!exact
                        && key.len() > module.len()
                        && key.ends_with(module)
                        && key
                            .get(..key.len().saturating_sub(module.len()))
                            .is_some_and(|head| head.ends_with('/')))
            })
            .collect()
    }

    /// Pairs the test file at `test` with the code files of `matches`, or, when they are two
    /// modules (two files of the same role: two headers or two implementations), with none,
    /// leaving their units incomplete. A code file pairs on both sides: its old-side units are
    /// those of a file the range deletes (T-S31 a), whose range test is never read as a candidate.
    /// A C or C++ header and an implementation with the same base name count as one module wherever
    /// they live; the test must still call a unit for a pair. `false` once the relation cap is
    /// reached.
    fn pair_module(&mut self, test: usize, matches: &[usize]) -> bool {
        let headers = matches
            .iter()
            .filter(|&&m| self.range.get(m).is_some_and(|r| is_header(&r.path)))
            .count();
        if headers > 1 || matches.len().saturating_sub(headers) > 1 {
            for &m in matches {
                self.mark_file(m);
            }
            return true;
        }
        for &m in matches {
            if m == test {
                continue;
            }
            let Some(code) = self.range.get(m).map(|r| r.path.clone()) else {
                continue;
            };
            if !self.pair(test, &code, false, false) || !self.pair(test, &code, true, false) {
                return false;
            }
        }
        true
    }

    /// Pairs the range files: each with itself, each test file with its code file by base name
    /// and by the modules it imports (REQ-T02, T02b, T02c, T03).
    fn pair_range(&mut self) {
        for pos in 0..self.range.len() {
            let Some(range_file) = self.range.get(pos) else {
                continue;
            };
            let Some(extractor) = range_file.extractor else {
                continue;
            };
            if range_file.file.is_none() || range_file.role == TestPathRole::Infrastructure {
                continue;
            }
            let path = range_file.path.clone();
            let role = range_file.role;
            // Read once, here: taken, not copied.
            let imports = self
                .range
                .get_mut(pos)
                .map(|r| std::mem::take(&mut r.imports))
                .unwrap_or_default();
            if !self.pair(pos, &path, false, true) {
                return;
            }
            if role != TestPathRole::Test {
                continue;
            }
            let group = language_group(extractor.language_id()).to_string();
            if let Some(base) = extractor.test_base_name(&path) {
                let matches = self.by_stem(&base, &group);
                if !self.pair_module(pos, &matches) {
                    return;
                }
            }
            for module in &imports {
                let matches = if module.starts_with(RELATIVE_CURRENT)
                    || module.starts_with(RELATIVE_PARENT)
                {
                    resolve_relative(&path, module)
                        .map(|key| self.modules(&key, &group, true))
                        .unwrap_or_default()
                } else {
                    self.by_suffix(module, &group)
                };
                if !self.pair_module(pos, &matches) {
                    return;
                }
            }
        }
    }

    /// The code files of `group` whose base name is `stem`, from the module index. O(log f + m).
    fn by_stem(&self, stem: &str, group: &str) -> Vec<usize> {
        self.modules
            .get(group)
            .and_then(|stems| stems.get(stem))
            .cloned()
            .unwrap_or_default()
    }

    /// The code files a non-relative module resolves to: as a `/`-suffix of their module key,
    /// cutting segments from the right until one matches. O(s · (log f + m)) for s segments.
    fn by_suffix(&self, module: &str, group: &str) -> Vec<usize> {
        let mut candidate = module;
        loop {
            let matches = self.modules(candidate, group, false);
            if !matches.is_empty() {
                return matches;
            }
            match candidate.rsplit_once('/') {
                Some((head, _)) if !head.is_empty() => candidate = head,
                _ => return Vec::new(),
            }
        }
    }

    /// Whether `name` is common: more than [`MAX_CALLERS_PER_NAME`] units name it outside test
    /// files and test units (infrastructure files such as `conftest.py`, `fixtures/` and
    /// `support/` hold no tests, REQ-T01b, so their occurrences count), its definitions and
    /// same-named units aside (D1). Each occurrence is
    /// counted in the narrowest unit around it, as `rag::callers_for` counts callers (a method, not
    /// its class). Every name is common when the index stopped recording occurrences
    /// ([`LexicalIndex::callers_complete`] is false): the callers past the cap are not counted, so
    /// no name can be shown rare (REQ-T14c, an index at its cap). Occurrences are read under the
    /// name's [`index_key`]; a name with none is common. Memorized per name;
    /// O(occurrences of `name` · depth · log s).
    fn is_common(&mut self, name: &str) -> bool {
        // MAGI FIX (Loop3 2A L3): past the occurrence cap a name with more than
        // MAX_CALLERS_PER_NAME callers counted fewer, and its test associated by reference.
        if !self.index.callers_complete() {
            return true;
        }
        if let Some(&known) = self.common.get(name) {
            return known;
        }
        // MAGI FIX (Loop2 iter10 L2): the index records `$helper` as `helper`; a name with no
        // index key (`$`) cannot be counted, so it is common (Undetermined, never Untested).
        let Some(key) = index_key(name) else {
            return true;
        };
        let defined = self.index.definitions(name);
        let mut callers: BTreeSet<(usize, u32, u32)> = BTreeSet::new();
        for (file, line) in self.index.occurrences(key) {
            if defined
                .iter()
                .any(|(f, a, b)| f == file && (*a..=*b).contains(&line))
            {
                continue;
            }
            let Some(range_file) = self.range_pos.get(file).and_then(|&p| self.range.get(p)) else {
                continue;
            };
            if range_file.role == TestPathRole::Test {
                continue;
            }
            let Some(span) = Span::narrowest(&range_file.spans, line) else {
                continue;
            };
            if span.test || span.name == name {
                continue;
            }
            let pos = self.range_pos.get(file).copied().unwrap_or(0);
            callers.insert((pos, span.lines.0, span.lines.1));
            if callers.len() > MAX_CALLERS_PER_NAME {
                break;
            }
        }
        let common = callers.len() > MAX_CALLERS_PER_NAME;
        self.common.insert(name.to_string(), common);
        common
    }

    /// Associates by reference (REQ-T04): each new-side unit, through each of its names that is not
    /// common, with the range test units that call that name. A name cut as common leaves the unit
    /// incomplete (never Untested, T-S25), whatever its other names find: a test reached only through
    /// the cut name was not searched.
    fn by_reference(&mut self) {
        for unit in 0..self.units.len() {
            let Some(key) = self.units.get(unit) else {
                continue;
            };
            if key.old_side {
                continue;
            }
            let names = self.names.get(unit).cloned().unwrap_or_default();
            for name in &names {
                if self.is_common(name) {
                    if let Some(flag) = self.incomplete.get_mut(unit) {
                        *flag = true;
                    }
                    continue;
                }
                if !self.by_name(unit, name) {
                    return;
                }
            }
        }
    }

    /// Associates unit `unit` with the range test units that call `name`; `false` once the
    /// relation cap is reached. Each test unit is checked for the call once, however many lines of
    /// it name the unit (checking per occurrence scanned a long test once per line, quadratic).
    ///
    /// The test units that call `name` depend only on the name, so they are found once per name
    /// ([`Search::places_calling`]); U27 depends only on the unit and the test file
    /// ([`Search::name_counts`]), so it is checked once per file. O(f·s·log k) per unit for the
    /// f range files that call `name`, plus the pairs it stores: a name that U27 rejects for many
    /// units no longer rereads every test that calls it for each of them.
    fn by_name(&mut self, unit: usize, name: &str) -> bool {
        // MAGI FIX (Loop2 iter6 L1): every unit reread every place of its name, and when U27
        // rejected them all nothing was stored and the cap never stopped the walk (U × T).
        if !self.callers_by_file.contains_key(name) {
            let places = self.places_calling(name);
            self.callers_by_file.insert(name.to_string(), places);
            let infrastructure = self.infrastructure_calling(name);
            self.infrastructure_callers
                .insert(name.to_string(), infrastructure);
        }
        // [Loop2 iter16 L3] A reviewed infrastructure file never pairs (REQ-T01b), but a test in it that calls
        // the unit means the reviewed files may hold its test: the search cannot finish (REQ-T14c).
        let called_from_infrastructure = self
            .infrastructure_callers
            .get(name)
            .map_or(&[][..], Vec::as_slice)
            .iter()
            .filter_map(|&pos| self.range.get(pos).and_then(|r| r.file.as_ref()))
            .any(|f| self.name_counts(unit, name, f));
        if called_from_infrastructure {
            self.set_incomplete(unit);
        }
        let mut places: Vec<(usize, usize)> = Vec::new();
        for (pos, tests) in self
            .callers_by_file
            .get(name)
            .map_or(&[][..], Vec::as_slice)
        {
            count_pair_visit();
            let counts = self
                .range
                .get(*pos)
                .and_then(|r| r.file.as_ref())
                .is_some_and(|f| self.name_counts(unit, name, f));
            if counts {
                places.extend(tests.iter().map(|&t| (*pos, t)));
            }
        }
        places.into_iter().all(|(pos, t)| self.add(unit, pos, t))
    }

    /// The range test units that call `name`, grouped by range position, both in position order:
    /// every occurrence of `name` (read under its [`index_key`]) in a range file that is not
    /// infrastructure, kept when the test
    /// unit around it calls `name` ([`TestFile::calls`]). O(o·log o + c) for the o occurrences of
    /// `name` and the cost c of the call checks.
    fn places_calling(&self, name: &str) -> CallPlaces {
        let candidates: BTreeSet<(usize, usize)> = self
            .index
            .occurrences(index_key(name).unwrap_or(name))
            .inspect(|_| count_pair_visit())
            .filter_map(|(file, line)| {
                let pos = *self.range_pos.get(file)?;
                let range_file = self.range.get(pos)?;
                if range_file.role == TestPathRole::Infrastructure {
                    return None;
                }
                Some((pos, range_file.file.as_ref()?.test_at(line)?))
            })
            .collect();
        let mut grouped: CallPlaces = Vec::new();
        for (pos, t) in candidates {
            let calls = self
                .range
                .get(pos)
                .and_then(|r| r.file.as_ref())
                .and_then(|f| f.tests.get(t).map(|test| f.calls(test, name)))
                .unwrap_or(false);
            if !calls {
                continue;
            }
            match grouped.last_mut() {
                Some((last, tests)) if *last == pos => tests.push(t),
                _ => grouped.push((pos, vec![t])),
            }
        }
        grouped
    }

    /// The range positions, ascending and each once, of the test-infrastructure files whose
    /// unpaired test unit at an occurrence of `name` calls it ([`TestFile::unpaired_calls_at`]).
    /// O(o·log o + c) for the o occurrences of `name` and the cost c of the call checks.
    fn infrastructure_calling(&self, name: &str) -> Vec<usize> {
        let positions: BTreeSet<usize> = self
            .index
            .occurrences(index_key(name).unwrap_or(name))
            .filter_map(|(file, line)| {
                let pos = *self.range_pos.get(file)?;
                let range_file = self.range.get(pos)?;
                let calls = range_file.role == TestPathRole::Infrastructure
                    && range_file.file.as_ref()?.unpaired_calls_at(line, name);
                calls.then_some(pos)
            })
            .collect();
        positions.into_iter().collect()
    }

    /// Whether a call of `name` in `file` may associate unit `unit` (U27): always for a unit's
    /// only name or a container's own name; for a container's method name only when `file` also
    /// names the container on a code line ([`TestFile::names`]), by its own name or, for a Rust
    /// trait impl, by its implementing type, so a generic method name (`.get(`) in an unrelated
    /// test file associates no class. O(s·log k) for the unit's s confirming names (one or two)
    /// and the file's k identifiers.
    fn name_counts(&self, unit: usize, name: &str, file: &TestFile) -> bool {
        match self.owners.get(unit) {
            Some(signals) if !signals.is_empty() && !signals.iter().any(|s| s == name) => {
                signals.iter().any(|s| file.names(s))
            }
            _ => true,
        }
    }

    /// Reads the candidate paths of every unit, in `changed_units` order (REQ-T15, D2).
    fn by_candidates(&mut self) {
        let shared = self.shared_candidates();
        for unit in 0..self.units.len() {
            let Some(key) = self.units.get(unit) else {
                continue;
            };
            let (file, old_side) = (key.file.clone(), key.old_side);
            let paths = self
                .registry
                .get(&file)
                .map(|e| e.candidate_test_paths(&file))
                .unwrap_or_default();
            if paths.is_empty() {
                self.set_incomplete(unit);
            }
            for path in paths {
                if let Some(&pos) = self.range_pos.get(&path) {
                    // [Loop2 iter15 L2] A range file at the candidate path whose role is infrastructure is never
                    // paired (REQ-T01b), but a path rule cannot tell that it holds no test of the unit: the search
                    // did not complete (REQ-T14c).
                    if self
                        .range
                        .get(pos)
                        .is_some_and(|f| f.role == TestPathRole::Infrastructure)
                    {
                        self.set_incomplete(unit);
                    }
                    continue;
                }
                let outcome = match self.memo.get(&(path.clone(), old_side)) {
                    Some(&known) => known,
                    None => {
                        let ambiguous = shared.get(&path).is_some_and(|s| s.len() > 1);
                        let outcome = self.read_candidate(&path, &file, old_side, ambiguous);
                        self.memo.insert((path.clone(), old_side), outcome);
                        outcome
                    }
                };
                if matches!(outcome, Candidate::Incomplete) {
                    self.set_incomplete(unit);
                }
                if self.full {
                    return;
                }
            }
        }
    }

    /// Marks unit `unit` incomplete.
    fn set_incomplete(&mut self, unit: usize) {
        if let Some(flag) = self.incomplete.get_mut(unit) {
            *flag = true;
        }
    }

    /// The candidate paths of the range's code files, with the files that produce each.
    fn shared_candidates(&self) -> BTreeMap<String, BTreeSet<usize>> {
        let mut shared: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
        for (pos, range_file) in self.range.iter().enumerate() {
            if range_file.role != TestPathRole::Code {
                continue;
            }
            let Some(extractor) = range_file.extractor else {
                continue;
            };
            for path in extractor.candidate_test_paths(&range_file.path) {
                shared.entry(path).or_default().insert(pos);
            }
        }
        shared
    }

    /// Reads one candidate path for the code file `code` on `old_side`, applying the filter's
    /// path rules and content verdict, the caps, and the shared-path ambiguity; a loaded
    /// candidate is paired with `code` at once.
    fn read_candidate(
        &mut self,
        path: &str,
        code: &str,
        old_side: bool,
        ambiguous: bool,
    ) -> Candidate {
        // MAGI FIX (Loop3 2A L6): a relation cap reached before the candidate search (in the range or
        // by reference) still let one candidate be read; past a cap that has refused anything (reads, bytes, a relation), nothing more is read.
        if self.stopped || self.full {
            return Candidate::Incomplete;
        }
        if !(self.readable)(path) {
            return Candidate::Incomplete;
        }
        // MAGI FIX (Loop8 7A L1): infrastructure is never paired (REQ-T01b), as the range load and both range
        // routes already decide. [Loop2 iter15 L2] It is still read for existence: an absent one completes the
        // search, a present one leaves it incomplete, since a path rule cannot know the file holds no test.
        let infrastructure = self
            .registry
            .get(path)
            .is_some_and(|e| e.test_path_role(path) == TestPathRole::Infrastructure);
        if self.reads >= MAX_CANDIDATE_READS {
            self.stopped = true;
            return Candidate::Incomplete;
        }
        self.reads = self.reads.saturating_add(1);
        let (face, read) = if old_side {
            (Face::Old, self.source.read_old(path))
        } else {
            (Face::New, self.source.read(path))
        };
        let bytes = match read {
            Err(_) => return Candidate::Incomplete,
            Ok(None) => return Candidate::Absent,
            Ok(Some(bytes)) => bytes,
        };
        let slot = self.guard.read.len();
        self.guard.read.push((face, path.to_string(), false));
        if infrastructure {
            // Not kept: the release guard drops its bytes.
            return Candidate::Incomplete;
        }
        let total = self.bytes.saturating_add(bytes.len());
        if total > MAX_CANDIDATE_BYTES {
            self.stopped = true;
            return Candidate::Incomplete;
        }
        self.bytes = total;
        if ambiguous || content_verdict(path, [Some(&bytes), None]).is_some() {
            return Candidate::Incomplete;
        }
        let Some(text) = decode_text(&bytes) else {
            return Candidate::Incomplete;
        };
        let Some(extractor) = self.registry.get(path) else {
            // Read but not understood: the search did not complete (REQ-T14c).
            return Candidate::Incomplete;
        };
        let (file, _) = TestFile::load(extractor, path, text, None, (old_side, false, true));
        drop(bytes);
        let origin = self.range.len().saturating_add(self.candidates.len());
        self.candidates.push(file);
        let before = self.seen.len();
        self.pair(origin, code, old_side, false);
        if self.seen.len() > before {
            if let Some(entry) = self.guard.read.get_mut(slot) {
                entry.2 = true;
            }
        }
        Candidate::Loaded
    }

    /// The association: each unit's tests sorted by REQ-T10b and its state. An old-side unit with
    /// no associated test is `Undetermined`, never `Untested` (see [`UnitTestState::Undetermined`]);
    /// one with associated tests gets its state as any other unit. A second pass turns `Untested`
    /// into `Undetermined` for a unit whose file and side hold a unit with associated tests (U26);
    /// this is the one place states are decided, so the planner's companions, the precheck and the
    /// delivered notes all read the same state (PM-P-2). O(u log u) for u units.
    fn finish(mut self) -> TestAssociation {
        let mut lookup = BTreeMap::new();
        let mut tests = Vec::with_capacity(self.units.len());
        let mut states = Vec::with_capacity(self.units.len());
        let found = std::mem::take(&mut self.found);
        for (i, (mut list, incomplete)) in found.into_iter().zip(&self.incomplete).enumerate() {
            list.sort_by_key(|f| (!f.test.changed, f.cost, f.origin, f.test.lines.0));
            let deleted_alone = list.is_empty() && self.units.get(i).is_some_and(|u| u.old_side);
            let incomplete = *incomplete || self.full || self.all_incomplete || deleted_alone;
            let state = if list.iter().any(|f| f.assertion && !f.skipped) {
                UnitTestState::Tested
            } else if incomplete {
                UnitTestState::Undetermined
            } else if list.iter().any(|f| !f.skipped) {
                UnitTestState::NoAssertion
            } else if !list.is_empty() {
                UnitTestState::AllSkipped
            } else {
                UnitTestState::Untested
            };
            if let Some(unit) = self.units.get(i) {
                lookup.entry(unit.clone()).or_insert(i);
            }
            tests.push(list.into_iter().map(|f| f.test).collect());
            states.push(state);
        }
        let with_tests: BTreeSet<(&str, bool)> = self
            .units
            .iter()
            .zip(&states)
            .filter(|(_, state)| {
                matches!(
                    state,
                    UnitTestState::Tested | UnitTestState::NoAssertion | UnitTestState::AllSkipped
                )
            })
            .map(|(unit, _)| (unit.file.as_str(), unit.old_side))
            .collect();
        for (unit, state) in self.units.iter().zip(states.iter_mut()) {
            if *state == UnitTestState::Untested
                && with_tests.contains(&(unit.file.as_str(), unit.old_side))
            {
                *state = UnitTestState::Undetermined;
            }
        }
        let mut anchors: BTreeMap<String, Vec<(u32, u32, Option<usize>)>> = BTreeMap::new();
        for (pos, range_file) in self.range.iter().enumerate() {
            let Some(file) = range_file.file.as_ref() else {
                continue;
            };
            let changed: Vec<(u32, u32, Option<usize>)> = file
                .tests
                .iter()
                .enumerate()
                .filter(|(_, t)| t.changed)
                .map(|(t, test)| {
                    (
                        test.lines.0,
                        test.lines.1,
                        self.anchors.get(&(pos, t)).copied(),
                    )
                })
                .collect();
            if !changed.is_empty() {
                anchors.insert(range_file.path.clone(), changed);
            }
        }
        TestAssociation {
            units: self.units.to_vec(),
            lookup,
            tests,
            states,
            anchors,
            item_starts: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::review::error::ReviewError;
    use crate::review::source::Face;
    use crate::review::test_support::MapSource;
    /// [CP2-4-C3] A `MapSource` that records every `release(face, path)` (shared by the two release tests: DRY).
    struct Releases(MapSource, std::sync::Mutex<Vec<(Face, String)>>);
    impl ContentSource for Releases {
        fn read(&self, path: &str) -> Result<Option<Vec<u8>>, ReviewError> {
            self.0.read(path)
        }
        fn read_old(&self, path: &str) -> Result<Option<Vec<u8>>, ReviewError> {
            self.0.read_old(path)
        }
        fn release(&self, face: Face, path: &str) {
            self.1.lock().expect("lock").push((face, path.to_string()));
        }
    }

    fn associated(
        new: &[(&str, &str)],
        changed: &[(&str, &str, (u32, u32))],
    ) -> (TestAssociation, Vec<UnitKey>) {
        let src = MapSource::new(new, &[]);
        let reg = LanguageRegistry::new();
        // [RD3-D2] One `ReviewFile` per distinct path, as a real range gives: a row per changed unit repeated the file
        // when two units share it, and a Green that counts code files by entry saw `src/a.rs` twice and called the
        // path pair of `a_paired_test_associates_with_the_units_it_calls…` ambiguous (REQ-T02, measured).
        let mut files: Vec<ReviewFile> = Vec::new();
        for (p, _, _) in changed {
            if !files.iter().any(|f| f.path == *p) {
                files.push(ReviewFile {
                    path: (*p).into(),
                    diff: None,
                });
            }
        }
        let texts: Vec<(String, String)> = new
            .iter()
            .filter(|(p, _)| files.iter().any(|f| f.path == *p))
            .map(|(p, t)| ((*p).into(), (*t).into()))
            .collect();
        let index = LexicalIndex::build_with_old(&texts, &[], &reg);
        let units: Vec<UnitKey> = changed
            .iter()
            .filter(|(_, label, _)| !label.is_empty())
            .map(|(p, _, l)| UnitKey {
                file: (*p).into(),
                lines: *l,
                old_side: false,
            })
            .collect();
        (
            TestAssociation::associate(&files, &units, &index, &src, &reg, &|_| true),
            units,
        )
    }

    #[test]
    fn showing_tests_parses_each_hunk_once_whatever_its_tests() {
        // [Loop2 iter16 L1] `item_shows_test` parsed the hunk once per test it intersects (T × hunk bytes), before
        // the time pre-check could refuse anything. A deterministic count, never a clock.
        const TESTS: usize = 200;
        let range = crate::review::test_support::OneHunkOverManyTests::new(TESTS);
        assert_eq!(
            range.tests.tests_of(&range.unit).len(),
            TESTS,
            "fixture: every test pairs"
        );
        let items = crate::review::batching::hunk_items("tests/a.rs", &range.diff).expect("items");
        crate::review::batching::reset_hunk_parses();
        let _ = range.tests.select_for_items(
            std::slice::from_ref(&range.unit),
            &items,
            &BTreeSet::new(),
        );
        let parses = crate::review::batching::hunk_parses();
        assert!(
            parses <= items.len(),
            "{parses} parses for {} items",
            items.len()
        );
    }

    #[test]
    fn a_test_in_a_reviewed_infrastructure_file_leaves_its_unit_undetermined() {
        // [Loop2 iter16 L3] A changed @Test class in a support package, at no candidate path of the code, was dropped
        // as infrastructure and the unit it calls read Untested ("No test associated … in the reviewed files").
        let code = "src/main/java/a/billing/Pay.java";
        let infra = "src/test/java/a/support/PaymentFlowTest.java";
        let (a, u) = associated(
            &[
                (code, "class Pay {\n    static int pay() { return 1; }\n}\n"),
                (
                    infra,
                    "class PaymentFlowTest {\n    @Test\n    void t() { assertEquals(1, Pay.pay()); }\n}\n",
                ),
            ],
            &[(code, "pay", (2, 2)), (infra, "", (1, 4))],
        );
        assert!(
            a.tests_of(&u[0]).is_empty(),
            "infrastructure never pairs (REQ-T01b)"
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
    }

    #[test]
    fn a_reviewed_infrastructure_file_without_a_call_leaves_its_unit_untested() {
        // [Loop2 iter16 L3] Guard against over-applying: a support file that never calls the unit says nothing.
        let code = "src/main/java/a/billing/Pay.java";
        let infra = "src/test/java/a/support/PaymentFlowTest.java";
        let (a, u) = associated(
            &[
                (code, "class Pay {\n    static int pay() { return 1; }\n}\n"),
                (
                    infra,
                    "class PaymentFlowTest {\n    @Test\n    void t() { assertEquals(1, Other.run()); }\n}\n",
                ),
            ],
            &[(code, "pay", (2, 2)), (infra, "", (1, 4))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
    }

    #[test]
    fn a_test_in_a_nested_plain_module_is_its_own_test_unit() {
        // [Loop2 iter16 U1] `mod tests { mod parsing { #[test] fn uses() … } }` was read as one test unit, the whole
        // module, so a change in another nested test counted it shown while only that fn reached the batch.
        // `t` calls another unit of the file: a test that calls none would pair with every unit (REQ-T03).
        let text = "pub fn parse(s: &str) -> i32 { s.len() as i32 }\npub fn other() -> bool { true }\n\n#[cfg(test)]\nmod tests {\n    mod parsing {\n        #[test]\n        fn uses() {\n            assert_eq!(super::super::parse(\"1\"), 1);\n        }\n    }\n    mod checks {\n        #[test]\n        fn t() {\n            assert!(super::super::other());\n        }\n    }\n}\n";
        let (a, u) = associated(&[("src/a.rs", text)], &[("src/a.rs", "parse", (1, 1))]);
        let labels: Vec<&str> = a.tests_of(&u[0]).iter().map(|t| t.label.as_str()).collect();
        assert_eq!(
            labels,
            vec!["uses"],
            "the test unit is the nested fn, not the module"
        );
    }

    #[test]
    fn a_test_found_by_reference_associates_without_a_path_convention() {
        // T-S2
        let (a, u) = associated(
            &[
                ("lib/x.py", "def score():\n    return 1\n"),
                (
                    "checks/test_things.py",
                    "def test_score():\n    assert score() == 1\n",
                ),
            ],
            &[
                ("lib/x.py", "score", (1, 2)),
                ("checks/test_things.py", "", (1, 2)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.tests_of(&u[0])[0].file, "checks/test_things.py");
    }

    #[test]
    fn a_dollar_named_function_pairs_with_the_test_that_calls_it() {
        // [Loop2 iter10 L2] The extractor names a unit `$helper`, but the call scan split `$helper(` into `helper`, so
        // the test that calls it paired nothing and the unit read Untested (a false REQ-T14 line).
        let (a, u) = associated(
            &[
                ("src/dom.js", "export function $helper(x) {\n  return x + 1;\n}\n"),
                (
                    "src/dom.test.js",
                    "import { $helper } from './dom';\ntest('helper', () => {\n  expect($helper(1)).toBe(2);\n});\n",
                ),
            ],
            &[("src/dom.js", "$helper", (1, 3)), ("src/dom.test.js", "", (1, 4))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert!(calls("x = $helper(1);", "$helper"));
        assert!(!calls("x = $helper(1);", "helper"));
    }

    #[test]
    fn a_dollar_named_function_is_found_by_reference() {
        // [Loop2 iter10 L2] The lexical index records ASCII runs only (`$helper` as `helper`), so a lookup by the
        // unit's own name found no place and a test outside the path convention left `$helper` Untested.
        let (a, u) = associated(
            &[
                (
                    "lib/dom.js",
                    "export function $helper(x) {\n  return x + 1;\n}\n",
                ),
                (
                    "checks/things.test.js",
                    "test('helper', () => {\n  expect($helper(1)).toBe(2);\n});\n",
                ),
            ],
            &[
                ("lib/dom.js", "$helper", (1, 3)),
                ("checks/things.test.js", "", (1, 3)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.tests_of(&u[0])[0].file, "checks/things.test.js");
    }

    #[test]
    fn a_plain_function_does_not_pair_with_a_test_that_calls_only_its_dollar_namesake() {
        // [Loop2 iter10 L2] The reverse: `$helper(` is no call of `helper`.
        let (a, u) = associated(
            &[
                (
                    "lib/dom.js",
                    "export function helper(x) {\n  return x + 1;\n}\n",
                ),
                (
                    "checks/things.test.js",
                    "test('helper', () => {\n  expect($helper(1)).toBe(2);\n});\n",
                ),
            ],
            &[
                ("lib/dom.js", "helper", (1, 3)),
                ("checks/things.test.js", "", (1, 3)),
            ],
        );
        assert!(a.tests_of(&u[0]).is_empty());
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::Untested,
            "no route left anything unsearched"
        );
    }

    #[test]
    fn a_dollar_named_function_with_many_callers_is_a_common_name() {
        // [Loop2 iter10 L2] The common-name count reads the index under the name's key: counted under `$helper`
        // itself it found no caller, so a name past MAX_CALLERS_PER_NAME associated by reference.
        let callers: String = (0..=MAX_CALLERS_PER_NAME)
            .map(|n| format!("function c{n}() {{ return $helper({n}); }}\n"))
            .collect();
        let (a, u) = associated(
            &[
                (
                    "lib/dom.js",
                    "export function $helper(x) {\n  return x + 1;\n}\n",
                ),
                ("lib/use.js", &callers),
                (
                    "checks/things.test.js",
                    "test('helper', () => {\n  expect($helper(1)).toBe(2);\n});\n",
                ),
            ],
            &[
                ("lib/dom.js", "$helper", (1, 3)),
                ("lib/use.js", "", (1, 1)),
                ("checks/things.test.js", "", (1, 3)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
    }

    #[test]
    fn a_function_named_only_by_a_dollar_is_undetermined_by_reference() {
        // [Loop2 iter10 L2] `$` has no index key: its callers cannot be counted, so it is never shown Untested.
        let (a, u) = associated(
            &[
                ("lib/q.js", "export function $(x) {\n  return x;\n}\n"),
                (
                    "checks/things.test.js",
                    "test('q', () => {\n  expect($(1)).toBe(1);\n});\n",
                ),
            ],
            &[
                ("lib/q.js", "$", (1, 3)),
                ("checks/things.test.js", "", (1, 3)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
    }

    #[test]
    fn an_ambiguous_path_does_not_associate_by_path() {
        // T-S4: src/a.rs and lib/a.rs both match tests/a.rs; no reference → Undetermined.
        let (a, u) = associated(
            &[
                ("src/a.rs", "pub fn alpha() {}\n"),
                ("lib/a.rs", "pub fn beta() {}\n"),
                ("tests/a.rs", "#[test]\nfn t() { assert!(true); }\n"),
            ],
            &[
                ("src/a.rs", "alpha", (1, 1)),
                ("lib/a.rs", "beta", (1, 1)),
                ("tests/a.rs", "", (1, 2)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
        assert!(a.tests_of(&u[0]).is_empty());
    }

    #[test]
    fn a_cut_reference_does_not_block_the_path_route() {
        // T-S5 + D1: 11 production callers make `associated` common; 11 test callers alone would not.
        // [CP2-2-C19] The unit label is `associated` too (it was `run`, a leftover that named nothing in the code).
        let mut new: Vec<(String, String)> =
            vec![("src/r.rs".into(), "pub fn associated() {}\n".into())];
        for i in 0..11 {
            new.push((format!("src/c{i}.rs"), "fn f() { associated(); }\n".into()));
        }
        new.push((
            "tests/r.rs".into(),
            "#[test]\nfn t() { associated(); assert!(true); }\n".into(),
        ));
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![("src/r.rs", "associated", (1, 1))];
        for (p, _) in &refs[1..] {
            changed.push((*p, "", (1, 3)));
        } // [PM-P-C6] `p` is `&&str` here
        let (a, u) = associated(&refs, &changed);
        // Path convention still associates tests/r.rs ↔ src/r.rs (exact base name).
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn a_changed_test_pairs_by_path_with_a_changed_mod_rs_named_by_its_folder() {
        // [Loop2 review M3] The module index keyed `src/pay/mod.rs` as `mod`, so `tests/pay.rs` (base name `pay`)
        // did not pair by path; with `associated` cut as common, the path was the only route.
        let mut new: Vec<(String, String)> =
            vec![("src/pay/mod.rs".into(), "pub fn associated() {}\n".into())];
        for i in 0..11 {
            new.push((format!("src/c{i}.rs"), "fn f() { associated(); }\n".into()));
        }
        new.push((
            "tests/pay.rs".into(),
            "#[test]\nfn t() { associated(); assert!(true); }\n".into(),
        ));
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> =
            vec![("src/pay/mod.rs", "associated", (1, 1))];
        for (p, _) in &refs[1..] {
            changed.push((*p, "", (1, 3)));
        }
        let (a, u) = associated(&refs, &changed);
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        // The folder names the module only for a Rust `mod.rs` that is not the package's `src/mod.rs`.
        assert_eq!(module_key("src/pay/mod.rs"), "src/pay");
        assert_eq!(module_key("src/mod.rs"), "src/mod");
        assert_eq!(module_key("lib/mod.py"), "lib/mod");
    }

    #[test]
    fn a_reference_cut_as_common_leaves_the_unit_undetermined_not_untested() {
        // T-S25: only link is a common name, no path, no import.
        let mut new: Vec<(String, String)> =
            vec![("src/r.rs".into(), "pub fn associated() {}\n".into())];
        for i in 0..11 {
            new.push((format!("src/c{i}.rs"), "fn f() { associated(); }\n".into()));
        }
        new.push((
            "checks/x.rs".into(),
            "#[test]\nfn t() { associated(); assert!(true); }\n".into(),
        ));
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![("src/r.rs", "associated", (1, 1))];
        for (p, _) in &refs[1..] {
            changed.push((*p, "", (1, 3)));
        } // [PM-P-C6] `p` is `&&str` here
        let (a, u) = associated(&refs, &changed);
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
    }

    #[test]
    fn a_reference_through_an_index_past_its_occurrence_cap_leaves_the_unit_undetermined() {
        // [Loop3 2A L3] Eleven production callers make `pay` common (T-S25), but the index stopped recording
        // occurrences after the first few: the common-name count saw too few callers, the test's call (listed first)
        // associated by reference and the unit read Tested on an undercounted cut. An index past its cap cannot
        // tell a common name from a rare one, so the reference route is cut and the unit is Undetermined (REQ-T14c,
        // «an index that reached its cap»).
        let mut new: Vec<(String, String)> = vec![
            (
                "checks/x.rs".into(),
                "#[test]\nfn t() { pay(); assert!(true); }\n".into(),
            ),
            ("src/r.rs".into(), "pub fn pay() {}\n".into()),
        ];
        for i in 0..11 {
            new.push((format!("src/c{i}.rs"), "fn f() { pay(); }\n".into()));
        }
        let reg = LanguageRegistry::new();
        let index = LexicalIndex::build_with_occurrence_cap(&new, &reg, 18);
        let recorded = index.occurrences("pay").count();
        assert!(!index.callers_complete(), "fixture: the cap is reached");
        assert!(
            (2..=MAX_CALLERS_PER_NAME).contains(&recorded),
            "fixture: the callers are undercounted ({recorded})"
        );
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let src = MapSource::new(&refs, &[]);
        let files: Vec<ReviewFile> = new
            .iter()
            .map(|(p, _)| ReviewFile {
                path: p.clone(),
                diff: None,
            })
            .collect();
        let unit = UnitKey {
            file: "src/r.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        assert_eq!(a.state(&unit), UnitTestState::Undetermined);
        assert!(a.tests_of(&unit).is_empty());
    }

    #[test]
    fn eleven_test_callers_alone_do_not_make_a_name_common() {
        // [PM-P-C7] D1 itself (REQ-T04, [PM-C4]): the common-name cut counts only non-test occurrences.
        // Eleven tests call `associated`, no production code does, and nothing links them by path or import:
        // the reference associates. Counting the tests (11 > MAX_CALLERS_PER_NAME) would cut it.
        let mut new: Vec<(String, String)> =
            vec![("src/r.rs".into(), "pub fn associated() {}\n".into())];
        for i in 0..11 {
            new.push((
                format!("checks/t{i:02}.rs"),
                format!("#[test]\nfn t{i}() {{ associated(); assert!(true); }}\n"),
            ));
        }
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![("src/r.rs", "associated", (1, 1))];
        for (p, _) in &refs[1..] {
            changed.push((*p, "", (1, 2)));
        }
        let (a, u) = associated(&refs, &changed);
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        // [CP2-1-C12] `tests_of` is the full list (CP2-1-C4): the per-unit cap is applied at delivery, where it is
        // pinned by T5's `changed_tests_fill_the_per_unit_cap_before_unchanged_ones` and its mutation (f).
        assert_eq!(
            a.tests_of(&u[0]).len(),
            11,
            "every associated test, in range order"
        );
        assert_eq!(a.tests_of(&u[0])[0].file, "checks/t00.rs");
    }

    #[test]
    fn a_test_module_inside_a_code_file_is_not_a_non_test_occurrence() {
        // [CP2-8-C7] Melchior CP2-8: D1 counts the UNITS that name the identifier outside test units and test files
        // [CP2-12-C11] (today's caller count of `rag.rs:782`, so the definition does not count and the cut is more
        // than MAX_CALLERS_PER_NAME = 10, minus test units and test files)
        // (unit level, spec REQ-T04). Ten production callers plus a `mod tests` of a Code-role file: counted per file
        // the name had eleven occurrences and was cut; per unit it has ten and the reference associates.
        let mut new: Vec<(String, String)> =
            vec![("src/r.rs".into(), "pub fn associated() {}\n".into())];
        for i in 0..10 {
            new.push((format!("src/c{i}.rs"), "fn f() { associated(); }\n".into()));
        }
        new.push(("src/c10.rs".into(),
        "pub fn g() {}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() { associated(); assert!(true); }\n}\n".into()));
        new.push((
            "checks/x.rs".into(),
            "#[test]\nfn t() { associated(); assert!(true); }\n".into(),
        ));
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![("src/r.rs", "associated", (1, 1))];
        for (p, _) in &refs[1..] {
            changed.push((*p, "", (1, 6)));
        }
        let (a, u) = associated(&refs, &changed);
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::Tested,
            "ten non-test units: not common"
        );
    }

    #[test]
    fn a_test_of_two_units_anchors_to_the_first_in_range_order() {
        // [CP2-8-C2] Melchior CP2-8: the anchor of a test associated with several changed units was unpinned. It is the
        // first in `changed_units` (range) order, not the first the test calls.
        let (a, u) = associated(
        &[("src/a.py", "def parse():\n    return 1\n"), ("src/b.py", "def render():\n    return 1\n"),
          ("tests/test_api.py", "from a import parse\nfrom b import render\n\ndef test_api():\n    assert render() == 1\n    assert parse() == 1\n")],
        &[("src/a.py", "parse", (1, 2)), ("src/b.py", "render", (1, 2)), ("tests/test_api.py", "", (1, 6))],
    );
        assert_eq!(
            a.anchor_of("tests/test_api.py", (4, 6)),
            Some(&u[0]),
            "range order, not call order"
        );
        assert_eq!(
            a.anchor_of("tests/test_api.py", (1, 2)),
            None,
            "import lines intersect no test unit"
        );
    }

    #[test]
    fn a_test_of_two_units_anchors_to_the_first_in_range_order_whatever_its_import_order() {
        // L9: the test above imports `a` before `b`, so `parse` is paired first and the first stored unit is also the
        // first in range order. Importing `b` first pairs `render` first: the anchor is still `parse`.
        let (a, u) = associated(
        &[("src/a.py", "def parse():\n    return 1\n"), ("src/b.py", "def render():\n    return 1\n"),
          ("tests/test_api.py", "from b import render\nfrom a import parse\n\ndef test_api():\n    assert render() == 1\n    assert parse() == 1\n")],
        &[("src/a.py", "parse", (1, 2)), ("src/b.py", "render", (1, 2)), ("tests/test_api.py", "", (1, 6))],
    );
        assert_eq!(
            a.anchor_of("tests/test_api.py", (4, 6)),
            Some(&u[0]),
            "range order, not import order"
        );
    }

    #[test]
    fn a_combined_jest_only_each_test_associates_its_code() {
        // L3: a file holding only `it.only.each` tests had no test unit, so `pay` read as «none found».
        let (a, u) = associated(
            &[
                ("src/pay.js", "export function pay(a) {\n  return a;\n}\n"),
                (
                    "src/pay.test.js",
                    "it.only.each([[1]])('pays', (a) => {\n  expect(pay(a)).toBe(1);\n});\n",
                ),
            ],
            &[
                ("src/pay.js", "pay", (1, 3)),
                ("src/pay.test.js", "", (1, 3)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn a_relative_python_import_resolves_against_the_test_folder_only() {
        // [CP2-9-C1] Melchior CP2-9: `from .audit import check` names tests/unit/audit.py, which does not exist. Read as
        // the bare module `audit`, the right-prefix rule paired it with src/pkg/audit.py; with `check` common (cut, D1)
        // that import pair alone made the unit Tested.
        let mut new: Vec<(String, String)> = vec![(
            "src/pkg/audit.py".into(),
            "def check():\n    return 1\n".into(),
        )];
        for i in 0..11 {
            new.push((
                format!("src/c{i}.py"),
                "def f():\n    return check()\n".into(),
            ));
        }
        new.push((
            "tests/unit/test_x.py".into(),
            "from .audit import check\n\ndef test_x():\n    assert check() == 1\n".into(),
        ));
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> =
            vec![("src/pkg/audit.py", "check", (1, 2))];
        for (p, _) in &refs[1..] {
            changed.push((*p, "", (1, 4)));
        }
        let (a, u) = associated(&refs, &changed);
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::Undetermined,
            "no import pair: the only link is a common name"
        );
    }

    #[test]
    fn an_import_that_resolves_to_two_files_pairs_with_neither() {
        // [CP2-12-C4] Melchior CP2-12: the path route refuses a shared candidate; the import route had no counterpart.
        // `parse` is common (cut, D1) in both files, so the only link is `from app import parse`, which right-prefix
        // matches src/app.py and lib/app.py: neither pairs and both stay Undetermined.
        let mut new: Vec<(String, String)> = vec![
            ("src/app.py".into(), "def parse():\n    return 1\n".into()),
            ("lib/app.py".into(), "def parse():\n    return 1\n".into()),
        ];
        for i in 0..11 {
            new.push((
                format!("src/c{i}.py"),
                "def f():\n    return parse()\n".into(),
            ));
        }
        new.push((
            "checks/test_x.py".into(),
            "from app import parse\n\ndef test_x():\n    assert parse() == 1\n".into(),
        ));
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![
            ("src/app.py", "parse", (1, 2)),
            ("lib/app.py", "parse", (1, 2)),
        ];
        for (p, _) in &refs[2..] {
            changed.push((*p, "", (1, 4)));
        }
        let (a, u) = associated(&refs, &changed);
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
        assert_eq!(a.state(&u[1]), UnitTestState::Undetermined);
    }

    #[test]
    fn the_mark_text_includes_the_attribute_lines_above_a_unit() {
        // [CP2-8-C8] Caspar CP2-8: «the same text» for `has_assertion` and `is_skipped_test` had no guardian, because the
        // extractor already includes the attribute lines (RD3). Built from a unit that starts at its `fn` line, this
        // guard does not depend on the extractor.
        let file = "use x;\n\n#[test]\n#[should_panic]\nfn boom() {\n    panic!(\"x\");\n}\n";
        use crate::review::languages::{SemanticUnit, UnitKind}; // [RD12-D2] the T3 test module does not import them
        let unit = SemanticUnit {
            kind: UnitKind::Function,
            name: "boom".into(),
            file: "tests/a.rs".into(),
            start_line: 5,
            end_line: 7,
            content: "fn boom() {\n    panic!(\"x\");\n}\n".into(),
            changed_lines: Vec::new(),
        }; // [RD12-D1] [CP2-11-C8] the struct has a seventh field, `changed_lines` (measured)
        let text = mark_text(file, &unit);
        assert!(
            text.contains("#[test]") && text.contains("#[should_panic]"),
            "{text}"
        );
        assert!(
            text.contains("fn boom()") && !text.contains("use x;"),
            "{text}"
        );
        // [CP2-9-C5] Melchior CP2-9: a doc comment or a blank line between the mark and the declaration does not
        // break the run.
        let file = "use x;\n#[test]\n#[ignore]\n/// Slow.\n\nfn slow() {\n    a();\n}\n";
        let unit = SemanticUnit {
            start_line: 6,
            end_line: 8,
            content: "fn slow() {\n    a();\n}\n".into(),
            name: "slow".into(),
            ..unit.clone()
        };
        let text = mark_text(file, &unit);
        assert!(
            text.contains("#[ignore]") && !text.contains("use x;"),
            "{text}"
        );
        // [CP2-11-C8] A plain `//` comment does not break the run either.
        let file = "#[test]\n#[ignore]\n// flaky on CI\nfn flaky() {\n    a();\n}\n";
        let unit = SemanticUnit {
            start_line: 4,
            end_line: 6,
            content: "fn flaky() {\n    a();\n}\n".into(),
            name: "flaky".into(),
            ..unit
        };
        assert!(mark_text(file, &unit).contains("#[ignore]"));
    }

    #[test]
    fn a_compound_prefix_associates_only_when_the_test_imports_the_module() {
        // T-S14 and T-S15
        let (a, u) = associated(
            &[
                ("src/pkg/audit.py", "def check():\n    return 1\n"),
                ("src/pkg/app.py", "def boot():\n    return 1\n"),
                ("src/pkg/config.py", "def load():\n    return 1\n"),
                (
                    "tests/unit/test_audit_fidelity.py",
                    "from pkg.audit import check\ndef test_f():\n    assert check() == 1\n",
                ),
                (
                    "tests/test_app_startup.py",
                    "from pkg.config import load\ndef test_s():\n    assert load() == 1\n",
                ),
            ],
            &[
                ("src/pkg/audit.py", "check", (1, 2)),
                ("src/pkg/app.py", "boot", (1, 2)),
                ("src/pkg/config.py", "load", (1, 2)),
                ("tests/unit/test_audit_fidelity.py", "", (1, 3)),
                ("tests/test_app_startup.py", "", (1, 3)),
            ],
        );
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::Tested,
            "audit by confirmed prefix"
        );
        assert_eq!(
            a.state(&u[1]),
            UnitTestState::Untested,
            "app: prefix without import does not associate"
        );
        assert_eq!(a.state(&u[2]), UnitTestState::Tested, "config by import");
    }

    #[test]
    fn an_include_associates_a_catch2_main() {
        // T-S16
        let (a, u) = associated(
        &[("src/my_lib.cpp", "int factorial(int n) { return n; }\n"),
          ("include/my_lib.h", "int factorial(int n);\n"),
          ("tests/main.cc", "#include \"my_lib.h\"\nTEST_CASE(\"f\", \"[f]\") {\n  REQUIRE(factorial(0) == 0);\n}\n")],
        &[("src/my_lib.cpp", "factorial", (1, 1)), ("tests/main.cc", "", (1, 4))],
    );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn an_include_associates_when_header_and_implementation_both_change() {
        // [CP2-13-C7] Melchior CP2-13: with both include/my_lib.h and src/my_lib.cpp in the range, the module `my_lib`
        // matched two files and [CP2-12-C4] refused the pair; that is the ordinary C++ layout, not an ambiguity.
        // [RD17-D1] Isolated from REQ-T04 like `an_include_associates_even_when_the_reference_is_cut`: with `factorial`
        // not cut, the call alone associated and mutation (al) left the test green (seventeenth dry run, by reading).
        let mut new: Vec<(String, String)> = vec![
        ("src/my_lib.cpp".into(), "int factorial(int n) { return n; }\n".into()),
        ("include/my_lib.h".into(), "int factorial(int n);\n".into()),
        ("tests/main.cc".into(),
         "#include \"my_lib.h\"\nTEST_CASE(\"f\", \"[f]\") {\n  REQUIRE(factorial(0) == 0);\n}\n".into()),
    ];
        for i in 0..11 {
            new.push((
                format!("src/c{i:02}.cpp"),
                format!("int c{i}() {{ return factorial(1); }}\n"),
            ));
        }
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![
            ("src/my_lib.cpp", "factorial", (1, 1)),
            ("include/my_lib.h", "", (1, 1)),
            ("tests/main.cc", "", (1, 4)),
        ];
        for (p, _) in &refs[3..] {
            changed.push((*p, "", (1, 1)));
        }
        let (a, u) = associated(&refs, &changed);
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn an_unchanged_test_at_a_candidate_path_is_found_outside_the_range() {
        // T-S26 + D2: tests/a.rs is not in the range; read by path from the same side.
        let (a, u) = associated(
            &[
                ("src/a.rs", "pub fn parse() {}\n"),
                (
                    "tests/a.rs",
                    "#[test]\nfn p() { a::parse(); assert!(true); }\n",
                ),
            ],
            &[("src/a.rs", "parse", (1, 1))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert!(!a.tests_of(&u[0])[0].changed);
    }

    #[test]
    fn an_excluded_candidate_is_not_read_and_leaves_the_unit_undetermined() {
        // T-S26 second half: the filter excludes tests/a.rs.
        let src = MapSource::new(
            &[
                ("src/a.rs", "pub fn parse() {}\n"),
                (
                    "tests/a.rs",
                    "#[test]\nfn p() { a::parse(); assert!(true); }\n",
                ),
            ],
            &[],
        );
        let reg = LanguageRegistry::new();
        let files = vec![ReviewFile {
            path: "src/a.rs".into(),
            diff: None,
        }];
        let index = LexicalIndex::build_with_old(
            &[("src/a.rs".into(), "pub fn parse() {}\n".into())],
            &[],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|p| p != "tests/a.rs",
        );
        assert_eq!(a.state(&unit), UnitTestState::Undetermined);
        assert!(a.tests_of(&unit).is_empty());
    }

    #[test]
    fn no_test_anywhere_searched_is_untested() {
        // T-S13 state half.
        let (a, u) = associated(
            &[("src/a.rs", "pub fn parse() {}\n")],
            &[("src/a.rs", "parse", (1, 1))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
    }

    #[test]
    fn an_unnamed_default_export_is_undetermined_not_untested() {
        // [Loop3 2A L2] `export default function() {}` is named by the `unnamed` sentinel, never a callable name. The
        // test calls the default import as `pay()`, so a search for `unnamed(` found nothing and read the unit as «none
        // found» (REQ-T14c). A unit with no callable name is never searched by name: it is incomplete.
        let (a, u) = associated(
            &[
                ("src/pay.js", "export default function() {\n  return 1;\n}\n"),
                (
                    "src/pay.test.js",
                    "import pay from './pay';\ntest('pays', () => {\n  expect(pay()).toBe(1);\n});\n",
                ),
            ],
            &[("src/pay.js", "unnamed", (1, 3))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
        assert!(a.tests_of(&u[0]).is_empty());
    }

    #[test]
    fn an_anonymous_default_class_is_undetermined_not_untested() {
        // [Loop2 iter14 L1] An anonymous class keeps its method names, so it was not incomplete, but U27 confirms a
        // method call only by the class's own name, which `<anonymous>` never is: the unit read Untested and got a
        // false REQ-T14 line. One row per extractor that names a class `<anonymous>` (JavaScript, TypeScript).
        let test = "import Pay from './pay';\ntest('settles', () => {\n  expect(new Pay().settle()).toBe(2);\n});\n";
        for ext in ["js", "ts"] {
            let (code_path, test_path) = (format!("src/pay.{ext}"), format!("src/pay.test.{ext}"));
            let code = "export default class {\n  settle() {\n    return 2;\n  }\n}\n";
            let (a, u) = associated(
                &[(code_path.as_str(), code), (test_path.as_str(), test)],
                &[(code_path.as_str(), "<anonymous>", (1, 5))],
            );
            assert_eq!(a.state(&u[0]), UnitTestState::Undetermined, "{ext}");
            assert!(a.tests_of(&u[0]).is_empty(), "{ext}");
            // A named class the test names still pairs (the fix touches only unnameable containers).
            let named = "export default class Pay {\n  settle() {\n    return 2;\n  }\n}\n";
            let (a, u) = associated(
                &[(code_path.as_str(), named), (test_path.as_str(), test)],
                &[(code_path.as_str(), "Pay", (1, 5))],
            );
            assert_eq!(a.state(&u[0]), UnitTestState::Tested, "{ext}");
        }
    }

    #[test]
    fn an_anonymous_cpp_class_is_undetermined_not_untested() {
        // [Loop2 iter14 L1] The C++ row: `class { … } pay;` is named `<anonymous>` as well, and its method call
        // `p.settle()` can never be confirmed by a class name.
        let test = "TEST_CASE(\"settles\") {\n  Pay p;\n  REQUIRE(p.settle() == 2);\n}\n";
        let code = "class {\npublic:\n  int settle() {\n    return 2;\n  }\n} pay;\n";
        let (a, u) = associated(
            &[("src/pay.cpp", code), ("src/pay_test.cpp", test)],
            &[("src/pay.cpp", "<anonymous>", (1, 6))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
        assert!(a.tests_of(&u[0]).is_empty());
        // A named class the test names still pairs.
        let named = "class Pay {\npublic:\n  int settle() {\n    return 2;\n  }\n};\n";
        let (a, u) = associated(
            &[("src/pay.cpp", named), ("src/pay_test.cpp", test)],
            &[("src/pay.cpp", "Pay", (1, 6))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn a_byte_order_mark_does_not_hide_a_first_line_test() {
        // [Loop2 iter14 U1] U+FEFF is no whitespace, so a test that opens on line 1 after a BOM could read no
        // construct or callee there, and the unit's only test was lost: the unit read Untested.
        let rows: [(&str, &str, &str, &str, &str); 5] = [
            (
                "js",
                "src/pay.js",
                "export function pay() {\n  return 1;\n}\n",
                "src/pay.test.js",
                "\u{FEFF}test('pays', () => {\n  expect(pay()).toBe(1);\n});\n",
            ),
            (
                "rust",
                "src/pay.rs",
                "pub fn pay() {\n}\n",
                "tests/pay.rs",
                "\u{FEFF}#[test]\nfn t() {\n    pay();\n    assert!(true);\n}\n",
            ),
            (
                "go",
                "pay.go",
                "func pay() int {\n\treturn 1\n}\n",
                "pay_test.go",
                "\u{FEFF}func TestPay(t *testing.T) {\n\tif pay() != 1 {\n\t\tt.Error(\"x\")\n\t}\n}\n",
            ),
            (
                "java",
                "src/Pay.java",
                "class Pay {\n  static int pay() {\n    return 1;\n  }\n}\n",
                "src/PayTest.java",
                "\u{FEFF}@Test\nvoid pays() {\n  assertEquals(1, Pay.pay());\n}\n",
            ),
            (
                "cpp",
                "src/pay.cpp",
                "int pay() {\n  return 1;\n}\n",
                "src/pay_test.cpp",
                "\u{FEFF}TEST_CASE(\"pays\") {\n  REQUIRE(pay() == 1);\n}\n",
            ),
        ];
        for (lang, code_path, code, test_path, test) in rows {
            let last = u32::try_from(code.lines().count()).unwrap_or(1);
            let label = if lang == "java" { "Pay" } else { "pay" };
            let (a, u) = associated(
                &[(code_path, code), (test_path, test)],
                &[(code_path, label, (1, last))],
            );
            assert_eq!(a.state(&u[0]), UnitTestState::Tested, "{lang}");
        }
    }

    #[test]
    fn a_method_really_named_unnamed_is_searched_by_name() {
        // [Loop4 3A L5] The sentinel of an anonymous construct was the legal identifier `unnamed`: a method of that
        // name was dropped from its impl's names, `f.unnamed()` in the conventional test no longer paired, and the impl
        // got a false REQ-T14 line.
        let (a, u) = associated(
            &[
                (
                    "src/foo.rs",
                    "pub struct Foo;\nimpl Foo {\n    pub fn unnamed(&self) -> u8 { 1 }\n}\n",
                ),
                (
                    "tests/foo.rs",
                    "#[test]\nfn t() {\n    let f = Foo;\n    assert_eq!(f.unnamed(), 1);\n}\n",
                ),
            ],
            &[("src/foo.rs", "Foo", (2, 4))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn test_infrastructure_files_do_not_associate_by_path_and_get_no_line() {
        // T-S18 / REQ-T01b. The support files carry test-shaped content (a test unit with an assertion that
        // calls `make`), so only their infrastructure role keeps them from pairing with `src/pkg/helpers.py`.
        // Their own lack of a REQ-T14 line is pinned in `pipeline::tests` (`changed_units` skips non-code roles).
        let infra = "def test_it():\n    assert make() == 1\n";
        let (a, u) = associated(
            &[
                ("src/pkg/helpers.py", "def make():\n    return 1\n"),
                ("tests/support/helpers.py", infra),
                ("tests/conftest.py", infra),
            ],
            &[
                ("src/pkg/helpers.py", "make", (1, 2)),
                ("tests/support/helpers.py", "test_it", (1, 2)),
                ("tests/conftest.py", "test_it", (1, 2)),
            ],
        );
        assert!(a.tests_of(&u[0]).is_empty(), "no infrastructure file pairs");
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
    }

    #[test]
    fn a_collected_test_under_a_support_folder_leaves_its_unit_undetermined() {
        // Loop2 iter17 L1: Python and JS/TS read test units only in Test-role files, so a collected test file under
        // `support/` or `fixtures/` had no unpaired test and its unit read Untested. `JS_TEST_DIR` is `__tests__`.
        for (code, code_text, span, infra, infra_text, name) in [
            (
                "src/pkg/flow.py",
                "def run():\n    return 1\n",
                (1, 2),
                "tests/support/test_flow.py",
                "from pkg.flow import run\n\ndef test_run():\n    assert run() == 1\n",
                "run",
            ),
            (
                "src/pay.js",
                "export function pay() {\n  return 1;\n}\n",
                (1, 3),
                "__tests__/fixtures/pay.test.js",
                "test('pays', () => {\n  expect(pay()).toBe(1);\n});\n",
                "pay",
            ),
        ] {
            let (a, u) = associated(
                &[(code, code_text), (infra, infra_text)],
                &[(code, name, span), (infra, "", (1, 4))],
            );
            assert!(
                a.tests_of(&u[0]).is_empty(),
                "{infra}: infrastructure never pairs (REQ-T01b)"
            );
            assert_eq!(a.state(&u[0]), UnitTestState::Undetermined, "{infra}");
        }
    }

    #[test]
    fn a_java_test_class_next_to_its_code_in_src_associates() {
        // T-S17: the `Test*` prefix pairs `TestLuhn.java` with `Luhn.java` although the test lives in `src/`.
        let (a, u) = associated(
            &[
                (
                    "src/luhn/Luhn.java",
                    "public class Luhn {\n    public boolean valid(String s) {\n        return true;\n    }\n}\n",
                ),
                (
                    "src/luhn/TestLuhn.java",
                    "public class TestLuhn {\n    @Test\n    public void accepts() {\n        Luhn luhn = new Luhn();\n        assertTrue(luhn.valid(\"0\"));\n    }\n}\n",
                ),
            ],
            &[
                ("src/luhn/Luhn.java", "Luhn", (1, 5)),
                ("src/luhn/TestLuhn.java", "", (1, 7)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.tests_of(&u[0])[0].file, "src/luhn/TestLuhn.java");
    }

    #[test]
    fn an_unchanged_java_test_class_in_src_is_found_by_the_test_prefix() {
        // T-S17, the path half: `TestLuhn.java` is outside the range, so only the candidate path
        // `src/luhn/TestLuhn.java` (the `Test*` prefix, REQ-T02) can bring it in. The changed pair above can be
        // found by reference alone and would not notice the prefix rule.
        let (a, u) = associated(
            &[
                (
                    "src/luhn/Luhn.java",
                    "public class Luhn {\n    public boolean valid(String s) {\n        return true;\n    }\n}\n",
                ),
                (
                    "src/luhn/TestLuhn.java",
                    "public class TestLuhn {\n    @Test\n    public void accepts() {\n        Luhn luhn = new Luhn();\n        assertTrue(luhn.valid(\"0\"));\n    }\n}\n",
                ),
            ],
            &[("src/luhn/Luhn.java", "Luhn", (1, 5))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        let found = a.tests_of(&u[0]);
        assert_eq!(found[0].file, "src/luhn/TestLuhn.java");
        assert!(!found[0].changed);
    }

    #[test]
    fn a_file_named_like_a_test_without_test_units_does_not_associate() {
        // T-S37 (REQ-T16 a)
        let (a, u) = associated(
            &[
                ("src/pay.py", "def pay(x):\n    return x\n"),
                (
                    "tests/test_pay.py",
                    "import pay\ndef helper():\n    pay(1)\n",
                ),
            ],
            &[
                ("src/pay.py", "pay", (1, 2)),
                ("tests/test_pay.py", "", (1, 3)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
    }

    #[test]
    fn a_test_without_assertions_gives_the_no_assertion_state() {
        // T-S38 state half (REQ-T16b)
        let (a, u) = associated(
            &[
                ("src/pay.py", "def pay(x):\n    return x\n"),
                ("tests/test_pay.py", "def test_pay():\n    pay(1)\n"),
            ],
            &[
                ("src/pay.py", "pay", (1, 2)),
                ("tests/test_pay.py", "", (1, 2)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::NoAssertion);
    }

    #[test]
    fn a_go_test_asserting_through_a_non_ascii_receiver_is_tested() {
        // L5 (iteration 8): the `*testing.T` parameter `té` was not read back, so its `té.Error(` was no assertion
        // and the unit got a false "contain no assertion" note.
        let (a, u) = associated(
            &[
                ("pay.go", "func Pay(x int) int {\n    return x\n}\n"),
                (
                    "pay_test.go",
                    "func TestPay(té *testing.T) {\n    if Pay(1) != 1 { té.Error(\"x\") }\n}\n",
                ),
            ],
            &[("pay.go", "Pay", (1, 3)), ("pay_test.go", "", (1, 3))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn a_mention_in_a_comment_or_string_is_not_a_call() {
        // T-S39 (REQ-T16 c): no path convention links checks/ to lib/.
        let (a, u) = associated(
            &[
                ("lib/pay.py", "def pay(x):\n    return x\n"),
                (
                    "checks/test_misc.py",
                    "# covers pay\ndef test_m():\n    s = \"pay\"\n    assert s\n",
                ),
            ],
            &[
                ("lib/pay.py", "pay", (1, 2)),
                ("checks/test_misc.py", "", (1, 4)),
            ],
        );
        assert_ne!(a.state(&u[0]), UnitTestState::Tested);
        // [CP2-1-C11] A mention is no association and nothing cut the search: no test, not "undetermined".
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
    }

    #[test]
    fn a_call_inside_a_multi_line_string_or_template_is_not_a_call() {
        // [CP2-10-C4] Melchior CP2-10: T-S39's rows are single-line mentions; a per-line stripper passes them and still
        // reads `pay(1)` inside a docstring or a JS template as a call, a false Tested.
        let (a, u) = associated(
        &[("lib/pay.py", "def pay(x):\n    return x\n"),
          ("checks/test_doc.py", "def test_d():\n    \"\"\"\n    pay(1) is checked elsewhere\n    \"\"\"\n    assert True\n")],
        &[("lib/pay.py", "pay", (1, 2)), ("checks/test_doc.py", "", (1, 5))],
    );
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::Untested,
            "a docstring is no call"
        );
        let (a, u) = associated(
        &[("lib/pay.ts", "export function pay(x: number) { return x; }\n"),
          ("checks/doc.test.ts", "it('d', () => {\n  const s = `\n  pay(1)\n  `;\n  expect(s).toBeTruthy();\n});\n")],
        &[("lib/pay.ts", "pay", (1, 1)), ("checks/doc.test.ts", "", (1, 6))],
    );
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::Untested,
            "a template literal is no call"
        );
    }

    #[test]
    fn a_call_match_is_a_whole_identifier_not_a_substring() {
        // Review Focus 3.
        // [RD2-D3] `checks/test_misc.py`, not `checks/test_m.py`: `test_m.py` ↔ `m.py` is an exact path pair
        // (REQ-T02), so a correct Green associated it by path and the call rule was never measured.
        let (a, u) = associated(
            &[
                ("lib/m.py", "def x():\n    return 1\n"),
                (
                    "checks/test_misc.py",
                    "def test_m():\n    assert max(1, 2) == 2\n",
                ),
            ],
            &[
                ("lib/m.py", "x", (1, 2)),
                ("checks/test_misc.py", "", (1, 2)),
            ],
        );
        assert_ne!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.state(&u[0]), UnitTestState::Untested); // [CP2-1-C11]
    }

    #[test]
    fn a_candidate_read_that_fails_leaves_the_unit_undetermined() {
        // Review Focus 1. [Loop2 iter15 D4] Named for what it measures: a failing read; the source's own refusal of
        // a directory or a link is pinned at source.rs.
        // [PM-P-C8] The plan's fixture was the one of `no_test_anywhere_searched_is_untested` with a weaker
        // assertion, so it measured nothing of its own. A directory or a refused link is, to the
        // association, a candidate whose read FAILS (the real source refuses the link itself, source.rs:1972):
        // the search is incomplete, so the unit is Undetermined, never Untested, and nothing panics (REQ-T07,
        // spec §7: «if anything fails inside test_assoc, the unit is undetermined»).
        struct CandidateFails(MapSource);
        impl ContentSource for CandidateFails {
            fn read(&self, path: &str) -> Result<Option<Vec<u8>>, ReviewError> {
                if path == "tests/foo.rs" {
                    return Err(ReviewError::Git("is a directory".into()));
                }
                self.0.read(path)
            }
            fn read_old(&self, path: &str) -> Result<Option<Vec<u8>>, ReviewError> {
                self.0.read_old(path)
            }
        }
        let src = CandidateFails(MapSource::new(&[("src/foo.rs", "pub fn f() {}\n")], &[]));
        let reg = LanguageRegistry::new();
        let files = vec![ReviewFile {
            path: "src/foo.rs".into(),
            diff: None,
        }];
        let index = LexicalIndex::build_with_old(
            &[("src/foo.rs".into(), "pub fn f() {}\n".into())],
            &[],
            &reg,
        );
        let unit = UnitKey {
            file: "src/foo.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        assert_eq!(a.state(&unit), UnitTestState::Undetermined);
        assert!(a.tests_of(&unit).is_empty());
    }

    #[test]
    fn a_deleted_code_file_reads_its_tests_from_the_old_side() {
        // T-S31 (a): the unit lives on the old side; candidates are read with read_old.
        let src = MapSource::new(
            &[],
            &[
                ("src/a.rs", "pub fn gone() {}\n"),
                (
                    "tests/a.rs",
                    "#[test]\nfn g() { a::gone(); assert!(true); }\n",
                ),
            ],
        );
        let reg = LanguageRegistry::new();
        let files = vec![ReviewFile {
            path: "src/a.rs".into(),
            diff: Some(String::new()),
        }];
        let index = LexicalIndex::build_with_old(
            &[],
            &[("src/a.rs".into(), "pub fn gone() {}\n".into())],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: true,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        assert_eq!(a.state(&unit), UnitTestState::Tested);
    }

    #[test]
    fn tests_in_two_files_are_both_associated_in_order() {
        // T-S32. [CP2-1-C9] The two tests now have the same token cost (`q` was 3 bytes shorter, so under the
        // REQ-T10b size rule it went first and the expected order was wrong): at equal cost, range order decides.
        let (a, u) = associated(
            &[
                ("src/a.rs", "pub fn parse() {}\n"),
                (
                    "tests/a.rs",
                    "#[test]\nfn p() { a::parse(); assert!(true); }\n",
                ),
                (
                    "checks/more.rs",
                    "#[test]\nfn q() { a::parse(); assert!(true); }\n",
                ),
            ],
            &[
                ("src/a.rs", "parse", (1, 1)),
                ("tests/a.rs", "", (1, 2)),
                ("checks/more.rs", "", (1, 2)),
            ],
        );
        let files: Vec<&str> = a.tests_of(&u[0]).iter().map(|t| t.file.as_str()).collect();
        assert_eq!(files, vec!["tests/a.rs", "checks/more.rs"]);
    }

    #[test]
    fn a_test_module_without_resolvable_references_associates_the_whole_file() {
        // T-S33 (REQ-T03 second clause)
        let src = "pub fn a() {}\npub fn b() {}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() { assert!(true); }\n}\n";
        let (a, u) = associated(
            &[("src/m.rs", src)],
            &[("src/m.rs", "a", (1, 1)), ("src/m.rs", "b", (2, 2))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.state(&u[1]), UnitTestState::Tested);
    }

    #[test]
    fn a_python_test_function_in_a_production_file_is_code_not_a_test() {
        // [Loop1 I4] pytest would not collect `test_add` from `src/pkg/calc.py`: it is code, so it pairs `add`
        // neither by reference nor through the whole-file clause, and it can get its own REQ-T14 line.
        let src =
            "def add(a, b):\n    return a + b\n\ndef test_add():\n    assert add(1, 1) == 2\n";
        let (a, u) = associated(
            &[("src/pkg/calc.py", src)],
            &[
                ("src/pkg/calc.py", "add", (1, 2)),
                ("src/pkg/calc.py", "test_add", (4, 5)),
            ],
        );
        assert!(a.tests_of(&u[0]).is_empty(), "add has no test");
        // Loop2 iter11 H5: the exact state, not just "not Tested": the search completed and found nothing.
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
        assert!(a.tests_of(&u[1]).is_empty());
    }

    #[test]
    fn a_test_module_calling_a_nested_unit_of_the_file_does_not_associate_the_whole_file() {
        // [Loop1 W1] REQ-T03 second clause is for a module with NO resolvable reference. A test that calls
        // `Cfg::new()` or `c.check()` of an unchanged impl references the file: the changed `parse` must not get it.
        // Mutation: build the clause's names from top-level spans only → `builds` lands in `tests_of(parse)`.
        let head = "pub fn parse() {}\npub struct Cfg { x: u8 }\nimpl Cfg {\n    fn new() -> Self { Cfg { x: 1 } }\n    fn check(&self) -> u8 { self.x }\n}\n";
        for body in [
            "let c = Cfg::new(); assert_eq!(c.x, 1);",
            "let c = Cfg { x: 1 }; assert_eq!(c.check(), 1);",
        ] {
            let src = format!(
                "{head}#[cfg(test)]\nmod tests {{\n    use super::*;\n    #[test]\n    fn builds() {{ {body} }}\n}}\n"
            );
            let (a, u) = associated(&[("src/m.rs", &src)], &[("src/m.rs", "parse", (1, 1))]);
            assert!(
                a.tests_of(&u[0]).is_empty(),
                "a test calling a nested unit of the file is not a module without references: {body}"
            );
            // Loop2 iter11 H5: the exact state; no changed sibling is Tested, so the search ends Untested.
            assert_eq!(a.state(&u[0]), UnitTestState::Untested, "{body}");
        }
    }

    #[test]
    fn a_test_module_that_calls_some_units_associates_only_those() {
        // [CP2-13-C8] Melchior CP2-13: the whole-file rule is for a module with NO resolvable reference. One that calls
        // `a` but not `b` associates `a` only; a Green applying the whole-file rule always marked `b` Tested too.
        let src = "pub fn a() {}\npub fn b() {}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() { super::a(); assert!(true); }\n}\n";
        let (a, u) = associated(
            &[("src/m.rs", src)],
            &[("src/m.rs", "a", (1, 1)), ("src/m.rs", "b", (2, 2))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        // [C4 U26] Nothing calls `b` (its list is empty); beside the Tested `a` it is Undetermined, no longer
        // Untested (spec change U26).
        assert!(
            a.tests_of(&u[1]).is_empty(),
            "no candidate path exists and nothing calls `b`"
        );
        assert_eq!(a.state(&u[1]), UnitTestState::Undetermined);
    }

    #[test]
    fn association_is_deterministic() {
        // T-S9 association half.
        let input = [
            ("src/a.rs", "pub fn parse() {}\n"),
            (
                "tests/a.rs",
                "#[test]\nfn p() { a::parse(); assert!(true); }\n",
            ),
        ];
        let (a1, u) = associated(&input, &[("src/a.rs", "parse", (1, 1))]);
        let (a2, _) = associated(&input, &[("src/a.rs", "parse", (1, 1))]);
        assert_eq!(a1.tests_of(&u[0]), a2.tests_of(&u[0]));
    }

    #[test]
    fn a_renamed_test_associates_by_its_new_path() {
        // [CP2-1-C5] T-S35 rename row (REQ-T01 [PM-C16]): tests/old.rs was renamed to tests/a.rs. Eleven
        // production callers make `parse` common, so the reference is cut and only the path can associate: by
        // the new name (`a` ↔ src/a.rs); the old one (`old`) matches no code file.
        let test = "#[test]\nfn t() { parse(); assert!(true); }\n";
        let mut new: Vec<(String, String)> =
            vec![("src/a.rs".into(), "pub fn parse() {}\n".into())];
        for i in 0..11 {
            new.push((format!("src/c{i}.rs"), "fn f() { parse(); }\n".into()));
        }
        new.push(("tests/a.rs".into(), test.into()));
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let src = MapSource::new(&refs, &[("tests/old.rs", test)]);
        let reg = LanguageRegistry::new();
        let rename = "diff --git a/tests/old.rs b/tests/a.rs\nsimilarity index 100%\nrename from tests/old.rs\nrename to tests/a.rs\n";
        let files: Vec<ReviewFile> = refs
            .iter()
            .map(|(p, _)| ReviewFile {
                path: (*p).into(),
                diff: (*p == "tests/a.rs").then(|| rename.to_string()),
            })
            .collect();
        let index = LexicalIndex::build_with_old(&new, &[], &reg);
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        assert_eq!(a.state(&unit), UnitTestState::Tested);
        assert_eq!(a.tests_of(&unit)[0].file, "tests/a.rs");
    }

    #[test]
    fn a_deleted_test_does_not_count_as_an_existing_test() {
        // [CP2-1-C6] T-S31 (b): tests/a.rs is deleted in the range and src/a.rs changes. The deleted test lives
        // only on the old side, so for a new-side unit it associates nothing, by path or by reference: the
        // candidate is read from the unit's side, with no fallback to the other one.
        let test = "#[test]\nfn p() { a::parse(); assert!(true); }\n";
        let src = MapSource::new(
            &[("src/a.rs", "pub fn parse() {}\n")],
            &[("tests/a.rs", test)],
        );
        let reg = LanguageRegistry::new();
        let files = vec![
            ReviewFile {
                path: "src/a.rs".into(),
                diff: None,
            },
            ReviewFile {
                path: "tests/a.rs".into(),
                diff: Some(String::new()),
            },
        ];
        let index = LexicalIndex::build_with_old(
            &[("src/a.rs".into(), "pub fn parse() {}\n".into())],
            &[("tests/a.rs".into(), test.into())],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        assert_eq!(a.state(&unit), UnitTestState::Untested);
        assert!(a.tests_of(&unit).is_empty());
    }

    #[test]
    fn reaching_the_candidate_read_cap_leaves_later_units_undetermined() {
        // [CP2-1-C7] T-S26 third clause, REQ-T15 (c)(d): each earlier code file spends at least one candidate
        // read (`tests/<stem>.rs`, pinned in T1), so the cap is reached before the last unit. Its existing
        // candidate is never read and the unit is Undetermined; an early unit, searched in full, is Untested.
        let mut new: Vec<(String, String)> = (0..MAX_CANDIDATE_READS)
            .map(|i| (format!("src/f{i:04}.rs"), format!("pub fn f{i}() {{}}\n")))
            .collect();
        new.push(("src/zzz.rs".into(), "pub fn last() {}\n".into()));
        new.push((
            "tests/zzz.rs".into(),
            "#[test]\nfn t() { zzz::last(); assert!(true); }\n".into(),
        ));
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let changed: Vec<(&str, &str, (u32, u32))> = refs[..refs.len() - 1]
            .iter()
            .map(|(p, _)| (*p, "unit", (1, 1)))
            .collect();
        let (a, u) = associated(&refs, &changed);
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::Untested,
            "searched before the cap"
        );
        let last = u.last().expect("the last unit");
        assert_eq!(last.file, "src/zzz.rs");
        assert_eq!(
            a.state(last),
            UnitTestState::Undetermined,
            "the cap was reached before it"
        );
        assert!(a.tests_of(last).is_empty());
    }

    #[test]
    fn reaching_the_candidate_byte_cap_leaves_the_unit_undetermined() {
        // [CP2-1-C7] REQ-T15 (c)(d): the first candidate takes about three quarters of the byte cap; the second
        // would pass it, so it is discarded whole and its unit is Undetermined, while the first stays Tested.
        let pad = "// pad\n".repeat(MAX_CANDIDATE_BYTES / 7 * 3 / 4);
        let t_a = format!("#[test]\nfn t() {{ a::alpha(); assert!(true); }}\n{pad}");
        let t_b = format!("#[test]\nfn t() {{ b::beta(); assert!(true); }}\n{pad}");
        let (a, u) = associated(
            &[
                ("src/a.rs", "pub fn alpha() {}\n"),
                ("src/b.rs", "pub fn beta() {}\n"),
                ("tests/a.rs", &t_a),
                ("tests/b.rs", &t_b),
            ],
            &[("src/a.rs", "alpha", (1, 1)), ("src/b.rs", "beta", (1, 1))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.state(&u[1]), UnitTestState::Undetermined);
        assert!(a.tests_of(&u[1]).is_empty());
    }

    #[test]
    fn a_candidate_the_content_filter_would_skip_is_not_associated() {
        // [CP2-1-C8] REQ-T15 (b): the filter's content verdict applies to a candidate as to a reviewed file;
        // `readable` only answers the path rules. Not UTF-8, binary or holding a key block: not read into the
        // association, not named, and the unit is Undetermined.
        let reg = LanguageRegistry::new();
        let code: &[u8] = b"pub fn parse() {}\n";
        let not_utf8: &[u8] = b"#[test]\nfn p() { a::parse(); assert!(true); }\n\xff\n";
        let binary: &[u8] = b"#[test]\nfn p() { a::parse(); assert!(true); }\n\0\n";
        let key_block = "#[test]\nfn p() { a::parse(); assert!(true); }\nconst K: &str = \"-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----\";\n"; // allow-secret-scan
        let files = vec![ReviewFile {
            path: "src/a.rs".into(),
            diff: None,
        }];
        let index = LexicalIndex::build_with_old(
            &[("src/a.rs".into(), "pub fn parse() {}\n".into())],
            &[],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        for (why, test) in [
            ("not utf-8", not_utf8),
            ("binary", binary),
            ("key block", key_block.as_bytes()),
        ] {
            let src = MapSource::with_bytes(&[("src/a.rs", code), ("tests/a.rs", test)]);
            let a = TestAssociation::associate(
                &files,
                std::slice::from_ref(&unit),
                &index,
                &src,
                &reg,
                &|_| true,
            );
            assert_eq!(a.state(&unit), UnitTestState::Undetermined, "{why}");
            assert!(a.tests_of(&unit).is_empty(), "{why}");
        }
    }

    #[test]
    fn a_candidate_over_the_source_size_cap_is_not_associated() {
        // [CP2-1-C8] REQ-T15 (b), «over the size cap»: the source refuses the file with `TooLarge`.
        struct TooLargeCandidate(MapSource);
        impl ContentSource for TooLargeCandidate {
            fn read(&self, path: &str) -> Result<Option<Vec<u8>>, ReviewError> {
                if path == "tests/a.rs" {
                    return Err(ReviewError::TooLarge {
                        path: path.into(),
                        limit: 1,
                    });
                }
                self.0.read(path)
            }
            fn read_old(&self, path: &str) -> Result<Option<Vec<u8>>, ReviewError> {
                self.0.read_old(path)
            }
        }
        let src = TooLargeCandidate(MapSource::new(&[("src/a.rs", "pub fn parse() {}\n")], &[]));
        let reg = LanguageRegistry::new();
        let files = vec![ReviewFile {
            path: "src/a.rs".into(),
            diff: None,
        }];
        let index = LexicalIndex::build_with_old(
            &[("src/a.rs".into(), "pub fn parse() {}\n".into())],
            &[],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        assert_eq!(a.state(&unit), UnitTestState::Undetermined);
        assert!(a.tests_of(&unit).is_empty());
    }

    #[test]
    fn associated_tests_are_ordered_changed_first_then_by_token_cost() {
        // [CP2-1-C9] REQ-T10b: size is the token cost of the test unit's text. `long` comes first in range order
        // and still goes after `short`; the unchanged test at the candidate path is as small as `short` and still
        // goes after both changed ones.
        let long = "#[test]\nfn p() { a::parse(); assert!(true); assert!(true); assert!(true); }\n";
        let short = "#[test]\nfn q() { a::parse(); assert!(true); }\n";
        let (a, u) = associated(
            &[
                ("src/a.rs", "pub fn parse() {}\n"),
                ("checks/long.rs", long),
                ("checks/short.rs", short),
                (
                    "tests/a.rs",
                    "#[test]\nfn r() { a::parse(); assert!(true); }\n",
                ),
            ],
            &[
                ("src/a.rs", "parse", (1, 1)),
                ("checks/long.rs", "", (1, 2)),
                ("checks/short.rs", "", (1, 2)),
            ],
        );
        let order: Vec<(&str, bool)> = a
            .tests_of(&u[0])
            .iter()
            .map(|t| (t.file.as_str(), t.changed))
            .collect();
        assert_eq!(
            order,
            vec![
                ("checks/short.rs", true),
                ("checks/long.rs", true),
                ("tests/a.rs", false)
            ]
        );
    }

    #[test]
    fn a_confirmed_prefix_and_an_import_associate_even_when_the_reference_is_cut() {
        // [CP2-1-C10] T-S14/T-S15 isolated from REQ-T04: in `a_compound_prefix_associates_only…` the tests also
        // call `check()`/`load()` by name, so the reference alone made both positive assertions pass. Eleven
        // production callers make both names common here: only the confirmed prefix (audit) and the import
        // (config) can associate.
        let mut new: Vec<(String, String)> = vec![
            (
                "src/pkg/audit.py".into(),
                "def check():\n    return 1\n".into(),
            ),
            (
                "src/pkg/config.py".into(),
                "def load():\n    return 1\n".into(),
            ),
            (
                "tests/unit/test_audit_fidelity.py".into(),
                "from pkg.audit import check\ndef test_f():\n    assert check() == 1\n".into(),
            ),
            (
                "tests/test_app_startup.py".into(),
                "from pkg.config import load\ndef test_s():\n    assert load() == 1\n".into(),
            ),
        ];
        for i in 0..11 {
            new.push((
                format!("src/pkg/c{i:02}.py"),
                "def c():\n    return check() + load()\n".into(),
            ));
        }
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![
            ("src/pkg/audit.py", "check", (1, 2)),
            ("src/pkg/config.py", "load", (1, 2)),
        ];
        for (p, _) in &refs[2..] {
            changed.push((*p, "", (1, 3)));
        }
        let (a, u) = associated(&refs, &changed);
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::Tested,
            "audit by the confirmed prefix alone"
        );
        assert_eq!(
            a.state(&u[1]),
            UnitTestState::Tested,
            "config by the import alone"
        );
    }

    #[test]
    fn a_from_package_import_of_a_module_confirms_the_prefix_even_when_the_reference_is_cut() {
        // [Loop1 W2] T-S14 written as `from pkg import audit` (REQ-T02b, T02c): eleven production callers make
        // `check` and `load` common, so only the import can associate. A symbol import (`from pkg.config import
        // load`) still pairs with its module.
        let mut new: Vec<(String, String)> = vec![
            (
                "src/pkg/audit.py".into(),
                "def check():\n    return 1\n".into(),
            ),
            (
                "src/pkg/config.py".into(),
                "def load():\n    return 1\n".into(),
            ),
            (
                "tests/unit/test_audit_fidelity.py".into(),
                "from pkg import audit\ndef test_f():\n    assert audit.check() == 1\n".into(),
            ),
            (
                "tests/test_app_startup.py".into(),
                "from pkg.config import load\ndef test_s():\n    assert load() == 1\n".into(),
            ),
        ];
        for i in 0..11 {
            new.push((
                format!("src/pkg/c{i:02}.py"),
                "def c():\n    return check() + load()\n".into(),
            ));
        }
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![
            ("src/pkg/audit.py", "check", (1, 2)),
            ("src/pkg/config.py", "load", (1, 2)),
        ];
        for (p, _) in &refs[2..] {
            changed.push((*p, "", (1, 3)));
        }
        let (a, u) = associated(&refs, &changed);
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::Tested,
            "audit by `from pkg import audit`"
        );
        assert_eq!(
            a.state(&u[1]),
            UnitTestState::Tested,
            "config by the symbol import"
        );
    }

    #[test]
    fn an_include_associates_even_when_the_reference_is_cut() {
        // [CP2-1-C10] T-S16 isolated from REQ-T04: eleven production callers make `factorial` common, and
        // `tests/main.cc` matches no code file by name; only the include can associate.
        let mut new: Vec<(String, String)> = vec![
        ("src/my_lib.cpp".into(), "int factorial(int n) { return n; }\n".into()),
        ("tests/main.cc".into(),
         "#include \"my_lib.h\"\nTEST_CASE(\"f\", \"[f]\") {\n  REQUIRE(factorial(0) == 0);\n}\n".into()),
    ];
        for i in 0..11 {
            new.push((
                format!("src/c{i:02}.cpp"),
                format!("int c{i}() {{ return factorial(1); }}\n"),
            ));
        }
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![
            ("src/my_lib.cpp", "factorial", (1, 1)),
            ("tests/main.cc", "", (1, 4)),
        ];
        for (p, _) in &refs[2..] {
            changed.push((*p, "", (1, 1)));
        }
        let (a, u) = associated(&refs, &changed);
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn candidate_reads_are_kept_apart_by_side() {
        // [CP2-2-C1] `gone` is an old-side unit and `kept` a new-side unit of src/a.rs; both produce the candidate
        // tests/a.rs. The source's two sides of that path differ (synthetic on purpose: the contract is per
        // (path, side), whatever the source returns): the old side tests both names, the new side does not exist.
        // In either unit order, `gone` is Tested from the old side and `kept` is Untested; a read memory keyed by
        // path alone serves one side's answer to the other unit (order 1: `kept`'s `None` hides `gone`'s test;
        // order 2: `gone`'s bytes give `kept` a test that does not exist on its side).
        let old_test = "#[test]\nfn g() { a::gone(); a::kept(); assert!(true); }\n";
        let new_code = "pub fn kept() {}\n";
        let old_code = "pub fn gone() {}\npub fn kept() {}\n";
        let src = MapSource::new(
            &[("src/a.rs", new_code)],
            &[("src/a.rs", old_code), ("tests/a.rs", old_test)],
        );
        let reg = LanguageRegistry::new();
        let files = vec![ReviewFile {
            path: "src/a.rs".into(),
            diff: Some(String::new()),
        }];
        let index = LexicalIndex::build_with_old(
            &[("src/a.rs".into(), new_code.into())],
            &[("src/a.rs".into(), old_code.into())],
            &reg,
        );
        let gone = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: true,
        };
        let kept = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        for units in [
            vec![kept.clone(), gone.clone()],
            vec![gone.clone(), kept.clone()],
        ] {
            let a = TestAssociation::associate(&files, &units, &index, &src, &reg, &|_| true);
            assert_eq!(a.state(&gone), UnitTestState::Tested, "order {units:?}");
            assert_eq!(a.state(&kept), UnitTestState::Untested, "order {units:?}");
            // [CP2-2-C2] The test carries the side it was read from.
            assert!(
                a.tests_of(&gone).iter().all(|t| t.old_side),
                "order {units:?}"
            );
        }
    }

    #[test]
    fn the_two_sides_of_one_test_get_distinct_companion_keys() {
        // [CP2-2-C2] An unchanged tests/a.rs (same bytes on both sides) tests an old-side and a new-side unit at the
        // same lines. Each unit's test carries its side and the two keys differ, so the packer never charges them as
        // one and delivery never fetches one side for the other.
        let test = "#[test]\nfn t() { a::gone(); a::kept(); assert!(true); }\n";
        let new_code = "pub fn kept() {}\n";
        let old_code = "pub fn gone() {}\npub fn kept() {}\n";
        let src = MapSource::new(
            &[("src/a.rs", new_code), ("tests/a.rs", test)],
            &[("src/a.rs", old_code), ("tests/a.rs", test)],
        );
        let reg = LanguageRegistry::new();
        let files = vec![ReviewFile {
            path: "src/a.rs".into(),
            diff: Some(String::new()),
        }];
        let index = LexicalIndex::build_with_old(
            &[("src/a.rs".into(), new_code.into())],
            &[("src/a.rs".into(), old_code.into())],
            &reg,
        );
        let gone = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: true,
        };
        let kept = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            &[gone.clone(), kept.clone()],
            &index,
            &src,
            &reg,
            &|_| true,
        );
        let (g, k) = (a.tests_of(&gone), a.tests_of(&kept));
        assert_eq!((g.len(), k.len()), (1, 1));
        assert!(g[0].old_side && !k[0].old_side);
        assert_eq!(
            (g[0].file.as_str(), g[0].lines),
            (k[0].file.as_str(), k[0].lines),
            "fixture: same path and lines"
        );
        assert!(g[0].companion_key.starts_with("test:") && k[0].companion_key.starts_with("test:"));
        assert_ne!(g[0].companion_key, k[0].companion_key);
    }

    #[test]
    fn a_planned_range_anchors_through_the_first_test_unit_it_intersects() {
        // [CP2-2-C4] `anchor_of` takes an item's range, not a test unit's: a hunk is usually wider or narrower than
        // the unit. Exact matching returned `None` for every real hunk and silently disabled grouping.
        let test = "use a::parse;\n\n#[test]\nfn p() { a::parse(); assert!(true); }\n#[test]\nfn r() { b::render(); assert!(true); }\n";
        let (a, u) = associated(
            &[
                ("src/a.rs", "pub fn parse() {}\n"),
                ("src/b.rs", "pub fn render() {}\n"),
                ("tests/api.rs", test),
            ],
            &[
                ("src/a.rs", "parse", (1, 1)),
                ("src/b.rs", "render", (1, 1)),
                ("tests/api.rs", "", (1, 6)),
            ],
        );
        assert_eq!(
            a.anchor_of("tests/api.rs", (1, 6)),
            Some(&u[0]),
            "whole file: the first test unit, `p`"
        );
        assert_eq!(
            a.anchor_of("tests/api.rs", (2, 4)),
            Some(&u[0]),
            "a hunk that starts before `p`"
        );
        assert_eq!(a.anchor_of("tests/api.rs", (6, 6)), Some(&u[1]), "only `r`");
        assert_eq!(
            a.anchor_of("tests/api.rs", (1, 1)),
            None,
            "only the import line: no test unit"
        );
    }

    #[test]
    fn a_paired_test_associates_with_the_units_it_calls_not_with_the_whole_file() {
        // [CP2-2-C5] tests/a.rs pairs with src/a.rs by path; its only test calls `parse`, so `render`, in the same
        // code file, gets nothing from the pair. A union that gave the pair to every unit of the file passed the rest
        // of this task and broke T5's fifteen-test fixture (`at_most_the_batch_total_of_tests…`).
        let code = "pub fn parse() {}\npub fn render() {}\n";
        let changed = [
            ("src/a.rs", "parse", (1, 1)),
            ("src/a.rs", "render", (2, 2)),
            ("tests/a.rs", "", (1, 2)),
        ];
        let (a, u) = associated(
            &[
                ("src/a.rs", code),
                (
                    "tests/a.rs",
                    "#[test]\nfn p() { a::parse(); assert!(true); }\n",
                ),
            ],
            &changed,
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        // [C4 U26] `render` gets nothing from the pair (asserted by its empty list); beside the Tested `parse` it is
        // Undetermined, no longer Untested (spec change U26).
        assert!(a.tests_of(&u[1]).is_empty());
        assert_eq!(a.state(&u[1]), UnitTestState::Undetermined);
        // A paired test that calls no unit of its pair associates with none (REQ-T16 c); the whole-file rule is the
        // same file's alone (REQ-T03, T-S33).
        let (b, v) = associated(
            &[
                ("src/a.rs", code),
                ("tests/a.rs", "#[test]\nfn smoke() { assert!(true); }\n"),
            ],
            &changed,
        );
        assert_eq!(b.state(&v[0]), UnitTestState::Untested);
        assert_eq!(b.state(&v[1]), UnitTestState::Untested);
    }

    #[test]
    fn a_discarded_candidate_is_released_from_the_source() {
        // [CP2-2-C3] A candidate read and left out by the content verdict (a key block) is released on its side, as
        // the filter releases a file it leaves out (filter.rs:432): the source neither keeps it nor charges it to its
        // total.
        let key_block = "#[test]\nfn p() { a::parse(); assert!(true); }\nconst K: &str = \"-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----\";\n"; // allow-secret-scan
        let src = Releases(
            MapSource::new(
                &[
                    ("src/a.rs", "pub fn parse() {}\n"),
                    ("tests/a.rs", key_block),
                ],
                &[],
            ),
            std::sync::Mutex::new(Vec::new()),
        );
        let reg = LanguageRegistry::new();
        let files = vec![ReviewFile {
            path: "src/a.rs".into(),
            diff: None,
        }];
        let index = LexicalIndex::build_with_old(
            &[("src/a.rs".into(), "pub fn parse() {}\n".into())],
            &[],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        assert_eq!(a.state(&unit), UnitTestState::Undetermined);
        let released = src.1.lock().expect("lock").clone();
        assert!(
            released.contains(&(Face::New, "tests/a.rs".to_string())),
            "{released:?}"
        );
    }

    #[test]
    fn a_candidate_path_that_is_a_range_file_is_served_from_the_range() {
        // [CP2-14-C2] Melchior/Caspar CP2-14: `tests/a.rs` is both a range file and a candidate path of `src/a.rs`. It
        // is associated once, as a changed test, and never released (a range file is the filter's, not a candidate).
        let code = "pub fn parse() {}\n";
        let test = "#[test]\nfn p() { a::parse(); assert!(true); }\n";
        let (a, u) = associated(
            &[("src/a.rs", code), ("tests/a.rs", test)],
            &[("src/a.rs", "parse", (1, 1)), ("tests/a.rs", "", (1, 2))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(
            a.tests_of(&u[0]).len(),
            1,
            "one test, not a range copy plus a candidate copy"
        );
        assert!(
            a.tests_of(&u[0]).iter().all(|t| t.changed),
            "served from the range, so changed"
        );
        // A range test file that associates with nothing is not released either.
        let idle = "#[test]\nfn smoke() { assert!(true); }\n";
        let src = Releases(
            MapSource::new(&[("src/a.rs", code), ("tests/a.rs", idle)], &[]),
            std::sync::Mutex::new(Vec::new()),
        );
        let reg = LanguageRegistry::new();
        let files = vec![
            ReviewFile {
                path: "src/a.rs".into(),
                diff: None,
            },
            ReviewFile {
                path: "tests/a.rs".into(),
                diff: None,
            },
        ];
        let index = LexicalIndex::build_with_old(
            &[
                ("src/a.rs".into(), code.into()),
                ("tests/a.rs".into(), idle.into()),
            ],
            &[],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let b = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        assert_eq!(b.state(&unit), UnitTestState::Untested);
        assert!(
            src.1.lock().expect("lock").is_empty(),
            "a range file is never released as a candidate"
        );
    }

    #[test]
    fn tests_all_marked_skipped_give_their_own_state_in_precedence_order() {
        // [CP2-2-C23] REQ-T16d, T-S44 (state half). Fails in Red by the `todo!()` of `associate`.
        let code = "def pay(x):\n    return x\n";
        let state_with = |test: &str| {
            let (a, u) = associated(
                &[("src/pay.py", code), ("tests/test_pay.py", test)],
                &[
                    ("src/pay.py", "pay", (1, 2)),
                    ("tests/test_pay.py", "", (1, 8)),
                ],
            );
            a.state(&u[0])
        };
        let skipped =
            "import pytest\n\n@pytest.mark.skip\ndef test_pay():\n    assert pay(1) == 2\n";
        assert_eq!(
            state_with(skipped),
            UnitTestState::AllSkipped,
            "the only test is marked"
        );
        let plus_real = format!("{skipped}\ndef test_more():\n    assert pay(2) == 2\n");
        assert_eq!(
            state_with(&plus_real),
            UnitTestState::Tested,
            "one effective test is enough"
        );
        let plus_no_assert = format!("{skipped}\ndef test_more():\n    pay(2)\n");
        assert_eq!(
            state_with(&plus_no_assert),
            UnitTestState::NoAssertion,
            "an unmarked test without assertion wins"
        );
        let commented =
            "import pytest\n\n# @pytest.mark.skip\ndef test_pay():\n    assert pay(1) == 2\n";
        assert_eq!(
            state_with(commented),
            UnitTestState::Tested,
            "a mark in a comment does not count"
        );
        // The marked test still travels with its text (REQ-T16c 2).
        let (a, u) = associated(
            &[("src/pay.py", code), ("tests/test_pay.py", skipped)],
            &[
                ("src/pay.py", "pay", (1, 2)),
                ("tests/test_pay.py", "", (1, 5)),
            ],
        );
        assert_eq!(a.tests_of(&u[0]).len(), 1);
    }

    #[test]
    fn an_attribute_above_a_rust_test_counts_as_its_mark() {
        // [CP2-2-C23] The mark is read on the unit text WITH the attribute lines above it, whether or not the
        // extractor's unit includes them (PM-S-4).
        let (a, u) = associated(
            &[
                ("src/a.rs", "pub fn parse() {}\n"),
                (
                    "tests/a.rs",
                    "#[test]\n#[ignore]\nfn p() { a::parse(); assert!(true); }\n",
                ),
            ],
            &[("src/a.rs", "parse", (1, 1)), ("tests/a.rs", "", (1, 3))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::AllSkipped);
    }

    #[test]
    fn a_test_in_a_skipped_module_or_disabled_class_counts_as_skipped() {
        // [CP2-7-C4] U22: the state reads the enclosing-scope mark too (REQ-T16d).
        let (a, u) = associated(
        &[("src/pay.py", "def pay(x):\n    return x + 1\n"),
          ("tests/test_pay.py", "import pytest\nfrom pay import pay\npytestmark = pytest.mark.skip(reason=\"slow\")\n\ndef test_pay():\n    assert pay(1) == 2\n")],
        &[("src/pay.py", "pay", (1, 2)), ("tests/test_pay.py", "", (1, 6))],
    );
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::AllSkipped,
            "a skipped module"
        );
        assert_eq!(
            a.tests_of(&u[0]).len(),
            1,
            "the marked test still travels with its text"
        );
        let (a, u) = associated(
        &[("src/main/java/a/Pay.java", "class Pay {\n    static int pay(int x) { return x + 1; }\n}\n"),
          ("src/test/java/a/PayTest.java", "@Disabled\nclass PayTest {\n    @Test\n    void pays() { assertEquals(2, Pay.pay(1)); }\n}\n")],
        &[("src/main/java/a/Pay.java", "pay", (2, 2)), ("src/test/java/a/PayTest.java", "", (1, 5))],
    );
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::AllSkipped,
            "a disabled class"
        );
    }

    #[test]
    fn a_test_in_a_skipped_python_class_counts_as_skipped() {
        // [CP2-11-C4] U23 (user, 2026-11-30): a skip decorator on a Python test class marks its methods.
        let (a, u) = associated(
        &[("src/pay.py", "def pay(x):\n    return x + 1\n"),
          ("tests/test_pay.py", "import pytest\nfrom pay import pay\n\n@pytest.mark.skip(reason=\"slow\")\nclass TestPay:\n    def test_pay(self):\n        assert pay(1) == 2\n")],
        &[("src/pay.py", "pay", (1, 2)), ("tests/test_pay.py", "", (1, 7))],
    );
        assert_eq!(a.state(&u[0]), UnitTestState::AllSkipped);
    }

    #[test]
    fn a_crlf_test_file_associates_by_call_as_with_lf() {
        // [CP2-5-C9] Review Focus 2, call half (REQ-T16 c): the call criterion is T3's, not T1's.
        let state_with = |eol: &str| {
            let test = "def test_pay():\n    assert pay(1) == 2\n".replace('\n', eol);
            let (a, u) = associated(
                &[
                    ("src/pay.py", "def pay(x):\n    return x\n"),
                    ("tests/test_pay.py", &test),
                ],
                &[
                    ("src/pay.py", "pay", (1, 2)),
                    ("tests/test_pay.py", "", (1, 2)),
                ],
            );
            a.state(&u[0])
        };
        assert_eq!(state_with("\n"), UnitTestState::Tested);
        assert_eq!(state_with("\r\n"), UnitTestState::Tested);
    }

    #[test]
    fn a_candidate_that_associates_for_a_later_unit_is_never_released() {
        // [CP2-4-C3] Release is decided once per (path, side), at the end of `associate`: an eager per-unit release
        // dropped tests/test_pay.py after `parse` found nothing in it, before `render` associated it, so T5 would
        // re-read and re-charge it.
        let code = "def parse():\n    return 0\n\n\ndef render():\n    return 1\n";
        let src = Releases(
            MapSource::new(
                &[
                    ("src/pay.py", code),
                    (
                        "tests/test_pay.py",
                        "def test_r():\n    assert render() == 1\n",
                    ),
                ],
                &[],
            ),
            std::sync::Mutex::new(Vec::new()),
        );
        let reg = LanguageRegistry::new();
        let files = vec![ReviewFile {
            path: "src/pay.py".into(),
            diff: None,
        }];
        let index = LexicalIndex::build_with_old(&[("src/pay.py".into(), code.into())], &[], &reg);
        let parse = UnitKey {
            file: "src/pay.py".into(),
            lines: (1, 2),
            old_side: false,
        };
        let render = UnitKey {
            file: "src/pay.py".into(),
            lines: (5, 6),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            &[parse.clone(), render.clone()],
            &index,
            &src,
            &reg,
            &|_| true,
        );
        // [C4 U26] `parse` finds nothing, and `render`, in the same file, is Tested: `parse` is Undetermined (was
        // Untested before U26; the spec changed, the fixture did not).
        assert!(
            a.tests_of(&parse).is_empty(),
            "fixture: its search finds nothing"
        );
        assert_eq!(a.state(&parse), UnitTestState::Undetermined);
        assert_eq!(a.state(&render), UnitTestState::Tested);
        let released = src.1.lock().expect("lock").clone();
        assert!(
            !released.contains(&(Face::New, "tests/test_pay.py".to_string())),
            "{released:?}"
        );
    }

    #[test]
    fn reaching_the_association_cap_leaves_the_remaining_units_undetermined() {
        // [CP2-4-C1] One more relation than MAX_ASSOCIATIONS for `parse`, then the test of `render`: the cap ends
        // the search, `parse` keeps Tested with exactly the stored tests, `render` is Undetermined, never Untested.
        let many: String = (0..=MAX_ASSOCIATIONS)
            .map(|i| format!("def test_p{i}():\n    assert parse() == 0\n"))
            .collect();
        let tests = format!("{many}def test_r():\n    assert render() == 1\n");
        let code = "def parse():\n    return 0\n\n\ndef render():\n    return 1\n";
        let (a, u) = associated(
            &[("src/pay.py", code), ("tests/test_pay.py", &tests)],
            &[
                ("src/pay.py", "parse", (1, 2)),
                ("src/pay.py", "render", (5, 6)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.tests_of(&u[0]).len(), MAX_ASSOCIATIONS);
        assert_eq!(a.state(&u[1]), UnitTestState::Undetermined);
    }

    /// The changed functions of the pairing-cost test below.
    const HOSTILE_PAIR_UNITS: usize = 4_000;

    /// The test units of the pairing-cost test below, each calling one function: under [`MAX_ASSOCIATIONS`].
    const HOSTILE_PAIR_TESTS: usize = 2_000;

    /// The candidate units the pairing may visit per unit and per test of the pairing-cost test below: each test
    /// reads the name-order entries of the names it calls (its function, plus the one entry past it that ends the
    /// lookup) and the unit it pairs with. A pairing that checks every test against every changed unit visits
    /// `HOSTILE_PAIR_TESTS × HOSTILE_PAIR_UNITS` candidates, three orders of magnitude more.
    const PAIR_VISITS_PER_ITEM: usize = 4;

    #[test]
    fn a_file_of_many_units_and_many_tests_pairs_in_linear_time() {
        // L2: one range file holds every changed unit and a `mod tests` calling them. Pairing the file with itself
        // checked every test against every changed unit before the relation cap applied: T × U work. The work is
        // counted, not timed: the candidate units the pairing visits stay linear in units plus tests.
        let mut text: String = (0..HOSTILE_PAIR_UNITS)
            .map(|i| format!("pub fn f{i}() -> usize {{ {i} }}\n"))
            .collect();
        text.push_str("#[cfg(test)]\nmod tests {\n    use super::*;\n");
        for i in 0..HOSTILE_PAIR_TESTS {
            text.push_str(&format!(
                "    #[test]\n    fn t{i}() {{ assert_eq!(f{i}(), {i}); }}\n"
            ));
        }
        text.push_str("}\n");
        let changed: Vec<(String, (u32, u32))> = (0..HOSTILE_PAIR_UNITS)
            .map(|i| {
                let line = u32::try_from(i + 1).expect("small");
                (format!("f{i}"), (line, line))
            })
            .collect();
        let rows: Vec<(&str, &str, (u32, u32))> = changed
            .iter()
            .map(|(label, lines)| ("src/a.rs", label.as_str(), *lines))
            .collect();
        PAIR_VISITS.with(|visits| visits.set(0));
        let (a, u) = associated(&[("src/a.rs", &text)], &rows);
        let visits = PAIR_VISITS.with(std::cell::Cell::get);
        assert!(visits > 0, "fixture: the counted walk ran");
        let bound = PAIR_VISITS_PER_ITEM * (HOSTILE_PAIR_UNITS + HOSTILE_PAIR_TESTS);
        assert!(visits <= bound, "{visits} candidate visits, bound {bound}");
        let relations: usize = u.iter().map(|k| a.tests_of(k).len()).sum();
        assert!(relations <= MAX_ASSOCIATIONS, "{relations}");
        assert_eq!(relations, HOSTILE_PAIR_TESTS);
        for i in [0, HOSTILE_PAIR_TESTS - 1] {
            assert_eq!(a.state(&u[i]), UnitTestState::Tested, "f{i}");
            let labels: Vec<&str> = a.tests_of(&u[i]).iter().map(|t| t.label.as_str()).collect();
            assert_eq!(labels, vec![format!("t{i}").as_str()], "f{i}");
        }
    }

    #[test]
    fn a_test_file_that_names_no_class_pairs_method_calls_in_linear_time() {
        // [MAGI Loop2 iter6 L1] Every changed class has a method `f`, and every test calls `x.f()` without naming
        // any class, so U27 rejects each name-order entry of `f`: no pair is stored, the relation cap never stops
        // the walk, and each test read all the `f` entries again: T × U work before any model call. The work is
        // counted, not timed.
        let code: String = (0..HOSTILE_PAIR_UNITS)
            .map(|i| format!("class C{i}:\n    def f(self):\n        return {i}\n"))
            .collect();
        let tests: String = (0..HOSTILE_PAIR_TESTS)
            .map(|i| format!("def test_{i}():\n    assert x.f() == 1\n"))
            .collect();
        let changed: Vec<(String, (u32, u32))> = (0..HOSTILE_PAIR_UNITS)
            .map(|i| {
                let first = u32::try_from(3 * i + 1).expect("small");
                (format!("C{i}"), (first, first + 2))
            })
            .collect();
        let rows: Vec<(&str, &str, (u32, u32))> = changed
            .iter()
            .map(|(label, lines)| ("src/a.py", label.as_str(), *lines))
            .collect();
        PAIR_VISITS.with(|visits| visits.set(0));
        let (a, u) = associated(&[("src/a.py", &code), ("tests/test_a.py", &tests)], &rows);
        let visits = PAIR_VISITS.with(std::cell::Cell::get);
        assert!(visits > 0, "fixture: the counted walk ran");
        let bound = PAIR_VISITS_PER_ITEM * (HOSTILE_PAIR_UNITS + HOSTILE_PAIR_TESTS);
        assert!(visits <= bound, "{visits} candidate visits, bound {bound}");
        for (i, unit) in u.iter().enumerate() {
            assert!(
                a.tests_of(unit).is_empty(),
                "C{i}: U27 keeps an unnamed class unpaired"
            );
        }
    }

    #[test]
    fn a_range_test_file_that_names_no_class_associates_by_reference_in_linear_time() {
        // [MAGI Loop2 iter6 L1, the reference route] The same classes and tests, the test file now in the range
        // under a name that pairs with no code file: each class reached the tests through its method `f`, and U27
        // rejected every one, so no relation was stored and every class checked every test again (U × T).
        let code: String = (0..HOSTILE_PAIR_UNITS)
            .map(|i| format!("class C{i}:\n    def f(self):\n        return {i}\n"))
            .collect();
        let tests: String = (0..HOSTILE_PAIR_TESTS)
            .map(|i| format!("def test_{i}():\n    assert x.f() == 1\n"))
            .collect();
        let changed: Vec<(String, (u32, u32))> = (0..HOSTILE_PAIR_UNITS)
            .map(|i| {
                let first = u32::try_from(3 * i + 1).expect("small");
                (format!("C{i}"), (first, first + 2))
            })
            .collect();
        let mut rows: Vec<(&str, &str, (u32, u32))> = changed
            .iter()
            .map(|(label, lines)| ("src/a.py", label.as_str(), *lines))
            .collect();
        rows.push(("checks/test_things.py", "", (0, 0)));
        PAIR_VISITS.with(|visits| visits.set(0));
        let (a, u) = associated(
            &[("src/a.py", &code), ("checks/test_things.py", &tests)],
            &rows,
        );
        let visits = PAIR_VISITS.with(std::cell::Cell::get);
        assert!(visits > 0, "fixture: the counted walk ran");
        let bound = PAIR_VISITS_PER_ITEM * (HOSTILE_PAIR_UNITS + HOSTILE_PAIR_TESTS);
        assert!(visits <= bound, "{visits} candidate visits, bound {bound}");
        for (i, unit) in u.iter().enumerate() {
            assert!(
                a.tests_of(unit).is_empty(),
                "C{i}: U27 keeps an unnamed class unpaired"
            );
        }
    }

    /// The changed classes of the container-lookup cost test below: every one is a container of its file.
    const HOSTILE_CONTAINERS: usize = 10_000;

    /// The container comparisons the name resolution may make per changed unit and per halving of the
    /// container list: one binary search for the unit's own lines and, at most, one more for its narrowest unit,
    /// each a comparison per halving plus the one that settles it. A scan of every container per unit makes
    /// about `HOSTILE_CONTAINERS² / 2` comparisons (5·10⁷), some ninety times the bound this test enforces
    /// (4 · 10 000 · 14 = 560 000).
    const CONTAINER_COMPARES_PER_HALVING: usize = 4;

    #[test]
    fn a_file_of_many_containers_resolves_names_in_log_linear_time() {
        // L1 (MAGI Loop 2 iteration 5): `resolve_names` found a unit's container by scanning every container of
        // its file, once or twice per changed unit: U × C comparisons on one generated file of classes before any
        // model call. The work is counted, not timed: the comparisons stay within k · U · log C.
        let text: String = (0..HOSTILE_CONTAINERS)
            .map(|i| format!("class C{i}:\n    pass\n"))
            .collect();
        let changed: Vec<(String, (u32, u32))> = (0..HOSTILE_CONTAINERS)
            .map(|i| {
                let start = u32::try_from(2 * i + 1).expect("small");
                (format!("C{i}"), (start, start + 1))
            })
            .collect();
        let mut rows: Vec<(&str, &str, (u32, u32))> = changed
            .iter()
            .map(|(label, lines)| ("src/gen.py", label.as_str(), *lines))
            .collect();
        let tests = "from gen import C0\n\n\ndef test_c0():\n    assert C0() is not None\n";
        rows.push(("tests/test_gen.py", "", (1, 5)));
        CONTAINER_COMPARES.with(|compares| compares.set(0));
        let (a, u) = associated(
            &[("src/gen.py", &text), ("tests/test_gen.py", tests)],
            &rows,
        );
        let compares = CONTAINER_COMPARES.with(std::cell::Cell::get);
        let halvings = (usize::BITS - HOSTILE_CONTAINERS.leading_zeros()) as usize;
        let bound = CONTAINER_COMPARES_PER_HALVING * HOSTILE_CONTAINERS * halvings;
        assert!(compares > 0, "fixture: the classes are containers");
        assert!(
            compares <= bound,
            "{compares} container comparisons, bound {bound}"
        );
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::Tested,
            "C0 still resolves to its name"
        );
    }

    #[test]
    fn a_top_level_test_call_in_a_production_javascript_file_is_no_test_of_its_units() {
        // L2 (MAGI Loop 2 iteration 5): Jest, Mocha and Vitest collect only from test files, but a top-level `test(`
        // in a Code-role `.js` file was a test unit; the file paired with itself and the whole-file fallback gave
        // `pay` the false "contain no assertion" line. No test file exists, so `pay` keeps its REQ-T14 state.
        let code =
            "function pay(a) {\n  return a + 1;\n}\n\ntest('pay smoke', () => { run(); });\n";
        let (a, u) = associated(&[("src/app.js", code)], &[("src/app.js", "pay", (1, 3))]);
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
        assert!(a.tests_of(&u[0]).is_empty());
    }

    #[test]
    fn a_tagged_template_each_test_at_a_candidate_path_tests_its_unit() {
        // L3 (MAGI Loop 2 iteration 5): a candidate holding only a tagged-template `it.each` had no test unit, so the
        // unit read `Untested` and got a false "No test associated…" line.
        let code = "function pay(a) {\n  return a + 1;\n}\n";
        let tests = "import { pay } from './pay';\n\nit.each`\n  a | b\n  ${1} | ${2}\n`('pays $a', ({ a, b }) => {\n  expect(pay(a)).toBe(b);\n});\n";
        let (a, u) = associated(
            &[("src/pay.js", code), ("src/pay.test.js", tests)],
            &[("src/pay.js", "pay", (1, 3))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn no_candidate_is_read_once_the_association_cap_is_reached() {
        // [Loop3 2A L6] The range alone reaches MAX_ASSOCIATIONS; the candidate search still read the first unit's
        // first candidate before looking at the cap, against «Past a cap nothing more is read». No path outside the
        // range is read, and a unit whose candidate exists is Undetermined.
        struct Counting(MapSource, std::sync::Mutex<Vec<String>>);
        impl ContentSource for Counting {
            fn read(&self, path: &str) -> Result<Option<Vec<u8>>, ReviewError> {
                self.1.lock().expect("lock").push(path.to_string());
                self.0.read(path)
            }
            fn read_old(&self, path: &str) -> Result<Option<Vec<u8>>, ReviewError> {
                self.1.lock().expect("lock").push(path.to_string());
                self.0.read_old(path)
            }
        }
        let many: String = (0..=MAX_ASSOCIATIONS)
            .map(|i| format!("def test_p{i}():\n    assert parse() == 0\n"))
            .collect();
        let code = "def parse():\n    return 0\n";
        let other = "def other():\n    return 1\n";
        let outside = "from other import other\n\ndef test_o():\n    assert other() == 1\n";
        let range = ["src/pay.py", "tests/test_pay.py", "src/other.py"];
        let source = Counting(
            MapSource::new(
                &[
                    ("src/pay.py", code),
                    ("tests/test_pay.py", &many),
                    ("src/other.py", other),
                    ("tests/test_other.py", outside),
                ],
                &[],
            ),
            std::sync::Mutex::new(Vec::new()),
        );
        let reg = LanguageRegistry::new();
        let files: Vec<ReviewFile> = range
            .iter()
            .map(|p| ReviewFile {
                path: (*p).into(),
                diff: None,
            })
            .collect();
        let index = LexicalIndex::build_with_old(
            &[
                ("src/pay.py".into(), code.into()),
                ("tests/test_pay.py".into(), many.clone()),
                ("src/other.py".into(), other.into()),
            ],
            &[],
            &reg,
        );
        let units = [("src/pay.py", (1, 2)), ("src/other.py", (1, 2))].map(|(f, l)| UnitKey {
            file: f.into(),
            lines: l,
            old_side: false,
        });
        let a = TestAssociation::associate(&files, &units, &index, &source, &reg, &|_| true);
        assert_eq!(
            a.tests_of(&units[0]).len(),
            MAX_ASSOCIATIONS,
            "fixture: the cap is reached"
        );
        let read = source.1.lock().expect("lock").clone();
        let outside_reads: Vec<&String> = read
            .iter()
            .filter(|p| !range.contains(&p.as_str()))
            .collect();
        assert!(
            outside_reads.is_empty(),
            "read past the cap: {outside_reads:?}"
        );
        assert_eq!(a.state(&units[1]), UnitTestState::Undetermined);
    }

    #[test]
    fn a_unit_the_association_never_searched_is_undetermined() {
        // [CP2-3-C5] T6's batch_notes asks the state of every changed unit of a batch; one the association was not
        // given must never read as «none found» (REQ-T14c). Fails in Red by the `todo!()` of `empty`.
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        assert_eq!(
            TestAssociation::empty().state(&unit),
            UnitTestState::Undetermined
        );
        assert!(TestAssociation::empty().tests_of(&unit).is_empty());
    }

    #[test]
    fn a_candidate_shared_by_two_code_files_leaves_both_undetermined() {
        // [RD3-D7] T-S4 when the test is NOT in the range: tests/test_app.py is a candidate path of both src/app.py and
        // lib/app.py (same base name), so the path pairs it with neither (REQ-T02, «two candidates») and the search is
        // not complete: both units are Undetermined, never Untested (REQ-T14c). T6's `an_undetermined_unit_gets_no_line`
        // depends on it and no T3 test pinned it: a prototype that passed every other T3 test read the candidate for
        // `src/app.py`, found no call and emitted REQ-T14 there (measured, third dry run).
        let (a, u) = associated(
            &[
                ("src/app.py", "def parse():\n    return 1\n"),
                ("lib/app.py", "def parse():\n    return 1\n"),
                ("tests/test_app.py", "def test_x():\n    assert True\n"),
            ],
            &[
                ("src/app.py", "parse", (1, 2)),
                ("lib/app.py", "parse", (1, 2)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
        assert_eq!(a.state(&u[1]), UnitTestState::Undetermined);
    }

    #[test]
    fn a_shared_candidate_that_does_not_exist_is_no_ambiguity() {
        // [CP2-11-C6] Melchior CP2-11: «shared candidate → Undetermined» only holds when the file exists. A shared path
        // that is absent is a complete answer ([CP2-2-C6]): both units end Untested and get their REQ-T14 line.
        let (a, u) = associated(
            &[
                ("src/app.py", "def parse():\n    return 1\n"),
                ("lib/app.py", "def parse():\n    return 1\n"),
            ],
            &[
                ("src/app.py", "parse", (1, 2)),
                ("lib/app.py", "parse", (1, 2)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
        assert_eq!(a.state(&u[1]), UnitTestState::Untested);
    }
    // ---- Fix round 1 (review of task 3) ----

    #[test]
    fn a_skipped_member_does_not_skip_its_whole_rust_test_module() {
        // C1: one `#[ignore]` member of a `mod tests` must not mark the module skipped; the state is
        // decided per member, and one effective member makes the unit Tested.
        let src = "pub fn parse() {}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn a() { super::parse(); assert!(true); }\n    #[test]\n    #[ignore]\n    fn b() { super::parse(); assert!(true); }\n}\n";
        let (a, u) = associated(&[("src/a.rs", src)], &[("src/a.rs", "parse", (1, 1))]);
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn a_skipped_method_does_not_skip_its_whole_python_test_class() {
        // C1, Python: one `@pytest.mark.skip` method of `class TestPay` and one effective method.
        let test = "import pytest\nfrom pay import pay\n\n\nclass TestPay:\n    @pytest.mark.skip\n    def test_a(self):\n        assert pay(1) == 1\n\n    def test_b(self):\n        assert pay(2) == 2\n";
        let (a, u) = associated(
            &[
                ("src/pay.py", "def pay(x):\n    return x\n"),
                ("tests/test_pay.py", test),
            ],
            &[
                ("src/pay.py", "pay", (1, 2)),
                ("tests/test_pay.py", "", (1, 11)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn a_disabled_method_does_not_disable_its_whole_java_test_class() {
        // C1, Java: one `@Disabled` `@Test` method and one effective one.
        let test = "class PayTest {\n    @Test\n    @Disabled\n    void a() { assertEquals(1, Pay.pay(1)); }\n\n    @Test\n    void b() { assertEquals(2, Pay.pay(2)); }\n}\n";
        let (a, u) = associated(
            &[
                (
                    "src/main/java/a/Pay.java",
                    "class Pay {\n    static int pay(int x) { return x; }\n}\n",
                ),
                ("src/test/java/a/PayTest.java", test),
            ],
            &[
                ("src/main/java/a/Pay.java", "pay", (2, 2)),
                ("src/test/java/a/PayTest.java", "", (1, 8)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn eleven_callers_that_are_methods_of_one_class_make_a_name_common() {
        // I1: D1 counts the narrowest unit around each occurrence, as `rag::callers_for` does; eleven
        // methods of one class are eleven callers, so `run` is common and the reference is cut.
        let methods: String = (0..11)
            .map(|i| format!("    def m{i}(self):\n        return run()\n\n"))
            .collect();
        let class = format!("class C:\n{methods}");
        let (a, u) = associated(
            &[
                ("src/r.py", "def run():\n    return 1\n"),
                ("src/c.py", &class),
                ("checks/test_x.py", "def test_x():\n    assert run() == 1\n"),
            ],
            &[
                ("src/r.py", "run", (1, 2)),
                ("src/c.py", "", (1, 34)),
                ("checks/test_x.py", "", (1, 2)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
    }

    #[test]
    fn a_test_unit_outside_every_hunk_is_not_changed() {
        // I3: `changed` is per test unit, as `anchor_of` defines it: in a range file whose hunk touches
        // only `p`, the associated `q` is an unchanged test.
        let test = "#[test]\nfn p() { a::parse(); assert!(true); }\n#[test]\nfn q() { a::parse(); assert!(true); }\n";
        let src = MapSource::new(
            &[("src/a.rs", "pub fn parse() {}\n"), ("tests/a.rs", test)],
            &[],
        );
        let reg = LanguageRegistry::new();
        let diff = "diff --git a/tests/a.rs b/tests/a.rs\n--- a/tests/a.rs\n+++ b/tests/a.rs\n@@ -1,2 +1,2 @@\n #[test]\n-fn p() {}\n+fn p() { a::parse(); assert!(true); }\n";
        let files = vec![
            ReviewFile {
                path: "src/a.rs".into(),
                diff: None,
            },
            ReviewFile {
                path: "tests/a.rs".into(),
                diff: Some(diff.into()),
            },
        ];
        let index = LexicalIndex::build_with_old(
            &[
                ("src/a.rs".into(), "pub fn parse() {}\n".into()),
                ("tests/a.rs".into(), test.into()),
            ],
            &[],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        let changed: Vec<(&str, bool)> = a
            .tests_of(&unit)
            .iter()
            .map(|t| (t.label.as_str(), t.changed))
            .collect();
        assert_eq!(changed, vec![("p", true), ("q", false)]);
    }

    #[test]
    fn a_call_written_in_a_comment_or_string_inside_a_test_is_not_a_call() {
        // I4 (c): the mentions sit inside the test body and are followed by `(`, so only the code-only
        // view tells them from a call.
        let (a, u) = associated(
            &[
                ("lib/pay.py", "def pay(x):\n    return x\n"),
                (
                    "checks/test_m2.py",
                    "def test_m():\n    # pay(1)\n    s = \"pay(1)\"\n    assert s\n",
                ),
            ],
            &[
                ("lib/pay.py", "pay", (1, 2)),
                ("checks/test_m2.py", "", (1, 4)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
    }

    #[test]
    fn a_candidate_present_only_on_the_old_side_is_no_test_of_a_new_unit() {
        // I4 (j): tests/a.rs is outside the range and exists only on the old side; for a new-side unit
        // the candidate is read with `read` alone, never with `read_old` as a fallback.
        let test = "#[test]\nfn p() { a::parse(); assert!(true); }\n";
        let src = MapSource::new(
            &[("src/a.rs", "pub fn parse() {}\n")],
            &[("tests/a.rs", test)],
        );
        let reg = LanguageRegistry::new();
        let files = vec![ReviewFile {
            path: "src/a.rs".into(),
            diff: None,
        }];
        let index = LexicalIndex::build_with_old(
            &[("src/a.rs".into(), "pub fn parse() {}\n".into())],
            &[],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        assert_eq!(a.state(&unit), UnitTestState::Untested);
        assert!(a.tests_of(&unit).is_empty());
    }

    #[test]
    fn a_renamed_and_edited_test_is_served_from_the_range_by_its_new_path() {
        // I4 (k): renamed and edited, tests/a.rs is a range file under its new path, so its test is a
        // changed one; read under the old path, the candidate route would find it unchanged.
        let test = "#[test]\nfn t() { parse(); assert!(true); }\n";
        let mut new: Vec<(String, String)> =
            vec![("src/a.rs".into(), "pub fn parse() {}\n".into())];
        for i in 0..11 {
            new.push((format!("src/c{i}.rs"), "fn f() { parse(); }\n".into()));
        }
        new.push(("tests/a.rs".into(), test.into()));
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let src = MapSource::new(&refs, &[("tests/old.rs", "#[test]\nfn t() {}\n")]);
        let reg = LanguageRegistry::new();
        let diff = "diff --git a/tests/old.rs b/tests/a.rs\nsimilarity index 60%\nrename from tests/old.rs\nrename to tests/a.rs\n--- a/tests/old.rs\n+++ b/tests/a.rs\n@@ -1,2 +1,2 @@\n #[test]\n-fn t() {}\n+fn t() { parse(); assert!(true); }\n";
        let files: Vec<ReviewFile> = refs
            .iter()
            .map(|(p, _)| ReviewFile {
                path: (*p).into(),
                diff: (*p == "tests/a.rs").then(|| diff.to_string()),
            })
            .collect();
        let index = LexicalIndex::build_with_old(&new, &[], &reg);
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        assert_eq!(a.state(&unit), UnitTestState::Tested);
        assert_eq!(a.tests_of(&unit).len(), 1);
        assert!(
            a.tests_of(&unit)[0].changed,
            "served from the range, not as a candidate"
        );
    }

    #[test]
    fn a_turbofish_call_is_a_call() {
        // M1: `parse::<u32>(` calls `parse`; without it the unit read as untested (a false REQ-T14 line).
        let (a, u) = associated(
            &[
                ("src/a.rs", "pub fn parse<T>() {}\n"),
                (
                    "checks/x.rs",
                    "#[test]\nfn t() { let _ = parse::<u32>(); assert!(true); }\n",
                ),
            ],
            &[("src/a.rs", "parse", (1, 1)), ("checks/x.rs", "", (1, 2))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn a_changed_test_unit_is_never_associated_with_itself() {
        // M5: a test unit given as a changed unit would call itself through its own declaration.
        let (a, u) = associated(
            &[("tests/a.rs", "#[test]\nfn p() { assert!(true); }\n")],
            &[("tests/a.rs", "p", (1, 2))],
        );
        assert!(
            a.tests_of(&u[0]).iter().all(|t| t.label != "p"),
            "{:?}",
            a.tests_of(&u[0])
        );
    }

    #[test]
    fn the_old_side_read_to_name_a_unit_is_released() {
        // M7: the old side `associate` reads to name an old-side unit is released like any other read
        // it does not keep.
        let src = Releases(
            MapSource::new(&[], &[("src/a.rs", "pub fn gone() {}\n")]),
            std::sync::Mutex::new(Vec::new()),
        );
        let reg = LanguageRegistry::new();
        let files = vec![ReviewFile {
            path: "src/a.rs".into(),
            diff: Some(String::new()),
        }];
        let index = LexicalIndex::build_with_old(
            &[],
            &[("src/a.rs".into(), "pub fn gone() {}\n".into())],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: true,
        };
        let _ = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        let released = src.1.lock().expect("lock").clone();
        assert!(
            released.contains(&(Face::Old, "src/a.rs".to_string())),
            "{released:?}"
        );
    }
    #[test]
    fn a_turbofish_scan_stops_at_its_bound_or_at_a_character_type_arguments_never_hold() {
        // Security: the turbofish after an occurrence is scanned a bounded distance, so each
        // occurrence costs O(1) whatever the untrusted text holds after it.
        assert!(
            calls("let x = parse::<Vec<u32>>(x);", "parse"),
            "a nested turbofish is still a call"
        );
        let long = format!("parse::<{}>(x)", "A".repeat(4096));
        assert!(!calls(&long, "parse"), "past the bound: no call");
        // Loop2 iter11 L4: the contract changes here. A line break no longer ends the scan, since rustfmt breaks a
        // long turbofish over lines; the byte bound alone keeps each occurrence O(1), across lines too.
        assert!(
            calls("parse::<\n    u32,\n>(x)", "parse"),
            "rustfmt breaks a long turbofish over lines"
        );
        assert!(
            !calls(&format!("parse::<{}>(x)", "A\n".repeat(2048)), "parse"),
            "the byte bound still holds across lines"
        );
        assert!(!calls("parse::<u32; x>(x)", "parse"), "a `;` ends the scan");
        assert!(
            !calls("parse::<u32 { x }>(x)", "parse"),
            "a brace ends the scan"
        );
    }

    #[test]
    fn a_turbofish_split_over_lines_is_a_call() {
        // Loop2 iter11 L4: rustfmt breaks a long turbofish over lines; read as no call, the unit got a false REQ-T14
        // line. The test unit's whole range is read for calls, not one line.
        let (a, u) = associated(
            &[
                ("src/a.rs", "pub fn parse<T>() {}\n"),
                (
                    "checks/x.rs",
                    "#[test]\nfn t() {\n    let _ = parse::<\n        u32,\n    >();\n    assert!(true);\n}\n",
                ),
            ],
            &[("src/a.rs", "parse", (1, 1)), ("checks/x.rs", "", (1, 7))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn a_turbofish_holding_an_array_or_a_const_block_is_a_call() {
        // [Loop2 L10] A `;` inside `[u8; 4]` or the braces of a const generic argument are no statement end or
        // block: stopping there read the call as none and left the unit untested, a false REQ-T14 line.
        assert!(
            calls("let x = parse::<[u8; 4]>(x);", "parse"),
            "an array type"
        );
        assert!(calls("let x = f::<{ 3 }>();", "f"), "a const block");
        assert!(
            calls("let x = f::<Vec<[u8; 4]>, { N + 1 }>();", "f"),
            "nested generics, an array and a const block"
        );
        assert!(calls("let x = f::<[[u8; 2]; 3]>();", "f"), "nested arrays");
        // Malformed or unterminated: still no call, still bounded.
        assert!(!calls("parse::<[u8; 4>(x)", "parse"), "an unclosed `[`");
        assert!(!calls("parse::<u32]>(x)", "parse"), "a stray `]`");
        assert!(!calls("parse::<{ 3 >(x)", "parse"), "an unclosed `{{`");
        let long = format!("parse::<[{}]>(x)", "u8; ".repeat(1024));
        assert!(!calls(&long, "parse"), "past the bound inside brackets");
    }

    #[test]
    fn a_turbofish_closing_a_bracket_with_the_wrong_kind_is_not_a_call() {
        // [Loop2 review M4] The depth counter did not match kinds, so `[u8; 4}` closed and read as a call.
        assert!(!calls("parse::<[u8; 4}>(x)", "parse"), "`[` closed by `}}`");
        assert!(!calls("f::<{ 3 ]>()", "f"), "`{{` closed by `]`");
        assert!(!calls("f::<[[u8; 2}; 3]>()", "f"), "a nested mismatch");
        assert!(calls("f::<[{ 2 }; 3]>()", "f"), "matched kinds nest");
    }

    #[test]
    fn thousands_of_unclosed_turbofish_finish_and_do_not_associate() {
        // Security: an adversarial test body with thousands of `parse::<` never closed. Unbounded, each
        // occurrence scanned to the end of the unit (quadratic); bounded by bytes (Loop2 iter11 L4), each
        // stops after the byte limit, across lines too.
        let body: String = "    let _ = parse::<\n".repeat(5_000);
        let test = format!("#[test]\nfn t() {{\n{body}    assert!(true);\n}}\n");
        let (a, u) = associated(
            &[
                ("src/a.rs", "pub fn parse<T>() {}\n"),
                ("checks/x.rs", &test),
            ],
            &[
                ("src/a.rs", "parse", (1, 1)),
                ("checks/x.rs", "", (1, 5_004)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
    }
    // ---- Fix round 2 (re-review of task 3) ----

    #[test]
    fn one_test_calling_thousands_of_changed_units_associates_each_of_them() {
        // I-N1: the identifiers a test unit calls are computed once per review, so a single test that
        // calls thousands of changed units costs one pass over its text. This test guards the functional
        // result at that scale (every unit associates); the cost itself is guarded by the `PAIR_VISITS` tests
        // above, not here.
        const UNITS: usize = 5_000;
        let code: String = (0..UNITS)
            .map(|i| format!("pub fn f{i}() {{}}\n"))
            .collect();
        let calls: String = (0..UNITS).map(|i| format!("    f{i}();\n")).collect();
        let test = format!("#[test]\nfn t() {{\n{calls}    assert!(true);\n}}\n");
        let mut changed: Vec<(String, String, (u32, u32))> = (0..UNITS)
            .map(|i| {
                let line = u32::try_from(i + 1).expect("small");
                ("src/a.rs".to_string(), format!("f{i}"), (line, line))
            })
            .collect();
        changed.push(("checks/x.rs".into(), String::new(), (1, 5_004)));
        let refs: Vec<(&str, &str, (u32, u32))> = changed
            .iter()
            .map(|(p, l, r)| (p.as_str(), l.as_str(), *r))
            .collect();
        let (a, u) = associated(&[("src/a.rs", &code), ("checks/x.rs", &test)], &refs);
        assert_eq!(u.len(), UNITS);
        assert!(u.iter().all(|unit| a.state(unit) == UnitTestState::Tested));
        assert!(u.iter().all(|unit| a.tests_of(unit).len() == 1));
    }

    #[test]
    fn a_test_container_whose_members_are_all_skipped_is_all_skipped() {
        // m1: with tests decided per member (C1), every member's own mark must still reach the state.
        let rust = "pub fn parse() {}\n#[cfg(test)]\nmod tests {\n    #[test]\n    #[ignore]\n    fn a() { super::parse(); assert!(true); }\n    #[test]\n    #[ignore]\n    fn b() { super::parse(); assert!(true); }\n}\n";
        let (a, u) = associated(&[("src/a.rs", rust)], &[("src/a.rs", "parse", (1, 1))]);
        assert_eq!(a.state(&u[0]), UnitTestState::AllSkipped, "rust");
        let python = "import pytest\nfrom pay import pay\n\n\nclass TestPay:\n    @pytest.mark.skip\n    def test_a(self):\n        assert pay(1) == 1\n\n    @pytest.mark.skip\n    def test_b(self):\n        assert pay(2) == 2\n";
        let (a, u) = associated(
            &[
                ("src/pay.py", "def pay(x):\n    return x\n"),
                ("tests/test_pay.py", python),
            ],
            &[
                ("src/pay.py", "pay", (1, 2)),
                ("tests/test_pay.py", "", (1, 12)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::AllSkipped, "python");
        let java = "class PayTest {\n    @Test\n    @Disabled\n    void a() { assertEquals(1, Pay.pay(1)); }\n\n    @Test\n    @Disabled\n    void b() { assertEquals(2, Pay.pay(2)); }\n}\n";
        let (a, u) = associated(
            &[
                (
                    "src/main/java/a/Pay.java",
                    "class Pay {\n    static int pay(int x) { return x; }\n}\n",
                ),
                ("src/test/java/a/PayTest.java", java),
            ],
            &[
                ("src/main/java/a/Pay.java", "pay", (2, 2)),
                ("src/test/java/a/PayTest.java", "", (1, 9)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::AllSkipped, "java");
    }

    #[test]
    fn a_one_line_test_lends_no_mark_to_the_next_test() {
        // [Loop2 iter13 L1] A mark line holding a one-line definition opened a run that the next test's attribute
        // continued, so the next test read the first one's `#[ignore]` (a false "all skipped" line) or its assertion
        // (a false Tested state).
        let code = "pub fn pay() {}\npub fn other() {}\n";
        let state = |test: &str| {
            let last = u32::try_from(test.lines().count()).expect("small");
            let (a, u) = associated(
                &[("src/a.rs", code), ("checks/x.rs", test)],
                &[("src/a.rs", "pay", (1, 1)), ("checks/x.rs", "", (1, last))],
            );
            a.state(&u[0])
        };
        let skipped = "#[ignore] #[test] fn a() { other(); assert!(true); }\n#[test]\nfn b() { pay(); assert!(true); }\n";
        assert_eq!(
            state(skipped),
            UnitTestState::Tested,
            "rust: b carries no #[ignore]"
        );
        let asserting = "#[test] fn a() { other(); assert!(true); }\n#[test]\nfn b() { pay(); }\n";
        assert_eq!(
            state(asserting),
            UnitTestState::NoAssertion,
            "rust: b borrows no assertion"
        );
        // A mark run with braces inside its brackets still reaches its test.
        let bracketed = "#[test_case(|x| { x })]\n#[ignore]\nfn b() { pay(); assert!(true); }\n";
        assert_eq!(
            state(bracketed),
            UnitTestState::AllSkipped,
            "rust: braces inside brackets"
        );
        let pay = "class Pay {\n    static int pay(int x) { return x; }\n    static int other(int x) { return x; }\n}\n";
        let java = |test: &str| {
            let last = u32::try_from(test.lines().count()).expect("small");
            let (a, u) = associated(
                &[
                    ("src/main/java/a/Pay.java", pay),
                    ("src/test/java/a/PayTest.java", test),
                ],
                &[
                    ("src/main/java/a/Pay.java", "pay", (2, 2)),
                    ("src/test/java/a/PayTest.java", "", (1, last)),
                ],
            );
            a.state(&u[0])
        };
        let skipped = "class PayTest {\n    @Disabled @Test void a() { assertEquals(1, Pay.other(1)); }\n    @Test\n    void b() { assertEquals(1, Pay.pay(1)); }\n}\n";
        assert_eq!(
            java(skipped),
            UnitTestState::Tested,
            "java: b carries no @Disabled"
        );
        let asserting = "class PayTest {\n    @Test void a() { assertEquals(1, Pay.other(1)); }\n    @Test\n    void b() { Pay.pay(1); }\n}\n";
        assert_eq!(
            java(asserting),
            UnitTestState::NoAssertion,
            "java: b borrows no assertion"
        );
        // An annotation argument with braces inside its parentheses keeps the run.
        let braced = "class PayTest {\n    @ParameterizedTest\n    @ValueSource(ints = {1})\n    @Disabled\n    void b(int x) { assertEquals(1, Pay.pay(x)); }\n}\n";
        assert_eq!(
            java(braced),
            UnitTestState::AllSkipped,
            "java: braces inside parentheses"
        );
    }

    #[test]
    fn a_changed_range_test_of_a_deleted_code_file_associates_and_anchors() {
        // [T4 review I2] T-S31 (a): src/a.rs is deleted in the range and tests/a.rs, a range file, changes.
        // The test pairs with the deleted file's old-side unit by base name: the unit is Tested (never a
        // false "no test") and the changed test is anchored to it, so the planner can group them.
        let test = "#[test]\nfn g() { a::gone(); assert!(true); }\n";
        // [Loop2 iter13 D3] The old side of tests/a.rs holds its pre-edit text, as the diff says, so a
        // read of the wrong side finds no call and leaves the unit Untested.
        let old_test = "#[test]\nx\n";
        let src = MapSource::new(
            &[("tests/a.rs", test)],
            &[("src/a.rs", "pub fn gone() {}\n"), ("tests/a.rs", old_test)],
        );
        let reg = LanguageRegistry::new();
        let files = vec![
            ReviewFile {
                path: "src/a.rs".into(),
                diff: Some("@@ -1,1 +0,0 @@\n-pub fn gone() {}\n".into()),
            },
            ReviewFile {
                path: "tests/a.rs".into(),
                diff: Some(
                    "@@ -1,2 +1,2 @@\n #[test]\n-x\n+fn g() { a::gone(); assert!(true); }\n".into(),
                ),
            },
        ];
        let index = LexicalIndex::build_with_old(
            &[("tests/a.rs".into(), test.into())],
            &[
                ("src/a.rs".into(), "pub fn gone() {}\n".into()),
                ("tests/a.rs".into(), old_test.into()),
            ],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: true,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        assert_eq!(a.state(&unit), UnitTestState::Tested);
        assert_eq!(a.anchor_of("tests/a.rs", (1, 2)), Some(&unit));
    }

    /// The association of one deleted `src/a.rs` (`pub fn gone() {}`) with `extra` range files.
    fn deleted_gone(
        new: &[(&str, &str)],
        old: &[(&str, &str)],
        extra: Vec<ReviewFile>,
    ) -> UnitTestState {
        let gone = "pub fn gone() {}\n";
        let mut old_side: Vec<(&str, &str)> = vec![("src/a.rs", gone)];
        old_side.extend_from_slice(old);
        let src = MapSource::new(new, &old_side);
        let reg = LanguageRegistry::new();
        let mut files = vec![ReviewFile {
            path: "src/a.rs".into(),
            diff: Some("@@ -1,1 +0,0 @@\n-pub fn gone() {}\n".into()),
        }];
        files.extend(extra);
        let new_texts: Vec<(String, String)> = new
            .iter()
            .map(|(p, t)| ((*p).into(), (*t).into()))
            .collect();
        let old_texts: Vec<(String, String)> = old_side
            .iter()
            .map(|(p, t)| ((*p).into(), (*t).into()))
            .collect();
        let index = LexicalIndex::build_with_old(&new_texts, &old_texts, &reg);
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: true,
        };
        TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        )
        .state(&unit)
    }

    #[test]
    fn a_deleted_unit_named_only_by_reference_is_undetermined() {
        // [T4 re-review I3 (a)] The reference route does not search old-side units, so a test that
        // only names the deleted function leaves the search incomplete: never a false "no test".
        let test = "#[test]\nfn m() { gone(); assert!(true); }\n";
        let state = deleted_gone(
            &[("checks/mention.rs", test)],
            &[],
            vec![ReviewFile {
                path: "checks/mention.rs".into(),
                diff: Some(
                    "@@ -0,0 +1,2 @@\n+#[test]\n+fn m() { gone(); assert!(true); }\n".into(),
                ),
            }],
        );
        assert_eq!(state, UnitTestState::Undetermined);
    }

    #[test]
    fn a_deleted_unit_whose_test_is_deleted_too_is_undetermined() {
        // [T4 re-review I3 (b)] Code and test deleted together: the range test has no new side and its
        // path is a range file, so it is never read as a candidate. The search is incomplete.
        let test = "#[test]\nfn g() { a::gone(); assert!(true); }\n";
        let state = deleted_gone(
            &[],
            &[("tests/a.rs", test)],
            vec![ReviewFile {
                path: "tests/a.rs".into(),
                diff: Some(
                    "@@ -1,2 +0,0 @@\n-#[test]\n-fn g() { a::gone(); assert!(true); }\n".into(),
                ),
            }],
        );
        assert_eq!(state, UnitTestState::Undetermined);
    }

    #[test]
    fn a_modified_unit_with_no_test_anywhere_is_still_untested() {
        // [T4 re-review I3] The deleted-unit rule is scoped to the old side: a new-side unit whose
        // search completed with nothing found stays Untested.
        let src = MapSource::new(&[("src/a.rs", "pub fn kept() {}\n")], &[]);
        let reg = LanguageRegistry::new();
        let files = vec![ReviewFile {
            path: "src/a.rs".into(),
            diff: Some("@@ -1,1 +1,1 @@\n-pub fn old() {}\n+pub fn kept() {}\n".into()),
        }];
        let index = LexicalIndex::build_with_old(
            &[("src/a.rs".into(), "pub fn kept() {}\n".into())],
            &[],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        assert_eq!(a.state(&unit), UnitTestState::Untested);
    }

    /// `src/a.py` with `parse` changed, one changed test file (`tests/unit/test_a.py`, anchored to
    /// `parse`) and one unchanged file at a candidate path (`tests/test_a.py`) holding `unchanged`
    /// test functions that call `parse`.
    fn parse_with_tests(unchanged: usize) -> (TestAssociation, Vec<UnitKey>) {
        let body: String = (0..unchanged)
            .map(|i| format!("def test_u{i}():\n    assert parse() == 1\n\n"))
            .collect();
        let unchanged_file = format!("from a import parse\n\n{body}");
        associated(
            &[
                ("src/a.py", "def parse():\n    return 1\n"),
                (
                    "tests/unit/test_a.py",
                    "from a import parse\n\ndef test_c():\n    assert parse() == 1\n",
                ),
                ("tests/test_a.py", unchanged_file.as_str()),
            ],
            &[
                ("src/a.py", "parse", (1, 2)),
                ("tests/unit/test_a.py", "", (1, 4)),
            ],
        )
    }

    #[test]
    fn reserved_tests_leave_out_a_changed_test_anchored_to_the_unit() {
        // REQ-T10e: an anchored changed test travels as code with its unit, so it is no companion.
        let (a, u) = parse_with_tests(1);
        assert!(
            a.tests_of(&u[0]).iter().any(|t| t.changed),
            "fixture: the changed test is associated"
        );
        let reserved = a.reserved_tests(&u[0]);
        assert_eq!(reserved.len(), 1);
        assert!(!reserved[0].changed);
    }

    #[test]
    fn reserved_tests_stop_at_the_per_unit_window() {
        // [PM-C9]: the window is the first MAX_TESTS_PER_UNIT of `tests_of`, the changed test included.
        let (a, u) = parse_with_tests(5);
        let reserved: Vec<&str> = a
            .reserved_tests(&u[0])
            .iter()
            .map(|t| t.label.as_str())
            .collect();
        assert_eq!(reserved.len(), MAX_TESTS_PER_UNIT - 1, "{reserved:?}");
    }

    #[test]
    fn the_window_splits_mandatory_optional_and_left_out() {
        let (a, u) = parse_with_tests(5);
        let keys: BTreeSet<&str> = a
            .reserved_tests(&u[0])
            .iter()
            .map(|t| t.companion_key.as_str())
            .collect();
        let sel = a.select_for_batch(&u[..1], &keys, &|_| false);
        assert_eq!(sel.mandatory.len(), keys.len());
        assert_eq!(
            sel.optional.len(),
            1,
            "the anchored changed test is optional"
        );
        assert!(sel.optional.iter().all(|t| t.changed));
        assert_eq!(sel.left_out.len(), 5 + 1 - MAX_TESTS_PER_UNIT);
        let none = a.select_for_batch(&u[..1], &BTreeSet::new(), &|_| false);
        assert!(none.mandatory.is_empty());
        assert_eq!(none.optional.len(), MAX_TESTS_PER_UNIT);
    }

    #[test]
    fn a_test_reviewed_here_is_neither_sent_nor_left_out() {
        // [CP2-6-C10]: reviewed as code in this batch, inside the window or past it.
        let (a, u) = parse_with_tests(5);
        let sel = a.select_for_batch(&u[..1], &BTreeSet::new(), &|_| true);
        assert!(sel.mandatory.is_empty() && sel.optional.is_empty() && sel.left_out.is_empty());
    }

    #[test]
    fn a_unit_unknown_to_the_association_selects_nothing() {
        let (a, _) = parse_with_tests(2);
        let other = UnitKey {
            file: "src/zz.py".into(),
            lines: (1, 2),
            old_side: false,
        };
        assert!(a.reserved_tests(&other).is_empty());
        let units = [other];
        let sel = a.select_for_batch(&units, &BTreeSet::new(), &|_| false);
        assert!(sel.mandatory.is_empty() && sel.optional.is_empty() && sel.left_out.is_empty());
    }

    #[test]
    fn the_batch_total_cuts_in_unit_order_and_a_shared_test_counts_once() {
        // REQ-T10, T10b: five units with three tests each are fifteen candidates; twelve survive,
        // and the last unit loses its three. One test calls f0 and f1: it is counted once.
        let mut code: Vec<(String, String)> = Vec::new();
        let mut tests = String::new();
        for i in 0..5 {
            code.push((
                format!("src/f{i}.py"),
                format!("def f{i}():\n    return 1\n"),
            ));
            tests.push_str(&format!("from f{i} import f{i}\n"));
        }
        for i in 0..5 {
            for j in 0..3 {
                tests.push_str(&format!("\ndef test_f{i}_{j}():\n    assert f{i}() == 2\n"));
            }
        }
        tests.push_str("\ndef test_shared():\n    assert f0() == f1()\n");
        let mut rows: Vec<(&str, &str)> =
            code.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        rows.push(("checks/test_all.py", tests.as_str()));
        let changed: Vec<(&str, &str, (u32, u32))> = code
            .iter()
            .enumerate()
            .map(|(i, (p, _))| (p.as_str(), ["f0", "f1", "f2", "f3", "f4"][i], (1, 2)))
            .chain(std::iter::once((
                "checks/test_all.py",
                "",
                (1, u32::try_from(tests.lines().count()).expect("fits")),
            )))
            .collect();
        let (a, u) = associated(&rows, &changed);
        let units = &u[..5];
        let keys: BTreeSet<&str> = units
            .iter()
            .flat_map(|k| a.tests_of(k))
            .map(|t| t.companion_key.as_str())
            .collect();
        let sel = a.select_for_batch(units, &keys, &|_| false);
        assert_eq!(sel.mandatory.len(), MAX_TESTS_TOTAL);
        let out: Vec<&str> = sel.left_out.iter().map(|(_, t)| t.label.as_str()).collect();
        assert_eq!(out.iter().filter(|n| n.starts_with("test_f4_")).count(), 3);
        assert_eq!(
            out.iter().filter(|n| **n == "test_shared").count(),
            1,
            "the shared test is declared once: {out:?}"
        );
        let names: BTreeSet<&str> = sel.mandatory.iter().map(|t| t.label.as_str()).collect();
        assert_eq!(names.len(), MAX_TESTS_TOTAL, "no test twice");
        assert!(!names.iter().any(|n| n.starts_with("test_f4_")));
    }

    #[test]
    fn a_unit_is_placed_on_its_first_item_only() {
        // [T5 review C1, CP2-3-C8] The units of an item: those whose recorded item start the item has.
        let (mut a, units) = associated(
            &[(
                "src/a.py",
                "class Svc:\n    def a(self):\n        return 1\n",
            )],
            &[("src/a.py", "Svc", (1, 3))],
        );
        a.set_item_starts(vec![Some(2)]);
        let hunk = |first: u32| BatchItem::Hunk {
            file: "src/a.py".into(),
            text: String::new(),
            first_line: first,
            last_line: first,
            old_first_line: first,
            old_last_line: first,
        };
        assert_eq!(a.units_placed_on(&hunk(2)), vec![&units[0]]);
        assert!(a.units_placed_on(&hunk(3)).is_empty(), "not its first item");
        a.set_item_starts(vec![None]);
        assert!(
            a.units_placed_on(&hunk(2)).is_empty(),
            "a unit with no item"
        );
    }

    // ---- Task 5, fix round 2: a Rust `impl` unit is named by its type and its methods ----

    /// A Rust file: `struct Svc` elsewhere, then `impl Svc` with one method per name (lines 1 to 2 + 3·n), then
    /// `tail` (a test module, possibly empty).
    fn rust_impl(methods: &[&str], tail: &str) -> String {
        let body: String = methods
            .iter()
            .map(|m| format!("    pub fn {m}(&self) -> u32 {{\n        1\n    }}\n"))
            .collect();
        format!("impl Svc {{\n{body}}}\n{tail}")
    }

    #[test]
    fn an_impl_is_associated_through_its_second_method_name() {
        // [T5 fix2, Concern 1] An `impl` has no definition name of its own; it is named by its type and its methods,
        // so a test that calls only the second method associates with the impl unit.
        let code = rust_impl(&["parse", "render"], "");
        // [U27] The test file names the type (`-> Svc`): a method name alone associates no container any more.
        let test = "fn svc() -> Svc {\n    Svc\n}\n\n#[test]\nfn renders() {\n    assert_eq!(svc().render(), 1);\n}\n";
        let (a, u) = associated(
            &[("src/svc.rs", &code), ("checks/x.rs", test)],
            &[("src/svc.rs", "Svc", (1, 8)), ("checks/x.rs", "", (1, 8))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.tests_of(&u[0]).len(), 1);
    }

    #[test]
    fn an_impl_is_associated_with_its_own_test_module_calling_a_method() {
        // [T5 fix2, Concern 1] REQ-T03: the file's `mod tests` calls `.parse()` (not the type): it associates.
        let tail = "\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn parses() {\n        let s = Svc;\n        assert_eq!(s.parse(), 1);\n    }\n}\n";
        let code = rust_impl(&["parse"], tail);
        let (a, u) = associated(&[("src/svc.rs", &code)], &[("src/svc.rs", "Svc", (1, 5))]);
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn an_impl_is_associated_with_a_test_module_that_names_nothing_of_the_file() {
        // [T5 fix2, Concern 1] REQ-T03 second clause (T-S33): a test unit of the file that calls none of its named
        // units associates with all of them, the impl included.
        let tail = "\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() {\n        assert!(true);\n    }\n}\n";
        let code = rust_impl(&["parse"], tail);
        let (a, u) = associated(&[("src/svc.rs", &code)], &[("src/svc.rs", "Svc", (1, 5))]);
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn an_impl_whose_method_name_is_common_is_undetermined_not_untested() {
        // [T5 fix2, Concern 1] D1 / REQ-T14c: eleven production units call `run`, so the name is cut as common and
        // the search for the impl is incomplete: never a false "no test".
        let mut new: Vec<(String, String)> = vec![("src/svc.rs".into(), rust_impl(&["run"], ""))];
        for i in 0..11 {
            new.push((
                format!("src/c{i}.rs"),
                "fn f(s: &Svc) { s.run(); }\n".into(),
            ));
        }
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![("src/svc.rs", "Svc", (1, 5))];
        for (p, _) in &refs[1..] {
            changed.push((*p, "", (1, 1)));
        }
        let (a, u) = associated(&refs, &changed);
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
        assert!(a.tests_of(&u[0]).is_empty());
    }

    #[test]
    fn an_impl_with_one_common_name_still_associates_through_another() {
        // [T5 fix2, Minor 2] D1 / REQ-T04 cut one name at a time: eleven production units call `run`, but none
        // names `Svc`, so only `run` is cut. A test that calls `Svc(` associates through the type name, and the
        // impl is Tested. With every name cut (the test above) it is Undetermined; the two tests together tell
        // "one name cut" from "all names cut".
        let mut new: Vec<(String, String)> = vec![
            ("src/svc.rs".into(), rust_impl(&["run"], "")),
            (
                "checks/x.rs".into(),
                "#[test]\nfn runs() {\n    assert_eq!(Svc(1).run(), 1);\n}\n".into(),
            ),
        ];
        for i in 0..11 {
            new.push((
                format!("src/c{i}.rs"),
                "fn f(s: &Other) { s.run(); }\n".into(),
            ));
        }
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> =
            vec![("src/svc.rs", "Svc", (1, 5)), ("checks/x.rs", "", (1, 4))];
        for (p, _) in &refs[2..] {
            changed.push((*p, "", (1, 1)));
        }
        let (a, u) = associated(&refs, &changed);
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.tests_of(&u[0]).len(), 1);
        assert_eq!(a.tests_of(&u[0])[0].label, "runs");
    }

    // ---- Criterion 4 fix (U25): a class unit is named by its own name and its methods, like an impl ----

    #[test]
    fn a_python_class_is_associated_through_a_method_call_on_an_instance() {
        // [C4 U25] AI-Tarot: `adapter.decide(...)` did not associate `MagiDecideAdapter`, so its batch carried a
        // false REQ-T14 line. The instance comes from a helper, so the test unit never names the class.
        let test = "from pkg.adapter import Adapter\n\ndef make():\n    return Adapter()\n\ndef test_x():\n    a = make()\n    assert a.decide() == 1\n";
        let (a, u) = associated(
            &[
                (
                    "src/pkg/adapter.py",
                    "class Adapter:\n    def decide(self):\n        return 1\n",
                ),
                ("tests/unit/test_other_name.py", test),
            ],
            &[
                ("src/pkg/adapter.py", "Adapter", (1, 3)),
                ("tests/unit/test_other_name.py", "", (1, 8)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.tests_of(&u[0]).len(), 1);
        assert_eq!(a.tests_of(&u[0])[0].label, "test_x");
    }

    #[test]
    fn a_java_class_is_associated_through_a_method_call_by_reference() {
        // [C4 U25] REQ-T16 (c) counts `.method(`: a Java class answers to its methods' names. [U27] The test file
        // names the class (`Pay make()`), the second signal a method name now needs.
        let (a, u) = associated(
            &[
                (
                    "src/main/java/a/Pay.java",
                    "class Pay {\n    int pay(int x) {\n        return x + 1;\n    }\n}\n",
                ),
                (
                    "src/test/java/a/OtherTest.java",
                    "class OtherTest {\n    Pay make() { return null; }\n    @Test\n    void pays() {\n        assertEquals(2, make().pay(1));\n    }\n}\n",
                ),
            ],
            &[
                ("src/main/java/a/Pay.java", "Pay", (1, 5)),
                ("src/test/java/a/OtherTest.java", "", (1, 7)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn a_javascript_class_is_associated_through_a_method_call_by_reference() {
        // [C4 U25] The same for a JS class, whose methods carry no keyword. [U27] The test file names the class
        // (`new Pay()`), the second signal a method name now needs.
        let (a, u) = associated(
            &[
                (
                    "lib/pay.js",
                    "class Pay {\n  pay(x) {\n    return x + 1;\n  }\n}\n",
                ),
                (
                    "checks/other.test.js",
                    "const make = () => new Pay();\n\nit('p', () => {\n  expect(make().pay(1)).toBe(2);\n});\n",
                ),
            ],
            &[
                ("lib/pay.js", "Pay", (1, 5)),
                ("checks/other.test.js", "", (1, 5)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn a_class_whose_only_method_name_is_common_is_undetermined_not_untested() {
        // [C4 U25] D1 / REQ-T14c: eleven production units call `.run()`, so the method name is cut as common and the
        // search for the class is incomplete: never a false "no test".
        let mut new: Vec<(String, String)> = vec![(
            "src/svc.py".into(),
            "class Svc:\n    def run(self):\n        return 1\n".into(),
        )];
        for i in 0..11 {
            new.push((
                format!("src/c{i}.py"),
                "def f(s):\n    return s.run()\n".into(),
            ));
        }
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![("src/svc.py", "Svc", (1, 3))];
        for (p, _) in &refs[1..] {
            changed.push((*p, "", (1, 2)));
        }
        let (a, u) = associated(&refs, &changed);
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
        assert!(a.tests_of(&u[0]).is_empty());
    }

    // ---- U27: a container's method name associates only when the test file names the container ----

    /// A Python class `Store` with one method `get`, changed (U27 fixtures).
    const U27_STORE: &str = "class Store:\n    def get(self, k):\n        return k\n";

    #[test]
    fn a_generic_method_call_in_an_unrelated_test_file_does_not_associate_a_class() {
        // [U27] `cache.get(1)` in a test file that never names `Store` rested only on the method name: a generic
        // name (`.get(`) associated an unrelated class.
        let test = "def test_cache():\n    cache = make_cache()\n    assert cache.get(1) == 1\n";
        let (a, u) = associated(
            &[
                ("src/pkg/store.py", U27_STORE),
                ("tests/test_other.py", test),
            ],
            &[
                ("src/pkg/store.py", "Store", (1, 3)),
                ("tests/test_other.py", "", (1, 3)),
            ],
        );
        assert!(a.tests_of(&u[0]).is_empty());
        // Loop2 iter11 H5: the exact state; the search completed and found nothing.
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
    }

    #[test]
    fn a_method_call_associates_a_class_the_test_file_imports() {
        // [U27] The AI-Tarot shape keeps working: the file imports `Store` and builds it in a helper, so the test
        // unit only calls `.get(`. Passes before U27 by design: it guards against over-applying the rule.
        let test = "from pkg.store import Store\n\ndef make():\n    return Store()\n\ndef test_get():\n    s = make()\n    assert s.get(1) == 1\n";
        let (a, u) = associated(
            &[
                ("src/pkg/store.py", U27_STORE),
                ("tests/test_store.py", test),
            ],
            &[
                ("src/pkg/store.py", "Store", (1, 3)),
                ("tests/test_store.py", "", (1, 8)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.tests_of(&u[0]).len(), 1);
        assert_eq!(a.tests_of(&u[0])[0].label, "test_get");
    }

    #[test]
    fn a_class_name_only_in_a_comment_or_a_string_is_no_second_signal() {
        // [U27] The type name must appear on a code line: a comment or a string does not count (REQ-T16 c).
        let test = "# Store\ndef test_cache():\n    cache = make_cache(\"Store\")\n    assert cache.get(1) == 1\n";
        let (a, u) = associated(
            &[
                ("src/pkg/store.py", U27_STORE),
                ("tests/test_other.py", test),
            ],
            &[
                ("src/pkg/store.py", "Store", (1, 3)),
                ("tests/test_other.py", "", (1, 4)),
            ],
        );
        assert!(a.tests_of(&u[0]).is_empty());
        // Loop2 iter11 H5: the exact state; the search completed and found nothing.
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
    }

    #[test]
    fn a_rust_impl_is_associated_through_a_method_only_when_the_test_file_names_its_type() {
        // [U27] `.parse()` alone does not associate `impl Svc`; with `Svc::new()` in the same test file it does.
        let code = rust_impl(&["parse"], "");
        let without = "#[test]\nfn parses() {\n    assert_eq!(make().parse(), 1);\n}\n";
        let (a, u) = associated(
            &[("src/svc.rs", &code), ("checks/x.rs", without)],
            &[("src/svc.rs", "Svc", (1, 5)), ("checks/x.rs", "", (1, 4))],
        );
        assert!(a.tests_of(&u[0]).is_empty());
        // Loop2 iter11 H5: the exact state; the search completed and found nothing.
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
        let with = "fn make() -> Svc {\n    Svc::new()\n}\n\n\
                    #[test]\nfn parses() {\n    assert_eq!(make().parse(), 1);\n}\n";
        let (a, u) = associated(
            &[("src/svc.rs", &code), ("checks/x.rs", with)],
            &[("src/svc.rs", "Svc", (1, 5)), ("checks/x.rs", "", (1, 8))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.tests_of(&u[0]).len(), 1);
        assert_eq!(a.tests_of(&u[0])[0].label, "parses");
    }

    /// A Rust trait impl `impl Parse for Json` with one method `parse_doc`, at lines 3-7 (U27 fix round 1).
    const U27_TRAIT_IMPL: &str =
        "pub struct Json;\n\nimpl Parse for Json {\n    pub fn parse_doc(&self, s: &str) -> u32 {\n        1\n    }\n}\n";

    /// Associates `test` (at `path`, 6 lines) with the trait impl of [`U27_TRAIT_IMPL`] and returns the labels of
    /// the impl's tests.
    fn trait_impl_tests(path: &str, test: &str) -> Vec<String> {
        let (a, u) = associated(
            &[("src/parser.rs", U27_TRAIT_IMPL), (path, test)],
            &[("src/parser.rs", "Parse", (3, 7)), (path, "", (1, 6))],
        );
        a.tests_of(&u[0]).iter().map(|t| t.label.clone()).collect()
    }

    #[test]
    fn a_trait_impl_is_associated_through_a_method_when_the_test_file_names_the_implementing_type()
    {
        // [U27 fix round 1, I1] `impl Parse for Json` is named after the trait, but a test file that names only the
        // type (a glob import brings the trait in) is the second signal too: `Json.parse_doc(` associates.
        let test = "use mycrate::prelude::*;\n\n#[test]\nfn parses() {\n    assert_eq!(Json.parse_doc(\"x\"), 1);\n}\n";
        assert_eq!(
            trait_impl_tests("tests/parser.rs", test),
            vec!["parses".to_string()]
        );
        let test = "use crate::x::Json;\n\n#[test]\nfn parses() {\n    assert_eq!(make().parse_doc(\"x\"), 1);\n}\n";
        assert_eq!(
            trait_impl_tests("checks/x.rs", test),
            vec!["parses".to_string()]
        );
    }

    #[test]
    fn the_implementing_type_of_a_rust_impl_header_drops_generics_lifetimes_and_paths() {
        // [U27 fix round 1, I1] The header shapes `rust_impl_self_type` reads; an inherent impl has none.
        for (header, expected) in [
            ("impl Foo {\n", None),
            ("impl<T> Foo<T> {\n", None),
            ("impl Parse for Json {\n", Some("Json")),
            ("unsafe impl<T: Send> Send for Foo<T> {\n", Some("Foo")),
            (
                "impl<'a, T: Iterator<Item = u8>> Trait for a::Wrap<'a, T> {\n",
                Some("Wrap"),
            ),
            (
                "impl<F: Fn() -> u8> Run for &'a mut Holder<F> {\n",
                Some("Holder"),
            ),
            (
                "impl<T> Tr for T where T: for<'b> Fn(&'b u8) {\n",
                Some("T"),
            ),
            (
                "impl<T> Tr for Wrap<T> where Wrap<T>: for <'b> Fn(&'b u8) {\n",
                Some("Wrap"),
            ),
        ] {
            assert_eq!(rust_impl_self_type(header), expected, "{header}");
        }
    }

    #[test]
    fn an_infrastructure_candidate_is_never_read_as_a_test() {
        // [Loop8 7A L1] REQ-T01b: the Java candidate of `a/fixtures/Builder.java` lies under a `fixtures/` folder
        // of the test root, so its role is Infrastructure; read as a test it would make `build` Tested and be
        // sent as `test` context, though the same file inside the range contributes nothing.
        let candidate = "src/test/java/a/fixtures/BuilderTest.java";
        let code = "src/main/java/a/fixtures/Builder.java";
        assert!(
            LanguageRegistry::new()
                .get(code)
                .is_some_and(|e| e.candidate_test_paths(code).iter().any(|p| p == candidate)),
            "fixture: the candidate search reaches the infrastructure path"
        );
        assert_eq!(
            LanguageRegistry::new()
                .get(candidate)
                .map(|e| e.test_path_role(candidate)),
            Some(TestPathRole::Infrastructure),
            "fixture: the candidate is infrastructure"
        );
        let (a, u) = associated(
            &[
                (code, "class Builder {\n    static int build() { return 1; }\n}\n"),
                (
                    candidate,
                    "class BuilderTest {\n    @Test\n    void b() { assertEquals(1, Builder.build()); }\n}\n",
                ),
            ],
            &[(code, "build", (2, 2))],
        );
        assert!(a.tests_of(&u[0]).is_empty());
        // [Loop2 iter15 L2] A path rule cannot know the file holds no tests (REQ-T01b says infrastructure "holds no
        // tests"), so an existing infrastructure candidate leaves the search incomplete: silence, never "no test".
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
    }

    #[test]
    fn an_absent_infrastructure_candidate_still_completes_the_search() {
        // [Loop2 iter15 L2] Only a file that exists at the infrastructure path leaves the search incomplete.
        let code = "src/main/java/a/fixtures/Builder.java";
        let (a, u) = associated(
            &[(
                code,
                "class Builder {\n    static int build() { return 1; }\n}\n",
            )],
            &[(code, "build", (2, 2))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
    }

    #[test]
    fn a_changed_infrastructure_file_at_the_candidate_path_leaves_the_unit_undetermined() {
        // [Loop2 iter15 L2] The same file inside the range: never paired (REQ-T01b), but the search did not see
        // whether it holds a test of the unit.
        let code = "src/main/java/a/fixtures/Builder.java";
        let infra = "src/test/java/a/fixtures/BuilderTest.java";
        let (a, u) = associated(
            &[
                (code, "class Builder {\n    static int build() { return 1; }\n}\n"),
                (
                    infra,
                    "class BuilderTest {\n    @Test\n    void b() { assertEquals(1, Builder.build()); }\n}\n",
                ),
            ],
            &[(code, "build", (2, 2)), (infra, "", (1, 4))],
        );
        assert!(
            a.tests_of(&u[0]).is_empty(),
            "infrastructure never pairs (REQ-T01b)"
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
    }

    #[test]
    fn a_trait_impl_is_associated_through_a_method_when_the_test_file_names_the_trait() {
        // [U27 fix round 1, I1] The trait name stays a second signal, as before the fix.
        let test = "use crate::x::Parse;\n\n#[test]\nfn parses() {\n    assert_eq!(make().parse_doc(\"x\"), 1);\n}\n";
        assert_eq!(
            trait_impl_tests("checks/x.rs", test),
            vec!["parses".to_string()]
        );
    }

    #[test]
    fn a_trait_impl_is_not_associated_through_a_method_when_the_test_file_names_neither() {
        // [U27 fix round 1, I1] Neither the trait nor the implementing type on a code line: no second signal.
        let test = "// Json Parse\n\n#[test]\nfn parses() {\n    assert_eq!(make().parse_doc(\"Json\"), 1);\n}\n";
        assert!(trait_impl_tests("checks/x.rs", test).is_empty());
    }

    #[test]
    fn a_cross_file_generic_method_call_no_longer_silences_an_untested_sibling() {
        // [U27 + U26] Before U27, `cache.get(1)` in an unrelated test made `Store` Tested, so its untested sibling
        // `helper` was Undetermined (no REQ-T14 line). Without that association the file has no tested unit and
        // `helper` gets the REQ-T14 state again.
        let code = "class Store:\n    def get(self, k):\n        return k\n\n\ndef helper():\n    return 2\n";
        let test = "def test_cache():\n    cache = make_cache()\n    assert cache.get(1) == 1\n";
        let (a, u) = associated(
            &[("src/pkg/store.py", code), ("tests/test_other.py", test)],
            &[
                ("src/pkg/store.py", "Store", (1, 3)),
                ("src/pkg/store.py", "helper", (6, 7)),
                ("tests/test_other.py", "", (1, 3)),
            ],
        );
        assert!(a.tests_of(&u[0]).is_empty());
        assert_eq!(a.state(&u[1]), UnitTestState::Untested);
    }

    // ---- Criterion 4 fix (U26): an unassociated unit beside a tested one is Undetermined ----

    #[test]
    fn a_helper_in_a_file_with_a_tested_unit_is_undetermined_not_untested() {
        // [C4 U26] A private helper exercised through the public API has no direct association; its file has a
        // tested unit, so "no test found" would be a false REQ-T14 line.
        let (a, u) = associated(
            &[
                (
                    "src/app.py",
                    "def parse():\n    return 1\n\n\ndef _helper():\n    return 2\n",
                ),
                (
                    "tests/unit/test_app.py",
                    "from app import parse\n\ndef test_parse():\n    assert parse() == 1\n",
                ),
            ],
            &[
                ("src/app.py", "parse", (1, 2)),
                ("src/app.py", "_helper", (5, 6)),
                ("tests/unit/test_app.py", "", (1, 4)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.state(&u[1]), UnitTestState::Undetermined);
        assert!(a.tests_of(&u[1]).is_empty());
    }

    #[test]
    fn a_helper_beside_a_unit_whose_tests_lack_assertions_is_undetermined() {
        // [C4 U26] "Tests without assertion" counts as a unit with tests for the rule.
        let (a, u) = associated(
            &[
                (
                    "src/app.py",
                    "def parse():\n    return 1\n\n\ndef _helper():\n    return 2\n",
                ),
                (
                    "tests/unit/test_app.py",
                    "from app import parse\n\ndef test_parse():\n    parse()\n",
                ),
            ],
            &[
                ("src/app.py", "parse", (1, 2)),
                ("src/app.py", "_helper", (5, 6)),
                ("tests/unit/test_app.py", "", (1, 4)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::NoAssertion);
        assert_eq!(a.state(&u[1]), UnitTestState::Undetermined);
    }

    #[test]
    fn two_unassociated_units_of_a_file_with_no_test_both_stay_untested() {
        // [C4 U26] The rule needs another unit of the file with tests: a file with none keeps the REQ-T14 state on
        // every unit (T-S13, T-S15). Passes before the change by design: it guards against over-applying the rule.
        let (a, u) = associated(
            &[(
                "src/app.py",
                "def parse():\n    return 1\n\n\ndef render():\n    return 2\n",
            )],
            &[
                ("src/app.py", "parse", (1, 2)),
                ("src/app.py", "render", (5, 6)),
            ],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Untested);
        assert_eq!(a.state(&u[1]), UnitTestState::Untested);
    }

    #[test]
    fn a_workspace_crate_reads_the_unchanged_test_beside_its_own_src() {
        // [Loop2 L4] Cargo's integration tests live in the package's `tests/`: for `crates/a/src/x.rs` the only
        // candidate was the repository root's `tests/x.rs`, so the crate's own test was never read and the unit
        // read Untested, a false REQ-T14 line.
        let (a, u) = associated(
            &[
                ("crates/a/src/x.rs", "pub fn x() -> u32 {\n    1\n}\n"),
                (
                    "crates/a/tests/x.rs",
                    "#[test]\nfn t() {\n    assert_eq!(a::x(), 1);\n}\n",
                ),
            ],
            &[("crates/a/src/x.rs", "x", (1, 3))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(a.tests_of(&u[0])[0].file, "crates/a/tests/x.rs");
        let (a, u) = associated(
            &[
                ("src/pay/mod.rs", "pub fn pay() -> u32 {\n    1\n}\n"),
                (
                    "tests/pay.rs",
                    "#[test]\nfn t() {\n    assert_eq!(pay(), 1);\n}\n",
                ),
            ],
            &[("src/pay/mod.rs", "pay", (1, 3))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested, "mod.rs");
    }

    #[test]
    fn a_candidate_without_an_extractor_leaves_the_unit_undetermined() {
        // [Loop2 L8] `src/.x.py` has an empty stem, so one of its candidates is `tests/.py`, a path no extractor
        // reads. Counted as loaded, it completed the search and the unit read Untested, a false REQ-T14 line.
        let (a, u) = associated(
            &[
                ("src/.x.py", "def pay():\n    return 1\n"),
                ("tests/.py", "def test_pay():\n    assert pay() == 1\n"),
            ],
            &[("src/.x.py", "pay", (1, 2))],
        );
        assert!(
            LanguageRegistry::new().get("tests/.py").is_none(),
            "fixture: the candidate has no extractor"
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
    }

    /// The methods of the one class of the container-names order test below: enough to repeat a name across a
    /// real extraction, small enough that the extractor's own cost stays negligible.
    const MANY_CLASS_METHODS: usize = 300;

    /// The items of the comparison-count guard of `unique_in_order`: a scan of the kept items per item would
    /// compare about 2·10^8 pairs here, the set about 3·10^5.
    const COUNTED_ITEMS: u32 = 20_000;

    /// An item that counts every comparison made on it, to bound a dedup's cost without a clock.
    #[derive(Clone)]
    struct Counted<'c> {
        value: u32,
        comparisons: &'c std::sync::atomic::AtomicUsize,
    }

    impl PartialEq for Counted<'_> {
        fn eq(&self, other: &Self) -> bool {
            self.comparisons
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.value == other.value
        }
    }

    impl Eq for Counted<'_> {}

    impl PartialOrd for Counted<'_> {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    impl Ord for Counted<'_> {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.comparisons
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.value.cmp(&other.value)
        }
    }

    #[test]
    fn the_first_seen_dedup_compares_in_k_log_k() {
        // [Loop2 L9, review I1] `container_names` kept each method name once by scanning the names already kept:
        // quadratic in one class's methods, before the review's clock, on an untrusted file. Counted, not timed.
        let comparisons = std::sync::atomic::AtomicUsize::new(0);
        let item = |value| Counted {
            value,
            comparisons: &comparisons,
        };
        let items = (0..COUNTED_ITEMS).map(item).chain(std::iter::once(item(0)));
        let kept: Vec<u32> = unique_in_order(items).iter().map(|c| c.value).collect();
        let used = comparisons.load(std::sync::atomic::Ordering::Relaxed);
        let k = usize::try_from(COUNTED_ITEMS).expect("fits");
        let bound = 4 * k * (k.ilog2() as usize + 2);
        assert!(
            used <= bound,
            "{used} comparisons for {k} items (bound {bound})"
        );
        assert_eq!(kept.len(), k, "the repeat is dropped");
        assert_eq!(kept.first(), Some(&0));
        assert_eq!(
            kept.last(),
            Some(&(COUNTED_ITEMS - 1)),
            "first-seen order kept"
        );
    }

    /// The text of `container_names` in this file, from its `fn` line to the closing brace at column 0.
    ///
    /// The needles are assembled with `concat!` so this guard does not find itself in the source.
    fn container_names_source() -> String {
        let source = include_str!("test_assoc.rs").replace('\r', "");
        let start = source
            .find(concat!("fn container_", "names("))
            .expect("container_names is defined in this file");
        let body = source.get(start..).expect("a char boundary");
        let end = body.find("\n}\n").expect("the function closes at column 0");
        body.get(..end).expect("a char boundary").to_string()
    }

    #[test]
    fn container_names_dedups_through_the_log_linear_helper_only() {
        // [Loop2 round 1C N2] The comparison-count guard above binds `unique_in_order`, not its use: a
        // `container_names` that went back to scanning the kept names (quadratic in one class's methods,
        // on an untrusted file) would leave it green. Strings cannot be counted from outside, so the use is
        // pinned in the source: the helper is called, and no linear membership scan appears beside it.
        let body = container_names_source();
        assert!(
            body.contains(concat!("unique_in_", "order(")),
            "container_names must dedup through unique_in_order"
        );
        for scan in [
            concat!(".con", "tains("),
            concat!(".ite", "r().any("),
            concat!(".ite", "r().position("),
        ] {
            assert!(
                !body.contains(scan),
                "container_names must not scan the kept names with `{scan}`"
            );
        }
    }

    #[test]
    fn a_class_of_many_methods_is_named_once_each_in_first_seen_order() {
        let mut text = String::from("class Big:\n");
        for i in 0..MANY_CLASS_METHODS {
            text.push_str(&format!("    def m{i}(self):\n        return {i}\n"));
        }
        text.push_str("    def m0(self):\n        return 0\n");
        let reg = LanguageRegistry::new();
        let extractor = reg.get("src/big.py").expect("known");
        let (_, _, containers) = named(extractor, "src/big.py", Some(&text));
        let names = &containers.first().expect("one class").2;
        assert_eq!(
            names.len(),
            MANY_CLASS_METHODS + 1,
            "the class, then each method once"
        );
        assert_eq!(names.first().map(String::as_str), Some("Big"));
        assert_eq!(names.get(1).map(String::as_str), Some("m0"));
        let last = format!("m{}", MANY_CLASS_METHODS - 1);
        assert_eq!(names.last(), Some(&last), "first-seen order kept");
    }

    /// A JS/TS range with `pay` made common by eleven production callers, so only the test's import can associate
    /// it (REQ-T02c); `extra` adds changed code units after `server/pay.ts`'s `pay` (unit 0).
    fn js_sibling_import_range(extra: &[(&str, &str)]) -> (TestAssociation, Vec<UnitKey>) {
        let mut new: Vec<(String, String)> = vec![
            (
                "web/checkout.test.ts".into(),
                "import { pay } from \"./pay\";\nit('pays', () => {\n  expect(pay(1)).toBe(1);\n});\n".into(),
            ),
            (
                "web/pay.ts".into(),
                "export function pay(x: number) {\n  return x;\n}\n".into(),
            ),
            (
                "server/pay.ts".into(),
                "export function pay(x: number) {\n  return x;\n}\n".into(),
            ),
        ];
        for i in 0..11 {
            new.push((
                format!("lib/c{i:02}.ts"),
                "export function c() {\n  return pay(1);\n}\n".into(),
            ));
        }
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![("server/pay.ts", "pay", (1, 3))];
        for &(path, label) in extra {
            changed.push((path, label, (1, 3)));
        }
        changed.push(("web/checkout.test.ts", "", (1, 4)));
        for (p, _) in &refs[3..] {
            changed.push((*p, "", (1, 3)));
        }
        associated(&refs, &changed)
    }

    #[test]
    fn a_js_sibling_import_does_not_pair_a_same_named_module_elsewhere() {
        // [Loop2 L2] `./pay` names the test's sibling `web/pay.ts`, which the range does not touch; resolved by
        // repository-wide suffix it paired `server/pay.ts`, a module the test never imports.
        let (a, u) = js_sibling_import_range(&[]);
        // Loop2 iter11 H5: the exact state; `pay` is a common name in this range, so the search is Undetermined.
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined);
        assert!(a.tests_of(&u[0]).is_empty());
    }

    #[test]
    fn a_js_sibling_import_pairs_the_module_beside_the_test() {
        // [Loop2 L2] With both `pay` modules in the range, `./pay` pairs only the one beside the test; resolved by
        // suffix it matched both and paired neither.
        let (a, u) = js_sibling_import_range(&[("web/pay.ts", "pay")]);
        // Loop2 iter11 H5: the exact state; `pay` is a common name in this range, so the search is Undetermined.
        assert_eq!(a.state(&u[0]), UnitTestState::Undetermined, "server/pay.ts");
        assert_eq!(a.state(&u[1]), UnitTestState::Tested, "web/pay.ts");
        assert_eq!(a.tests_of(&u[1])[0].file, "web/checkout.test.ts");
    }

    #[test]
    fn js_gap_test_units_are_stored_in_line_order_and_found_by_line() {
        // [Loop2 iter9 L1] One-line `it('g1', h1);` calls are gap units the extractor appends after every later
        // construct; the binary searches over a file's test units need them in line order.
        let test = "it('g1', h1);\nfunction h1() { expect(1).toBe(1); }\nit('g2', h2);\nfunction h2() {}\n\
                    it('pays', () => {\n  expect(pay(1)).toBe(2);\n});\n";
        let (a, u) = associated(
            &[
                ("src/pay.js", "function pay(x) { return x + 1; }\n"),
                ("checks/flows.test.js", test),
            ],
            &[
                ("src/pay.js", "pay", (1, 1)),
                ("checks/flows.test.js", "", (1, 7)),
            ],
        );
        assert_eq!(
            a.state(&u[0]),
            UnitTestState::Tested,
            "reference route finds `pays`"
        );
        assert_eq!(
            a.tests_of(&u[0])[0].lines,
            (5, 7),
            "the construct, not a gap unit"
        );
        assert_eq!(
            a.anchor_of("checks/flows.test.js", (5, 7)),
            Some(&u[0]),
            "grouping anchor"
        );
    }

    /// [Loop4 3A L3] `src/common.rs` with a common-named `setup` (11 production callers) and an integration test
    /// `tests/it.rs` that declares or imports its own `common` crate module with `declaration`.
    fn rust_test_crate_range(declaration: &str) -> (TestAssociation, Vec<UnitKey>) {
        let mut new: Vec<(String, String)> =
            vec![("src/common.rs".into(), "pub fn setup() {}\n".into())];
        for i in 0..11 {
            new.push((format!("src/c{i}.rs"), "fn f() { setup(); }\n".into()));
        }
        new.push((
            "tests/it.rs".into(),
            format!("{declaration}\n#[test]\nfn t() {{ common::setup(); assert!(true); }}\n"),
        ));
        let refs: Vec<(&str, &str)> = new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
        let mut changed: Vec<(&str, &str, (u32, u32))> = vec![("src/common.rs", "setup", (1, 1))];
        for (p, _) in &refs[1..] {
            changed.push((*p, "", (1, 3)));
        }
        associated(&refs, &changed)
    }

    #[test]
    fn a_test_crates_mod_declaration_does_not_pair_a_same_named_src_module() {
        // [Loop4 3A L3] In `tests/it.rs`, `mod common;` and `use crate::common::...` name the test crate's own module
        // (`tests/common.rs`), never `src/common.rs`; resolved by repository suffix they paired the two, and the
        // common-name cut was bypassed (a false `Tested`).
        for declaration in [
            "mod common;",
            "use crate::common::setup;",
            "use crate::{common};",
        ] {
            let (a, u) = rust_test_crate_range(declaration);
            assert_eq!(a.state(&u[0]), UnitTestState::Undetermined, "{declaration}");
            assert!(a.tests_of(&u[0]).is_empty(), "{declaration}");
        }
    }

    #[test]
    fn a_test_crates_module_file_beside_the_test_leaves_the_src_module_unpaired() {
        // [Loop4 3A L3] The same declaration resolves against the test file's own folder: `tests/common.rs` and
        // `tests/common/mod.rs` are the module, and the src module stays unpaired.
        for module in ["tests/common.rs", "tests/common/mod.rs"] {
            let mut new: Vec<(String, String)> = vec![
                ("src/common.rs".into(), "pub fn setup() {}\n".into()),
                (module.into(), "pub fn helper() {}\n".into()),
                (
                    "tests/it.rs".into(),
                    "mod common;\n#[test]\nfn t() { common::helper(); assert!(true); }\n".into(),
                ),
            ];
            for i in 0..11 {
                new.push((format!("src/c{i}.rs"), "fn f() { setup(); }\n".into()));
            }
            let refs: Vec<(&str, &str)> =
                new.iter().map(|(p, t)| (p.as_str(), t.as_str())).collect();
            let mut changed: Vec<(&str, &str, (u32, u32))> =
                vec![("src/common.rs", "setup", (1, 1))];
            for (p, _) in &refs[1..] {
                changed.push((*p, "", (1, 3)));
            }
            let (a, u) = associated(&refs, &changed);
            assert_eq!(a.state(&u[0]), UnitTestState::Undetermined, "{module}");
        }
    }

    #[test]
    fn a_test_in_a_hunks_context_lines_only_is_not_changed() {
        // [Loop2 iter15 L1] The header range holds git's context lines; a test they reach was counted as changed
        // and "reviewed here", though no item brings its text (REQ-T16c 2).
        let test = "#[test]\nfn p() { a::parse(); assert!(true); }\n#[test]\nfn q() { a::parse(); assert!(true); }\n";
        let src = MapSource::new(
            &[("src/a.rs", "pub fn parse() {}\n"), ("tests/a.rs", test)],
            &[],
        );
        let reg = LanguageRegistry::new();
        // Line 2 changes; lines 3-4 (all of `q`) are context in the same hunk.
        let diff = concat!(
            "diff --git a/tests/a.rs b/tests/a.rs\n--- a/tests/a.rs\n+++ b/tests/a.rs\n@@ -1,4 +1,4 @@\n",
            " #[test]\n-fn p() {}\n+fn p() { a::parse(); assert!(true); }\n #[test]\n",
            " fn q() { a::parse(); assert!(true); }\n"
        );
        let files = vec![
            ReviewFile {
                path: "src/a.rs".into(),
                diff: None,
            },
            ReviewFile {
                path: "tests/a.rs".into(),
                diff: Some(diff.into()),
            },
        ];
        let index = LexicalIndex::build_with_old(
            &[
                ("src/a.rs".into(), "pub fn parse() {}\n".into()),
                ("tests/a.rs".into(), test.into()),
            ],
            &[],
            &reg,
        );
        let unit = UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let a = TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &src,
            &reg,
            &|_| true,
        );
        let changed: Vec<(&str, bool)> = a
            .tests_of(&unit)
            .iter()
            .map(|t| (t.label.as_str(), t.changed))
            .collect();
        assert_eq!(
            changed,
            vec![("p", true), ("q", false)],
            "context lines change nothing"
        );
    }

    #[test]
    fn a_unittest_camel_case_method_pairs_its_unit() {
        // [Loop2 iter15 L3 b] unittest collects `testPay`; a `def test_`-only rule left the file with no test and
        // put "No test associated" on `pay`.
        let code = "def pay(x):\n    return x + 1\n";
        let test = concat!(
            "import unittest\nfrom pkg.pay import pay\n\n\nclass TestPay(unittest.TestCase):\n",
            "    def testPay(self):\n        self.assertEqual(pay(1), 2)\n"
        );
        let (a, u) = associated(
            &[("src/pkg/pay.py", code), ("tests/test_pay.py", test)],
            &[("src/pkg/pay.py", "pay", (1, 2))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
    }

    #[test]
    fn a_cpp_raw_string_delimiter_named_like_a_unit_is_no_call() {
        // [Loop2 iter15 L5] `R"json(` kept its delimiter as code, so `json(` read as a call of the changed `json()`.
        let code = "int json() { return 1; }\n";
        let test = "TEST_CASE(\"t\") {\n    auto s = R\"json({\"a\": 1})json\";\n    REQUIRE(s.size() > 0);\n}\n";
        let (a, u) = associated(
            &[("src/a.cpp", code), ("tests/test_a.cpp", test)],
            &[
                ("src/a.cpp", "json", (1, 1)),
                ("tests/test_a.cpp", "", (1, 4)),
            ],
        );
        assert!(a.tests_of(&u[0]).is_empty());
    }

    #[test]
    fn an_unclosed_disabled_java_class_marks_no_later_test() {
        // [Loop2 iter15 U1] An unclosed `@Disabled` class (a file mid-edit, or a misread brace) has no block end:
        // scoped to the end of the file it marked every later test skipped and put a false "all marked skipped"
        // line in front of the mage. Pinned without a fix: the scope does reach EOF (the second text's scope covers
        // `t`), but a test unit after an unclosed block is not extracted, so nothing is marked.
        let code = "class Pay {\n    static int pay() { return 1; }\n}\n";
        let pay_test = "class PayTest {\n    @Test\n    void t() { assertEquals(1, Pay.pay()); }\n";
        let unclosed_method = format!("@Disabled\nclass Old {{\n    void x() {{\n}}\n{pay_test}");
        let unclosed_class =
            format!("@Disabled\nclass Old {{\n    void x() {{}}\n\n{pay_test}}}\n");
        for test in [unclosed_method, unclosed_class] {
            let (a, u) = associated(
                &[
                    ("src/main/java/a/Pay.java", code),
                    ("src/test/java/a/PayTest.java", test.as_str()),
                ],
                &[("src/main/java/a/Pay.java", "pay", (2, 2))],
            );
            assert_ne!(a.state(&u[0]), UnitTestState::AllSkipped, "{test}");
        }
    }
}
