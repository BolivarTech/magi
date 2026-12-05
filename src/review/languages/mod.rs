// Author: Julian Bolivar
// Version: 0.27.0
// Date: 2026-12-03

//! Language-aware semantic extraction for source code.
//!
//! This module provides extractors that recognize syntactic boundaries
//! (functions, classes, structs, declaration groups) in source code
//! and return the units that contain changed lines. Used by the
//! review pipeline to send complete code units to the trio.
//!
//! # Architecture
//!
//! - [`LanguageExtractor`] trait defines the extraction interface.
//! - [`ExtractorKind`] enum provides zero-cost dispatch to concrete extractors.
//! - [`LanguageRegistry`] maps file extensions to extractors.
//!
//! # When to add an extractor rule
//!
//! The extractors are heuristics, and a file they misread loses no line: its lines fall into
//! gap units and are still reviewed. A new rule therefore goes in only when a measured review
//! lost context it needed, never to make a construct look tidier, and "this file gets no
//! extractor" is a supported outcome, not a failure. When one language needs behavior the
//! others do not share, it gets its own [`LanguageExtractor`] impl rather than another switch
//! in the shared brace-family extractor.

pub mod brace_family;
pub mod python;
pub(crate) mod python_strings;
pub mod scanner;
mod test_conventions;

pub(crate) use test_conventions::rust_module_folder;

/// The UTF-8 byte order mark a file may open with. U+FEFF is no whitespace, so `str::trim` keeps
/// it: a reader of the first line passes over it to find what opens there (the Python extractor's
/// construct detection, the test association's decoding of a file it reads).
pub(crate) const BYTE_ORDER_MARK: char = '\u{FEFF}';

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};

use crate::review::source::MAX_REVIEW_FILE_BYTES;

// A reviewed file holds at most `MAX_REVIEW_FILE_BYTES` bytes, so at most that many lines: the
// extractors' `u32::try_from(lines.len()).unwrap_or(u32::MAX)` never takes its fallback on a
// file the review reads. Checked at compile time, so raising the cap past `u32::MAX` fails the
// build instead of letting a line number saturate.
const _: () = assert!(MAX_REVIEW_FILE_BYTES <= u32::MAX as u64);

/// Kind of semantic code unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitKind {
    /// A standalone function (Rust `fn`, C function, Python `def`, JS function).
    Function,
    /// A method inside a class or impl block.
    Method,
    /// A class definition (Python `class`, Java/C#/JS class).
    Class,
    /// A struct definition (Rust, C, Go).
    Struct,
    /// An enum definition.
    Enum,
    /// A trait or interface definition.
    Trait,
    /// An impl block (Rust-specific).
    Impl,
    /// A module block (Rust `mod name { ... }`, a C++ `namespace`); split into its items like an
    /// impl block, its functions staying [`UnitKind::Function`].
    Module,
    /// A group of related top-level declarations: constants, statics,
    /// type aliases, imports, macros, global variables.
    DeclarationGroup,
    /// Fallback: changed lines not inside any recognized construct.
    /// Context is lines around the change.
    TopLevel,
}

impl UnitKind {
    /// Whether a function directly inside a block of this kind is a method: an impl, a class or
    /// a trait (an interface) holds methods; a module, a namespace or a declaration group holds
    /// free functions. O(1).
    pub fn holds_methods(self) -> bool {
        matches!(self, Self::Impl | Self::Class | Self::Trait)
    }
}

/// A semantic unit of code extracted from a source file.
#[derive(Debug, Clone)]
pub struct SemanticUnit {
    /// Kind of code block.
    pub kind: UnitKind,
    /// Name of the construct (function name, struct name, or
    /// descriptive label like "imports" or "constants").
    pub name: String,
    /// Source file path.
    pub file: String,
    /// Start line (1-indexed, inclusive).
    pub start_line: u32,
    /// End line (1-indexed, inclusive).
    pub end_line: u32,
    /// Complete source code of the unit (including doc comments
    /// and attributes above the declaration).
    pub content: String,
    /// Lines within this unit that were modified in the PR.
    pub changed_lines: Vec<u32>,
}

/// What a path is to its language's test convention (REQ-T01, T01b).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TestPathRole {
    /// Production code: no test convention applies.
    Code,
    /// A test file by its language's convention.
    Test,
    /// Test infrastructure (helpers, fixtures, `conftest.py`): under a test directory but holding no tests.
    Infrastructure,
}

/// Language-specific code extractor.
///
/// Implementors recognize syntactic boundaries (functions, classes,
/// declaration groups) in source code and return the units that
/// contain changed lines.
///
/// Concrete types: [`brace_family::BraceFamilyExtractor`],
/// [`python::PythonExtractor`].
/// Dispatched via [`ExtractorKind`] enum.
pub trait LanguageExtractor {
    /// Language identifier (e.g., "rust", "c", "python").
    fn language_id(&self) -> &str;
    /// File extensions this extractor handles (without dot).
    fn extensions(&self) -> &[&str];
    /// Extract semantic units from full file content, filtering
    /// to only those that overlap with `changed_lines`.
    ///
    /// Each unit's `changed_lines` is sorted. With [`ChangedLines::Only`] the changed lines are
    /// sorted once and each construct takes its share by binary search, O(c log c + n) for c
    /// changed lines; with [`ChangedLines::All`] (a file reviewed whole) no set of every line is
    /// built and each construct's share is its own range, O(n). Both give the same units for
    /// the same lines.
    ///
    /// # Arguments
    ///
    /// * `content` - Full file content.
    /// * `file_path` - Path to the file, copied into each unit.
    /// * `changed_lines` - The changed lines: a `&HashSet<u32>` converts to
    ///   [`ChangedLines::Only`].
    ///
    /// # Returns
    ///
    /// The units of the constructs that hold a changed line, then one fallback unit per gap
    /// between constructs that holds one; empty when no line changed.
    fn extract_units<'a>(
        &self,
        content: &str,
        file_path: &str,
        changed_lines: impl Into<ChangedLines<'a>>,
    ) -> Vec<SemanticUnit>;

    /// Splits a block unit (an `impl`, a class, a trait, a module or a namespace) one level down:
    /// the functions of a type's block become [`UnitKind::Method`] units (a module's stay
    /// functions, [`UnitKind::holds_methods`]), other nested constructs keep their kind, and
    /// the lines between them (the block's header, the blank lines and its closing line) become
    /// pieces with the block's kind and name, so the block's header is never lost.
    ///
    /// # Arguments
    ///
    /// * `unit` - A unit this extractor returned from [`Self::extract_units`].
    ///
    /// # Returns
    ///
    /// The pieces in line order, covering every line of `unit` exactly once, each with the
    /// changed lines of `unit` it holds; empty when `unit` is not a block or holds no member.
    fn split_block(&self, unit: &SemanticUnit) -> Vec<SemanticUnit>;

    /// Classifies a repository path by its language's test convention (REQ-T01, T01b).
    ///
    /// A path is [`TestPathRole::Test`] when it lies under one of the language's test directories
    /// (`tests/**` in Rust and Python, `test/**` in Java, `__tests__/**` in JavaScript and TypeScript,
    /// `test/**` and `tests/**` in C and C++) or when its file name carries the language's test mark
    /// (`test_*.py`, `*_test.go`, `FooTest.java`, `foo.test.ts`, `utest_*.c`, and so on). It is
    /// [`TestPathRole::Infrastructure`] when, under a test directory, it is `conftest.py` or
    /// `__init__.py` (Python) or lies under a `support/` or `fixtures/` directory; such a file holds no
    /// tests and is reviewed like any other file. Any other path is [`TestPathRole::Code`].
    ///
    /// # Arguments
    ///
    /// * `_path` - A repository path as git reports it: relative, `/`-separated, case-sensitive.
    ///
    /// # Returns
    ///
    /// The path's role. The default, for a language with no test convention, is
    /// [`TestPathRole::Code`].
    fn test_path_role(&self, _path: &str) -> TestPathRole {
        TestPathRole::Code
    }

    /// The name of the code module a test file is about, with its test mark stripped (REQ-T02):
    /// `tests/foo.rs` and `test_foo.py` give `foo`, `pay.service.spec.ts` gives `pay.service`.
    ///
    /// # Arguments
    ///
    /// * `_test_path` - A repository path, as for [`Self::test_path_role`].
    ///
    /// # Returns
    ///
    /// The module name, or `None` when the path's role is not [`TestPathRole::Test`] or nothing is
    /// left once the mark is stripped. The default is `None`.
    fn test_base_name(&self, _test_path: &str) -> Option<String> {
        None
    }

    /// The conventional test paths of a code file (REQ-T02, T15): the places where an unchanged
    /// test of that file is looked for. `src/foo.rs` gives `tests/foo.rs`, `pay.py` gives
    /// `tests/test_pay.py` and its kin, `Foo.java` gives `FooTest.java` and its kin.
    ///
    /// Only a plain repository path has candidates: relative, `/`-separated, with no empty, `.` or
    /// `..` component and no `\`. Any other path gives none, and every candidate built is a plain
    /// path too; reading a candidate still goes through the content source, which refuses paths
    /// outside the workspace.
    ///
    /// # Arguments
    ///
    /// * `_code_path` - The repository path of a code file.
    ///
    /// # Returns
    ///
    /// The candidate paths in a fixed order, without duplicates. The default is empty.
    fn candidate_test_paths(&self, _code_path: &str) -> Vec<String> {
        Vec::new()
    }

    /// Whether a unit is a test unit by its language's convention (REQ-T16 a).
    ///
    /// Rust: a function carrying `#[test]` or an async/parameterized test attribute (`#[tokio::test]`,
    /// `#[async_std::test]`, `#[rstest]`, `#[test_case]`). Python, in a test file only: a function or method
    /// named `test` or `test_*`.
    /// Go, in a `_test.go` file only: a top-level function (never a method) `Test` or `Test*` whose
    /// next character is not lowercase. Java: a method carrying one of `JAVA_TEST_ANNOTATIONS` (`@Test`,
    /// `@ParameterizedTest`, `@RepeatedTest`, `@TestFactory`, `@TestTemplate`).
    /// JavaScript and TypeScript, in a test file only: an `it`, `test` or `describe` call, their skip forms (`it.skip`,
    /// `test.skip`, `describe.skip`, `xit`, `xtest`, `xdescribe`) and their parameterized forms
    /// (`it.each(…)(…)`, `test.each(…)(…)`, `describe.each(…)(…)`, or with a tagged-template table,
    /// `` it.each`…`(…) ``), also combined (`it.skip.each`, `it.only.each`). The call is recognized by the
    /// callee at the start of the unit's text, never by the unit's name, because a dotted call is
    /// named after its last segment (`skip`). C and C++: a Catch2 `TEST_CASE`, `SCENARIO`,
    /// `TEST_CASE_METHOD` or `TEMPLATE_TEST_CASE` block, or a GoogleTest `TEST`, `TEST_F`,
    /// `TEST_P`, `TYPED_TEST` or `TYPED_TEST_P` block.
    ///
    /// A container that was not split is a test unit too: a Rust `mod` carrying `#[cfg(test)]` or
    /// named `tests` that holds its braced body; a Python `class Test*` in a test file holding, among
    /// its direct members, a `def test_` or `def test(` method or a `class Test*` that does so in
    /// turn (to eight levels, as pytest collects nested classes); and a Java class whose direct
    /// members include an `@Test` method (an outer class that only holds a nested test class is
    /// not). A plain `mod` or `class` is not.
    ///
    /// # Arguments
    ///
    /// * `_unit` - A unit this extractor returned.
    ///
    /// # Returns
    ///
    /// `true` for a test unit. The default is `false`.
    fn is_test_unit(&self, _unit: &SemanticUnit) -> bool {
        false
    }

    /// Whether a text holds an assertion of its language (REQ-T16 b).
    ///
    /// Each language has a table of assertion marks, stored as written, receiver included
    /// (`t.Error`, `self.assert`, `pytest.raises`). A mark is matched on the code-only view of the
    /// text, so a mark inside a comment or a string never counts, and only where the character
    /// before it is neither an identifier character nor a `.`, except a Go receiver, which may
    /// follow a `.` (a `*testing.T` held in a field asserts with `h.t.Error(`; `st.Error(` still
    /// holds no `t.Error`): `fmt.Errorf(` holds no `t.Error` and `RECHECK(` no `CHECK`. A bare
    /// mark also ends at an identifier boundary (`CHECKSUM(`
    /// holds no `CHECK`), and a mark's family forms (`CHECK_FALSE`, `t.Errorf`) match because the
    /// table or the family rule names them. A keyword mark such as Python's `assert` also needs a
    /// non-identifier character after it (`assertion = …` is no assertion). In Go the
    /// receiver `t` stands for the name of the `*testing.T` parameter read from the text's
    /// signatures (`func TestA(tt *testing.T)` asserts with `tt.Error(`; every name of
    /// `a, b *testing.T` is a receiver); a text with no such
    /// parameter falls back to `t`. In Java a JUnit assertion called through its class
    /// (`Assertions.assertEquals(`, `org.junit.Assert.assertTrue(`) counts too.
    ///
    /// # Arguments
    ///
    /// * `_text` - The test's text, as given to [`Self::is_skipped_test`].
    ///
    /// # Returns
    ///
    /// `true` when an assertion mark matches. The default is `false`.
    fn has_assertion(&self, _text: &str) -> bool {
        false
    }

    /// The modules a text imports, as written (REQ-T02b, T02c).
    ///
    /// Separators are normalized to `/` and a relative import keeps its relativity (`./`, `../`)
    /// in every language, so the caller resolves it against the test file's folder, never by a
    /// repository-wide suffix. Standard-library imports are left out (Python, Java and Rust by
    /// their tables), and so are `super::` paths, JavaScript / TypeScript package specifiers and
    /// C / C++ `<…>` includes. Every other import is kept, a third-party one included: its name
    /// cannot tell it from the repository's own package, and resolving it is the caller's job.
    /// The paths are never resolved to files here: matching them against the reviewed files and
    /// the candidate paths is the caller's job.
    ///
    /// # Arguments
    ///
    /// * `_text` - The text of a test file.
    ///
    /// # Returns
    ///
    /// The imported module paths in text order, without duplicates, until the file's budget of
    /// path bytes has been built (repeated paths count): four times the text's length
    /// (`IMPORT_OUTPUT_BYTES_PER_INPUT_BYTE`), never more than `MAX_IMPORT_OUTPUT_BYTES`. Any
    /// import past that is dropped, which can cost a pair but never adds a no-test note. The
    /// default is empty.
    fn imported_modules(&self, _text: &str) -> Vec<String> {
        Vec::new()
    }

    /// Whether a test unit carries its language's skip or disable mark (REQ-T16d).
    ///
    /// The marks are one table per language: Rust `#[ignore]` (also `#[ignore = "…"]`); Python
    /// `@pytest.mark.skip`, `@pytest.mark.skipif`, `@unittest.skip`, `@unittest.skipIf`,
    /// `@unittest.skipUnless`; Go `t.Skip(`, `t.SkipNow(`, `t.Skipf(` (with the receiver read as for
    /// [`Self::has_assertion`]); Java `@Disabled`, `@Ignore`; JavaScript and TypeScript `it.skip(`,
    /// `test.skip(`, `describe.skip(`, `xit(`, `xtest(`, `xdescribe(`; C and C++ the Catch2 tags
    /// `[.]` and `[!hide]` and the GoogleTest `DISABLED_` prefix. Marks match by the rule of
    /// [`Self::has_assertion`], and a conditional mark (`skipif`, a `t.Skip` inside an `if`)
    /// counts. `xfail` and its kin are no skips: the test runs.
    ///
    /// A mark in a comment or a string does not count, with one exception: the Catch2 tag is a
    /// string argument, and it counts only inside the tags argument (the second string) of a
    /// Catch2 header, never in a string of the body. In JavaScript and
    /// TypeScript a mark counts only in the unit's header, the callee that opens it: a live
    /// `describe` holding an `it.skip` is not skipped, while `describe.skip` and `xdescribe` are. A
    /// live `describe` whose every inner `it` is skipped therefore reads as live, which is the safe
    /// side: it never yields a false "all skipped".
    ///
    /// # Arguments
    ///
    /// * `_text` - The unit's text preceded by the attribute or decorator lines directly above it,
    ///   so the answer does not depend on whether the extractor puts `#[ignore]` or
    ///   `@pytest.mark.skip` inside the unit. A repeated line is harmless.
    ///
    /// # Returns
    ///
    /// `true` when the unit is marked. The default is `false`.
    fn is_skipped_test(&self, _text: &str) -> bool {
        false
    }

    /// The line ranges of a file that a skip or disable mark of an enclosing scope covers
    /// (REQ-T16d); a test unit is covered when its first line falls in one.
    ///
    /// Java: the block of any class with `@Disabled` or `@Ignore` among the annotations directly
    /// above its declaration (or before `class` on its own line), nested classes included; class
    /// blocks are found by brace depth on the code-only view. Python: the block of a class whose
    /// decorators directly above it hold `@pytest.mark.skip`, `@pytest.mark.skipif`,
    /// `@unittest.skip`, `@unittest.skipIf` or `@unittest.skipUnless`, and the whole file when a
    /// top-level `pytestmark = …` assignment holds `pytest.mark.skip` or `pytest.mark.skipif`
    /// (alone or in a list; `xfail` is no skip). Only the first 64 lines of a `pytestmark` value
    /// are read, a bound on untrusted text: a mark past them is ignored. Marks are read on the
    /// code-only view and matched as in [`Self::has_assertion`]. Every other language has no scope
    /// mark.
    ///
    /// Meant to be computed once per file: O(F·k) for the file's F bytes and the language's k skip
    /// marks (a fixed handful), never once per test unit.
    ///
    /// # Arguments
    ///
    /// * `_file_text` - The whole text of a test file.
    ///
    /// # Returns
    ///
    /// The covered ranges, 1-based and inclusive, in file order. The default is empty.
    fn skipped_scopes(&self, _file_text: &str) -> Vec<(u32, u32)> {
        Vec::new()
    }
}

/// A construct found inside a block: `(kind, name, first, last)`, lines 1-based and inclusive,
/// counted from the block's first line.
pub(crate) type Member = (UnitKind, String, u32, u32);

/// The pieces of `block` given its `members`: each member as a unit ([`UnitKind::Function`]
/// becomes [`UnitKind::Method`] when the block's kind holds methods, [`UnitKind::holds_methods`]),
/// and each stretch between members (the header, blank lines,
/// the closing line) as a piece with the block's kind and name. Shared by the extractors'
/// [`LanguageExtractor::split_block`].
///
/// # Arguments
///
/// * `block` - The block unit. Its changed lines may come in any order: a sorted copy is used
///   when they are not sorted.
/// * `members` - Its members in block lines, sorted by start and disjoint.
///
/// # Returns
///
/// The pieces sorted by start line, covering every line of `block` once, each with the changed
/// lines of `block` it holds; empty when `members` is. O(n log n) for the block's n lines.
///
/// A piece may hold no changed line (a stretch between two members of a block whose changes
/// are elsewhere): coverage of every line is the contract, so the block's header is never lost.
/// Its one production caller splits a file reviewed whole, where every line is changed and no
/// piece is left without one; batching packs a piece by its content, never by its changed
/// lines.
pub(crate) fn split_into_members(block: &SemanticUnit, members: Vec<Member>) -> Vec<SemanticUnit> {
    if members.is_empty() {
        return Vec::new();
    }
    // `content` is the block's lines joined by '\n': `str::lines` gives them back exactly.
    // Every extractor builds it with `str::lines`, so a CRLF file reaches here without its '\r'
    // and the pieces carry the same text the unpieced unit did.
    // MAGI FIX (S6 loop 18, B2a-7): splitting on '\n' read a trailing newline as one more line,
    // so the last piece ran one line past the block; `str::lines` gives no such line.
    let lines: Vec<&str> = block.content.lines().collect();
    // MAGI FIX (loop 29, B2b2): `str::lines` gives no line for a last line that is empty, so a
    // block ending in one (a gap unit's trailing blank line) left it in no piece; the block's own
    // span counts its lines, and a piece past the text's end holds empty content.
    let total = block
        .end_line
        .checked_sub(block.start_line)
        .and_then(|span| span.checked_add(1))
        .unwrap_or_else(|| u32::try_from(lines.len()).unwrap_or(u32::MAX));
    let base = block.start_line.saturating_sub(1);
    // MAGI FIX (S6 loop 19, B2a-6): the shares are taken by binary search, which needs the
    // changed lines sorted; a unit built by a caller with them unsorted gave pieces the wrong
    // lines. The extractors' units are strictly increasing (sorted, no duplicates), so the copy is
    // made only when they are not; a sorted list with duplicates is copied too, and its pieces'
    // shares come out deduplicated.
    let changed: Cow<'_, [u32]> = if block.changed_lines.is_sorted_by(|a, b| a < b) {
        Cow::Borrowed(&block.changed_lines)
    } else {
        let mut sorted = block.changed_lines.clone();
        sorted.sort_unstable();
        sorted.dedup();
        Cow::Owned(sorted)
    };
    let piece = |kind: UnitKind, name: String, first: u32, last: u32| SemanticUnit {
        kind,
        name,
        file: block.file.clone(),
        start_line: first.saturating_add(base),
        end_line: last.saturating_add(base),
        content: lines
            .get(first.saturating_sub(1) as usize..(last as usize).min(lines.len()))
            .unwrap_or(&[])
            .join("\n"),
        changed_lines: lines_in_range(
            &changed,
            first.saturating_add(base),
            last.saturating_add(base),
        )
        .to_vec(),
    };
    let ranges: Vec<(u32, u32)> = members.iter().map(|m| (m.2, m.3)).collect();
    // MAGI FIX (B2a A4): every line is changed here, so only the orphans are needed; taking
    // them from `ChangedLines::All.assign` built and dropped a copy of every member's lines.
    let orphans = uncovered_lines(&ranges, total);
    // MAGI FIX (B2a 4): the gaps were built as units, their content joined, then joined again
    // as pieces; only their ranges are taken now.
    let gaps = gap_ranges(&ranges, orphans, total);
    let mut parts: Vec<SemanticUnit> = members
        .into_iter()
        .map(|(kind, name, first, last)| {
            // MAGI FIX (B2a 1): a module's or a namespace's functions are free functions; only a
            // type's block (an impl, a class, a trait) holds methods.
            let kind = if kind == UnitKind::Function && block.kind.holds_methods() {
                UnitKind::Method
            } else {
                kind
            };
            piece(kind, name, first, last)
        })
        .chain(
            gaps.into_iter()
                .map(|(first, last, _)| piece(block.kind, block.name.clone(), first, last)),
        )
        .collect();
    parts.sort_by_key(|u| u.start_line);
    parts
}

/// The lines [`LanguageExtractor::extract_units`] treats as changed.
///
/// # Examples
///
/// ```
/// use magi_rs::review::languages::{ChangedLines, LanguageExtractor, LanguageRegistry};
///
/// let registry = LanguageRegistry::new();
/// let rust = registry.get("a.rs").expect("registered");
/// let units = rust.extract_units("fn f() {\n    x();\n}\n", "a.rs", ChangedLines::All);
/// assert_eq!(units.len(), 1);
/// ```
#[derive(Debug, Clone, Copy)]
pub enum ChangedLines<'a> {
    /// Every line of the file (a file reviewed whole), without materializing them.
    All,
    /// Only these lines (1-based).
    Only(&'a HashSet<u32>),
}

impl<'a> From<&'a HashSet<u32>> for ChangedLines<'a> {
    fn from(lines: &'a HashSet<u32>) -> Self {
        Self::Only(lines)
    }
}

impl ChangedLines<'_> {
    /// Whether no line is changed. [`ChangedLines::All`] is never empty, even for an empty file
    /// (which has no line to give out).
    pub fn is_empty(&self) -> bool {
        match self {
            Self::All => false,
            Self::Only(lines) => lines.is_empty(),
        }
    }

    /// Hands the changed lines out to the constructs and the gaps between them.
    ///
    /// # Arguments
    ///
    /// * `ranges` - `(start, end)` line ranges (1-based, inclusive) of the constructs, sorted by
    ///   start and disjoint, as the extractors detect them.
    /// * `total` - Line count of the file: [`ChangedLines::All`] means `1..=total`.
    ///
    /// # Returns
    ///
    /// The sorted changed lines of each range, in the order of `ranges`, and the changed lines
    /// outside every range (the orphans, sorted). O(c log c + c log r) for
    /// [`ChangedLines::Only`] with c lines and r ranges, O(total) for [`ChangedLines::All`].
    pub(crate) fn assign(&self, ranges: &[(u32, u32)], total: u32) -> (Vec<Vec<u32>>, Vec<u32>) {
        match self {
            Self::Only(set) => {
                let mut sorted: Vec<u32> = set.iter().copied().collect();
                sorted.sort_unstable();
                let shares = ranges
                    .iter()
                    .map(|&(start, end)| lines_in_range(&sorted, start, end).to_vec())
                    .collect();
                let orphans = sorted
                    .into_iter()
                    .filter(|&line| {
                        let next = ranges.partition_point(|&(start, _)| start <= line);
                        next.checked_sub(1)
                            .and_then(|i| ranges.get(i))
                            .is_none_or(|&(_, end)| end < line)
                    })
                    .collect();
                (shares, orphans)
            }
            Self::All => {
                let shares = ranges
                    .iter()
                    .map(|&(start, end)| (start..=end.min(total)).collect())
                    .collect();
                (shares, uncovered_lines(ranges, total))
            }
        }
    }
}

/// The lines of `1..=total` outside every range, sorted: the orphans of
/// [`ChangedLines::All`].
///
/// # Arguments
///
/// * `ranges` - `(start, end)` line ranges (1-based, inclusive), sorted by start and disjoint.
/// * `total` - Line count of the file.
///
/// # Returns
///
/// The uncovered lines, in order. O(total + r) for r ranges.
fn uncovered_lines(ranges: &[(u32, u32)], total: u32) -> Vec<u32> {
    let mut orphans = Vec::new();
    let mut next = 1u32;
    for &(start, end) in ranges {
        orphans.extend(next..start.min(total.saturating_add(1)));
        next = next.max(end.saturating_add(1));
    }
    orphans.extend(next..=total);
    orphans
}

/// Enum dispatch for language extractors.
///
/// Each variant wraps a concrete extractor. The enum delegates
/// [`LanguageExtractor`] methods to the inner type via match arms.
/// This avoids `Box<dyn>` and is trivially [`Clone`]-able. The brace-family extractor is
/// boxed: its keyword tables make it some 200 bytes, against none for Python, and each
/// registered extension holds one.
// MAGI FIX (S6 loop 18, B2b-5): boxed when the per-language word list grew the extractor.
#[derive(Clone)]
pub enum ExtractorKind {
    /// Brace-delimited languages (Rust, C, C++, Go, Java, JS, TS).
    BraceFamily(Box<brace_family::BraceFamilyExtractor>),
    /// Indentation-delimited (Python).
    Python(python::PythonExtractor),
}

impl LanguageExtractor for ExtractorKind {
    fn language_id(&self) -> &str {
        match self {
            Self::BraceFamily(e) => e.language_id(),
            Self::Python(e) => e.language_id(),
        }
    }

    fn extensions(&self) -> &[&str] {
        match self {
            Self::BraceFamily(e) => e.extensions(),
            Self::Python(e) => e.extensions(),
        }
    }

    fn extract_units<'a>(
        &self,
        content: &str,
        file_path: &str,
        changed_lines: impl Into<ChangedLines<'a>>,
    ) -> Vec<SemanticUnit> {
        let changed_lines = changed_lines.into();
        match self {
            Self::BraceFamily(e) => e.extract_units(content, file_path, changed_lines),
            Self::Python(e) => e.extract_units(content, file_path, changed_lines),
        }
    }

    fn split_block(&self, unit: &SemanticUnit) -> Vec<SemanticUnit> {
        match self {
            Self::BraceFamily(e) => e.split_block(unit),
            Self::Python(e) => e.split_block(unit),
        }
    }

    fn test_path_role(&self, path: &str) -> TestPathRole {
        match self {
            Self::BraceFamily(e) => e.test_path_role(path),
            Self::Python(e) => e.test_path_role(path),
        }
    }

    fn test_base_name(&self, test_path: &str) -> Option<String> {
        match self {
            Self::BraceFamily(e) => e.test_base_name(test_path),
            Self::Python(e) => e.test_base_name(test_path),
        }
    }

    fn candidate_test_paths(&self, code_path: &str) -> Vec<String> {
        match self {
            Self::BraceFamily(e) => e.candidate_test_paths(code_path),
            Self::Python(e) => e.candidate_test_paths(code_path),
        }
    }

    fn is_test_unit(&self, unit: &SemanticUnit) -> bool {
        match self {
            Self::BraceFamily(e) => e.is_test_unit(unit),
            Self::Python(e) => e.is_test_unit(unit),
        }
    }

    fn has_assertion(&self, text: &str) -> bool {
        match self {
            Self::BraceFamily(e) => e.has_assertion(text),
            Self::Python(e) => e.has_assertion(text),
        }
    }

    fn imported_modules(&self, text: &str) -> Vec<String> {
        match self {
            Self::BraceFamily(e) => e.imported_modules(text),
            Self::Python(e) => e.imported_modules(text),
        }
    }

    fn is_skipped_test(&self, text: &str) -> bool {
        match self {
            Self::BraceFamily(e) => e.is_skipped_test(text),
            Self::Python(e) => e.is_skipped_test(text),
        }
    }

    fn skipped_scopes(&self, file_text: &str) -> Vec<(u32, u32)> {
        match self {
            Self::BraceFamily(e) => e.skipped_scopes(file_text),
            Self::Python(e) => e.skipped_scopes(file_text),
        }
    }
}

impl ExtractorKind {
    /// The code-only view of `text` ([`scanner::code_only_view`]): same length in bytes and same
    /// line breaks, with every comment and the content of every literal blanked, so a call or a
    /// mark inside a comment, a string, a docstring or a template is never read as code.
    ///
    /// For a language with a test convention the rules come from that convention's table, the same
    /// view its marks and assertions are read on (one source); a language without one falls back
    /// to the rules its extractor scans with. O(bytes of `text`).
    ///
    /// # Arguments
    ///
    /// * `text` - Any text of this extractor's language.
    ///
    /// # Returns
    ///
    /// The view.
    pub(crate) fn code_only_view(&self, text: &str) -> String {
        if let Some(language) = test_conventions::TestLanguage::from_language_id(self.language_id())
        {
            return language.code_only_view(text);
        }
        let rules = match self {
            Self::BraceFamily(e) => e.lexical_rules().clone(),
            Self::Python(_) => scanner::LexicalRules::python(),
        };
        scanner::code_only_view(rules, text)
    }
}

/// Registry of language extractors, keyed by file extension.
///
/// # Examples
///
/// ```
/// use magi_rs::review::languages::LanguageRegistry;
///
/// let registry = LanguageRegistry::new();
/// assert!(registry.get("src/main.rs").is_some());
/// assert!(registry.get("unknown.xyz").is_none());
/// ```
pub struct LanguageRegistry {
    // MAGI FIX (S6 loop 18, B2a-5): a `HashMap` listed the extensions in an order that changed
    // from one process to the next; a `BTreeMap` lists them sorted, at O(log k) per lookup.
    extractors: BTreeMap<String, ExtractorKind>,
}

impl LanguageRegistry {
    /// Create a registry with all built-in extractors. Each declared extension is stored in
    /// ASCII lower case, the form [`Self::get`] looks up, so the match ignores case whatever
    /// case an extractor declares.
    ///
    /// The built-in extractors declare disjoint extensions (pinned by
    /// `the_built_in_extractors_declare_disjoint_extensions`). Were two to share one, the
    /// extractor registered later would take it, deterministically (brace-family ones in
    /// [`brace_family::all_extractors`] order, then Python); that test fails first, so a new
    /// extractor cannot displace another in silence.
    pub fn new() -> Self {
        // MAGI FIX (B2a 2): the lookup lowercases the path's extension; the stored keys are
        // lowercased too, so the two sides never depend on how an extractor spells them.
        let mut registry = Self {
            extractors: BTreeMap::new(),
        };

        // Register brace-family extractors
        for extractor in brace_family::all_extractors() {
            for ext in extractor.extensions() {
                registry.extractors.insert(
                    ext.to_ascii_lowercase(),
                    ExtractorKind::BraceFamily(Box::new(extractor.clone())),
                );
            }
        }

        // Register Python
        let py = python::PythonExtractor;
        for ext in py.extensions() {
            registry
                .extractors
                .insert(ext.to_ascii_lowercase(), ExtractorKind::Python(py));
        }

        registry
    }

    /// File extensions (without the dot) that have a registered extractor, in sorted order.
    pub fn extensions(&self) -> impl Iterator<Item = &str> {
        self.extractors.keys().map(String::as_str)
    }

    /// Get the extractor for a file path, or `None` for unknown extensions. The extension is
    /// matched ignoring its ASCII case (`A.RS` is Rust), as [`detect_language`] does, and read
    /// the same way ([`file_extension`]): a name without a dot, or whose only dot leads it
    /// (`rs`, `.rs`), has none.
    ///
    /// [`detect_language`]: crate::review::context::detect_language
    /// [`file_extension`]: crate::review::context::file_extension
    pub fn get(&self, file_path: &str) -> Option<&ExtractorKind> {
        // MAGI FIX (S6 loop 4): an upper-case extension lost its extractor.
        // MAGI FIX (S6 loop 6): a name without a dot was taken whole as its extension.
        // MAGI FIX (S6 loop 17, B1-1): one reading of the extension, shared with the label.
        let ext = crate::review::context::file_extension(file_path)?;
        self.extractors.get(&ext.to_ascii_lowercase())
    }
}

impl Default for LanguageRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// The narrowest unit of `units` that holds `line`.
///
/// Extractors give top-level units only, so a nested list is built by the caller (a block and
/// the pieces [`LanguageExtractor::split_block`] cuts from it). Among the units that hold the
/// line the one with the smallest span wins; on a tie the first in `units` does.
///
/// # Arguments
///
/// * `units` - The candidate units, in any order.
/// * `line` - A 1-based line number.
///
/// # Returns
///
/// The narrowest unit holding `line`, or `None` when no unit does. O(n) for n units.
pub fn enclosing_unit(units: &[SemanticUnit], line: u32) -> Option<&SemanticUnit> {
    units
        .iter()
        .filter(|u| (u.start_line..=u.end_line).contains(&line))
        .min_by_key(|u| u.end_line.saturating_sub(u.start_line))
}

/// The changed lines of `sorted` that fall in `start..=end`.
///
/// Extractors call it once per construct with the changed lines sorted once, so a whole file
/// (every line changed) costs O(c log n + n) for c constructs and n lines instead of O(c × n).
///
/// # Arguments
///
/// * `sorted` - Changed lines, sorted ascending and without repeats.
/// * `start` - First line of the range (1-based, inclusive).
/// * `end` - Last line of the range (1-based, inclusive).
///
/// # Returns
///
/// The sub-slice of `sorted` inside the range, empty when none is.
pub(crate) fn lines_in_range(sorted: &[u32], start: u32, end: u32) -> &[u32] {
    let lo = sorted.partition_point(|&l| l < start);
    let hi = sorted.partition_point(|&l| l <= end).max(lo);
    sorted.get(lo..hi).unwrap_or(&[])
}

/// The fallback units of the changed lines no construct holds: one [`UnitKind::TopLevel`] unit
/// per gap between constructs that holds orphans, spanning that whole gap and nothing else.
///
/// A gap runs from the line after the previous construct (or line 1) to the line before the
/// next one (or the last line), so a fallback unit never holds a construct and a file split by
/// units keeps each unit as small as its source allows.
///
/// # Arguments
///
/// * `lines` - The file's lines.
/// * `file_path` - Path to the file.
/// * `constructs` - `(start, end)` line ranges (1-based, inclusive) of the file's constructs,
///   sorted by start and disjoint.
/// * `orphans` - Changed lines outside every construct; a 0, or a line past the last one, names
///   no line of the file and is ignored, as [`fallback_extract`] ignores it.
///
/// # Returns
///
/// The units, in line order. O(o log o + o log c) for o orphans and c constructs.
pub(crate) fn gap_units(
    lines: &[&str],
    file_path: &str,
    constructs: &[(u32, u32)],
    orphans: Vec<u32>,
) -> Vec<SemanticUnit> {
    let total = u32::try_from(lines.len()).unwrap_or(u32::MAX);
    gap_ranges(constructs, orphans, total)
        .into_iter()
        .map(|(first, last, changed_lines)| SemanticUnit {
            kind: UnitKind::TopLevel,
            name: format!("lines {first}-{last}"),
            file: file_path.to_string(),
            start_line: first,
            end_line: last,
            content: lines
                .get(first.saturating_sub(1) as usize..(last as usize).min(lines.len()))
                .unwrap_or(&[])
                .join("\n"),
            changed_lines,
        })
        .collect()
}

/// The gaps between constructs that hold orphans, as [`gap_units`] spans them, without their
/// content: `(first, last, orphans)`, lines 1-based and inclusive, the orphans sorted. Shared by
/// [`gap_units`] and [`split_into_members`], which builds each piece's content once.
///
/// # Arguments
///
/// * `constructs` - `(start, end)` line ranges (1-based, inclusive), sorted by start and
///   disjoint.
/// * `orphans` - Changed lines outside every construct; a 0, or a line past `total`, is ignored.
/// * `total` - Line count of the text.
///
/// # Returns
///
/// The gaps, in line order. O(o log o + o log c) for o orphans and c constructs.
fn gap_ranges(
    constructs: &[(u32, u32)],
    mut orphans: Vec<u32>,
    total: u32,
) -> Vec<(u32, u32, Vec<u32>)> {
    orphans.sort_unstable();
    orphans.dedup();
    let mut gaps: Vec<(u32, u32, Vec<u32>)> = Vec::new();
    // MAGI FIX (S6 loop 19, B2a-1): an orphan 0 gave a unit ending before its start; lines are
    // 1-based, so a 0 names no line to show.
    // MAGI FIX (B2a A3): a line past the last one gave a unit ending before its start, or one
    // holding a changed line outside its range; the file has no such line to show.
    for orphan in orphans
        .into_iter()
        .filter(|line| (1..=total).contains(line))
    {
        let next = constructs.partition_point(|&(start, _)| start <= orphan);
        let first = next
            .checked_sub(1)
            .and_then(|i| constructs.get(i))
            .map_or(1, |&(_, end)| end.saturating_add(1));
        let last = constructs
            .get(next)
            .map_or(total, |&(start, _)| start.saturating_sub(1));
        match gaps.last_mut() {
            Some((f, l, changed)) if *f == first && *l == last => changed.push(orphan),
            _ => gaps.push((first, last, vec![orphan])),
        }
    }
    gaps
}

/// Lines of context [`fallback_extract`] keeps on each side of a changed line.
const FALLBACK_CONTEXT_LINES: u32 = 20;

/// Create fallback semantic units for changed lines in unknown file types.
///
/// Each changed line gets a window of ±`FALLBACK_CONTEXT_LINES` (20) lines, clamped to the file;
/// windows that overlap or touch merge, so each `TopLevel` unit holds its changes and their
/// context, never the unchanged stretch between two distant changes.
///
/// # Arguments
///
/// * `content` - Full file content.
/// * `file_path` - Path to the file.
/// * `changed_lines` - Set of changed line numbers.
///
/// # Returns
///
/// The units in line order, each with its changed lines sorted; empty when nothing changed.
/// A changed line past the file's last line, or 0, is left out: the file has no such line to show.
/// O(c log c + n) for c changed lines and n lines of the file.
pub fn fallback_extract(
    content: &str,
    file_path: &str,
    changed_lines: &HashSet<u32>,
) -> Vec<SemanticUnit> {
    let lines: Vec<&str> = content.lines().collect();
    let total = u32::try_from(lines.len()).unwrap_or(u32::MAX);
    // MAGI FIX (S6 loop 18, B2a-4): a changed line past the last line opened a window whose
    // start fell after its end; a line the file does not have has nothing to show.
    // MAGI FIX (S6 loop 19, B2a-1): so did line 0, which lines (1-based) never are.
    let mut sorted: Vec<u32> = changed_lines
        .iter()
        .copied()
        .filter(|line| (1..=total).contains(line))
        .collect();
    sorted.sort_unstable();

    // MAGI FIX (S6 loop 3): one window per change, merged when they overlap or touch, instead of
    // one span from the first change to the last.
    let mut windows: Vec<(u32, u32, Vec<u32>)> = Vec::new();
    for line in sorted {
        let start = line.saturating_sub(FALLBACK_CONTEXT_LINES).max(1);
        let end = line.saturating_add(FALLBACK_CONTEXT_LINES).min(total);
        match windows.last_mut() {
            Some((_, last_end, changed)) if last_end.saturating_add(1) >= start => {
                *last_end = (*last_end).max(end);
                changed.push(line);
            }
            _ => windows.push((start, end, vec![line])),
        }
    }

    windows
        .into_iter()
        .map(|(start, end, changed)| SemanticUnit {
            kind: UnitKind::TopLevel,
            name: format!("lines {start}-{end}"),
            file: file_path.to_string(),
            start_line: start,
            end_line: end,
            content: lines
                .get(start.saturating_sub(1) as usize..(end as usize).min(lines.len()))
                .unwrap_or(&[])
                .join("\n"),
            changed_lines: changed,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One row of T-S35: (path, expected role, expected base name).
    const PATH_ROWS: &[(&str, TestPathRole, Option<&str>)] = &[
        ("tests/foo.rs", TestPathRole::Test, Some("foo")),
        ("src/foo.rs", TestPathRole::Code, None),
        ("tests/test_foo.py", TestPathRole::Test, Some("foo")),
        ("pkg/foo_test.py", TestPathRole::Test, Some("foo")),
        (
            "tests/unit/test_audit_fidelity.py",
            TestPathRole::Test,
            Some("audit_fidelity"),
        ),
        ("tests/conftest.py", TestPathRole::Infrastructure, None),
        ("tests/__init__.py", TestPathRole::Infrastructure, None),
        (
            "tests/support/helpers.py",
            TestPathRole::Infrastructure,
            None,
        ),
        ("tests/fixtures/data.py", TestPathRole::Infrastructure, None),
        ("foo_test.go", TestPathRole::Test, Some("foo")),
        (
            "src/test/java/a/FooTest.java",
            TestPathRole::Test,
            Some("Foo"),
        ),
        ("src/luhn/TestLuhn.java", TestPathRole::Test, Some("Luhn")),
        (
            "src/a/PrimeGenerator_Test.java",
            TestPathRole::Test,
            Some("PrimeGenerator"),
        ),
        ("lib/foo.test.ts", TestPathRole::Test, Some("foo")),
        ("lib/foo.spec.js", TestPathRole::Test, Some("foo")),
        ("lib/__tests__/foo.ts", TestPathRole::Test, Some("foo")),
        ("test/test_ring.c", TestPathRole::Test, Some("ring")),
        (
            "test/utest_rm_hashmap.cpp",
            TestPathRole::Test,
            Some("rm_hashmap"),
        ),
        ("tests/main.cc", TestPathRole::Test, Some("main")),
        ("TESTS/foo.rs", TestPathRole::Code, None), // case-sensitive, [PM-C16]
        // [CP2-1-C1] Patterns of REQ-T01 that had no row of their own.
        ("tests/foo.py", TestPathRole::Test, Some("foo")), // Python `tests/**`, no mark in the name
        ("test/a/Foo.java", TestPathRole::Test, Some("Foo")), // Java `test/**`, class not named as a test
        ("src/ring_test.c", TestPathRole::Test, Some("ring")), // C `*_test.*`
        ("src/ring_test.cpp", TestPathRole::Test, Some("ring")), // C++ `*_test.*`
        ("test/ring.c", TestPathRole::Test, Some("ring")),    // C `test/**`, no mark in the name
        // [CP2-1-C1] `\` is not a separator ([PM-C16]): a directory convention never matches through it.
        ("tests\\foo.rs", TestPathRole::Code, None),
        ("lib\\__tests__\\foo.ts", TestPathRole::Code, None),
        // [CP2-2-C14] A mark alone, outside any test directory: `test_*.py`, C `test_*` and Java `*Test.java` were
        // proven only together with a directory convention, so a directory-only rule passed them all.
        ("src/test_foo.py", TestPathRole::Test, Some("foo")),
        ("src/test_ring.c", TestPathRole::Test, Some("ring")),
        // [CP2-6-C2] `utest_*` as a mark of its own, outside any test directory, like `test_*` above.
        ("src/utest_ring.c", TestPathRole::Test, Some("ring")),
        ("src/a/FooTest.java", TestPathRole::Test, Some("Foo")),
        // [CP2-3-C2] `tests/**` is recursive (REQ-T01): a matcher that only accepts one level passed every row above.
        ("tests/unit/foo.rs", TestPathRole::Test, Some("foo")),
        ("tests/unit/foo.py", TestPathRole::Test, Some("foo")),
        // [CP2-4-C11] Java `src/test/**` with a plain class name: the only `src/test` row had the `*Test` mark too.
        ("src/test/java/a/Foo.java", TestPathRole::Test, Some("Foo")),
        // [Loop3 2B L8] A JS/TS mark counts only right before the last extension, as Jest `*.(test|spec).[jt]s`.
        ("webpack.test.config.js", TestPathRole::Code, None),
        (
            "pay.service.spec.ts",
            TestPathRole::Test,
            Some("pay.service"),
        ),
    ];
    // [CP2-1-C1] The rename row of T-S35 cannot live in a path-only table (the role of a path does not depend on
    // where it came from): it is T3's `a_renamed_test_associates_by_its_new_path`.

    #[test]
    fn every_test_path_convention_has_its_role_and_base_name() {
        let reg = LanguageRegistry::new();
        for (path, role, base) in PATH_ROWS {
            let ex = reg.get(path).expect("a known extension");
            assert_eq!(ex.test_path_role(path), *role, "role of {path}");
            assert_eq!(ex.test_base_name(path).as_deref(), *base, "base of {path}");
        }
    }

    #[test]
    fn a_file_without_an_extractor_has_no_test_convention() {
        // T-S11: a language with no extractor gets no convention; T3 turns that into Undetermined.
        let reg = LanguageRegistry::new();
        assert!(reg.get("notes.txt").is_none());
    }

    #[test]
    fn every_registered_extension_declares_its_candidate_test_paths() {
        // [CP2-3-C3] T-S11, the other reading: an extractor that kept the trait defaults would give no candidate
        // path, so «no hay» (REQ-T14) would be vacuous for its units. Every extension registered today belongs to a
        // language with a convention (REQ-T01); this pins it, so an extractor added later without one turns this red
        // instead of reaching NO_TEST_FOUND_NOTE. T3 declares the state of such a unit: Undetermined.
        // [CP2-4-C13] If this is red in Green because a registered language legitimately has no convention, the
        // conflict is escalated to the user; it is never solved by inventing candidate paths (REQ-T01).
        let reg = LanguageRegistry::new();
        let exts: Vec<String> = reg.extensions().map(str::to_string).collect();
        assert!(!exts.is_empty(), "fixture: the registry has extractors");
        for ext in exts {
            let path = format!("src/foo.{ext}");
            let ex = reg.get(&path).expect("registered");
            assert!(
                !ex.candidate_test_paths(&path).is_empty(),
                "{path}: no candidate test path"
            );
        }
    }

    #[test]
    fn candidate_test_paths_follow_each_convention() {
        let reg = LanguageRegistry::new();
        let cands = |p: &str| reg.get(p).expect("known").candidate_test_paths(p);
        assert!(cands("src/foo.rs").contains(&"tests/foo.rs".to_string()));
        // [Loop2 L4] A `mod.rs` is named by its folder, and a crate's `tests/` sits beside its own `src/` (Cargo's
        // package layout), not at the repository root.
        assert_eq!(cands("src/pay/mod.rs"), vec!["tests/pay.rs".to_string()]);
        assert_eq!(
            cands("crates/a/src/x.rs"),
            vec!["crates/a/tests/x.rs".to_string()]
        );
        assert_eq!(
            cands("crates/a/src/pay/mod.rs"),
            vec!["crates/a/tests/pay.rs".to_string()]
        );
        assert_eq!(
            cands("crates/a/src/net/http.rs"),
            vec!["crates/a/tests/http.rs".to_string()]
        );
        assert_eq!(cands("lib/x.rs"), vec!["tests/x.rs".to_string()]);
        assert!(cands("mod.rs").is_empty(), "a root mod.rs names no module");
        // [Loop2 review M2] A `mod.rs` right under `src/` would name the module `src`: no candidate.
        assert!(cands("src/mod.rs").is_empty(), "src/mod.rs names no module");
        assert!(
            cands("crates/a/src/mod.rs").is_empty(),
            "nor does a crate's src/mod.rs"
        );
        // [CP2-12-C9] `tests/unit/` is a fixed row of the Python table (the layout REQ-T01 observed in the user's
        // projects, AI-Tarot); candidates are a pure function of the path, never a directory walk.
        assert!(cands("src/pkg/audit.py").contains(&"tests/unit/test_audit.py".to_string()));
        assert!(cands("src/pkg/audit.py").contains(&"tests/test_audit.py".to_string()));
        assert!(cands("pkg/foo.go").contains(&"pkg/foo_test.go".to_string()));
        assert!(
            cands("src/main/java/a/Foo.java").contains(&"src/test/java/a/FooTest.java".to_string())
        );
        assert!(cands("lib/foo.ts").contains(&"lib/foo.test.ts".to_string()));
        // Deterministic and free of duplicates.
        let c = cands("src/pkg/audit.py");
        // [PM-P-C4] `Vec::dedup` only drops adjacent repeats; a set sees every repeat.
        let distinct: std::collections::BTreeSet<&String> = c.iter().collect();
        assert_eq!(distinct.len(), c.len(), "no candidate twice: {c:?}");
        assert_eq!(c, cands("src/pkg/audit.py"));
        // [CP2-2-C13] C/C++ and Java `test/**` had no candidate row (T-S35: a pattern without a row is untested);
        // a wrong table there gave a false «no hay» (REQ-T14) instead of reading the test.
        assert!(cands("src/ring.c").contains(&"test/test_ring.c".to_string()));
        assert!(cands("src/ring.c").contains(&"tests/test_ring.c".to_string()));
        assert!(cands("src/ring.c").contains(&"src/ring_test.c".to_string()));
        assert!(cands("src/ring.c").contains(&"test/utest_ring.c".to_string()));
        assert!(cands("src/ring.cpp").contains(&"src/ring_test.cpp".to_string()));
        assert!(cands("src/ring.cpp").contains(&"tests/test_ring.cpp".to_string()));
        // [CP2-6-C1] One candidate per remaining REQ-T01 naming pattern: a table that omitted any of them passed every
        // row above and gave its units a false «no hay».
        assert!(cands("src/pkg/audit.py").contains(&"src/pkg/audit_test.py".to_string()));
        assert!(cands("src/main/java/a/Foo.java")
            .contains(&"src/test/java/a/Foo_Test.java".to_string()));
        assert!(
            cands("src/main/java/a/Foo.java").contains(&"src/test/java/a/TestFoo.java".to_string())
        );
        assert!(cands("lib/foo.ts").contains(&"lib/foo.spec.ts".to_string()));
        assert!(cands("src/ring.cpp").contains(&"test/utest_ring.cpp".to_string()));
        assert!(cands("src/a/Foo.java").contains(&"test/a/FooTest.java".to_string()));
        assert!(cands("src/luhn/Luhn.java").contains(&"src/luhn/TestLuhn.java".to_string())); // T-S17
                                                                                              // [CP2-8-C4] Melchior CP2-8: directory-only test files (no name mark) are Test roles in PATH_ROWS, so they are
                                                                                              // candidates too; without them a unit whose only test is `tests/audit.py` got a false «no hay».
        assert!(cands("src/pkg/audit.py").contains(&"tests/audit.py".to_string()));
        assert!(cands("src/ring.c").contains(&"test/ring.c".to_string()));
        assert!(cands("src/ring.c").contains(&"tests/ring.c".to_string()));
        assert!(cands("src/main/java/a/Foo.java").contains(&"src/test/java/a/Foo.java".to_string()));
        assert!(cands("src/a/Foo.java").contains(&"test/a/Foo.java".to_string()));
        // [CP2-2-C13] Every candidate is, by definition, a path the convention maps back to the code file (REQ-T02):
        // a test path whose base name is the code file's stem. This holds for any row a Green adds.
        for code in [
            "src/foo.rs",
            "src/pkg/audit.py",
            "pkg/foo.go",
            "src/main/java/a/Foo.java",
            "src/a/Foo.java",
            "lib/foo.ts",
            "src/ring.c",
            "src/ring.cpp",
        ] {
            let stem = code
                .rsplit('/')
                .next()
                .and_then(|f| f.split('.').next())
                .expect("a file name");
            let ex = reg.get(code).expect("known");
            for c in cands(code) {
                assert_eq!(
                    ex.test_path_role(&c),
                    TestPathRole::Test,
                    "{c} (candidate of {code}) is a test path"
                );
                assert_eq!(
                    ex.test_base_name(&c).as_deref(),
                    Some(stem),
                    "{c} maps back to {code}"
                );
            }
        }
    }

    #[test]
    fn a_code_path_that_is_not_a_plain_repository_path_has_no_candidates() {
        // [CP2-10-C1] Caspar CP2-10 (security): a path with `..` from a crafted diff must not turn into a candidate
        // read outside the repository (`src/../etc/foo.py` → `tests/../etc/…`).
        let reg = LanguageRegistry::new();
        for p in [
            "src/../etc/foo.py",
            "../foo.py",
            "/abs/foo.py",
            "src/./foo.py",
            "src\\foo.py",
            concat!("src/", "/foo.py"),
        ] {
            // `concat!` builds the double slash: a literal double slash reads as a comment to the plan checker.
            assert!(
                reg.get(p)
                    .expect("known")
                    .candidate_test_paths(p)
                    .is_empty(),
                "{p}"
            );
        }
    }

    /// (path, source, expected test-unit names in order, expected names that assert).
    const UNIT_ROWS: &[(&str, &str, &[&str], &[&str])] = &[
        ("a.rs", "fn parse() {}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn parses() { assert_eq!(super::parse(), ()); }\n    #[test]\n    fn smoke() { super::parse(); }\n}\n",
            &["parses", "smoke"], &["parses"]),
        ("test_t.py", "def helper():\n    pass\n\ndef test_pay():\n    assert pay(1) == 2\n\nclass TestPay:\n    def test_zero(self):\n        self.assertEqual(pay(0), 0)\n",
            &["test_pay", "test_zero"], &["test_pay", "test_zero"]),
        ("a_test.go", "func TestPay(t *testing.T) {\n    if Pay(1) != 2 { t.Error(\"x\") }\n}\nfunc helper() {}\n",
            &["TestPay"], &["TestPay"]),
        ("FooTest.java", "class FooTest {\n  @Test\n  void pays() { assertEquals(2, Foo.pay(1)); }\n  void helper() {}\n}\n",
            &["pays"], &["pays"]),
        // [CP2-5-C4] REQ-T16 a: a bare `it(`/`test(` outside any `describe`. If the brace extractor does not yield a
        // top-level call block as a unit, the dry run measures it and the decision goes to the user, as with RD2-U1.
        // [RD6-U1] Measured (sixth dry run): with each call on ONE line, as below, the extractor yields a single
        // `TopLevel` fallback unit `lines 1-2` and no `it`/`test` unit, so no T1 Green can pass this row; with the
        // same calls spread over several lines it yields `it` (Function, lines 1-3) and `test` (Function, lines 4-6).
        // [CP2-5-C13] Decided by the user (RD6-U1 = B, U19): T1 changes the JS/TS brace extractor so the one-line
        // form is a unit too; the row stays as written and is now satisfiable.
        ("bar.test.ts", "it('pays', () => { expect(pay(1)).toBe(2); });\ntest('zero', () => { pay(0); });\n",
            &["it", "test"], &["it"]),
        ("foo.test.ts", "describe('pay', () => {\n  it('pays', () => { expect(pay(1)).toBe(2); });\n});\n",
            &["describe"], &["describe"]), // [RD2-D1] decision A: the brace extractor names the block
        ("main.cc", "#include \"my_lib.h\"\nTEST_CASE(\"factorial\", \"[f]\") {\n  REQUIRE(factorial(0) == 1);\n}\n",
            &["TEST_CASE"], &["TEST_CASE"]), // [RD2-D1] decision A
        // L4 (iteration 8): the parameterized, typed and fixture forms of GoogleTest and Catch2 are test units too; a
        // unit tested only through them got a false "no test" note.
        ("tests/codec_test.cpp", "TEST_P(CodecTest, RoundTrip) {\n  EXPECT_EQ(decode(encode(1)), 1);\n}\n",
            &["TEST_P"], &["TEST_P"]),
        ("tests/codec_test.cpp", "TYPED_TEST(CodecTest, RoundTrip) {\n  EXPECT_EQ(decode(encode(1)), 1);\n}\n",
            &["TYPED_TEST"], &["TYPED_TEST"]),
        ("tests/codec_test.cpp", "TYPED_TEST_P(CodecTest, RoundTrip) {\n  EXPECT_EQ(decode(encode(1)), 1);\n}\n",
            &["TYPED_TEST_P"], &["TYPED_TEST_P"]),
        ("tests/codec_test.cpp", "TEST_CASE_METHOD(Fixture, \"trip\", \"[codec]\") {\n  REQUIRE(trip(1) == 1);\n}\n",
            &["TEST_CASE_METHOD"], &["TEST_CASE_METHOD"]),
        ("tests/codec_test.cpp", "TEMPLATE_TEST_CASE(\"trip\", \"[codec]\", int, float) {\n  REQUIRE(trip(1) == 1);\n}\n",
            &["TEMPLATE_TEST_CASE"], &["TEMPLATE_TEST_CASE"]),
        // L2 (MAGI Loop 2 iteration 5): Jest, Mocha and Vitest collect only from test files, so a top-level call in a
        // production file is code, as a `test_*` in a production Python file is.
        ("src/app.js", "test('x', () => { expect(f()).toBe(1); });\n", &[], &[]),
        ("src/app.ts", "describe('x', () => {\n  it('y', () => { expect(f()).toBe(1); });\n});\n", &[], &[]),
        ("src/app.test.js", "test('x', () => { expect(f()).toBe(1); });\n", &["test"], &["test"]),
    ];

    /// [RD2-D1] The units the association looks at: each top-level unit, or its `split_block` pieces
    /// when it is a block (a Rust `mod tests`, a Python or Java test class).
    fn units_one_level_down(ex: &ExtractorKind, src: &str, path: &str) -> Vec<SemanticUnit> {
        let mut out = Vec::new();
        for unit in ex.extract_units(src, path, ChangedLines::All) {
            let pieces = ex.split_block(&unit);
            if pieces.is_empty() {
                out.push(unit);
            } else {
                out.extend(pieces);
            }
        }
        out
    }

    #[test]
    fn test_units_and_assertions_are_recognized_per_language() {
        let reg = LanguageRegistry::new();
        for (path, src, units, asserting) in UNIT_ROWS {
            let ex = reg.get(path).expect("known");
            let all = units_one_level_down(ex, src, path); // [RD2-D1]
            let tests: Vec<&SemanticUnit> = all.iter().filter(|u| ex.is_test_unit(u)).collect();
            let names: Vec<&str> = tests.iter().map(|u| u.name.as_str()).collect();
            assert_eq!(&names, units, "test units of {path}");
            let with: Vec<&str> = tests
                .iter()
                .filter(|u| ex.has_assertion(&u.content))
                .map(|u| u.name.as_str())
                .collect();
            assert_eq!(&with, asserting, "asserting units of {path}");
        }
    }

    /// [Loop2 D11] The REQ-T16 a/b marks the first tables left out, one row per language: (path, text, test units,
    /// asserting test units), counted one level down. Each row also holds forms that must not count: Rust
    /// `#[tokio::main]` and `#[rstest_reuse::template]`, Java `@Tested`, C/C++ `static_assert(` and `my_assert(`.
    const EXTENDED_MARK_ROWS: &[(&str, &str, usize, usize)] = &[
        ("a.rs", "#[cfg(test)]\nmod tests {\n    #[tokio::test]\n    async fn a() { assert!(f().await); }\n    #[tokio::test(flavor = \"multi_thread\")]\n    async fn b() { assert!(f().await); }\n    #[async_std::test]\n    async fn c() { assert!(f().await); }\n    #[rstest]\n    fn d() { assert!(g()); }\n    #[test_case(1 ; \"one\")]\n    fn e(x: u32) { assert!(h(x)); }\n    #[tokio::main]\n    async fn m() { assert!(true); }\n    #[rstest_reuse::template]\n    fn t() { assert!(true); }\n}\n",
            5, 5),
        ("FooTest.java", "class FooTest {\n  @ParameterizedTest\n  @ValueSource(strings = \"1\")\n  void a(String x) { assertEquals(1, f(x)); }\n  @RepeatedTest(3)\n  void b() { assertTrue(f(\"1\") > 0); }\n  @TestFactory\n  Object c() { assertTrue(f(\"1\") > 0); return null; }\n  @TestTemplate\n  void d() { assertTrue(f(\"1\") > 0); }\n  @Tested\n  void e() { assertTrue(true); }\n}\n",
            4, 4),
        ("baz.test.ts", "it.only('a', () => {\n  expect(f()).toBe(1);\n});\ntest.only('b', () => {\n  expect(f()).toBe(1);\n});\ndescribe.only('c', () => {\n  it('d', () => {\n    expect(f()).toBe(1);\n  });\n});\n",
            3, 3),
        ("main.cc", "TEST_CASE(\"a\") {\n  assert(f() == 1);\n}\nTEST_CASE(\"b\") {\n  static_assert(sizeof(int) == 4);\n  my_assert(f());\n}\n",
            2, 1),
        ("main.c", "TEST_CASE(\"a\") {\n  assert (f() == 1);\n}\nTEST_CASE(\"b\") {\n  my_assert(f());\n}\n",
            2, 1),
    ];

    #[test]
    fn the_extended_test_and_assertion_marks_count() {
        let reg = LanguageRegistry::new();
        // Every row is measured before failing, so one run shows each language's verdict.
        let mut wrong = Vec::new();
        for (path, src, units, asserting) in EXTENDED_MARK_ROWS {
            let ex = reg.get(path).expect("known");
            let all = units_one_level_down(ex, src, path);
            let tests: Vec<&SemanticUnit> = all.iter().filter(|u| ex.is_test_unit(u)).collect();
            let with = tests
                .iter()
                .filter(|u| ex.has_assertion(&u.content))
                .count();
            if (tests.len(), with) != (*units, *asserting) {
                let names: Vec<&str> = tests.iter().map(|u| u.name.as_str()).collect();
                wrong.push(format!(
                    "{path}: {} test units ({names:?}), {with} asserting; expected {units}, {asserting}",
                    tests.len()
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Every unit of `src` down to `depth` levels of blocks cut by `split_block`, in text order per level.
    fn units_down_to(ex: &ExtractorKind, src: &str, path: &str, depth: usize) -> Vec<SemanticUnit> {
        let mut out = Vec::new();
        let mut level = ex.extract_units(src, path, ChangedLines::All);
        for _ in 0..depth {
            let mut next = Vec::new();
            for unit in &level {
                next.extend(
                    ex.split_block(unit)
                        .into_iter()
                        .filter(|p| p.start_line != unit.start_line || p.end_line != unit.end_line),
                );
            }
            out.append(&mut level);
            level = next;
        }
        out.append(&mut level);
        out
    }

    #[test]
    fn a_rust_item_is_a_test_by_its_own_attributes_only() {
        // L3 (iteration 8): the test attributes were read anywhere in a Rust unit, so an inline production module
        // holding a `#[cfg(test)] mod tests` was itself a test unit, and a nested `#[ignore]` skipped its enclosing
        // unit. Only the attributes before the item's own body count.
        let src = "pub mod parser {\n    pub fn parse() -> bool {\n        helper()\n    }\n    #[cfg(test)]\n    mod tests {\n        #[test]\n        #[ignore]\n        fn t() {\n            assert!(super::parse());\n        }\n    }\n}\n";
        let reg = LanguageRegistry::new();
        let ex = reg.get("src/lib.rs").expect("known");
        let units = units_down_to(ex, src, "src/lib.rs", 3);
        let named = |name: &str| {
            units
                .iter()
                .find(|u| u.name == name)
                .unwrap_or_else(|| panic!("fixture: a unit named {name}: {units:#?}"))
        };
        let (parser, parse, tests, t) =
            (named("parser"), named("parse"), named("tests"), named("t"));
        assert!(
            !ex.is_test_unit(parser),
            "a production module holding a test module"
        );
        assert!(!ex.is_test_unit(parse), "a production function");
        assert!(ex.is_test_unit(tests), "the test module");
        assert!(ex.is_test_unit(t), "the test function");
        assert!(
            ex.is_skipped_test(&t.content),
            "the ignored test is skipped"
        );
        assert!(
            !ex.is_skipped_test(&tests.content),
            "a nested #[ignore] does not skip the enclosing module"
        );
        assert!(
            !ex.is_skipped_test(&parser.content),
            "nor the production module"
        );
    }

    #[test]
    fn test_detection_is_the_same_with_crlf_line_endings() {
        // Review Focus 2.
        let reg = LanguageRegistry::new();
        for (path, src, units, asserting) in UNIT_ROWS {
            let crlf = src.replace('\n', "\r\n");
            let ex = reg.get(path).expect("known");
            let all = units_one_level_down(ex, &crlf, path); // [RD2-D1]
            let tests: Vec<&SemanticUnit> = all.iter().filter(|u| ex.is_test_unit(u)).collect();
            assert_eq!(tests.len(), units.len(), "{path} with CRLF");
            assert_eq!(
                tests
                    .iter()
                    .filter(|u| ex.has_assertion(&u.content))
                    .count(),
                asserting.len(),
                "{path} assertions with CRLF"
            );
        }
    }

    #[test]
    fn imported_modules_name_repository_modules_only() {
        let reg = LanguageRegistry::new();
        let im = |p: &str, t: &str| reg.get(p).expect("known").imported_modules(t);
        // [Loop1 W2] An absolute `from X import n` names X and each X/n: n may be a module of X; a symbol falls
        // back to X through the association's suffix search.
        assert_eq!(
            im("t.py", "from pkg.audit import check\nimport os\n"),
            vec!["pkg/audit".to_string(), "pkg/audit/check".to_string()]
        );
        assert!(im("t.py", "from pkg import audit\n").contains(&"pkg/audit".to_string()));
        assert_eq!(
            im("t.py", "from pkg import audit as a, pay\n"),
            vec![
                "pkg".to_string(),
                "pkg/audit".to_string(),
                "pkg/pay".to_string()
            ]
        );
        assert_eq!(
            im(
                "t.py",
                "from pkg import (\n    audit,\n    pay as p,\n)\nimport pkg.ring\n"
            ),
            vec![
                "pkg".to_string(),
                "pkg/audit".to_string(),
                "pkg/pay".to_string(),
                "pkg/ring".to_string()
            ]
        );
        assert_eq!(im("t.py", "from pkg import *\n"), vec!["pkg".to_string()]);
        assert_eq!(
            im("main.cc", "#include \"my_lib.h\"\n#include <vector>\n"),
            vec!["my_lib".to_string()]
        );
        assert!(im("t.py", "import os\nimport json\n").is_empty()); // stdlib never associates (REQ-T02c)
                                                                    // [CP2-9-C2] The table is CPython's `sys.stdlib_module_names`, not a hand-picked few.
        assert!(im(
            "t.py",
            "import typing\nimport collections.abc\nfrom dataclasses import field\n"
        )
        .is_empty());
        // [CP2-9-C1] A relative Python import keeps its relativity; it never becomes a bare module name.
        assert_eq!(
            im("t.py", "from .audit import check\n"),
            vec!["./audit".to_string()]
        );
        assert_eq!(
            im("t.py", "from ..pkg.audit import check\n"),
            vec!["../pkg/audit".to_string()]
        );
        assert_eq!(
            im("t.py", "from . import audit\n"),
            vec!["./audit".to_string()]
        );
        // [CP2-12-C8] Rust: a nested group gives each leaf module; an alias names the module it renames.
        assert_eq!(
            im(
                "tests/a.rs",
                "use crate::{audit::{check, fix}, pay};\nuse crate::ring as r;\n"
            ),
            // [Loop4 3A L3] `crate` names the test crate: its modules sit beside the test file.
            vec![
                "./audit/check".to_string(),
                "./audit/fix".to_string(),
                "./pay".to_string(),
                "./ring".to_string()
            ]
        );
        // [CP2-1-C2] The other import forms REQ-T02b names: Rust `use`/`mod`, Java `import`, JS/TS `import`.
        assert_eq!(
            im(
                "tests/a.rs",
                "use crate::audit::check;\nmod helpers;\nuse std::fmt;\nuse super::parse;\n"
            ),
            // [Loop4 3A L3] `mod helpers;` is the test crate's own module: relative, never repository-wide.
            vec!["./audit/check".to_string(), "./helpers".to_string()]
        );
        assert_eq!(
            im(
                "FooTest.java",
                "import com.acme.Luhn;\nimport java.util.List;\n"
            ),
            vec!["com/acme/Luhn".to_string()]
        );
        assert_eq!(
            im(
                "foo.test.ts",
                "import { pay } from \"./pay\";\nimport fs from \"fs\";\n"
            ),
            // [Loop2 L2] The `./` stays: the import is relative to the test's folder, never repository-wide.
            vec!["./pay".to_string()]
        );
        // [CP2-5-C3] Python's plain import form (REQ-T02b confirms a compound prefix with it too).
        assert_eq!(
            im("t.py", "import pkg.audit\n"),
            vec!["pkg/audit".to_string()]
        );
        // A group `use` names each module of the group, in text order.
        assert_eq!(
            im("tests/a.rs", "use crate::{audit, pay};\n"),
            vec!["./audit".to_string(), "./pay".to_string()]
        );
        // An import in a comment or a string is no import; a bare JS/TS specifier is a package ([CP2-4-C10]).
        assert!(im("main.cc", "/* #include \"my_lib.h\" */\n").is_empty());
        assert!(im("t.py", "s = \"import pkg.audit\"\n").is_empty());
        assert!(im("foo.test.ts", "import pay from 'pay';\n").is_empty());
        // CRLF gives the same modules (Review Focus 2): no module name keeps a trailing carriage return.
        assert_eq!(
            im("t.py", "from pkg.audit import check\r\nimport pkg.pay\r\n"),
            vec![
                "pkg/audit".to_string(),
                "pkg/audit/check".to_string(),
                "pkg/pay".to_string()
            ]
        );
        assert_eq!(
            im("main.cc", "#include \"my_lib.h\"\r\n"),
            vec!["my_lib".to_string()]
        );
    }

    #[test]
    fn a_python_test_function_counts_only_in_a_test_file() {
        // [Loop1 I4] pytest collects `def test_*` and `class Test*` only from test files: in a production file they are
        // code. Mutation: ignore the file's role → the production rows read as tests.
        let reg = LanguageRegistry::new();
        let src = "def add(a, b):\n    return a + b\n\ndef test_add():\n    assert add(1, 1) == 2\n\nclass TestAdd:\n    def test_one(self):\n        assert add(0, 1) == 1\n";
        for (path, expected) in [
            ("src/pkg/calc.py", 0),
            ("tests/test_calc.py", 2),
            ("src/pkg/test_calc.py", 2),
        ] {
            let ex = reg.get(path).expect("python");
            let tests = ex
                .extract_units(src, path, ChangedLines::All)
                .iter()
                .filter(|u| ex.is_test_unit(u))
                .count();
            assert_eq!(tests, expected, "{path}");
        }
    }

    #[test]
    fn a_rust_assertion_macro_with_whitespace_before_its_arguments_is_an_assertion() {
        // Loop2 iter19 L1: the opener had to follow `!` directly, so `assert_eq! (a(), 1)` read as no assertion and
        // the unit got a false "contain no assertion" line.
        let reg = LanguageRegistry::new();
        let rs = reg.get("a.rs").expect("rust");
        assert!(rs.has_assertion("fn t() {\n    assert_eq! (a(), 1);\n}\n"));
        assert!(rs.has_assertion("fn t() {\n    assert!\n        (a() == 1);\n}\n"));
        // Guards: `!=` is not a macro bang, and an identifier starting with `assert` without `!` is not a macro.
        assert!(
            !rs.has_assertion("fn t() {\n    let assertion = 1;\n    if assertion != (2) {}\n}\n")
        );
        assert!(!rs.has_assertion("fn t() {\n    assert_ok (a());\n}\n"));
    }

    #[test]
    fn an_assertion_mark_in_a_comment_does_not_count() {
        // REQ-T16 b: an assertion is code, not a mention.
        let reg = LanguageRegistry::new();
        let py = reg.get("t.py").expect("python");
        assert!(!py.has_assertion("def test_x():\n    # assert pay(1) == 2\n    pay(1)\n"));
        let rs = reg.get("a.rs").expect("rust");
        assert!(!rs.has_assertion("fn t() {\n    // assert_eq!(a, b);\n    a();\n}\n"));
        assert!(rs.has_assertion("fn t() {\n    assert_eq!(a(), 1);\n}\n"));
        // [CP2-2-C15] The rule is language-generic (REQ-T16 b): one row per remaining language, with its own
        // comment forms (`//` and `/* */`) and its own assertion mark.
        for (path, commented, real) in [
            // A line comment's fixture is a multi-line literal: same text, and the comment ends at a real newline.
            (
                "a_test.go",
                "func TestA(t *testing.T) {
        // t.Error(\"x\")
        A()
    }
    ",
                "func TestA(t *testing.T) {\n    if A() != 1 { t.Error(\"x\") }\n}\n",
            ),
            (
                "FooTest.java",
                "@Test\nvoid a() {\n    /* assertEquals(1, f()); */\n    f();\n}\n",
                "@Test\nvoid a() {\n    assertEquals(1, f());\n}\n",
            ),
            (
                "foo.test.ts",
                "it('a', () => {
      // expect(f()).toBe(1);
      f();
    });
    ",
                "it('a', () => {\n  expect(f()).toBe(1);\n});\n",
            ),
            (
                "main.cc",
                "TEST_CASE(\"a\") {\n  /* REQUIRE(f() == 1); */\n  f();\n}\n",
                "TEST_CASE(\"a\") {\n  REQUIRE(f() == 1);\n}\n",
            ),
        ] {
            let ex = reg.get(path).expect("known");
            assert!(
                !ex.has_assertion(commented),
                "{path}: a commented-out mark is no assertion"
            );
            assert!(
                ex.has_assertion(real),
                "{path}: a mark in code is an assertion"
            );
        }
    }

    #[test]
    fn every_declared_assertion_mark_counts() {
        // [CP2-3-C4] REQ-T16 b names these marks and none had a row, so a typo in Green's tables passed in silence.
        let reg = LanguageRegistry::new();
        for (path, text) in [
            ("a.rs", "#[test]\n#[should_panic]\nfn t() {\n    a();\n}\n"),
            ("a.rs", "#[test]\nfn t() {\n    assert!(a());\n}\n"), // [CP2-6-C3] plain `assert!`
            (
                "test_a.py",
                "def test_a():\n    with pytest.raises(ValueError):\n        a()\n",
            ),
            (
                "test_a.py",
                "def test_a(self):\n    self.assertEqual(a(), 1)\n",
            ),
            (
                "a_test.go",
                "func TestA(t *testing.T) {\n    if A() != 1 { t.Fatal(\"x\") }\n}\n",
            ),
            (
                "FooTest.java",
                "@Test\nvoid a() {\n    assertThrows(E.class, () -> f());\n}\n",
            ),
            ("main.cc", "TEST_CASE(\"a\") {\n  CHECK(f() == 1);\n}\n"),
            ("main.cc", "TEST(A, B) {\n  EXPECT_EQ(f(), 1);\n}\n"),
        ] {
            assert!(
                reg.get(path).expect("known").has_assertion(text),
                "{path}: {text}"
            );
        }
    }

    #[test]
    fn an_assertion_mark_matches_at_an_identifier_boundary() {
        // [CP2-6-C12] Melchior CP2-6: the matching rule was unpinned. Plain substring matching makes Go's
        // `fmt.Errorf(` an assertion (it holds `t.Error`), and paren-exact marks miss `t.Errorf(`/`t.Fatalf(`.
        let reg = LanguageRegistry::new();
        for (path, text, asserts) in [
            (
                "a_test.go",
                "func TestA(t *testing.T) {\n    if A() != 1 { t.Errorf(\"x %d\", 1) }\n}\n",
                true,
            ),
            (
                "a_test.go",
                "func TestA(t *testing.T) {\n    if A() != 1 { t.Fatalf(\"x %d\", 1) }\n}\n",
                true,
            ),
            (
                "a_test.go",
                "func TestA(t *testing.T) {\n    err := fmt.Errorf(\"x\")\n    A(err)\n}\n",
                false,
            ),
            (
                "main.cc",
                "TEST_CASE(\"a\") {\n  CHECK_FALSE(f());\n}\n",
                true,
            ),
            // [CP2-13-C2] Caspar CP2-13: the `*testing.T` parameter may have any name.
            (
                "a_test.go",
                "func TestA(tt *testing.T) {\n    if A() != 1 { tt.Errorf(\"x\") }\n}\n",
                true,
            ),
            (
                "a_test.go",
                "func TestA(tt *testing.T) {\n    t := report()\n    t.Error(\"x\")\n}\n",
                false,
            ),
            // [CP2-14-C4] No `*testing.T` signature in the text: the receiver falls back to `t`.
            ("a_test.go", "if A() != 1 { t.Error(\"x\") }\n", true),
            ("main.cc", "TEST_CASE(\"a\") {\n  RECHECK(f());\n}\n", false),
            (
                "test_a.py",
                "def test_a():\n    assertion = a()\n    print(assertion)\n",
                false,
            ),
            ("test_a.py", "def test_a():\n    assert(a() == 1)\n", true),
        ] {
            assert_eq!(
                reg.get(path).expect("known").has_assertion(text),
                asserts,
                "{path}: {text}"
            );
        }
    }

    #[test]
    fn a_class_or_module_skip_mark_covers_its_tests() {
        // [CP2-7-C4] Caspar CP2-7, U22 (user, 2026-11-29): a test inside a disabled Java class or a skipped Python
        // module carries no mark of its own, so REQ-T16d left it `Tested`.
        let reg = LanguageRegistry::new();
        // [CP2-8-C3] Ranges once per file; a unit is covered when its first line falls in one.
        let covered = |scopes: Vec<(u32, u32)>, line: u32| {
            scopes.iter().any(|&(a, b)| a <= line && line <= b)
        };
        let java = reg.get("PayTest.java").expect("java");
        for (text, line, skipped) in [
            ("@Disabled\nclass PayTest {\n    @Test\n    void pays() {\n        assertEquals(2, pay(1));\n    }\n}\n", 4, true),
            ("class PayTest {\n    @Test\n    void pays() {\n        assertEquals(2, pay(1));\n    }\n}\n", 3, false),
            // JUnit 4 `@Ignore` on an outer class covers a nested class's test.
            ("@Ignore\nclass Outer {\n    class Inner {\n        @Test\n        void a() { assertEquals(1, f()); }\n    }\n}\n", 5, true),
            // A mark in a comment does not count.
            ("// @Disabled\nclass PayTest {\n    @Test\n    void pays() { assertEquals(2, pay(1)); }\n}\n", 4, false),
            // A class that ended before the test does not cover it.
            ("@Disabled\nclass Old {\n}\nclass PayTest {\n    @Test\n    void pays() { assertEquals(2, pay(1)); }\n}\n", 6, false),
            // [Loop3 2B L12] Annotation arguments over several lines keep the run; a mark covers only the declaration
            // that follows it on the same line.
            ("@Disabled(\n    \"reason\"\n)\nclass PayTest {\n    @Test\n    void pays() { assertEquals(2, pay(1)); }\n}\n", 6, true),
            ("@Disabled class A { } class B {\n    @Test\n    void b() { assertEquals(1, f()); }\n}\n", 1, true),
            ("@Disabled class A { } class B {\n    @Test\n    void b() { assertEquals(1, f()); }\n}\n", 3, false),
            ("@Disabled class A { } @Disabled class B {\n    @Test\n    void b() { assertEquals(1, f()); }\n}\n", 3, true),
            // [Loop2 iter11 L1] An annotated member on one line (`@Disabled void old() {}`) ends the annotation run,
            // and a mark inside an earlier class body on the same line does not reach the next class.
            ("class PayTest {\n    @Disabled void old() {}\n    class Inner {\n        @Test\n        void a() { assertEquals(1, f()); }\n    }\n}\n", 5, false),
            ("class A { @Disabled int f; } class B {\n    @Test\n    void b() { assertEquals(1, f()); }\n}\n", 3, false),
            ("@Disabled @Tag(\"slow\")\nclass PayTest {\n    @Test\n    void a() { assertEquals(1, f()); }\n}\n", 4, true),
            // [Loop2 iter12 DL1] A blank or comment-only line between the class annotation and `class` keeps the run,
            // as in Python.
            ("@Disabled\n\nclass PayTest {\n    @Test\n    void a() { assertEquals(1, f()); }\n}\n", 5, true),
            ("@Disabled\n// legacy\nclass PayTest {\n    @Test\n    void a() { assertEquals(1, f()); }\n}\n", 5, true),
        ] {
            assert_eq!(covered(java.skipped_scopes(text), line), skipped, "java line {line}: {text}");
            // [CP2-13-C5] Review Focus 2: CRLF gives the same ranges.
            assert_eq!(covered(java.skipped_scopes(&text.replace('\n', "\r\n")), line), skipped, "java CRLF {line}");
        }
        let py = reg.get("test_pay.py").expect("python");
        for (text, line, skipped) in [
            ("import pytest\npytestmark = pytest.mark.skip(reason=\"slow\")\n\ndef test_pay():\n    assert pay(1) == 2\n", 4, true),
            ("import pytest\npytestmark = [pytest.mark.slow, pytest.mark.skipif(True, reason=\"x\")]\n\ndef test_pay():\n    assert pay(1) == 2\n", 4, true),
            ("import pytest\npytestmark = pytest.mark.slow\n\ndef test_pay():\n    assert pay(1) == 2\n", 4, false),
            ("import pytest\npytestmark = pytest.mark.xfail\n\ndef test_pay():\n    assert pay(1) == 2\n", 4, false),
            // [CP2-12-C7] Only a TOP-LEVEL `pytestmark` covers the file; a local variable of that name does not.
            ("import pytest\n\ndef helper():\n    pytestmark = pytest.mark.skip\n    return pytestmark\n\ndef test_pay():\n    assert pay(1) == 2\n", 7, false),
            // [CP2-11-C4] U23: a skip decorator on a Python class covers its methods, and only them.
            ("import pytest\n@pytest.mark.skip(reason=\"slow\")\nclass TestPay:\n    def test_pay(self):\n        assert pay(1) == 2\n\ndef test_other():\n    assert pay(0) == 1\n", 4, true),
            ("import pytest\n@pytest.mark.skip(reason=\"slow\")\nclass TestPay:\n    def test_pay(self):\n        assert pay(1) == 2\n\ndef test_other():\n    assert pay(0) == 1\n", 7, false),
            ("import unittest\n@unittest.skipIf(True, \"x\")\nclass TestPay(unittest.TestCase):\n    def test_pay(self):\n        self.assertEqual(pay(1), 2)\n", 4, true),
            ("X = \"pytestmark = pytest.mark.skip\"\n\ndef test_pay():\n    assert pay(1) == 2\n", 3, false),
            // [Loop3 2B L10] A blank line, a comment line or a multi-line argument list (Black layout) between the
            // skip decorator and `class` does not detach it; a decorator that ends elsewhere does not reach the class.
            ("import pytest\n@pytest.mark.skip\n\nclass TestPay:\n    def test_pay(self):\n        assert pay(1) == 2\n", 5, true),
            ("import pytest\n@pytest.mark.skip\n# why\nclass TestPay:\n    def test_pay(self):\n        assert pay(1) == 2\n", 5, true),
            ("import sys\nimport pytest\n@pytest.mark.skipif(\n    sys.platform == \"win32\",\n    reason=\"no\",\n)\nclass TestPay:\n    def test_pay(self):\n        assert pay(1) == 2\n", 8, true),
            ("import pytest\n@pytest.mark.skip\ndef helper():\n    pass\n\nclass TestPay:\n    def test_pay(self):\n        assert pay(1) == 2\n", 7, false),
        ] {
            assert_eq!(covered(py.skipped_scopes(text), line), skipped, "python line {line}: {text}");
            assert_eq!(covered(py.skipped_scopes(&text.replace('\n', "\r\n")), line), skipped, "python CRLF {line}");
        }
        assert!(reg
            .get("a.rs")
            .expect("rust")
            .skipped_scopes("#[test]\nfn t() { assert!(true); }\n")
            .is_empty());
    }

    #[test]
    fn an_unsplit_test_container_is_a_test_unit() {
        // [CP2-8-C1] Melchior CP2-8: T4's `changed_units` drops test units with `is_test_unit`, and every row so far asked
        // it about functions or `describe`/`TEST_CASE` blocks. A Green that marked only functions let a whole `mod tests`
        // count as code and gave it a false «no hay».
        let reg = LanguageRegistry::new();
        for (path, src, name, is_test) in [
            ("src/a.rs", "pub fn parse() {}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn p() { super::parse(); assert!(true); }\n}\n", "tests", true),
            ("src/a.rs", "pub fn parse() {}\nmod helpers {\n    pub fn h() {}\n}\n", "helpers", false),
            ("tests/test_pay.py", "class TestPay:\n    def test_pay(self):\n        assert pay(1) == 2\n", "TestPay", true),
            ("src/pay.py", "class Pay:\n    def pay(self):\n        return 1\n", "Pay", false),
            ("src/test/java/a/FooTest.java", "class FooTest {\n    @Test\n    void a() { assertEquals(1, f()); }\n}\n", "FooTest", true),
            ("src/main/java/a/Foo.java", "class Foo {\n    int f() { return 1; }\n}\n", "Foo", false),
            // [CP2-9-C3] Direct members only: a production class holding a nested test class is not a test unit.
            ("src/main/java/a/Outer.java", "class Outer {\n    static class InnerTest {\n        @Test\n        void a() { assertEquals(1, f()); }\n    }\n}\n", "Outer", false),
            // [Loop3 2B L9] Python: a `def test_` nested in another method's body does not make the class a container.
            ("tests/test_pay.py", "class TestHelpers:\n    def make(self):\n        def test_x():\n            assert 1\n        return test_x\n", "TestHelpers", false),
            ("tests/test_pay.py", "class TestHelpers:\n\n    def make(self):\n        return 1\n\n    def test_y(self):\n        assert 1\n", "TestHelpers", true),
        ] {
            let ex = reg.get(path).expect("known");
            let units = ex.extract_units(src, path, ChangedLines::All);
            let unit = units.iter().find(|u| u.name == name).expect("fixture: the container is one unit");
            assert_eq!(ex.is_test_unit(unit), is_test, "{path}: {name}");
        }
    }

    #[test]
    fn a_python_test_class_with_a_wrapped_header_is_a_test_unit() {
        // [Loop3 2C I1] Black wraps a long base list over lines; the `):` line is indented like the class, which ended
        // the member scan before it saw the first method.
        let reg = LanguageRegistry::new();
        let path = "tests/test_pay.py";
        let ex = reg.get(path).expect("known");
        for (src, is_test) in [
            ("class TestPay(\n    Base,\n):\n    def test_x(self):\n        assert 1\n", true),
            ("class TestPay(\n    Base,\n    Mixin[int],\n):\n\n    def make(self):\n        return 1\n", false),
        ] {
            let units = ex.extract_units(src, path, ChangedLines::All);
            let unit = units.iter().find(|u| u.name == "TestPay").expect("fixture: the class is one unit");
            assert_eq!(ex.is_test_unit(unit), is_test, "{src}");
        }
    }

    #[test]
    fn a_python_test_class_holding_only_a_nested_test_class_is_a_test_unit() {
        // [Loop3 2C M2] pytest collects a `class Test*` nested in a `class Test*`; the outer class is a container when
        // its tests live there, and a `def test_` inside a method body or a non-test nested class still is not one.
        let reg = LanguageRegistry::new();
        let path = "tests/test_pay.py";
        let ex = reg.get(path).expect("known");
        for (src, is_test) in [
            ("class TestOuter:\n    class TestInner:\n        def test_a(self):\n            assert 1\n", true),
            ("class TestOuter:\n    def test_b(self):\n        assert 1\n\n    class TestInner:\n        def test_a(self):\n            assert 1\n", true),
            ("class TestOuter:\n    class TestInner(\n        Base,\n    ):\n        def test_a(self):\n            assert 1\n", true),
            ("class TestOuter:\n    class Helper:\n        def test_a(self):\n            assert 1\n", false),
            ("class TestOuter:\n    def make(self):\n        class TestInner:\n            def test_a(self):\n                assert 1\n", false),
            ("class TestOuter:\n    class TestInner:\n        def make(self):\n            assert 1\n", false),
        ] {
            let units = ex.extract_units(src, path, ChangedLines::All);
            let unit = units.iter().find(|u| u.name == "TestOuter").expect("fixture: the class is one unit");
            assert_eq!(ex.is_test_unit(unit), is_test, "{src}");
        }
    }

    #[test]
    fn a_python_test_class_whose_only_method_is_named_test_is_a_test_container() {
        // [Loop4 3A L1] pytest collects `def test(self)` like `def test_x`; the unit predicate already accepts the
        // exact name, so the container check must too.
        let reg = LanguageRegistry::new();
        let path = "tests/test_pay.py";
        let ex = reg.get(path).expect("known");
        for (src, is_test) in [
            ("class TestPay:\n    def test(self):\n        assert pay(1) == 1\n", true),
            ("class TestPay:\n    async def test(self):\n        assert pay(1) == 1\n", true),
            ("class TestPay:\n    def testing(self):\n        assert pay(1) == 1\n", false),
            ("class TestPay:\n    def make(self):\n        def test(self):\n            assert 1\n", false),
        ] {
            let units = ex.extract_units(src, path, ChangedLines::All);
            let unit = units.iter().find(|u| u.name == "TestPay").expect("fixture: the class is one unit");
            assert_eq!(ex.is_test_unit(unit), is_test, "{src}");
        }
    }

    #[test]
    fn the_typescript_and_cpp_test_blocks_are_not_split_today() {
        // [CP2-2-C16] Precondition of the `foo.test.ts` and `main.cc` rows of UNIT_ROWS under RD2-U1 (option A): they
        // expect the block names `describe`/`TEST_CASE`, which only survive `units_one_level_down` if `split_block`
        // returns no pieces for those blocks. T1 does not touch `extract_units` nor `split_block`, so this pins
        // today's behavior the rows rely on: if it is red, the two rows cannot go Green inside T1's scope.
        // [RD4-D1] (re-applies RD3-D1, absent from this text) Only the blocks the row names: `main.cc` also yields the
        // `declarations` group of its `#include`, which `split_block` returns as one piece of itself (measured).
        let reg = LanguageRegistry::new();
        for (path, src, names, _) in UNIT_ROWS
            .iter()
            .filter(|r| r.0 == "foo.test.ts" || r.0 == "main.cc")
        {
            let ex = reg.get(path).expect("known");
            let blocks: Vec<SemanticUnit> = ex
                .extract_units(src, path, ChangedLines::All)
                .into_iter()
                .filter(|u| names.contains(&u.name.as_str()))
                .collect();
            assert_eq!(blocks.len(), names.len(), "{path}: the named blocks exist");
            for unit in blocks {
                assert!(
                    ex.split_block(&unit).is_empty(),
                    "{path}: `{}` is split today",
                    unit.name
                );
            }
        }
    }

    #[test]
    fn a_one_line_js_test_call_is_a_unit_like_its_multi_line_form() {
        // [CP2-5-C13] RD6-U1 = B (user, 2026-11-29, U19): `it('x', () => { … });` written on one line came out as a
        // TopLevel filler, so a JS/TS test file of one-liners had no test unit and its code a false «no hay». The
        // one-line call is now a Function unit named after the call, as the same call on several lines already is.
        let reg = LanguageRegistry::new();
        let one =
            "it('pays', () => { expect(pay(1)).toBe(2); });\ntest('zero', () => { pay(0); });\n";
        let multi = "it('pays', () => {\n  expect(pay(1)).toBe(2);\n});\ntest('zero', () => {\n  pay(0);\n});\n";
        for path in ["bar.test.ts", "bar.test.js"] {
            let ex = reg.get(path).expect("known");
            let names = |src: &str| -> Vec<String> {
                ex.extract_units(src, path, ChangedLines::All)
                    .into_iter()
                    .map(|u| u.name)
                    .collect()
            };
            assert_eq!(
                names(multi),
                vec!["it".to_string(), "test".to_string()],
                "{path}: fixture, today's multi-line form"
            );
            assert_eq!(
                names(one),
                names(multi),
                "{path}: the one-line form gives the same units"
            );
            // [CP2-5-C14] RD7-U1: with or without the trailing `;`; a `function` block counts as an arrow one does.
            // [RD8-D1] The fixtures use `\n` escapes like every other string of the test (they had raw line
            // breaks inside the literals).
            let no_semicolons = "it('pays', () => { expect(pay(1)).toBe(2) })\ntest('zero', function () { pay(0) })\n";
            assert_eq!(
                names(no_semicolons),
                names(multi),
                "{path}: no trailing semicolons"
            );
            // RD7-U2: an object literal is no block, so the call stays what it is today.
            assert!(
                !names("foo({ a: 1 });\n").contains(&"foo".to_string()),
                "{path}: an object literal is no unit"
            );
            // [CP2-6-C18] Melchior CP2-6: the async arrow, the dominant form of real JS/TS tests.
            let async_one = "it('later', async () => { await pay(2); });\n";
            let async_multi = "it('later', async () => {\n  await pay(2);\n});\n";
            assert_eq!(
                names(async_one),
                names(async_multi),
                "{path}: an async arrow block counts"
            );
            assert_eq!(
                names(async_one),
                vec!["it".to_string()],
                "{path}: one unit named after the call"
            );
            // [CP2-9-C4] Melchior CP2-9: only the OUTERMOST call of the line is a unit; a call nested on the same line
            // is part of it.
            assert_eq!(
                names("describe('a', () => { it('b', () => { pay(1); }); });\n"),
                vec!["describe".to_string()],
                "{path}: outermost call only"
            );
            // [CP2-10-C8] Declared limit: two sibling one-line calls on ONE line give one unit, named after the first
            // (the rule is per line); standard formatting puts one statement per line.
            assert_eq!(
                names("it('a', () => { f(); }); it('b', () => { g(); });\n"),
                vec!["it".to_string()],
                "{path}: one unit per line"
            );
            // [CP2-11-C9] U24 (user, 2026-11-30): an arrow with an expression body, no braces, is a function too.
            assert_eq!(
                names("it('pays', () => expect(pay(1)).toBe(2));\n"),
                vec!["it".to_string()],
                "{path}: expression-body arrow"
            );
            assert_eq!(
                names("test('later', async () => expect(await pay(2)).toBe(3))\n"),
                vec!["test".to_string()],
                "{path}: async expression body, no semicolon"
            );
        }
    }

    #[test]
    fn a_js_skip_form_call_is_a_test_unit_and_a_skipped_one() {
        // [CP2-12-C10] Melchior CP2-12: the skip table has `it.skip(`, `xit(`, `describe.skip(`…, but nothing made those
        // calls test units, so the marks could never fire. Multi-line and one-line forms.
        let reg = LanguageRegistry::new();
        for path in ["bar.test.ts", "bar.test.js"] {
            let ex = reg.get(path).expect("known");
            for src in [
                "it.skip('a', () => {\n  expect(pay(1)).toBe(2);\n});\n",
                "xit('a', () => { expect(pay(1)).toBe(2); });\n",
                "describe.skip('d', () => {\n  f();\n});\n",
                "test.skip('t', () => expect(pay(1)).toBe(2));\n",
            ] {
                let units = ex.extract_units(src, path, ChangedLines::All);
                let unit = units.first().expect("fixture: one unit");
                assert!(ex.is_test_unit(unit), "{path}: a test unit: {src}");
                assert!(ex.is_skipped_test(&unit.content), "{path}: marked: {src}");
            }
        }
    }

    #[test]
    fn a_function_object_key_is_no_function_body_of_a_one_line_call() {
        // [Loop3 2B L13] U19: only a real `function` block (or `=>`) makes a one-line call a unit; `function` as a
        // key, a property or a name does not.
        let reg = LanguageRegistry::new();
        let ex = reg.get("bar.test.ts").expect("known");
        let names = |src: &str| -> Vec<String> {
            ex.extract_units(src, "bar.test.ts", ChangedLines::All)
                .into_iter()
                .map(|u| u.name)
                .collect()
        };
        for src in [
            "foo({ function: 1 });\n",
            "foo({ function });\n",
            "foo(x.function);\n",
        ] {
            assert!(!names(src).contains(&"foo".to_string()), "no unit: {src}");
        }
        for src in [
            "foo('/', function (req, res) { go(); });\n",
            "foo('/', function named(req) { go(); });\n",
            "foo('/', function* () { go(); });\n",
        ] {
            assert!(names(src).contains(&"foo".to_string()), "a unit: {src}");
        }
    }

    #[test]
    fn a_called_function_property_is_no_function_body_of_a_one_line_call() {
        // L8: `x.function(a)` calls a property named `function`, it opens no function expression; the one-line call
        // holding it became a unit, against the rule's own doc.
        let reg = LanguageRegistry::new();
        let ex = reg.get("bar.test.ts").expect("known");
        let names = |src: &str| -> Vec<String> {
            ex.extract_units(src, "bar.test.ts", ChangedLines::All)
                .into_iter()
                .map(|u| u.name)
                .collect()
        };
        for src in [
            "register(api.function(a), { a: 1 });\n",
            "register(api . function(a), { a: 1 });\n",
            "register(api?.function(a), { a: 1 });\n",
        ] {
            assert!(
                !names(src).contains(&"register".to_string()),
                "no unit: {src}"
            );
        }
        for src in [
            "run(function (a) { return a; });\n",
            "run(() => { return function (a) { return a; }; });\n",
        ] {
            assert!(names(src).contains(&"run".to_string()), "a unit: {src}");
        }
    }

    #[test]
    fn an_arrow_outside_the_call_is_no_function_body_of_a_one_line_call() {
        // [Loop2 iter10 L1] U19 asks for the function in the call's arguments; an arrow or a `function` expression
        // after the call (`foo(a) + (b => b);`) made the line a unit `foo`. A call chained right after it still counts.
        let reg = LanguageRegistry::new();
        let ex = reg.get("bar.test.ts").expect("known");
        let names = |src: &str| -> Vec<String> {
            ex.extract_units(src, "bar.test.ts", ChangedLines::All)
                .into_iter()
                .map(|u| u.name)
                .collect()
        };
        for src in [
            "foo(a) + (b => b);\n",
            "foo(a) ? bar : (x => x);\n",
            "foo(a), (function () { go(); });\n",
            // [Loop2 iter11 H6] A regex literal the lexer reads holds its `(`; the call's list still closes. A list
            // that does not close (here `]` balances the line's group count) reads as no arguments, never the rest.
            "foo(/\\(/) + (b => b);\n",
            "foo(] + (b => b);\n",
        ] {
            assert!(!names(src).contains(&"foo".to_string()), "no unit: {src}");
        }
        for src in [
            "foo('/', (r) => { go(); });\n",
            "foo(a).then(r => r);\n",
            "foo(a)?.then(r => r);\n",
            "foo(a)(b => b);\n",
            "foo(a).then(r => r).catch(e => e);\n",
        ] {
            assert!(names(src).contains(&"foo".to_string()), "a unit: {src}");
        }
    }

    #[test]
    fn a_typescript_generic_function_is_a_function_body_of_a_one_line_call() {
        // [Loop3 2C M3] U19: `function name<T>(` and `function <T>(` are real function expressions; the object key
        // `function:` stays none, and a generic list that never closes is no function.
        let reg = LanguageRegistry::new();
        let ex = reg.get("bar.test.ts").expect("known");
        let names = |src: &str| -> Vec<String> {
            ex.extract_units(src, "bar.test.ts", ChangedLines::All)
                .into_iter()
                .map(|u| u.name)
                .collect()
        };
        for src in [
            "foo('/', function named<T>(req: T) { go(); });\n",
            "foo('/', function <T>(req: T) { go(); });\n",
            "foo('/', function named<T extends () => void>(f: T) { go(); });\n",
            "foo('/', function* gen<T>() { go(); });\n",
        ] {
            assert!(names(src).contains(&"foo".to_string()), "a unit: {src}");
        }
        for src in [
            "foo({ function: 1 });\n",
            "foo(a < function, b > (c));\n",
            "foo(function<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<);\n",
        ] {
            assert!(!names(src).contains(&"foo".to_string()), "no unit: {src}");
        }
    }

    #[test]
    fn a_js_callee_with_whitespace_around_its_dot_is_read_like_the_tight_form() {
        // [Loop3 2B L11] `it .skip(` and `it. only(` are valid JS; the callee run stopped at the space.
        let reg = LanguageRegistry::new();
        let ex = reg.get("bar.test.ts").expect("known");
        for (src, skipped) in [
            ("it .skip('x', () => { expect(f()).toBe(1); })\n", true),
            ("it. skip('x', () => { expect(f()).toBe(1); })\n", true),
            ("it. only('x', () => { expect(f()).toBe(1); })\n", false),
            ("it .only('x', () => { expect(f()).toBe(1); })\n", false),
            // [Loop4 3A L2] The trailing `;` sends the line through `one_line_call_name`, not the signature path.
            ("it .skip('x', () => { expect(f()).toBe(1); });\n", true),
            ("it. skip('x', () => { expect(f()).toBe(1); });\n", true),
            ("it. only('x', () => { expect(f()).toBe(1); });\n", false),
            ("it .only('x', () => { expect(f()).toBe(1); });\n", false),
        ] {
            let units = ex.extract_units(src, "bar.test.ts", ChangedLines::All);
            let unit = units.first().expect("fixture: one unit");
            assert!(ex.is_test_unit(unit), "a test unit: {src}");
            assert_eq!(ex.is_skipped_test(&unit.content), skipped, "{src}");
            // [Loop4 3A L2] Named and shaped as the tight form is, not a gap unit.
            let tight = src.replace(" .", ".").replace(". ", ".");
            let tight_units = ex.extract_units(&tight, "bar.test.ts", ChangedLines::All);
            let tight_unit = tight_units.first().expect("fixture: one tight unit");
            assert_eq!(
                (&unit.name, unit.kind),
                (&tight_unit.name, tight_unit.kind),
                "{src}"
            );
        }
    }

    #[test]
    fn a_jest_each_form_is_a_test_unit() {
        // [CP2-13-C4] Caspar CP2-13: `it.each`/`test.each`/`describe.each` are common and were in no table, so a file of
        // parameterized tests had no test unit and its code a false «no hay».
        let reg = LanguageRegistry::new();
        for path in ["bar.test.ts", "bar.test.js"] {
            let ex = reg.get(path).expect("known");
            for src in [
                "it.each([[1, 2]])('pays %i', (a, b) => {\n  expect(pay(a)).toBe(b);\n});\n",
                "test.each([[1, 2]])('pays %i', (a, b) => expect(pay(a)).toBe(b));\n",
            ] {
                let units = ex.extract_units(src, path, ChangedLines::All);
                let unit = units.first().expect("fixture: one unit");
                assert!(ex.is_test_unit(unit), "{path}: {src}");
                assert!(ex.has_assertion(&unit.content), "{path}: {src}");
            }
        }
    }

    #[test]
    fn a_java_import_followed_by_a_tab_is_read() {
        // L7: `import\tx.Y;` was dropped and `import static\tx.Y.m;` read as `static\tx/Y/m`.
        let reg = LanguageRegistry::new();
        let java = reg.get("src/test/java/LuhnTest.java").expect("known");
        assert_eq!(
            java.imported_modules("import\tcom.acme.Luhn;\n"),
            vec!["com/acme/Luhn".to_string()]
        );
        assert_eq!(
            java.imported_modules("import static\tcom.acme.Luhn.check;\n"),
            vec!["com/acme/Luhn/check".to_string()]
        );
        assert_eq!(
            java.imported_modules("import  com.acme.Luhn;\n"),
            vec!["com/acme/Luhn".to_string()]
        );
    }

    #[test]
    fn an_include_next_directive_is_no_include() {
        // L5: `#include_next` starts with `include` but is another directive: it read as an include and paired the test
        // with `my_lib`. The glued `#include"my_lib.h"` stays an include.
        let reg = LanguageRegistry::new();
        let cpp = reg.get("tests/main.cc").expect("known");
        assert!(cpp
            .imported_modules("#include_next \"my_lib.h\"\n")
            .is_empty());
        assert_eq!(
            cpp.imported_modules("#include\"my_lib.h\"\n"),
            vec!["my_lib".to_string()]
        );
    }

    #[test]
    fn an_explicit_failure_call_is_an_assertion() {
        // L4: unittest's `self.fail(` and Go's `t.Fail()` / `t.FailNow()` fail the test like an assertion does; a test
        // asserting only through them read as «contain no assertion».
        let reg = LanguageRegistry::new();
        let py = reg.get("tests/test_a.py").expect("known");
        assert!(py
            .has_assertion("def test_pay(self):\n    if pay(1) != 1:\n        self.fail(\"x\")\n"));
        let go = reg.get("a_test.go").expect("known");
        assert!(
            go.has_assertion("func TestPay(t *testing.T) {\n    if Pay(1) != 1 { t.Fail() }\n}\n")
        );
        assert!(go.has_assertion(
            "func TestPay(t *testing.T) {\n    if Pay(1) != 1 { t.FailNow() }\n}\n"
        ));
        // The query `t.Failed()` stays no assertion.
        assert!(!go.has_assertion("func TestA(t *testing.T) {\n    if t.Failed() { log() }\n}\n"));
    }

    #[test]
    fn a_combined_jest_each_form_is_a_test_unit_and_its_skip_form_is_skipped() {
        // L3: `it.skip.each` and `it.only.each` read as one callee that was in no table: a file of only such tests had
        // no test unit and its code a false «no hay». The `.skip.each` forms are skipped, the `.only.each` forms run.
        let reg = LanguageRegistry::new();
        for path in ["bar.test.ts", "bar.test.js"] {
            let ex = reg.get(path).expect("known");
            for (callee, skipped) in [
                ("it.skip.each", true),
                ("test.skip.each", true),
                ("describe.skip.each", true),
                ("it.only.each", false),
                ("test.only.each", false),
                ("describe.only.each", false),
            ] {
                let src = format!(
                    "{callee}([[1, 2]])('pays %i', (a, b) => {{\n  expect(pay(a)).toBe(b);\n}});\n"
                );
                let units = ex.extract_units(&src, path, ChangedLines::All);
                let unit = units.first().expect("fixture: one unit");
                assert!(ex.is_test_unit(unit), "{path}: {callee}");
                assert_eq!(
                    ex.is_skipped_test(&unit.content),
                    skipped,
                    "{path}: {callee}"
                );
            }
        }
    }

    #[test]
    fn a_tagged_template_jest_each_form_is_a_test_unit_and_its_skip_form_is_skipped() {
        // L3 (MAGI Loop 2 iteration 5): `it.each`…`('x', fn)` takes its table as a tagged template, so no `(` follows
        // the callee and the call was no test unit: a file of only such tests left its code a false «no hay».
        let reg = LanguageRegistry::new();
        for path in ["bar.test.ts", "bar.test.js"] {
            let ex = reg.get(path).expect("known");
            for (callee, skipped) in [
                ("it.each", false),
                ("test.each", false),
                ("describe.each", false),
                ("it.only.each", false),
                ("it.skip.each", true),
                ("test.skip.each", true),
                ("describe.skip.each", true),
            ] {
                for src in [
                    format!(
                        "{callee}`\n  a | b\n  ${{1}} | ${{2}}\n`('pays $a', ({{ a, b }}) => {{\n  expect(pay(a)).toBe(b);\n}});\n"
                    ),
                    format!("{callee}`a | b ${{1}} | ${{2}}`('pays $a', ({{ a, b }}) => {{ expect(pay(a)).toBe(b); }});\n"),
                ] {
                    let units = ex.extract_units(&src, path, ChangedLines::All);
                    assert_eq!(units.len(), 1, "fixture: one unit: {path}: {src}");
                    let unit = units.first().expect("fixture: one unit");
                    assert!(unit.content.contains("expect(pay(a))"), "{path}: {src}");
                    assert!(ex.is_test_unit(unit), "{path}: {src}");
                    assert!(ex.has_assertion(&unit.content), "{path}: {src}");
                    assert_eq!(ex.is_skipped_test(&unit.content), skipped, "{path}: {src}");
                }
            }
        }
    }

    /// [CP2-2-C22] T-S44 / REQ-T16d, one row per mark and language: (path, unit text with the attribute or
    /// decorator lines above it, skipped?). Includes the mark in a comment or a string (does not count), `xfail`
    /// (runs, so not a skip), a conditional mark (counts) and the Catch2 tag (a string that does count).
    const SKIP_ROWS: &[(&str, &str, bool)] = &[
        ("a.rs", "#[test]\n#[ignore]\nfn slow() { assert!(true); }\n", true),
        // [CP2-13-C3] Caspar CP2-13: the reasoned form (Rust 1.61+); the mark is `#[ignore` followed by `]`, `=` or a
        // space, never a longer name.
        ("a.rs", "#[test]\n#[ignore = \"slow\"]\nfn slow() { assert!(true); }\n", true),
        ("a.rs", "#[test]\n#[ignored_by_ci]\nfn fast() { assert!(true); }\n", false),
        // L6: blanks, a line break included, may stand between the mark and its `]` or `=`.
        ("a.rs", "#[test]\n#[ignore ]\nfn slow() { assert!(true); }\n", true),
        ("a.rs", "#[test]\n#[ignore\n]\nfn slow() { assert!(true); }\n", true),
        ("a.rs", "#[test]\n#[ignore\n    = \"slow\"]\nfn slow() { assert!(true); }\n", true),
        ("a.rs", "#[test]\n#[ignored_by_tool]\nfn fast() { assert!(true); }\n", false),
        ("a.rs", "#[test]\nfn fast() { assert!(true); }\n", false),
        // [CP2-6-C5] `#[should_panic]` is an assertion mark (REQ-T16 b), never a skip: the test runs.
        ("a.rs", "#[test]\n#[should_panic]\nfn panics() { boom(); }\n", false),
        ("a.rs", "#[test]\nfn s() { let m = \"#[ignore]\"; assert!(!m.is_empty()); }\n", false), // string
        // [CP2-4-C12] Strings that span lines or are raw: a mark inside them does not count either.
        // [RD5-D2] The raw string holds a `"` before the mark: with `r#"#[ignore]"#` a reader that lexes it as a plain
        // `"…"` string hid the mark too, so the row passed without raw-string support (measured, fifth dry run).
        ("a.rs", "#[test]\nfn r() {\n    let m = r#\"a\" #[ignore]\"#;\n    assert!(!m.is_empty());\n}\n", false),
        // [CP2-6-C17] Caspar CP2-6: nested forms of the code-only lexer, a raw string with two hashes that holds `"#`
        // and a template literal nested inside `${}`. A lexer gap here is reported to the user, never a weaker row.
        ("a.rs", "#[test]\nfn r() {\n    let m = r##\"a\"# #[ignore]\"##;\n    assert!(!m.is_empty());\n}\n", false),
        ("foo.test.ts", "it('a', () => {\n  const s = `${`it.skip(`}`;\n  expect(s).toBe('it.skip(');\n});\n", false),
        ("t.py", "def test_a():\n    m = \"\"\"\n@pytest.mark.skip\n\"\"\"\n    assert m\n", false),
        ("foo.test.ts", "it('a', () => {\n  const m = `\nxit(\n`;\n  expect(m).toBeTruthy();\n});\n", false),
        ("t.py", "@pytest.mark.skip\ndef test_a():\n    assert a() == 1\n", true),
        ("t.py", "@pytest.mark.skipif(sys.platform == \"win32\", reason=\"x\")\ndef test_a():\n    assert a() == 1\n", true),
        ("t.py", "@unittest.skip(\"x\")\ndef test_a(self):\n    self.assertEqual(a(), 1)\n", true),
        ("t.py", "@unittest.skipIf(True, \"x\")\ndef test_a(self):\n    self.assertEqual(a(), 1)\n", true),
        ("t.py", "@unittest.skipUnless(False, \"x\")\ndef test_a(self):\n    self.assertEqual(a(), 1)\n", true),
        ("t.py", "@pytest.mark.xfail\ndef test_a():\n    assert a() == 1\n", false), // expected to fail: it runs
        ("t.py", "# @pytest.mark.skip\ndef test_a():\n    assert a() == 1\n", false), // comment
        ("t.py", "def test_a():\n    s = \"@pytest.mark.skip\"\n    assert s\n", false), // string
        ("a_test.go", "func TestA(t *testing.T) {\n    if testing.Short() { t.Skip(\"slow\") }\n    if A() != 1 { t.Error(\"x\") }\n}\n", true), // conditional
        ("a_test.go", "func TestA(t *testing.T) {\n    t.SkipNow()\n}\n", true),
        ("a_test.go", "func TestA(t *testing.T) {\n    t.Skipf(\"no %s\", \"db\")\n}\n", true),
        ("a_test.go", "func TestA(t *testing.T) {\n    if A() != 1 { t.Error(\"t.Skip(\") }\n}\n", false), // string
        // [CP2-14-C4] Melchior CP2-14: the skip marks follow the `*testing.T` parameter name, like the assertions.
        ("a_test.go", "func TestA(tt *testing.T) {\n    tt.Skip(\"slow\")\n}\n", true),
        ("a_test.go", "func TestA(tt *testing.T) {\n    t := fake()\n    t.Skip(\"x\")\n}\n", false),
        ("a_test.go", "if testing.Short() { t.Skip(\"slow\") }\n", true), // no signature: falls back to `t`
        ("FooTest.java", "@Disabled\n@Test\nvoid a() { assertEquals(1, f()); }\n", true),
        ("FooTest.java", "@Ignore\n@Test\nvoid a() { assertEquals(1, f()); }\n", true),
        ("FooTest.java", "/* @Disabled */\n@Test\nvoid a() { assertEquals(1, f()); }\n", false), // comment
        ("foo.test.ts", "it.skip('a', () => { expect(f()).toBe(1); });\n", true),
        ("foo.test.ts", "test.skip('a', () => { expect(f()).toBe(1); });\n", true),
        ("foo.test.ts", "describe.skip('a', () => { it('b', () => { expect(f()).toBe(1); }); });\n", true),
        ("foo.test.ts", "xit('a', () => { expect(f()).toBe(1); });\n", true),
        ("foo.test.ts", "xtest('a', () => { expect(f()).toBe(1); });\n", true),
        ("foo.test.ts", "xdescribe('a', () => { it('b', () => { expect(f()).toBe(1); }); });\n", true),
        ("foo.test.ts", "it('a', () => { expect('it.skip(').toBe('it.skip('); });\n", false), // string
        // [CP2-14-C1] Melchior CP2-14: a live describe with a skipped inner it is not skipped (header-only rule).
        ("foo.test.ts", "describe('a', () => {\n  it.skip('b', () => { expect(f()).toBe(1); });\n  it('c', () => { expect(f()).toBe(2); });\n});\n", false),
        ("foo.test.ts", "describe('a', () => { xit('b', () => { expect(f()).toBe(1); }); });\n", false),
        ("main.cc", "TEST_CASE(\"a\", \"[.]\") {\n  REQUIRE(f() == 1);\n}\n", true), // the Catch2 tag is a string
        ("main.cc", "TEST_CASE(\"a\", \"[!hide]\") {\n  REQUIRE(f() == 1);\n}\n", true),
        ("main.cc", "TEST(Suite, DISABLED_a) {\n  EXPECT_EQ(f(), 1);\n}\n", true),
        // L4 (iteration 8): the marks of the parameterized, typed and fixture forms.
        ("main.cc", "TEST_P(Suite, DISABLED_a) {\n  EXPECT_EQ(f(), 1);\n}\n", true),
        ("main.cc", "TYPED_TEST(Suite, DISABLED_a) {\n  EXPECT_EQ(f(), 1);\n}\n", true),
        ("main.cc", "TEST_CASE_METHOD(F, \"a\", \"[.]\") {\n  REQUIRE(f() == 1);\n}\n", true),
        ("main.cc", "TEMPLATE_TEST_CASE(\"a\", \"[!hide]\", int) {\n  REQUIRE(f() == 1);\n}\n", true),
        ("main.cc", "TEST_CASE_METHOD(F, \"a\", \"[f]\") {\n  REQUIRE(f() == 1);\n}\n", false),
        ("main.cc", "TEST_CASE(\"a\", \"[f]\") {\n  REQUIRE(f() == 1);\n}\n", false),
        // [CP2-12-C6] Caspar CP2-12: the tag in a body string is no mark.
        ("main.cc", "TEST_CASE(\"a\", \"[f]\") {\n  const char* tag = \"[.]\";\n  REQUIRE(f(tag) == 1);\n}\n", false),
        ("main.cc", "/* DISABLED_a */\nTEST(Suite, a) {\n  EXPECT_EQ(f(), 1);\n}\n", false), // comment
    ];

    #[test]
    fn skip_and_disable_marks_are_recognized_per_language() {
        // [CP2-2-C22] REQ-T16d, T-S44 (the T-S35 row of each language). Fails in Red by the `todo!()` stub.
        let reg = LanguageRegistry::new();
        for (path, text, skipped) in SKIP_ROWS {
            let ex = reg.get(path).expect("known");
            assert_eq!(ex.is_skipped_test(text), *skipped, "{path}: {text:?}");
            // CRLF gives the same answer (Review Focus 2).
            assert_eq!(
                ex.is_skipped_test(&text.replace('\n', "\r\n")),
                *skipped,
                "{path} with CRLF"
            );
        }
    }

    #[test]
    fn lines_in_range_returns_exactly_the_changed_lines_inside_the_range() {
        let sorted = [2, 4, 5, 9, 12];
        assert_eq!(lines_in_range(&sorted, 4, 9), &[4, 5, 9]);
        assert_eq!(lines_in_range(&sorted, 1, 2), &[2]);
        assert_eq!(lines_in_range(&sorted, 6, 8), &[] as &[u32]);
        assert_eq!(lines_in_range(&sorted, 13, 20), &[] as &[u32]);
        assert_eq!(lines_in_range(&[], 1, 5), &[] as &[u32]);
        assert_eq!(
            lines_in_range(&sorted, 9, 4),
            &[] as &[u32],
            "an empty range holds nothing"
        );
    }

    #[test]
    fn fallback_extract_gives_one_window_per_change_and_merges_overlapping_ones() {
        // [MAGI S6 loop 3, B6] one span from the first change to the last held everything
        // between two distant changes.
        let content: String = (1..=200).map(|n| format!("line {n}\n")).collect();
        let spans = |changed: &[u32]| -> Vec<(u32, u32, Vec<u32>)> {
            let set: HashSet<u32> = changed.iter().copied().collect();
            fallback_extract(&content, "a.txt", &set)
                .into_iter()
                .map(|u| (u.start_line, u.end_line, u.changed_lines))
                .collect()
        };
        assert_eq!(
            spans(&[5, 100, 199]),
            vec![
                (1, 25, vec![5]),
                (80, 120, vec![100]),
                (179, 200, vec![199])
            ]
        );
        assert_eq!(spans(&[30, 50, 71]), vec![(10, 91, vec![30, 50, 71])]);
        assert!(spans(&[]).is_empty());
    }

    #[test]
    fn a_one_line_call_with_a_function_block_is_a_unit_only_in_js_and_ts() {
        // Loop2 iter12 H6: `one_line_calls` is on for JS/TS only (U19, U21); the other brace languages leave such a
        // line to the top-level filler, as before v0.27.0.
        let reg = LanguageRegistry::new();
        for (path, src, line, is_unit) in [
            (
                "a.test.js",
                "const a = 1;\nit('x', () => { f(); });\nconst b = 2;\n",
                2,
                true,
            ),
            (
                "a.test.ts",
                "const a = 1;\nit('x', () => { f(); });\nconst b = 2;\n",
                2,
                true,
            ),
            (
                "a_test.go",
                "package p\n\nvar a = 1\nit(\"x\", () => { f(); });\nvar b = 2\n",
                4,
                false,
            ),
            (
                "a_test.c",
                "int a = 1;\nit(\"x\", () => { f(); });\nint b = 2;\n",
                2,
                false,
            ),
        ] {
            let ex = reg.get(path).expect("known");
            let units = ex.extract_units(src, path, ChangedLines::All);
            let call_unit = units.iter().any(|u| {
                u.kind == UnitKind::Function && u.start_line == line && u.end_line == line
            });
            assert_eq!(call_unit, is_unit, "{path}: {units:?}");
        }
    }

    #[test]
    fn every_line_of_a_whole_file_lands_in_one_unit_and_so_does_every_split_part() {
        // [MAGI S6 loop 4, B2] the extractors are heuristics; whatever they misread, a file
        // reviewed by units must send each of its lines exactly once, unit split or not. The
        // samples hold the constructs the loop-4 review named.
        let samples = [
            ("a.rs", "pub(super) async unsafe fn f() {\n    x();\n}\nunsafe impl Send for S {\n    fn a() {\n        if x {\n        } else {\n        }\n    }\n}\n"),
            ("a.c", "int counter = 0;\nint f(void)\n// keeps state;\n{\n    return 0;\n}\nstatic int g;\n"),
            ("a.cpp", "namespace n {\n    void f() {\n        try {\n        } catch (const E& e) {\n        }\n    }\n}\n"),
            ("a.java", "public final class C {\n    private static final int X = 1;\n    @Override\n    public String toString() {\n        return \"}\";\n    }\n    void run() {\n    }\n}\n"),
            ("a.js", "const r = /}/;\nclass K {\n  constructor(a) {\n    this.a = a.replace(/\\{/g, '');\n  }\n  get x() {\n    return `${ `n${1}` }`;\n  }\n}\ndescribe('x', () => {\n  it('y', () => {});\n});\n"),
            ("a.ts", "export abstract class A {\n  abstract run(): void;\n  async go() {\n    await x();\n  }\n}\n"),
            ("a.py", "def f(\n    x,\n) -> None:\n    y = call(\n1,\n)\n    return y\n\nclass C(\n        Base,\n):\n    def a(self):\n        return 1\n"),
            ("a.go", "package p\n\nfunc f() {\n\tif x {\n\t} else {\n\t}\n}\nfoo(\"x\", func() { f() })\n"),
            // [MAGI S6 loop 6, B2a] the lexical forms that loop 6 named.
            ("b.cpp", "void f() {\n    auto j = R\"x({\" })x\";\n}\nclass K {\n    void g() {\n    }\n};\n"),
            ("b.js", "function f() {\n  if (ok) /}/.test(s);\n  const t = `a ${\"`\"} {`;\n}\nfunction g() {\n}\n"),
            // [Loop2 iter12 H6] a one-line call with a function block: its own unit in JS/TS, filler in Go.
            ("c.js", "const a = 1;\nit('z', () => { f(); });\nconst b = 2;\n"),
        ];
        let registry = LanguageRegistry::new();
        // [MAGI S6 loop 6, B2a-c3] the extractors' ranges must be sorted and disjoint; nothing
        // asserts it at runtime, so every registered extractor must have a sample here.
        let sampled: HashSet<String> = samples
            .iter()
            .filter_map(|(path, _)| registry.get(path))
            .map(|e| e.language_id().to_string())
            .collect();
        for ext in registry.extensions() {
            let id = registry
                .get(&format!("x.{ext}"))
                .expect("registered")
                .language_id()
                .to_string();
            assert!(
                sampled.contains(&id),
                "no coverage sample for {id} (.{ext})"
            );
        }
        for (path, code) in samples {
            let ext = registry.get(path).expect("a registered extension");
            let total = u32::try_from(code.lines().count()).expect("small");
            let units = ext.extract_units(code, path, ChangedLines::All);
            let parts: Vec<SemanticUnit> = units
                .iter()
                .flat_map(|u| {
                    let split = ext.split_block(u);
                    if split.is_empty() {
                        vec![u.clone()]
                    } else {
                        split
                    }
                })
                .collect();
            for set in [&units, &parts] {
                for line in 1..=total {
                    let holders = set
                        .iter()
                        .filter(|u| u.start_line <= line && line <= u.end_line)
                        .count();
                    assert_eq!(holders, 1, "{path}: line {line} in {holders} units");
                }
            }
        }
    }

    #[test]
    fn all_lines_gives_the_same_units_as_the_set_of_every_line() {
        // [MAGI S6 loop 3, B9] `ChangedLines::All` replaces a set of every line for a file
        // reviewed whole; the units must not change.
        let samples = [
            ("a.rs", "use a::b;\n\n/// doc\npub fn plan(\n    a: u8,\n) -> u8 {\n    a\n}\n// gap\nimpl X {\n    fn y() {}\n}\nconst C: u8 = 1;\n"),
            ("a.c", "#include <x.h>\n\nint f(int a)\n{\n    return a;\n}\nstatic int g;\nextern \"C\" {\n    int h(void) {\n        return 0;\n    }\n}\n"),
            ("a.py", "import os\n\nX = 1\n\n@d\ndef f():\n    s = '''\ndef g():\n'''\n    return s\n\nclass C:\n    pass\n# tail\n"),
            ("a.java", "package p;\n\npublic class Foo {\n    public void run() {\n    }\n}\n"),
            ("a.js", "const a = 1;\nfunction f() {\n  return `${a}`;\n}\n\nclass K {}\n"),
            ("a.rs", ""),
            ("a.rs", "x"),
        ];
        let registry = LanguageRegistry::new();
        let view =
            |units: Vec<SemanticUnit>| -> Vec<(UnitKind, String, u32, u32, String, Vec<u32>)> {
                units
                    .into_iter()
                    .map(|u| {
                        (
                            u.kind,
                            u.name,
                            u.start_line,
                            u.end_line,
                            u.content,
                            u.changed_lines,
                        )
                    })
                    .collect()
            };
        for (path, text) in samples {
            let ex = registry.get(path).expect("registered");
            let total = u32::try_from(text.lines().count()).expect("small");
            let every: HashSet<u32> = (1..=total).collect();
            let from_set = view(ex.extract_units(text, path, &every));
            let from_all = view(ex.extract_units(text, path, ChangedLines::All));
            assert_eq!(from_all, from_set, "{path}: {text:?}");
        }
    }

    // --- Test 37: registry_dispatches_by_extension ---
    #[test]
    fn registry_dispatches_by_extension() {
        let registry = LanguageRegistry::new();
        let ext = registry.get("src/main.rs");
        assert!(ext.is_some(), ".rs should be registered");
        assert!(
            matches!(ext.unwrap(), ExtractorKind::BraceFamily(_)),
            ".rs should use BraceFamily extractor"
        );
    }

    // --- Test 38: registry_returns_none_for_unknown ---
    #[test]
    fn registry_returns_none_for_unknown() {
        let registry = LanguageRegistry::new();
        assert!(
            registry.get("data.xyz").is_none(),
            "Unknown extension should return None"
        );
    }

    #[test]
    fn no_extractor_panics_on_any_prefix_of_hostile_source() {
        // Release is panic=abort: hostile input must never abort an extractor.
        let samples = [
            "fn a() { let s = \"}\"; '\\'' /* { */ }\n#[x] fn b(",
            "def f(x):\n    '''\n  @d\nclass C:\n\tpass\"\"\"",
            "/* open\n} } { 'a' \"\\\" `t ${x}` r#\"x\"# \u{e9}\u{1F600}",
        ];
        let registry = LanguageRegistry::new();
        let every: HashSet<u32> = (1..=20).collect();
        for path in [
            "a.rs", "a.py", "a.c", "a.cpp", "a.js", "a.ts", "a.go", "a.java",
        ] {
            let ex = registry.get(path).expect("registered");
            for s in samples {
                for end in s.char_indices().map(|(i, _)| i).chain([s.len()]) {
                    for lines in [&every, &HashSet::new()] {
                        let _ = ex.extract_units(&s[..end], path, lines);
                    }
                }
            }
        }
    }

    #[test]
    fn the_default_registry_has_the_ported_extractors_and_none_for_config_files() {
        // `.rs` has an extractor and `rust` as its language; config and unknown files have
        // none (config_files is not ported).
        let registry = LanguageRegistry::new();
        assert!(registry.get("src/a.rs").is_some());
        for path in [
            "Cargo.toml",
            "notes.txt",
            "x.unknownlang",
            "a.yaml",
            "README.md",
        ] {
            assert!(registry.get(path).is_none(), "{path}");
        }
        assert_eq!(crate::review::context::detect_language("src/a.rs"), "rust");
    }

    #[test]
    fn a_file_name_without_an_extension_has_no_extractor() {
        // [MAGI S6 loop 6, B2a-m2] the text after the last dot was taken even when the name had
        // no dot, so a file named `rs` or `.rs` was scanned as Rust.
        let registry = LanguageRegistry::new();
        for path in [
            "rs",
            "src/py",
            ".rs",
            "src/.js",
            "dir.rs/file",
            "dir.rs\\file",
        ] {
            assert!(registry.get(path).is_none(), "{path}");
        }
        for path in ["a.rs", "src/b.test.ts", "C:\\x\\y.go"] {
            assert!(registry.get(path).is_some(), "{path}");
        }
    }

    #[test]
    fn a_crlf_file_gives_the_same_text_whole_split_or_through_the_fallback() {
        // [MAGI S6 loop 6, B2a-m3] declared green: every unit path splits with `str::lines`,
        // so no path keeps a '\r' another drops.
        let code = "impl A {\r\n    fn a() {\r\n        x();\r\n    }\r\n}\r\n";
        let registry = LanguageRegistry::new();
        let ext = registry.get("a.rs").expect("registered");
        let units = ext.extract_units(code, "a.rs", ChangedLines::All);
        let parts: Vec<SemanticUnit> = units.iter().flat_map(|u| ext.split_block(u)).collect();
        let every: HashSet<u32> = (1..=5).collect();
        let fallback = fallback_extract(code, "a.rs", &every);
        for unit in units.iter().chain(&parts).chain(&fallback) {
            assert!(!unit.content.contains('\r'), "{:?}", unit.content);
        }
        assert!(!parts.is_empty(), "the impl splits");
    }

    #[test]
    fn an_upper_case_extension_finds_its_extractor() {
        // [MAGI S6 loop 4, B1] a whole file named `A.RS` too large for one batch had no
        // extractor to split it, so the review failed as too large.
        let registry = LanguageRegistry::new();
        for path in ["src/A.RS", "m.Py", "x.JAVA", "y.Ts"] {
            assert!(registry.get(path).is_some(), "{path}");
        }
        assert!(registry.get("Makefile").is_none());
    }

    #[test]
    fn every_extractor_reports_its_extensions_through_the_trait() {
        let registry = LanguageRegistry::new();
        for ext in registry.extensions() {
            let ex = registry.get(&format!("a.{ext}")).expect("registered");
            assert!(
                ex.extensions().contains(&ext),
                "{ext}: {:?}",
                ex.extensions()
            );
        }
    }

    #[test]
    fn fallback_extract_ignores_changed_lines_past_the_end_of_the_file() {
        // [MAGI S6 loop 18, B2a-4] a changed line past the last line opened a window whose
        // start fell after its end, with no content and a changed line outside its range.
        let spans = |content: &str, changed: &[u32]| -> Vec<(u32, u32, Vec<u32>)> {
            let set: HashSet<u32> = changed.iter().copied().collect();
            fallback_extract(content, "a.txt", &set)
                .into_iter()
                .map(|u| (u.start_line, u.end_line, u.changed_lines))
                .collect()
        };
        assert_eq!(spans("a\nb\n", &[2, 40]), vec![(1, 2, vec![2])]);
        assert!(spans("a\nb\n", &[40]).is_empty());
        assert!(spans("", &[1]).is_empty());
    }

    #[test]
    fn gap_units_ignore_orphans_past_the_end_of_the_file() {
        // [MAGI B2a A3] `fallback_extract` left out a changed line past the last line, but
        // `gap_units` gave it a unit: inverted (start after end) when a construct ends the file,
        // or holding a changed line outside its own range.
        let lines = ["a", "b", "c"];
        assert!(gap_units(&lines, "a.rs", &[(1, 3)], vec![10]).is_empty());
        let units = gap_units(&lines, "a.rs", &[(1, 2)], vec![3, 10]);
        let spans: Vec<(u32, u32, Vec<u32>)> = units
            .into_iter()
            .map(|u| (u.start_line, u.end_line, u.changed_lines))
            .collect();
        assert_eq!(spans, vec![(3, 3, vec![3])]);
        assert!(gap_units(&[], "a.rs", &[], vec![1]).is_empty());
    }

    #[test]
    fn the_built_in_extractors_declare_disjoint_extensions() {
        // [MAGI B2a 5] a later extractor silently displaced an earlier one on a shared
        // extension. Passes by design: it guards the extractors added later.
        let mut declared: Vec<String> = brace_family::all_extractors()
            .iter()
            .flat_map(|e| e.extensions().iter().map(|x| x.to_ascii_lowercase()))
            .chain(
                python::PythonExtractor
                    .extensions()
                    .iter()
                    .map(|x| x.to_ascii_lowercase()),
            )
            .collect();
        let total = declared.len();
        declared.sort_unstable();
        declared.dedup();
        assert_eq!(declared.len(), total, "an extension is declared twice");
        assert_eq!(LanguageRegistry::new().extensions().count(), total);
    }

    #[test]
    fn the_registry_lists_its_extensions_in_sorted_order() {
        // [MAGI S6 loop 18, B2a-5] the extensions came in a hash map's order, which changes from
        // one process to the next.
        let registry = LanguageRegistry::new();
        let listed: Vec<&str> = registry.extensions().collect();
        let mut sorted = listed.clone();
        sorted.sort_unstable();
        assert_eq!(listed, sorted);
    }

    #[test]
    fn a_block_whose_content_ends_in_a_newline_splits_into_pieces_inside_the_block() {
        // [MAGI S6 loop 18, B2a-7] the content was split on '\n', so a trailing newline gave a
        // phantom last line and the closing piece ran one line past the block. A piece between
        // members holds only the block's changed lines inside it, none here.
        let block = SemanticUnit {
            kind: UnitKind::Impl,
            name: "X".to_string(),
            file: "a.rs".to_string(),
            start_line: 10,
            end_line: 12,
            content: "impl X {\n    fn a() {}\n}\n".to_string(),
            changed_lines: vec![11],
        };
        let pieces = split_into_members(&block, vec![(UnitKind::Function, "a".to_string(), 2, 2)]);
        let spans: Vec<(&str, UnitKind, u32, u32, Vec<u32>)> = pieces
            .iter()
            .map(|u| {
                (
                    u.name.as_str(),
                    u.kind,
                    u.start_line,
                    u.end_line,
                    u.changed_lines.clone(),
                )
            })
            .collect();
        assert_eq!(
            spans,
            vec![
                ("X", UnitKind::Impl, 10, 10, vec![]),
                ("a", UnitKind::Method, 11, 11, vec![11]),
                ("X", UnitKind::Impl, 12, 12, vec![]),
            ]
        );
    }

    #[test]
    fn a_changed_line_zero_gives_no_unit() {
        // [MAGI S6 loop 19, B2a-1] lines are 1-based, but a set holding 0 opened a fallback
        // window holding a line outside its range, and a gap unit ending before its start.
        let set: HashSet<u32> = [0].into_iter().collect();
        assert!(fallback_extract("a\nb\n", "a.txt", &set).is_empty());
        let with_two: HashSet<u32> = [0, 2].into_iter().collect();
        let units = fallback_extract("a\nb\n", "a.txt", &with_two);
        assert_eq!(
            units
                .iter()
                .map(|u| (u.start_line, u.end_line, u.changed_lines.clone()))
                .collect::<Vec<_>>(),
            vec![(1, 2, vec![2])]
        );
        let registry = LanguageRegistry::new();
        let rust = registry.get("a.rs").expect("registered");
        let units = rust.extract_units("fn f() {\n}\n", "a.rs", &set);
        assert!(
            units.is_empty(),
            "{:?}",
            units
                .iter()
                .map(|u| (u.start_line, u.end_line))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_block_with_unsorted_changed_lines_splits_with_each_line_in_its_piece() {
        // [MAGI S6 loop 19, B2a-6] the pieces took their share by binary search, which needs the
        // block's changed lines sorted; a block built with them unsorted gave pieces the wrong
        // lines. The public `split_block` now sorts a copy.
        let registry = LanguageRegistry::new();
        let rust = registry.get("a.rs").expect("registered");
        let block = SemanticUnit {
            kind: UnitKind::Impl,
            name: "X".to_string(),
            file: "a.rs".to_string(),
            start_line: 1,
            end_line: 4,
            content: "impl X {\n    fn a() {}\n    fn b() {}\n}".to_string(),
            changed_lines: vec![3, 4, 1, 2],
        };
        let pieces: Vec<(String, Vec<u32>)> = rust
            .split_block(&block)
            .into_iter()
            .map(|u| (u.name, u.changed_lines))
            .collect();
        assert_eq!(
            pieces,
            vec![
                ("X".to_string(), vec![1]),
                ("a".to_string(), vec![2]),
                ("b".to_string(), vec![3]),
                ("X".to_string(), vec![4]),
            ]
        );
    }

    #[test]
    fn enclosing_unit_picks_the_narrowest_unit_that_contains_the_line() {
        // [RED-DRYRUN 2026-10-17, D4] Panoptico's extractor yields top-level units only (measured:
        // `struct A; impl A { fn f }` is ONE unit "A" 1-6), so the nesting is built by hand.
        let units = vec![span_unit("A", 1, 6), span_unit("f", 3, 5)];
        let u = enclosing_unit(&units, 4).expect("line 4 is inside f");
        assert_eq!(u.name, "f");
        assert_eq!((u.start_line, u.end_line), (3, 5));
    }

    #[test]
    fn enclosing_unit_is_none_outside_every_unit() {
        // [RED-DRYRUN 2026-10-18] With an empty list no stub mutation could turn this red; one unit
        // that does not contain the line makes `units.first()` a red mutation.
        let units = vec![span_unit("A", 1, 6)];
        assert!(enclosing_unit(&units, 10).is_none());
        assert!(enclosing_unit(&[], 1).is_none());
    }

    /// A unit covering `start..=end` of `a.rs`. [CP2 MS3 pre-loop] MS2 approved does not port
    /// Panoptico's `make_unit`.
    fn span_unit(name: &str, start: u32, end: u32) -> SemanticUnit {
        SemanticUnit {
            kind: UnitKind::Function,
            name: name.into(),
            file: "a.rs".into(),
            start_line: start,
            end_line: end,
            content: String::new(),
            changed_lines: Vec::new(),
        }
    }
    #[test]
    fn a_js_test_base_name_keeps_every_dot_before_its_mark() {
        // REQ-T02 (review round 1): only the `.test`/`.spec` mark is stripped; the Angular/NestJS name
        // `pay.service.spec.ts` is about `pay.service.ts`, not about `pay`.
        let reg = LanguageRegistry::new();
        let ts = reg.get("src/pay.service.spec.ts").expect("typescript");
        assert_eq!(
            ts.test_base_name("src/pay.service.spec.ts").as_deref(),
            Some("pay.service")
        );
        assert_eq!(
            ts.test_base_name("src/pay.service.test.ts").as_deref(),
            Some("pay.service")
        );
        let cands = ts.candidate_test_paths("src/pay.service.ts");
        assert!(
            cands.contains(&"src/pay.service.spec.ts".to_string()),
            "{cands:?}"
        );
        assert!(
            cands.contains(&"src/pay.service.test.ts".to_string()),
            "{cands:?}"
        );
        for c in &cands {
            assert_eq!(
                ts.test_base_name(c).as_deref(),
                Some("pay.service"),
                "{c} maps back"
            );
        }
    }

    #[test]
    fn a_python_function_named_test_without_an_underscore_is_not_a_test_unit() {
        // REQ-T16 a (review round 1): the convention is `def test_*` and `class Test*`; `testable()` is code.
        let reg = LanguageRegistry::new();
        let path = "tests/test_a.py";
        let ex = reg.get(path).expect("python");
        let src = "def testable():\n    return 1\n\ndef test_a():\n    assert testable() == 1\n\nclass TestB:\n    def testing_mode(self):\n        return 2\n";
        let names: Vec<String> = units_one_level_down(ex, src, path)
            .into_iter()
            .filter(|u| ex.is_test_unit(u))
            .map(|u| u.name)
            .collect();
        assert_eq!(names, vec!["test_a".to_string()]);
        let class = ex
            .extract_units(src, path, ChangedLines::All)
            .into_iter()
            .find(|u| u.name == "TestB")
            .expect("fixture: the class is one unit");
        assert!(
            !ex.is_test_unit(&class),
            "a class with no `def test_` method is no test container"
        );
    }

    #[test]
    fn a_go_test_function_counts_only_as_a_top_level_function_of_a_test_file() {
        // [Loop4 3A L4] `go test` runs `func TestXxx(*testing.T)` of a `_test.go` file only: a production helper of
        // that name (a conformance suite) and a method are not tests.
        let reg = LanguageRegistry::new();
        for (path, src, is_test) in [
            ("a_test.go", "func TestFoo(t *testing.T) {\n    if A() != 1 { t.Error(\"x\") }\n}\n", true),
            ("storetest/store.go", "func TestStore(t *testing.T, s Store) {\n    if s.Get() != 1 { t.Error(\"x\") }\n}\n", false),
            ("a_test.go", "func (s S) TestFoo(t *testing.T) {\n    if A() != 1 { t.Error(\"x\") }\n}\n", false),
        ] {
            let ex = reg.get(path).expect("go");
            let units = ex.extract_units(src, path, ChangedLines::All);
            let unit = units.first().expect("fixture: one unit");
            assert_eq!(ex.is_test_unit(unit), is_test, "{path}: {src}");
        }
    }

    #[test]
    fn go_names_are_read_as_unicode_identifiers() {
        // L5 (iteration 8): the `*testing.T` parameter name was read back with an ASCII check, so `té` was not found,
        // the reader fell back to `t`, saw no assertion and the unit got a false "contain no assertion" note. And
        // `Testé` counted as a test though `go test` skips it: the letter after `Test` is lowercase.
        let reg = LanguageRegistry::new();
        let go = reg.get("a_test.go").expect("go");
        assert!(go.has_assertion(
            "func TestA(té *testing.T) {\n    if A() != 1 { té.Error(\"x\") }\n}\n"
        ));
        assert!(go.is_skipped_test("func TestA(té *testing.T) {\n    té.Skip(\"x\")\n}\n"));
        let src = "func Testé(t *testing.T) {\n    if A() != 1 { t.Error(\"x\") }\n}\n";
        let units = go.extract_units(src, "a_test.go", ChangedLines::All);
        let unit = units.first().expect("fixture: one unit");
        assert!(!go.is_test_unit(unit), "{unit:#?}");
    }

    #[test]
    fn python_imports_accept_any_whitespace_and_semicolon_separated_statements() {
        // [Loop4 3A L8] `import\tpkg.audit` was skipped, and `import os; import pkg.audit` read `os;` and lost the
        // second statement.
        let reg = LanguageRegistry::new();
        let im = |t: &str| reg.get("t.py").expect("known").imported_modules(t);
        assert_eq!(im("import\tpkg.audit\n"), vec!["pkg/audit".to_string()]);
        assert_eq!(im("import  pkg.audit\n"), vec!["pkg/audit".to_string()]);
        assert_eq!(
            im("import os; import pkg.audit\n"),
            vec!["pkg/audit".to_string()]
        );
        assert_eq!(im("import pkg.audit;\n"), vec!["pkg/audit".to_string()]);
        assert_eq!(
            im("x = 1; from pkg.audit import check\n"),
            vec!["pkg/audit".to_string(), "pkg/audit/check".to_string()]
        );
        assert_eq!(
            im("from\tpkg.audit\timport\tcheck\n"),
            vec!["pkg/audit".to_string(), "pkg/audit/check".to_string()]
        );
        // A name that only starts like the keyword is no import.
        assert!(im("importer = 1\nfromage = 2\n").is_empty());
    }

    #[test]
    fn java_method_annotations_are_read_in_the_header_only() {
        // [Loop4 3A L7] `@Test`, `@Disabled` and `@Ignore` of a method count before its signature, not anywhere in
        // its body: an annotated method of an anonymous class inside a helper made the helper a test (or skipped).
        let reg = LanguageRegistry::new();
        let path = "FooTest.java";
        let ex = reg.get(path).expect("java");
        for (method, is_test, skipped) in [
            ("@Test\nvoid a() { assertEquals(1, f()); }", true, false),
            ("void helper() { new Runnable() { @Test public void run() { assertEquals(1, f()); } }; }", false, false),
            ("@Test\nvoid a() { new Runnable() { @Disabled public void run() {} }; assertEquals(1, f()); }", true, false),
            ("@Disabled\n@Test\nvoid a() { assertEquals(1, f()); }", true, true),
            // An annotation argument may hold braces: the header runs to the first `{` outside parentheses.
            ("@ValueSource(ints = {1, 2})\n@ParameterizedTest\nvoid a(int x) { assertEquals(1, f(x)); }", true, false),
            ("@Ignore(\"x\")\n@Test(expected = Exception.class)\nvoid a() { f(); }", true, true),
        ] {
            let src = format!("class FooTest {{\n{method}\n}}\n");
            let unit = units_one_level_down(ex, &src, path)
                .into_iter()
                .find(|u| u.kind != UnitKind::Class)
                .expect("fixture: the method is one unit");
            assert_eq!(ex.is_test_unit(&unit), is_test, "test unit: {method}");
            assert_eq!(ex.is_skipped_test(&unit.content), skipped, "skipped: {method}");
        }
    }

    #[test]
    fn a_one_line_control_statement_is_not_a_call_unit() {
        // U19 (review round 1): the rule is for calls; a keyword statement is no callee.
        let reg = LanguageRegistry::new();
        for path in ["bar.js", "bar.ts"] {
            let ex = reg.get(path).expect("known");
            for src in [
                "if (ready) { items.forEach((x) => log(x)); }\n",
                "for (const x of xs) { xs.map((y) => y); }\n",
                "while (go()) { run(function () { step(); }); }\n",
            ] {
                let names: Vec<String> = ex
                    .extract_units(src, path, ChangedLines::All)
                    .into_iter()
                    .map(|u| u.name)
                    .collect();
                assert!(
                    !names
                        .iter()
                        .any(|n| ["if", "for", "while"].contains(&n.as_str())),
                    "{path}: {src} gave {names:?}"
                );
            }
        }
    }

    #[test]
    fn a_class_literal_is_not_a_class_declaration_for_skipped_scopes() {
        // REQ-T16d (review round 1): `E.class` in a disabled one-line test must not open a scope that covers the
        // next, live test.
        let reg = LanguageRegistry::new();
        let java = reg.get("PayTest.java").expect("java");
        let text = "class PayTest {\n    @Disabled\n    @Test\n    void a() { assertThrows(E.class, () -> f()); }\n    @Test\n    void b() { assertEquals(1, f()); }\n}\n";
        let scopes = java.skipped_scopes(text);
        assert!(
            !scopes.iter().any(|&(a, b)| a <= 6 && 6 <= b),
            "line 6 is live: {scopes:?}"
        );
    }

    #[test]
    fn a_skip_or_failure_query_is_not_a_mark() {
        // REQ-T16 b/T16d (review round 1): a mark ends at an identifier boundary; `t.Skipped()` and `t.Failed()`
        // only ask, and `@pytest.mark.skip_slow` is a mark of the user's own.
        let reg = LanguageRegistry::new();
        let go = reg.get("a_test.go").expect("go");
        assert!(
            !go.is_skipped_test("func TestA(t *testing.T) {\n    if t.Skipped() { log() }\n}\n")
        );
        assert!(!go.has_assertion("func TestA(t *testing.T) {\n    if t.Failed() { log() }\n}\n"));
        let py = reg.get("t.py").expect("python");
        assert!(!py.is_skipped_test("@pytest.mark.skip_slow\ndef test_a():\n    assert a() == 1\n"));
    }
    #[test]
    fn standard_assertion_marks_of_each_framework_count() {
        // REQ-T16 b is an open list of families (review round 1, controller decision): the standard assertions of
        // each language's main framework count, one row per mark.
        let reg = LanguageRegistry::new();
        for (path, text) in [
            ("a.rs", "#[test]\nfn t() {\n    assert!(a());\n}\n"),
            ("a.rs", "#[test]\nfn t() {\n    assert_eq!(a(), 1);\n}\n"),
            ("a.rs", "#[test]\nfn t() {\n    assert_ne!(a(), 2);\n}\n"),
            ("a.rs", "#[test]\nfn t() {\n    debug_assert!(a());\n}\n"),
            (
                "a.rs",
                "#[test]\nfn t() {\n    debug_assert_eq!(a(), 1);\n}\n",
            ),
            (
                "a.rs",
                "#[test]\nfn t() {\n    debug_assert_ne!(a(), 2);\n}\n",
            ),
            ("a.rs", "#[test]\n#[should_panic]\nfn t() {\n    a();\n}\n"),
            ("test_a.py", "def test_a():\n    assert a() == 1\n"),
            (
                "test_a.py",
                "def test_a():\n    with pytest.raises(ValueError):\n        a()\n",
            ),
            (
                "test_a.py",
                "def test_a():\n    if a():\n        pytest.fail(\"x\")\n",
            ),
            ("test_a.py", "def test_a(self):\n    self.assertTrue(a())\n"),
            (
                "a_test.go",
                "func TestA(t *testing.T) {\n    if A() != 1 { t.Error(\"x\") }\n}\n",
            ),
            (
                "a_test.go",
                "func TestA(t *testing.T) {\n    if A() != 1 { t.Fatal(\"x\") }\n}\n",
            ),
            (
                "a_test.go",
                "func TestA(t *testing.T) {\n    assert.Equal(t, 1, A())\n}\n",
            ),
            (
                "a_test.go",
                "func TestA(t *testing.T) {\n    require.NoError(t, A())\n}\n",
            ),
            (
                "FooTest.java",
                "@Test\nvoid a() {\n    assertEquals(1, f());\n}\n",
            ),
            (
                "FooTest.java",
                "@Test\nvoid a() {\n    assertTrue(f());\n}\n",
            ),
            (
                "FooTest.java",
                "@Test\nvoid a() {\n    assertNotNull(f());\n}\n",
            ),
            (
                "FooTest.java",
                "@Test\nvoid a() {\n    assertThrows(E.class, () -> f());\n}\n",
            ),
            (
                "FooTest.java",
                "@Test\nvoid a() {\n    assertThat(f()).isEqualTo(1);\n}\n",
            ),
            (
                "FooTest.java",
                "@Test\nvoid a() {\n    if (f() != 1) { fail(\"x\"); }\n}\n",
            ),
            ("main.cc", "TEST_CASE(\"a\") {\n  REQUIRE(f() == 1);\n}\n"),
            ("main.cc", "TEST_CASE(\"a\") {\n  CHECK(f() == 1);\n}\n"),
            ("main.cc", "TEST(A, B) {\n  EXPECT_EQ(f(), 1);\n}\n"),
            ("main.cc", "TEST(A, B) {\n  ASSERT_EQ(f(), 1);\n}\n"),
            (
                "foo.test.ts",
                "it('a', () => {\n  expect(f()).toBe(1);\n});\n",
            ),
            (
                "foo.test.ts",
                "it('a', async () => {\n  expect.assertions(1);\n  await f();\n});\n",
            ),
            ("foo.test.ts", "it('a', () => {\n  assert(f());\n});\n"),
            (
                "foo.test.ts",
                "it('a', () => {\n  assert.strictEqual(f(), 1);\n});\n",
            ),
        ] {
            assert!(
                reg.get(path).expect("known").has_assertion(text),
                "{path}: {text}"
            );
        }
    }

    #[test]
    fn a_rust_assert_family_macro_counts_and_a_lookalike_does_not() {
        // [Loop2 iter15 L3 a] The Rust marks were six exact macros under a rustdoc that claimed a family:
        // `assert_matches!`, `insta::assert_snapshot!` and `prop_assert_eq!` read "contain no assertion".
        let reg = LanguageRegistry::new();
        let rust = reg.get("tests/a.rs").expect("rust");
        for (text, asserts) in [
            (
                "#[test]\nfn t() { assert_matches!(pay(1), Ok(_)); }\n",
                true,
            ),
            (
                "#[test]\nfn t() { insta::assert_snapshot!(pay(1)); }\n",
                true,
            ),
            ("#[test]\nfn t() { prop_assert_eq!(pay(1), 2); }\n", true),
            (
                "#[test]\nfn t() { debug_assert_matches!(pay(1), Ok(_)); }\n",
                true,
            ),
            (
                "#[test]\nfn t() { assert_json_diff::assert_json_eq![pay(1), 2]; }\n",
                true,
            ),
            ("#[test]\nfn t() { let assertion = pay(1); }\n", false),
            ("#[test]\nfn t() { my_assert(pay(1)); }\n", false),
            ("#[test]\nfn t() { my_assert!(pay(1)); }\n", false),
            ("#[test]\nfn t() { if assert_ok != 1 { pay(1); } }\n", false),
        ] {
            assert_eq!(rust.has_assertion(text), asserts, "{text}");
        }
    }

    #[test]
    fn a_python_test_name_continues_with_a_non_lowercase_character() {
        // [Loop2 iter15 L3 b] unittest collects `testPay` and `test1`; a `def test_`-only rule saw no test in the
        // class. A lowercase continuation (`testing_helper`) stays a helper.
        let reg = LanguageRegistry::new();
        let path = "tests/test_pay.py";
        let ex = reg.get(path).expect("python");
        let class_only =
            "class TestPay(unittest.TestCase):\n    def testPay(self):\n        self.assertEqual(pay(1), 2)\n";
        let more = "    def test1(self):\n        self.assertTrue(pay(1))\n";
        let src = format!("{class_only}{more}    def testing_helper(self):\n        return 1\n");
        let all = units_one_level_down(ex, &src, path);
        let names: Vec<&str> = all
            .iter()
            .filter(|u| ex.is_test_unit(u))
            .map(|u| u.name.as_str())
            .collect();
        assert_eq!(names, vec!["testPay", "test1"]);
        let units = ex.extract_units(class_only, path, ChangedLines::All);
        assert!(
            units
                .iter()
                .any(|u| u.name == "TestPay" && ex.is_test_unit(u)),
            "a class whose only test is camelCase is a test container"
        );
    }

    #[test]
    fn a_catch2_scenario_is_a_test_unit() {
        // REQ-T16 a (review round 1, controller decision): the plan names `SCENARIO` beside `TEST_CASE` as a header.
        let reg = LanguageRegistry::new();
        let path = "tests/main.cc";
        let ex = reg.get(path).expect("cpp");
        let src = "SCENARIO(\"pays\") {\n  REQUIRE(f() == 1);\n}\n";
        let units = ex.extract_units(src, path, ChangedLines::All);
        let unit = units
            .iter()
            .find(|u| u.name == "SCENARIO")
            .expect("fixture: the scenario block is one unit");
        assert!(ex.is_test_unit(unit));
    }
    #[test]
    fn a_qualified_java_assertion_counts_and_an_arbitrary_receiver_does_not() {
        // REQ-T16 b (review round 2): JUnit's static calls are often written through their class, also fully
        // qualified; a `.assert*` of any other receiver is a helper of the code under test, not an assertion.
        let reg = LanguageRegistry::new();
        let java = reg.get("FooTest.java").expect("java");
        for (text, asserts) in [
            (
                "@Test
void a() {
    Assertions.assertEquals(1, f());
}
",
                true,
            ),
            (
                "@Test
void a() {
    Assert.assertTrue(f());
}
",
                true,
            ),
            (
                "@Test
void a() {
    org.junit.Assert.assertEquals(1, f());
}
",
                true,
            ),
            (
                "@Test
void a() {
    if (f() != 1) { Assertions.fail(\"x\"); }
}
",
                true,
            ),
            (
                "@Test
void a() {
    validator.assertValid(f());
}
",
                false,
            ),
            (
                "@Test
void a() {
    MyAssert.assertTrue(f());
}
",
                false,
            ),
        ] {
            assert_eq!(java.has_assertion(text), asserts, "{text}");
        }
    }

    #[test]
    fn a_one_line_dotted_test_call_is_a_function_unit_not_filler() {
        // U19: a one-line call whose callee carries a dot (`it.skip`, `test.skip`) is a Function unit like its
        // multi-line form, never the TopLevel filler; the skip tests read the callee from the content, which the
        // filler also holds, so only the unit kind tells the two apart.
        let reg = LanguageRegistry::new();
        let multi = "it.skip('a', () => {
  expect(pay(1)).toBe(2);
});
";
        for path in ["bar.test.ts", "bar.test.js"] {
            let ex = reg.get(path).expect("known");
            let kinds = |src: &str| -> Vec<UnitKind> {
                ex.extract_units(src, path, ChangedLines::All)
                    .into_iter()
                    .map(|u| u.kind)
                    .collect()
            };
            assert_eq!(
                kinds(multi),
                vec![UnitKind::Function],
                "{path}: fixture, the multi-line form"
            );
            for src in [
                "test.skip('t', () => expect(pay(1)).toBe(2));
",
                "it.skip('a', () => { expect(pay(1)).toBe(2); });
",
            ] {
                assert_eq!(kinds(src), kinds(multi), "{path}: {src}");
            }
        }
    }

    #[test]
    fn a_java_test_by_directory_without_a_name_mark_keeps_its_whole_name() {
        // REQ-T02: `Test` is a mark only when an uppercase letter follows it, so a file that is a test by its
        // directory alone keeps its whole name as its base name; `TestLuhn` still gives `Luhn`.
        let reg = LanguageRegistry::new();
        let java = reg.get("Foo.java").expect("java");
        for (path, base) in [
            ("src/test/Testimony.java", Some("Testimony")),
            ("src/test/java/a/Testimony.java", Some("Testimony")),
            ("src/test/TestLuhn.java", Some("Luhn")),
            ("src/test/LuhnTest.java", Some("Luhn")),
        ] {
            assert_eq!(java.test_base_name(path).as_deref(), base, "{path}");
        }
    }

    #[test]
    fn a_cpp_assertion_mark_is_not_the_start_of_another_word() {
        // REQ-T16 b: `CHECK` and `REQUIRE` cover their own family (`CHECK_FALSE(`, `REQUIRE_THROWS(`), never another
        // uppercase word that starts with them (`CHECKSUM(`, `REQUIREMENTS(`).
        let reg = LanguageRegistry::new();
        for path in ["main.cc", "main.c"] {
            let ex = reg.get(path).expect("known");
            for (body, asserts) in [
                ("CHECKSUM(buf);", false),
                ("REQUIREMENTS(spec);", false),
                ("CHECKED(x);", false),
                ("CHECK(f() == 1);", true),
                ("CHECK (f() == 1);", true),
                ("CHECK_FALSE(f());", true),
                ("REQUIRE(f() == 1);", true),
                ("REQUIRE_THROWS(f());", true),
                ("REQUIRE_THROWS_AS(f(), E);", true),
                ("EXPECT_EQ(f(), 1);", true),
                ("ASSERT_TRUE(f());", true),
            ] {
                let text = format!("TEST_CASE(\"a\") {{\n  {body}\n}}\n");
                assert_eq!(ex.has_assertion(&text), asserts, "{path}: {body}");
            }
        }
    }

    #[test]
    fn a_mark_glued_to_a_non_ascii_letter_is_part_of_another_identifier() {
        // [Loop2 L11] Identifiers are Unicode in every language here: an ASCII-only boundary read `caféassert` as
        // the `assert` keyword, so a test with no assertion counted as one (a false judge note instead of REQ-T16b).
        let reg = LanguageRegistry::new();
        for (path, text) in [
            ("test_a.py", "def test_a():\n    caféassert = 1\n    a()\n"),
            ("main.cc", "TEST_CASE(\"a\") {\n  ÜCHECK(f() == 1);\n}\n"),
            ("a.rs", "#[test]\nfn t() {\n    éassert!(a());\n}\n"),
        ] {
            assert!(
                !reg.get(path).expect("known").has_assertion(text),
                "{path}: {text}"
            );
        }
        // The plain marks still count.
        assert!(reg
            .get("test_a.py")
            .expect("known")
            .has_assertion("def test_a():\n    café = 1\n    assert a()\n"));
    }

    #[test]
    fn should_panic_is_an_assertion_only_as_a_whole_attribute() {
        // [Loop2 L12] `#[should_panic` matched as a prefix, so `#[should_panic_on_ci]`, another attribute, counted
        // as an assertion.
        let ex = LanguageRegistry::new();
        let ex = ex.get("a.rs").expect("known");
        for (attribute, asserts) in [
            ("#[should_panic]", true),
            ("#[should_panic(expected = \"x\")]", true),
            ("#[should_panic ]", true),
            ("#[should_panic (expected = \"x\")]", true),
            ("#[should_panic_on_ci]", false),
            ("#[should_panicky]", false),
        ] {
            let text = format!("#[test]\n{attribute}\nfn t() {{\n    a();\n}}\n");
            assert_eq!(ex.has_assertion(&text), asserts, "{attribute}");
        }
    }

    /// Nesting depth far past any bound on import groups: an unbounded recursion overflows the small stack below.
    const HOSTILE_IMPORT_DEPTH: usize = 100_000;
    /// A deliberately small stack: a bounded expansion fits, one frame per nesting level does not.
    const SMALL_IMPORT_STACK_BYTES: usize = 256 * 1024;

    /// Runs `imported_modules` of the extractor of `path` over `text` on a thread with [`SMALL_IMPORT_STACK_BYTES`]
    /// of stack and returns its result; a stack overflow aborts the test process, which fails the test.
    fn imports_on_small_stack(path: &'static str, text: String) -> Vec<String> {
        std::thread::Builder::new()
            .stack_size(SMALL_IMPORT_STACK_BYTES)
            .spawn(move || {
                LanguageRegistry::new()
                    .get(path)
                    .expect("known")
                    .imported_modules(&text)
            })
            .expect("spawn")
            .join()
            .expect("join")
    }

    #[test]
    fn deeply_nested_rust_use_groups_are_ignored_without_overflowing_the_stack() {
        // C1: a hostile `use a::{{{…b…}}};` nested far past the bound must not recurse once per level (a stack
        // overflow aborts the review); past the bound the import is ignored.
        let open = "{".repeat(HOSTILE_IMPORT_DEPTH);
        let close = "}".repeat(HOSTILE_IMPORT_DEPTH);
        let text = format!("use a::{open}b{close};\n");
        assert!(imports_on_small_stack("tests/x.rs", text).is_empty());
        // A real nested group still expands.
        assert_eq!(
            imports_on_small_stack("tests/x.rs", "use a::{b::{c::{d}}};\n".to_string()),
            vec!["a/b/c/d".to_string()]
        );
    }

    #[test]
    fn deeply_nested_python_import_parentheses_are_ignored_without_overflowing_the_stack() {
        // C1: `import ((((…a…))))` nested far past the bound is ignored, never recursed once per level.
        let open = "(".repeat(HOSTILE_IMPORT_DEPTH);
        let close = ")".repeat(HOSTILE_IMPORT_DEPTH);
        let text = format!("import {open}pkg{close}\n");
        assert!(imports_on_small_stack("tests/test_x.py", text).is_empty());
        assert_eq!(
            imports_on_small_stack("tests/test_x.py", "import (pkg)\n".to_string()),
            vec!["pkg".to_string()]
        );
    }

    /// The failure deadline of the scan-cost tests below. A linear scan of their inputs takes well under a second
    /// even in a debug build under a loaded suite; a scan that rereads the rest of the text at every trigger takes
    /// minutes. Generous on purpose: it waits on the scan's completion, it does not measure it.
    const LINEAR_SCAN_DEADLINE: std::time::Duration = std::time::Duration::from_secs(30);

    /// Runs `scan` on its own thread and returns its result, failing the test when it has not finished within
    /// [`LINEAR_SCAN_DEADLINE`] (a scan that is not linear in its input).
    fn finishes_in_linear_time<T: Send + 'static>(
        what: &str,
        scan: impl FnOnce() -> T + Send + 'static,
    ) -> T {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(scan());
        });
        match rx.recv_timeout(LINEAR_SCAN_DEADLINE) {
            Ok(value) => value,
            Err(_) => panic!("{what}: the scan did not finish within {LINEAR_SCAN_DEADLINE:?}; it rereads the text"),
        }
    }

    #[test]
    fn many_rust_use_words_without_a_semicolon_are_read_in_linear_time() {
        // C2: one million `use` words and no `;` (4 MB). Each `use` that searched to the end for its `;` reread
        // the rest of the text: about 2·10^12 bytes, minutes. Read once, it is a few milliseconds per megabyte.
        let text = "use ".repeat(1_000_000);
        let found = finishes_in_linear_time("rust use", move || {
            LanguageRegistry::new()
                .get("tests/x.rs")
                .expect("known")
                .imported_modules(&text)
        });
        assert!(found.is_empty());
    }

    #[test]
    fn many_rust_mod_words_on_one_unterminated_line_are_read_in_linear_time() {
        // C2: one million `mod` words on one line with no line break (4 MB). Each `mod` that searched to the end
        // for its line break reread the rest: about 2·10^12 bytes, minutes.
        let text = "mod ".repeat(1_000_000);
        let found = finishes_in_linear_time("rust mod", move || {
            LanguageRegistry::new()
                .get("tests/x.rs")
                .expect("known")
                .imported_modules(&text)
        });
        assert!(found.is_empty());
        // A declaration still counts on its own line, at the end of the text, and after an unterminated one.
        let reg = LanguageRegistry::new();
        let rust = reg.get("tests/x.rs").expect("known");
        assert_eq!(
            rust.imported_modules("mod a;\nuse b::c;\nmod d;\n"),
            vec!["./a".to_string(), "b/c".to_string(), "./d".to_string()]
        );
    }

    #[test]
    fn a_go_mark_through_a_field_holding_the_testing_t_counts() {
        // Loop2 iter11 L3: `h.t.Error(` was refused by the left boundary (`.`), a false "contain no assertion" line.
        let reg = LanguageRegistry::new();
        let go = reg.get("pay_test.go").expect("known");
        assert!(go.has_assertion(
            "func TestPay(t *testing.T) {\n    h := helper{t: t}\n    h.t.Error(\"x\")\n}\n"
        ));
        assert!(go.is_skipped_test(
            "func TestPay(t *testing.T) {\n    h := helper{t: t}\n    h.t.Skip()\n}\n"
        ));
        // The suffix protection stays: `st` is not the receiver `t`.
        assert!(!go.has_assertion("func TestPay(t *testing.T) {\n    st.Error(\"x\")\n}\n"));
        assert!(!go.is_skipped_test("func TestPay(t *testing.T) {\n    st.Skip()\n}\n"));
    }

    #[test]
    fn many_testing_t_declarations_in_a_go_test_are_read_in_linear_time() {
        // Loop2 iter11 L2: each receiver was deduped against a Vec and matched by a full scan of the text.
        const DECLS: usize = 200_000;
        let mut text = String::from("func TestA(t *testing.T) {\n");
        for i in 0..DECLS {
            text.push_str(&format!("    var v{i} *testing.T\n"));
        }
        text.push_str("    t.Error(\"x\")\n}\n");
        let found = finishes_in_linear_time("go receivers", move || {
            let reg = LanguageRegistry::new();
            let go = reg.get("pay_test.go").expect("known");
            (go.has_assertion(&text), go.is_skipped_test(&text))
        });
        assert_eq!(found, (true, false));
    }

    #[test]
    fn every_name_of_a_multi_name_testing_t_declaration_is_a_receiver() {
        // Loop2 iter12 L1: `a, b *testing.T` registered only `b`; a test asserting through `a` read "no assertion".
        let reg = LanguageRegistry::new();
        let go = reg.get("pay_test.go").expect("known");
        assert!(go.has_assertion(
            "func TestPay(t *testing.T) {\n    check := func(a, b *testing.T) { a.Error(\"x\") }\n    check(t, t)\n}\n"
        ));
        assert!(go.is_skipped_test(
            "func TestPay(t *testing.T) {\n    check := func(a, b *testing.T) { a.Skip() }\n    check(t, t)\n}\n"
        ));
        // A type before the list is no name: `T` of `testing.T` never becomes a receiver.
        assert!(!go.has_assertion("func f(a *testing.T, b *testing.T) {\n    T.Error(\"x\")\n}\n"));
    }

    #[test]
    fn a_long_multi_name_testing_t_declaration_is_read_in_linear_time() {
        // Loop2 iter12 L1: the name list before one `*testing.T` is read back once, whatever its length.
        let names = (0..200_000)
            .map(|i| format!("v{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let text = format!(
            "func TestA(t *testing.T) {{\n    var {names} *testing.T\n    t.Error(\"x\")\n}}\n"
        );
        let found = finishes_in_linear_time("go receiver list", move || {
            let reg = LanguageRegistry::new();
            let go = reg.get("pay_test.go").expect("known");
            (go.has_assertion(&text), go.is_skipped_test(&text))
        });
        assert_eq!(found, (true, false));
    }

    #[test]
    fn many_unclosed_disabled_java_classes_are_scoped_in_linear_time() {
        // C2: 100 000 lines `@Disabled class A {` whose blocks never close (2 MB). Each class that followed braces
        // to the end of the file, and counted every annotation line above it, reread the rest: about 10^11
        // characters, past eight minutes in a debug build; read once, under a second.
        const CLASSES: usize = 100_000;
        let mut text = "@Disabled class A {\n".repeat(CLASSES);
        text.push_str("@Test void t() { assertTrue(true); }\n");
        let scopes = finishes_in_linear_time("java classes", move || {
            LanguageRegistry::new()
                .get("src/test/java/ATest.java")
                .expect("known")
                .skipped_scopes(&text)
        });
        assert_eq!(scopes.len(), CLASSES);
        let last_line = u32::try_from(CLASSES + 1).expect("small");
        assert_eq!(scopes.first(), Some(&(1, last_line)));
    }

    #[test]
    fn many_disabled_java_classes_on_one_line_are_scoped_in_linear_time() {
        // [Loop3 2B L12] 150 000 `@Disabled class A { }` declarations on ONE line (3 MB): every declaration matched
        // the line's marks against its own span by a scan from the first mark, about 10^10 comparisons; one forward
        // pass over the sorted marks reads each once.
        const CLASSES: usize = 150_000;
        let text = "@Disabled class A { } ".repeat(CLASSES);
        let scopes = finishes_in_linear_time("one-line java classes", move || {
            LanguageRegistry::new()
                .get("src/test/java/ATest.java")
                .expect("known")
                .skipped_scopes(&text)
        });
        assert_eq!(scopes.len(), CLASSES);
    }

    #[test]
    fn many_unclosed_pytestmark_assignments_are_read_in_linear_time() {
        // C2: 50 000 lines `pytestmark = (` whose bracket never closes (750 KB). Each one read and copied every line
        // after it: about 2·10^10 characters, minutes.
        let mut text = "pytestmark = (\n".repeat(50_000);
        text.push_str("def test_a():\n    assert True\n");
        let scopes = finishes_in_linear_time("pytestmark", move || {
            LanguageRegistry::new()
                .get("tests/test_a.py")
                .expect("known")
                .skipped_scopes(&text)
        });
        assert!(scopes.is_empty());
    }

    #[test]
    fn deeply_nested_skipped_python_classes_are_scoped_in_linear_time() {
        // C2: 3 500 decorated classes, each nested in the one before (one tab of indentation per level, about
        // 12 MB). Each class that walked its body to the end of the file reread every deeper line; in a debug build
        // that walk ran past eight minutes already at 3 000 levels, while one read takes a few seconds. The size
        // is a trade-off: the text grows with the square of the levels, so more levels slow the green run down
        // faster than they widen the gap to the quadratic one.
        const LEVELS: usize = 3_500;
        let mut text = String::new();
        for level in 0..LEVELS {
            let indent = "\t".repeat(level);
            text.push_str(&format!("{indent}@unittest.skip\n{indent}class A:\n"));
        }
        text.push_str(&format!("{}def test_a(self):\n", "\t".repeat(LEVELS)));
        let scopes = finishes_in_linear_time("python classes", move || {
            LanguageRegistry::new()
                .get("tests/test_a.py")
                .expect("known")
                .skipped_scopes(&text)
        });
        assert_eq!(scopes.len(), LEVELS);
        let last_line = u32::try_from(2 * LEVELS + 1).expect("small");
        assert_eq!(scopes.first(), Some(&(1, last_line)));
        assert_eq!(scopes.last(), Some(&(last_line - 2, last_line)));
    }

    /// The number of distinct imports of the de-duplication cost test below (about 3 MB of import lines per row).
    /// Measured in a debug build: a check of every new import against all kept ones (about 2·10^10 comparisons) did
    /// not finish within [`LINEAR_SCAN_DEADLINE`] even at half this size, while the set-based check reads a row in
    /// about two seconds. Larger sizes (an 8 MiB file holds about 500 000) only shrink the margin of the green run
    /// under a loaded suite.
    const HOSTILE_DISTINCT_IMPORTS: usize = 200_000;

    #[test]
    fn many_distinct_imports_are_deduplicated_in_linear_time() {
        // N1: every import parser drops duplicates while keeping first-seen order. A duplicate check that compares
        // each new import with every one already kept is quadratic in the distinct imports: minutes of CPU before
        // any model call. One row per import parser.
        // (path, line text before the number, line text after it, prefix of the module path read back)
        let rows: [(&'static str, &str, &str, &str); 5] = [
            ("tests/test_x.py", "import a", "", "a"),
            ("tests/x.rs", "mod a", ";", "./a"),
            ("src/a.test.ts", "import x from './a", "';", "./a"),
            ("tests/x_test.cpp", "#include \"a", ".h\"", "a"),
            ("src/test/java/ATest.java", "import p.A", ";", "p/A"),
        ];
        for (path, before, after, module) in rows {
            let text: String = (0..HOSTILE_DISTINCT_IMPORTS)
                .map(|i| format!("{before}{i}{after}\n"))
                .collect();
            let found = finishes_in_linear_time(path, move || {
                LanguageRegistry::new()
                    .get(path)
                    .expect("known")
                    .imported_modules(&text)
            });
            assert_eq!(found.len(), HOSTILE_DISTINCT_IMPORTS, "{path}");
            assert_eq!(found.first(), Some(&format!("{module}0")), "{path}");
            let last = HOSTILE_DISTINCT_IMPORTS - 1;
            assert_eq!(found.last(), Some(&format!("{module}{last}")), "{path}");
        }
        // Duplicates are still dropped, first-seen order kept.
        let reg = LanguageRegistry::new();
        assert_eq!(
            reg.get("tests/test_x.py")
                .expect("known")
                .imported_modules("import b\nimport a\nimport b\n"),
            vec!["b".to_string(), "a".to_string()]
        );
    }

    /// The import budget of one test file: twice the largest file a review reads. The import readers must never
    /// emit more module-path bytes than this for one file, whatever the text holds.
    fn import_output_budget() -> usize {
        usize::try_from(MAX_REVIEW_FILE_BYTES.saturating_mul(2)).unwrap_or(usize::MAX)
    }

    /// The bytes of module paths an import list holds.
    fn import_bytes(found: &[String]) -> usize {
        found.iter().map(String::len).sum()
    }

    /// The number of `a` segments of the hostile prefixes below (about 3 KB of prefix).
    const HOSTILE_PREFIX_SEGMENTS: usize = 1_500;

    /// The number of group items or imported names of the hostile statements below: with the prefix above, about
    /// 30 MB of module paths when every one is built, past the budget.
    const HOSTILE_IMPORT_ITEMS: usize = 10_000;

    #[test]
    fn a_long_use_prefix_with_many_group_items_stays_within_the_import_budget() {
        // L1: each item of a group repeats the whole prefix before it, so the paths grow with prefix × items: an
        // 8 MiB file reached terabytes. The reader stops at its budget and keeps what it read first.
        let items: Vec<String> = (0..HOSTILE_IMPORT_ITEMS).map(|i| format!("b{i}")).collect();
        let text = format!(
            "use {}{{{}}};\n",
            "a::".repeat(HOSTILE_PREFIX_SEGMENTS),
            items.join(",")
        );
        let found = LanguageRegistry::new()
            .get("tests/x.rs")
            .expect("known")
            .imported_modules(&text);
        assert!(
            import_bytes(&found) <= import_output_budget(),
            "{}",
            import_bytes(&found)
        );
        let prefix = "a/".repeat(HOSTILE_PREFIX_SEGMENTS);
        assert_eq!(found.first(), Some(&format!("{prefix}b0")));
    }

    #[test]
    fn a_long_python_from_module_with_many_names_stays_within_the_import_budget() {
        // L1: `from <long module> import (b0, b1, …)` builds `<module>/<name>` per name: the same product.
        let names: Vec<String> = (0..HOSTILE_IMPORT_ITEMS).map(|i| format!("b{i}")).collect();
        let text = format!(
            "from {}a import ({})\n",
            "a.".repeat(HOSTILE_PREFIX_SEGMENTS),
            names.join(", ")
        );
        let found = LanguageRegistry::new()
            .get("tests/test_x.py")
            .expect("known")
            .imported_modules(&text);
        assert!(
            import_bytes(&found) <= import_output_budget(),
            "{}",
            import_bytes(&found)
        );
        let module = format!("{}a", "a/".repeat(HOSTILE_PREFIX_SEGMENTS));
        assert_eq!(found.first(), Some(&module));
        assert_eq!(found.get(1), Some(&format!("{module}/b0")));
    }

    #[test]
    fn repeated_identical_imports_spend_the_import_budget() {
        // L1 (security review): a duplicate keeps no bytes, so a budget that counted only kept paths let one long
        // path repeated many times be built and hashed again and again: bounded output, quadratic work. Every path
        // built counts, duplicates included: the reader stops once it has built the budget, so the import after the
        // repeated ones is never read.
        let rows: [(&'static str, String, String); 2] = [
            (
                "tests/x.rs",
                format!(
                    "use {}{{{}}};\nuse zzz;\n",
                    "a::".repeat(HOSTILE_PREFIX_SEGMENTS),
                    vec!["b"; HOSTILE_IMPORT_ITEMS].join(",")
                ),
                format!("{}b", "a/".repeat(HOSTILE_PREFIX_SEGMENTS)),
            ),
            (
                "tests/test_x.py",
                format!(
                    "from {}a import ({})\nimport zzz\n",
                    "a.".repeat(HOSTILE_PREFIX_SEGMENTS),
                    vec!["b"; HOSTILE_IMPORT_ITEMS].join(", ")
                ),
                format!("{}a/b", "a/".repeat(HOSTILE_PREFIX_SEGMENTS)),
            ),
        ];
        let reg = LanguageRegistry::new();
        for (path, text, repeated) in rows {
            let found = reg.get(path).expect("known").imported_modules(&text);
            assert!(found.contains(&repeated), "{path}");
            assert!(
                !found.contains(&"zzz".to_string()),
                "{path}: {} paths",
                found.len()
            );
        }
    }

    /// The most bytes of module paths the import readers may build per byte of a test file's text: the contract of
    /// the per-file budget, so a review's import lists stay a small multiple of the bytes it reads.
    const IMPORT_PATH_BYTES_PER_TEXT_BYTE: usize = 4;

    /// The number of `a` segments of the size-bound rows below (about 6 KB of prefix).
    const SIZE_BOUND_PREFIX_SEGMENTS: usize = 2_000;

    /// The number of group items or imported names of the size-bound rows below.
    const SIZE_BOUND_IMPORT_ITEMS: usize = 2_000;

    #[test]
    fn the_import_paths_of_a_file_are_bounded_by_its_size() {
        // L1 (iteration 8): a budget fixed per file let a 16 KB file build about 16 MiB of distinct paths, and a
        // review of many such files kept gigabytes before any model call. The paths of one file are bounded by a
        // small multiple of its own size.
        let items: Vec<String> = (0..SIZE_BOUND_IMPORT_ITEMS)
            .map(|i| format!("b{i}"))
            .collect();
        let rows: [(&'static str, String); 2] = [
            (
                "tests/t.rs",
                format!(
                    "use {}a::{{{}}};\n",
                    "a::".repeat(SIZE_BOUND_PREFIX_SEGMENTS),
                    items.join(",")
                ),
            ),
            (
                "tests/test_t.py",
                format!(
                    "from {}a import ({})\n",
                    "a.".repeat(SIZE_BOUND_PREFIX_SEGMENTS),
                    items.join(", ")
                ),
            ),
        ];
        let reg = LanguageRegistry::new();
        for (path, text) in rows {
            let found = reg.get(path).expect("known").imported_modules(&text);
            assert!(!found.is_empty(), "{path}: the first paths are kept");
            let bound = IMPORT_PATH_BYTES_PER_TEXT_BYTE * text.len();
            assert!(
                import_bytes(&found) <= bound,
                "{path}: {} bytes of paths for {} bytes of text (bound {bound})",
                import_bytes(&found),
                text.len()
            );
        }
    }

    #[test]
    fn a_use_path_of_many_segments_is_read_in_linear_time() {
        // L1: a path of two million segments (6 MB). Building it by copying the whole path at every segment copied
        // about 4·10^12 bytes; built in place, it is one pass.
        const SEGMENTS: usize = 2_000_000;
        let text = format!("use {}b;\n", "a::".repeat(SEGMENTS));
        let found = finishes_in_linear_time("rust use path", move || {
            LanguageRegistry::new()
                .get("tests/x.rs")
                .expect("known")
                .imported_modules(&text)
        });
        assert_eq!(found, vec![format!("{}b", "a/".repeat(SEGMENTS))]);
    }

    #[test]
    fn many_unclosed_js_import_specifiers_are_read_in_linear_time() {
        // C2: 50 000 lines `import x from '` whose string never closes, for each quote kind. This pins a property,
        // not a quadratic regression: each opener pairs with the next one as its closing quote, so the scans of one
        // quote kind never overlap and only the last can reach the end of the text. It passed against the code
        // before the C2 fix too, so it is no mutation-proven guardian of the scan cost.
        for quote in ['\'', '"', '`'] {
            let text = format!("import x from {quote}\n").repeat(50_000);
            let found = finishes_in_linear_time("js imports", move || {
                LanguageRegistry::new()
                    .get("src/a.test.ts")
                    .expect("known")
                    .imported_modules(&text)
            });
            assert!(found.is_empty(), "{quote}");
        }
    }
}
