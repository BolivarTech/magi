// Author: Julian Bolivar
// Version: 0.26.0
// Date: 2026-11-30

//! Association of changed code units with the tests that exercise them.
//!
//! Built once per review, before the planner runs. Deterministic: no model, embedder or network is
//! involved (REQ-T05). Anything the search cannot resolve leaves the unit
//! [`UnitTestState::Undetermined`], never [`UnitTestState::Untested`] (REQ-T14c).

use super::index::LexicalIndex;
use super::input::ReviewFile;
use super::languages::{LanguageRegistry, SemanticUnit};
use super::source::ContentSource;

/// The search outcome for one changed unit (REQ-T14c, T16b, T16d).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitTestState {
    /// At least one associated test is effective: a test unit, with an assertion, that calls the unit
    /// and carries no skip mark.
    Tested,
    /// Associated tests exist but no unmarked one has an assertion.
    NoAssertion,
    /// Associated tests exist and every one is marked skipped or disabled.
    AllSkipped,
    /// The search was complete and found no associated test.
    Untested,
    /// The search could not complete (a cap, an unreadable candidate, an ambiguous path).
    Undetermined,
}

/// A changed unit, by where it lives (same key shape as `rag::dedup_key`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct UnitKey {
    /// Path of the file, relative to the workspace.
    pub file: String,
    /// First and last line of the unit.
    pub lines: (u32, u32),
    /// Whether the unit lives on the old side of the diff.
    pub old_side: bool,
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
    /// The side the test was read from (the side of the unit it is associated with).
    pub old_side: bool,
    /// Whether the test is in the range (reviewed as code) or not.
    pub changed: bool,
    /// `"test:"` followed by the shape of `review_rag::companion_key`, distinct between sides.
    pub companion_key: String,
}

/// The association of every changed unit of a review with its tests (DD3: built once, freed together).
pub struct TestAssociation {
    _private: (),
}

/// Maximum associated tests delivered per unit as context (REQ-T10). Starting point, not a measurement.
pub const MAX_TESTS_PER_UNIT: usize = 3;

/// REQ-T15 (c): candidate-path reads per review. Starting point, not a measurement.
pub const MAX_CANDIDATE_READS: usize = 512;

/// Relations (test unit, code unit) stored per review. Starting point, not a measurement.
pub const MAX_ASSOCIATIONS: usize = 16_384;

/// REQ-T15 (c): bytes returned by candidate reads per review, cumulative. Starting point.
pub const MAX_CANDIDATE_BYTES: usize = 4 * 1024 * 1024;

impl TestAssociation {
    /// Associates the changed units with their tests. Never fails (REQ-T07): anything it cannot
    /// resolve leaves the unit [`UnitTestState::Undetermined`].
    pub fn associate(
        files: &[ReviewFile],
        changed_units: &[UnitKey],
        index: &LexicalIndex,
        source: &dyn ContentSource,
        registry: &LanguageRegistry,
        readable: &dyn Fn(&str) -> bool,
    ) -> Self {
        let _ = (files, changed_units, index, source, registry, readable);
        todo!()
    }

    /// An association that knows no unit: every state is `Undetermined`.
    pub fn empty() -> Self {
        todo!()
    }

    /// The `changed_units` `associate` was given, in that order.
    pub fn changed_units(&self) -> &[UnitKey] {
        todo!()
    }

    /// The state of a unit; a unit `associate` was not given is `Undetermined`.
    pub fn state(&self, unit: &UnitKey) -> UnitTestState {
        let _ = unit;
        todo!()
    }

    /// Every associated test of a unit, uncapped, in the order of REQ-T10b.
    pub fn tests_of(&self, unit: &UnitKey) -> &[AssociatedTest] {
        let _ = unit;
        todo!()
    }

    /// The first associated unit, in range order, of the changed test unit a range intersects.
    pub fn anchor_of(&self, test_file: &str, test_lines: (u32, u32)) -> Option<&UnitKey> {
        let _ = (test_file, test_lines);
        todo!()
    }
}

/// The text a skip mark and an assertion are read from: the unit text preceded by the contiguous
/// attribute or decorator lines right above it.
pub fn mark_text(file_text: &str, unit: &SemanticUnit) -> String {
    let _ = (file_text, unit);
    todo!()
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
    fn a_common_name_counts_only_non_test_occurrences() {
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
    fn a_candidate_path_that_is_a_directory_or_escapes_the_workspace_is_not_read() {
        // Review Focus 1. [PM-P-C8] The plan's fixture was the one of `no_test_anywhere_searched_is_untested`
        // with a weaker assertion, so it measured nothing of its own. A directory or a refused link is, to the
        // association, a candidate whose read FAILS (the real source refuses the link itself, source.rs:1972):
        // the search is incomplete, so the unit is Undetermined, never Untested, and nothing panics (REQ-T07,
        // spec §7: «si algo falla dentro de test_assoc, la unidad queda no determinado»).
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
    fn a_test_module_that_calls_some_units_associates_only_those() {
        // [CP2-13-C8] Melchior CP2-13: the whole-file rule is for a module with NO resolvable reference. One that calls
        // `a` but not `b` associates `a` only; a Green applying the whole-file rule always marked `b` Tested too.
        let src = "pub fn a() {}\npub fn b() {}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() { super::a(); assert!(true); }\n}\n";
        let (a, u) = associated(
            &[("src/m.rs", src)],
            &[("src/m.rs", "a", (1, 1)), ("src/m.rs", "b", (2, 2))],
        );
        assert_eq!(a.state(&u[0]), UnitTestState::Tested);
        assert_eq!(
            a.state(&u[1]),
            UnitTestState::Untested,
            "no candidate path exists and nothing calls `b`"
        );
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
        // [CP2-1-C8] REQ-T15 (b), «sobre el tope de tamaño»: the source refuses the file with `TooLarge`.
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
        assert_eq!(a.state(&u[1]), UnitTestState::Untested);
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
                    ("tests/test_pay.py", "", (1, 9)),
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
        assert_eq!(
            a.state(&parse),
            UnitTestState::Untested,
            "fixture: its search is complete and finds nothing"
        );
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

    #[test]
    fn a_unit_the_association_never_searched_is_undetermined() {
        // [CP2-3-C5] T6's batch_notes asks the state of every changed unit of a batch; one the association was not
        // given must never read as «no hay» (REQ-T14c). Fails in Red by the `todo!()` of `empty`.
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
        // lib/app.py (same base name), so the path pairs it with neither (REQ-T02, «dos candidatos») and the search is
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
}
