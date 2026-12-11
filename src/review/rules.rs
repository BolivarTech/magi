// Author: Julian Bolivar
// Version: 0.27.2
// Date: 2026-12-09

//! Review rules: the round's context file and the suppressions file (REQ-C01–C08, C13).

use std::path::Path;

use magi_core::schema::Category;

use super::error::ReviewError;

/// The largest context file a review accepts, in bytes (DD3). A starting point, not a
/// measurement (about 2 000 tokens); PM-S-2 watches its cost per batch.
pub const MAX_CONTEXT_FILE_BYTES: usize = 8_192;

/// The most `[[suppress]]` entries a suppressions file may hold (DD3). A starting point, not a
/// measurement.
pub const MAX_SUPPRESSION_ENTRIES: usize = 100;

/// Every category label a suppression accepts, as the product serializes `Category` (kebab-case).
pub const CATEGORY_LABELS: [(&str, Category); 16] = [
    ("buffer-overflow", Category::BufferOverflow),
    ("null-deref", Category::NullDeref),
    ("resource-leak", Category::ResourceLeak),
    ("unvalidated-input", Category::UnvalidatedInput),
    ("race-condition", Category::RaceCondition),
    ("error-handling", Category::ErrorHandling),
    ("hardcoded-secret", Category::HardcodedSecret),
    ("integer-overflow", Category::IntegerOverflow),
    ("injection", Category::Injection),
    ("logic-error", Category::LogicError),
    ("type-mismatch", Category::TypeMismatch),
    ("deprecated-api", Category::DeprecatedApi),
    ("performance", Category::Performance),
    ("style", Category::Style),
    ("documentation", Category::Documentation),
    ("other", Category::Other),
];

/// The round's context file, loaded and masked.
#[derive(Clone, Debug, PartialEq)]
pub struct ReviewContext {
    path: String,
    text: String,
}

impl ReviewContext {
    /// The path as shown (workspace-relative, `/`).
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The masked text.
    pub fn text(&self) -> &str {
        &self.text
    }
}

/// One `[[suppress]]` entry.
#[derive(Clone, Debug, PartialEq)]
pub struct Suppression {
    /// The finding's file, workspace-relative with `/`.
    pub file: String,
    /// One line.
    pub line: Option<u32>,
    /// An inclusive line range.
    pub lines: Option<(u32, u32)>,
    /// A category.
    pub category: Option<Category>,
    /// A title glob.
    pub title: Option<String>,
    /// Why the finding is suppressed (raw; masked when rendered).
    pub reason: String,
}

/// A loaded suppressions file.
#[derive(Clone, Debug, PartialEq)]
pub struct SuppressionSet {
    path: String,
    entries: Vec<Suppression>,
}

impl SuppressionSet {
    /// The path as shown (workspace-relative, `/`).
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The entries, in file order.
    pub fn entries(&self) -> &[Suppression] {
        &self.entries
    }
}

/// The per-review options: the context and the suppressions, both optional.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct ReviewOptions {
    /// The context file, if any.
    pub context: Option<ReviewContext>,
    /// The suppressions file, if any.
    pub suppressions: Option<SuppressionSet>,
}

/// Loads the context file.
///
/// # Errors
/// [`ReviewError::RulesFile`] with key `context_file`.
pub fn load_context(_path: &Path, _shown: &str) -> Result<Option<ReviewContext>, ReviewError> {
    Ok(None)
}

/// Loads the suppressions file.
///
/// # Errors
/// [`ReviewError::RulesFile`] with key `suppress_file`.
pub fn load_suppressions(_path: &Path, shown: &str) -> Result<SuppressionSet, ReviewError> {
    Ok(SuppressionSet {
        path: shown.into(),
        entries: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use magi_core::schema::Category;

    use super::*;
    use crate::review::error::ReviewError;

    const KEY: &str = concat!("sk-ant-", "api03-AAAAAAAAAAAAAAAAAAAA"); // allow-secret-scan

    fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, bytes).expect("write");
        path
    }

    fn key_block() -> String {
        let begin = concat!("-----", "BEGIN ", "PRIVATE KEY-----");
        let end = concat!("-----", "END ", "PRIVATE KEY-----");
        format!("{begin}\nMIIBVQIBADANBgkqhkiG9w0BAQEFAASCAT8w\nQQQQ\n{end}\n")
    }

    /// The message of the `RulesFile` error `load_suppressions` gives for `toml`.
    fn suppress_error(toml: &str) -> String {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(dir.path(), "s.toml", toml.as_bytes());
        match load_suppressions(&path, "rules/s.toml") {
            Err(
                e @ ReviewError::RulesFile {
                    key: "suppress_file",
                    ..
                },
            ) => e.to_string(),
            other => panic!("expected RulesFile(suppress_file), got {other:?}"),
        }
    }

    #[test]
    fn the_default_options_carry_no_context_and_no_suppressions() {
        let o = ReviewOptions::default();
        assert!(o.context.is_none() && o.suppressions.is_none());
    }

    #[test]
    fn a_context_file_is_loaded_with_its_shown_path_and_its_text() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(
            dir.path(),
            "ctx.md",
            b"# Ratified\nConfig changes are versioned.\n",
        );
        let ctx = load_context(&path, "docs/review-context.md")
            .expect("loads")
            .expect("not blank");
        assert_eq!(ctx.path(), "docs/review-context.md");
        assert!(
            ctx.text().contains("Config changes are versioned."),
            "{}",
            ctx.text()
        );
    }

    #[test]
    fn an_empty_or_blank_context_file_is_no_context() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (name, text) in [("empty.md", ""), ("blank.md", "  \n\t\n")] {
            let path = write(dir.path(), name, text.as_bytes());
            assert_eq!(load_context(&path, name).expect("loads"), None, "{name}");
        }
    }

    #[test]
    fn a_crlf_or_bom_rules_file_loads_like_its_lf_twin() {
        // [PM-P-C1] Review Focus 1: a file saved on Windows (CRLF, UTF-8 BOM) loads like its LF twin,
        // and the BOM never reaches the text that goes to the prompt.
        let dir = tempfile::tempdir().expect("tempdir");
        let lf = write(
            dir.path(),
            "lf.md",
            b"# Ratified\nConfig changes are versioned.\n",
        );
        let win = write(
            dir.path(),
            "win.md",
            b"\xef\xbb\xbf# Ratified\r\nConfig changes are versioned.\r\n",
        );
        let lf = load_context(&lf, "c.md").expect("lf").expect("not blank");
        let win = load_context(&win, "c.md")
            .expect("crlf + bom")
            .expect("not blank");
        assert!(
            !win.text().contains('\u{feff}'),
            "the BOM reached the text: {:?}",
            win.text()
        );
        // [CP2-1-C12] Normalization is pinned, not absorbed by the assertion: no CR reaches the prompt.
        assert!(
            !win.text().contains('\r'),
            "a CR reached the text: {:?}",
            win.text()
        );
        assert_eq!(lf.text(), win.text());
        let toml = "[[suppress]]\nfile = \"config.py\"\nline = 135\nreason = \"ratified\"\n";
        let lf_s = write(dir.path(), "lf.toml", toml.as_bytes());
        let win_bytes = [
            b"\xef\xbb\xbf".as_slice(),
            toml.replace('\n', "\r\n").as_bytes(),
        ]
        .concat();
        let win_s = write(dir.path(), "win.toml", &win_bytes);
        let lf_s = load_suppressions(&lf_s, "s.toml").expect("lf");
        assert_eq!(lf_s.entries().len(), 1);
        assert_eq!(
            lf_s.entries(),
            load_suppressions(&win_s, "s.toml")
                .expect("crlf + bom")
                .entries()
        );
    }

    #[test]
    fn a_context_file_at_the_byte_cap_loads_and_one_byte_over_is_refused_naming_the_cap() {
        let dir = tempfile::tempdir().expect("tempdir");
        let at = write(
            dir.path(),
            "at.md",
            "a".repeat(MAX_CONTEXT_FILE_BYTES).as_bytes(),
        );
        assert!(load_context(&at, "at.md").expect("at the cap").is_some());
        let over = write(
            dir.path(),
            "over.md",
            "a".repeat(MAX_CONTEXT_FILE_BYTES + 1).as_bytes(),
        );
        match load_context(&over, "docs/over.md") {
            Err(
                e @ ReviewError::RulesFile {
                    key: "context_file",
                    ..
                },
            ) => {
                let m = e.to_string();
                assert!(
                    m.contains("8192") && m.contains("MAX_CONTEXT_FILE_BYTES"),
                    "{m}"
                );
                assert!(m.contains("docs/over.md"), "{m}");
            }
            other => panic!("expected RulesFile, got {other:?}"),
        }
    }

    #[test]
    fn a_context_file_that_is_not_utf8_is_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(dir.path(), "bin.md", &[0xff, 0xfe, b'a']);
        match load_context(&path, "bin.md") {
            Err(e @ ReviewError::RulesFile { .. }) => assert!(e.to_string().contains("UTF-8")),
            other => panic!("expected RulesFile, got {other:?}"),
        }
    }

    #[test]
    fn a_missing_context_file_or_a_directory_is_refused_naming_the_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        match load_context(&dir.path().join("nope.md"), "docs/nope.md") {
            Err(e @ ReviewError::RulesFile { .. }) => {
                let m = e.to_string();
                assert!(
                    m.contains("docs/nope.md") && m.contains("cannot be read"),
                    "{m}"
                );
            }
            other => panic!("expected RulesFile, got {other:?}"),
        }
        match load_context(dir.path(), "docs") {
            Err(e @ ReviewError::RulesFile { .. }) => {
                assert!(e.to_string().contains("not a regular file"), "{e}");
            }
            other => panic!("expected RulesFile, got {other:?}"),
        }
    }

    #[test]
    fn a_one_line_secret_in_the_context_is_masked_when_loaded() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(
            dir.path(),
            "ctx.md",
            format!("Old key {KEY} is revoked.\n").as_bytes(),
        );
        let ctx = load_context(&path, "ctx.md")
            .expect("loads")
            .expect("not blank");
        assert!(!ctx.text().contains(KEY), "{}", ctx.text());
        assert!(ctx.text().contains("<redacted:"), "{}", ctx.text());
    }

    #[test]
    fn a_key_block_in_the_context_is_refused_without_quoting_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(
            dir.path(),
            "ctx.md",
            format!("notes\n{}", key_block()).as_bytes(),
        );
        match load_context(&path, "docs/ctx.md") {
            Err(e @ ReviewError::RulesFile { .. }) => {
                let m = e.to_string();
                assert!(m.contains("private-key block"), "{m}");
                assert!(!m.contains("MIIBVQ"), "{m}");
            }
            other => panic!("expected RulesFile, got {other:?}"),
        }
    }

    #[test]
    fn a_suppressions_file_loads_every_entry_with_its_criteria() {
        let dir = tempfile::tempdir().expect("tempdir");
        let toml =
            "[[suppress]]\nfile = \"config.py\"\nline = 135\nreason = \"Ratified in round 12\"\n\n\
                    [[suppress]]\nfile = \"app.py\"\nlines = [140, 160]\ntitle = \"B*\"\n\
                    category = \"logic-error\"\nreason = \"Root logger propagation is intended\"\n";
        let path = write(dir.path(), "s.toml", toml.as_bytes());
        let set = load_suppressions(&path, "rules/suppress.toml").expect("loads");
        assert_eq!(set.path(), "rules/suppress.toml");
        assert_eq!(
            set.entries(),
            &[
                Suppression {
                    file: "config.py".into(),
                    line: Some(135),
                    lines: None,
                    category: None,
                    title: None,
                    reason: "Ratified in round 12".into(),
                },
                Suppression {
                    file: "app.py".into(),
                    line: None,
                    lines: Some((140, 160)),
                    category: Some(Category::LogicError),
                    title: Some("B*".into()),
                    reason: "Root logger propagation is intended".into(),
                },
            ]
        );
    }

    #[test]
    fn an_empty_suppressions_file_is_valid_and_suppresses_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(dir.path(), "s.toml", b"# nothing ratified yet\n");
        let set = load_suppressions(&path, "rules/s.toml").expect("loads");
        assert!(set.entries().is_empty());
        // [CP2-11-C1] `suppress = []` is a file with no entries (REQ-C05), not the
        // «not an array of tables» row.
        let path = write(dir.path(), "e.toml", b"suppress = []\n");
        let set = load_suppressions(&path, "rules/e.toml").expect("an empty array loads");
        assert!(set.entries().is_empty());
    }

    #[test]
    fn every_category_label_is_the_one_the_report_serializes_and_no_other_spelling_is_accepted() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (label, category) in CATEGORY_LABELS {
            assert_eq!(
                serde_json::to_value(category).expect("serializes"),
                label,
                "table drift"
            );
            let toml =
                format!("[[suppress]]\nfile = \"a.py\"\ncategory = \"{label}\"\nreason = \"r\"\n");
            let path = write(dir.path(), "s.toml", toml.as_bytes());
            let set = load_suppressions(&path, "s.toml").expect(label);
            assert_eq!(set.entries()[0].category, Some(category), "{label}");
        }
        // `Category` deserializes any unknown text to `Other` (`serde(other)`): the loader
        // must not, or a typo would suppress every `other` finding.
        for wrong in ["LogicError", "logic_error", "Logic-Error", "bogus"] {
            let m = suppress_error(&format!(
                "[[suppress]]\nfile = \"a.py\"\ncategory = \"{wrong}\"\nreason = \"r\"\n"
            ));
            assert!(
                m.contains("entry 1") && m.contains("`category`"),
                "{wrong}: {m}"
            );
        }
    }

    #[test]
    fn every_invalid_entry_is_a_load_error_naming_its_number_and_key() {
        let ok = "[[suppress]]\nfile = \"a.py\"\nline = 3\nreason = \"fine\"\n\n";
        let cases: [(String, &[&str]); 13] = [
            (
                format!(
                    "{ok}[[suppress]]\nfile = \"a.py\"\nline = 3\nreason = \"r\"\nowner = \"me\"\n"
                ),
                &["entry 2", "unknown key", "`owner`"],
            ),
            (
                format!("{ok}[[suppress]]\nfile = \"a.py\"\nline = 3\nreason = \"  \"\n"),
                &["entry 2", "`reason`"],
            ),
            (
                format!("{ok}[[suppress]]\nfile = \"a.py\"\nline = 3\n"),
                &["entry 2", "`reason`"],
            ),
            (
                format!("{ok}[[suppress]]\nline = 3\nreason = \"r\"\n"),
                &["entry 2", "`file`"],
            ),
            (
                format!(
                    "{ok}[[suppress]]\nfile = \"a.py\"\nline = 3\nlines = [1, 4]\nreason = \"r\"\n"
                ),
                &["entry 2", "`line` and `lines`"],
            ),
            (
                format!("{ok}[[suppress]]\nfile = \"a.py\"\nlines = [9, 4]\nreason = \"r\"\n"),
                &["entry 2", "`lines`"],
            ),
            (
                format!("{ok}[[suppress]]\nfile = \"a.py\"\nlines = [0, 4]\nreason = \"r\"\n"),
                &["entry 2", "`lines`"],
            ),
            (
                format!("{ok}[[suppress]]\nfile = \"a.py\"\nline = 0\nreason = \"r\"\n"),
                &["entry 2", "`line`"],
            ),
            (
                format!("{ok}[[suppress]]\nfile = \"a.py\"\nline = \"3\"\nreason = \"r\"\n"),
                &["entry 2", "`line`"],
            ),
            (
                format!("{ok}[[suppress]]\nfile = \"a.py\"\nreason = \"r\"\n"),
                &["entry 2", "too broad"],
            ),
            (
                format!("{ok}[[suppress]]\nfile = \"a.py\"\ntitle = \"\"\nreason = \"r\"\n"),
                &["entry 2", "`title`"],
            ),
            (
                format!(
                    "{ok}[[suppress]]\nfile = \"a.py\"\ntitle = \"{}\"\nreason = \"r\"\n",
                    "t".repeat(257)
                ),
                &["entry 2", "`title`"],
            ),
            (
                format!("version = 2\n{ok}"),
                &["unknown top-level key", "`version`"],
            ),
        ];
        for (toml, needles) in cases {
            let m = suppress_error(&toml);
            for n in needles {
                assert!(m.contains(n), "{n:?} not in {m:?} for {toml:?}");
            }
            assert!(m.contains("rules/s.toml"), "{m}");
        }
        let m = suppress_error("suppress = 1\n");
        assert!(m.contains("array of tables"), "{m}");
    }

    #[test]
    fn the_hundredth_entry_loads_and_the_hundred_and_first_is_refused_naming_the_cap() {
        let entry = "[[suppress]]\nfile = \"a.py\"\nline = 1\nreason = \"r\"\n";
        let dir = tempfile::tempdir().expect("tempdir");
        let at = write(
            dir.path(),
            "at.toml",
            entry.repeat(MAX_SUPPRESSION_ENTRIES).as_bytes(),
        );
        assert_eq!(
            load_suppressions(&at, "at.toml")
                .expect("at the cap")
                .entries()
                .len(),
            100
        );
        let m = suppress_error(&entry.repeat(MAX_SUPPRESSION_ENTRIES + 1));
        assert!(
            m.contains("entry 101") && m.contains("MAX_SUPPRESSION_ENTRIES"),
            "{m}"
        );
    }

    #[test]
    fn a_suppressions_file_over_its_byte_bound_is_refused_before_parsing() {
        let m = suppress_error(&"#".repeat(65_537));
        assert!(m.contains("65536"), "{m}");
    }

    #[test]
    fn invalid_toml_names_the_line_and_never_echoes_it() {
        let m = suppress_error(&format!(
            "[[suppress]]\nfile = \"a.py\"\nreason = \"{KEY}\nline = 3\n"
        ));
        assert!(m.contains("invalid TOML at line"), "{m}");
        assert!(!m.contains(KEY), "{m}");
    }

    #[test]
    fn a_key_block_in_an_entry_is_refused_without_quoting_it() {
        let block = key_block().replace('\n', "\\n");
        let m = suppress_error(&format!(
            "[[suppress]]\nfile = \"a.py\"\nline = 3\nreason = \"{block}\"\n"
        ));
        assert!(
            m.contains("entry 1") && m.contains("private-key block"),
            "{m}"
        );
        assert!(!m.contains("MIIBVQ"), "{m}");
    }

    #[test]
    fn a_rules_file_error_names_its_key_and_shown_path_and_masks_its_cause() {
        let e = ReviewError::RulesFile {
            key: "--suppress",
            path: "rules/s.toml".into(),
            cause: format!("entry 3: unknown key `{KEY}`"),
        };
        let m = e.to_string();
        assert!(m.starts_with("--suppress rules/s.toml: "), "{m}");
        assert!(!m.contains(KEY), "{m}");
    }
}
