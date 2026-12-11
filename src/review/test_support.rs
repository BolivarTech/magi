// Author: Julian Bolivar
// Version: 0.27.0
// Date: 2026-12-06

//! Test doubles shared by the `review` module tests.

use std::collections::BTreeMap;

use super::error::ReviewError;
use super::source::{ContentSource, GitCommand};

/// Answers git by the exact joined argument list; anything else is an error naming it.
pub(crate) struct FakeGit(pub(crate) BTreeMap<String, Result<String, String>>);

impl FakeGit {
    pub(crate) fn from(pairs: &[(&str, Result<&str, &str>)]) -> Self {
        Self(
            pairs
                .iter()
                .map(|(k, v)| {
                    (
                        k.to_string(),
                        (*v).map(str::to_string).map_err(str::to_string),
                    )
                })
                .collect(),
        )
    }
}

impl GitCommand for FakeGit {
    fn run_bytes(&self, args: &[&str]) -> Result<Vec<u8>, ReviewError> {
        self.0
            .get(&args.join(" "))
            .cloned()
            .unwrap_or_else(|| Err(format!("unexpected: {}", args.join(" "))))
            .map(String::into_bytes)
            .map_err(ReviewError::Git)
    }
}

/// An in-memory content source: `new` side and `old` side by path.
pub(crate) struct MapSource {
    new: BTreeMap<String, Vec<u8>>,
    old: BTreeMap<String, Vec<u8>>,
}

impl MapSource {
    pub(crate) fn new(new: &[(&str, &str)], old: &[(&str, &str)]) -> Self {
        let m = |xs: &[(&str, &str)]| {
            xs.iter()
                .map(|(p, t)| (p.to_string(), t.as_bytes().to_vec()))
                .collect()
        };
        Self {
            new: m(new),
            old: m(old),
        }
    }

    pub(crate) fn with_bytes(new: &[(&str, &[u8])]) -> Self {
        Self {
            new: new
                .iter()
                .map(|(p, b)| (p.to_string(), b.to_vec()))
                .collect(),
            old: BTreeMap::new(),
        }
    }
}

impl ContentSource for MapSource {
    fn read(&self, path: &str) -> Result<Option<Vec<u8>>, ReviewError> {
        Ok(self.new.get(path).cloned())
    }

    fn read_old(&self, path: &str) -> Result<Option<Vec<u8>>, ReviewError> {
        Ok(self.old.get(path).cloned())
    }
}

/// A range where one hunk rewrites every line of `tests/a.rs`, a file of `tests` asserting tests of
/// `src/a.rs`'s `parse`, each two lines long with one changed line: one hunk intersects every test
/// (the shape of a formatter pass or a line-ending conversion).
pub(crate) struct OneHunkOverManyTests {
    /// The new side of both files.
    pub(crate) source: MapSource,
    /// `src/a.rs` whole, `tests/a.rs` by its diff.
    pub(crate) files: Vec<super::input::ReviewFile>,
    /// The diff of `tests/a.rs`: one hunk over the whole file.
    pub(crate) diff: String,
    /// The changed unit `parse`.
    pub(crate) unit: super::test_assoc::UnitKey,
    /// The association of `parse` with its tests.
    pub(crate) tests: super::test_assoc::TestAssociation,
}

impl OneHunkOverManyTests {
    /// Builds the range for `tests` tests. O(tests).
    pub(crate) fn new(tests: usize) -> Self {
        use std::fmt::Write;
        let (mut old, mut new) = (String::new(), String::new());
        for i in 0..tests {
            let _ = write!(old, "#[test]\nfn t{i}() {{ a::parse(); assert!(true); }}\n");
            let _ = write!(
                new,
                "#[test]\nfn t{i}() {{ a::parse(); assert!( true); }}\n"
            );
        }
        let lines = 2 * tests;
        let mut diff = format!(
            "diff --git a/tests/a.rs b/tests/a.rs\n--- a/tests/a.rs\n+++ b/tests/a.rs\n@@ -1,{lines} +1,{lines} @@\n"
        );
        for l in old.lines() {
            let _ = writeln!(diff, "-{l}");
        }
        for l in new.lines() {
            let _ = writeln!(diff, "+{l}");
        }
        let code = "pub fn parse() {}\n";
        let source = MapSource::new(&[("src/a.rs", code), ("tests/a.rs", &new)], &[]);
        let registry = super::languages::LanguageRegistry::new();
        let files = vec![
            super::input::ReviewFile {
                path: "src/a.rs".into(),
                diff: None,
            },
            super::input::ReviewFile {
                path: "tests/a.rs".into(),
                diff: Some(diff.clone()),
            },
        ];
        let index = super::index::LexicalIndex::build_with_old(
            &[("src/a.rs".into(), code.into()), ("tests/a.rs".into(), new)],
            &[],
            &registry,
        );
        let unit = super::test_assoc::UnitKey {
            file: "src/a.rs".into(),
            lines: (1, 1),
            old_side: false,
        };
        let tests = super::test_assoc::TestAssociation::associate(
            &files,
            std::slice::from_ref(&unit),
            &index,
            &source,
            &registry,
            &|_| true,
        );
        Self {
            source,
            files,
            diff,
            unit,
            tests,
        }
    }
}

/// Builds an `AgentOutput` through `Deserialize`, the only constructor magi-core offers.
pub(crate) fn out(
    agent: &str,
    verdict: &str,
    confidence: f64,
    findings: serde_json::Value,
) -> magi_core::schema::AgentOutput {
    serde_json::from_value(serde_json::json!({
        "agent": agent,
        "verdict": verdict,
        "confidence": confidence,
        "summary": "s",
        "reasoning": "r",
        "findings": findings,
        "recommendation": "x"
    }))
    .expect("a valid agent output")
}

/// One mage's verdict block, as a real seat emits it.
pub(crate) fn verdict(
    agent: &str,
    verdict: &str,
    confidence: f64,
    findings: serde_json::Value,
) -> String {
    let body = serde_json::json!({
        "agent": agent,
        "verdict": verdict,
        "confidence": confidence,
        "summary": format!("{agent} s"),
        "reasoning": "r",
        "recommendation": "go",
        "findings": findings
    });
    format!(
        "{}\n{body}\n{}",
        magi_core::verdict_markers::VERDICT_OPEN,
        magi_core::verdict_markers::VERDICT_CLOSE
    )
}

/// A REAL `MagiReport`, produced by magi-core's orchestrator over its no-network provider.
pub(crate) async fn real_report(
    findings: [serde_json::Value; 3],
) -> magi_core::reporting::MagiReport {
    use magi_core::schema::AgentName;
    let [m, b, c] = findings;
    let provider = magi_core::test_support::RoutingMockProvider::new()
        .with_agent_responses(
            AgentName::Melchior,
            vec![Ok(verdict("melchior", "approve", 0.9, m))],
        )
        .with_agent_responses(
            AgentName::Balthasar,
            vec![Ok(verdict("balthasar", "approve", 0.9, b))],
        )
        .with_agent_responses(
            AgentName::Caspar,
            vec![Ok(verdict("caspar", "approve", 0.9, c))],
        );
    magi_core::orchestrator::Magi::new(std::sync::Arc::new(provider))
        .analyze(&magi_core::schema::Mode::CodeReview, "review")
        .await
        .expect("a canned report")
}

/// A REAL `MagiReport` whose mages give `verdicts` (melchior, balthasar, caspar).
pub(crate) async fn real_report_with(
    verdicts: [&str; 3],
    findings: [serde_json::Value; 3],
) -> magi_core::reporting::MagiReport {
    use magi_core::schema::AgentName;
    let [m, b, c] = findings;
    let [vm, vb, vc] = verdicts;
    let provider = magi_core::test_support::RoutingMockProvider::new()
        .with_agent_responses(
            AgentName::Melchior,
            vec![Ok(verdict("melchior", vm, 0.9, m))],
        )
        .with_agent_responses(
            AgentName::Balthasar,
            vec![Ok(verdict("balthasar", vb, 0.9, b))],
        )
        .with_agent_responses(AgentName::Caspar, vec![Ok(verdict("caspar", vc, 0.9, c))]);
    magi_core::orchestrator::Magi::new(std::sync::Arc::new(provider))
        .analyze(&magi_core::schema::Mode::CodeReview, "review")
        .await
        .expect("a canned report")
}
