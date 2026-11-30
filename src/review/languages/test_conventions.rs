// Author: Julian Bolivar
// Version: 0.26.0
// Date: 2026-11-30

//! Test conventions per language (REQ-T01, T01b, T02, T02b, T02c, T16, T16d): which paths are tests or test
//! infrastructure, the module a test file is named after, the conventional test paths of a code file, which units
//! are tests, whether a text asserts or is skipped, and which modules a text imports. Pure functions over `const`
//! tables; every text is read through the code-only view of the language's lexer
//! ([`code_only_view`]), so a mark inside a comment or a string never counts.

use super::scanner::{code_only_view, LexicalRules};
use super::{SemanticUnit, TestPathRole, UnitKind};

/// Python modules shipped with CPython 3.12 (`sys.stdlib_module_names`). Regenerate this list when the minimum
/// supported Python version is raised; absolute imports whose first segment is in this list are ignored.
const PYTHON_STDLIB_MODULES: &[&str] = &[
    "__future__",
    "_abc",
    "_aix_support",
    "_ast",
    "_asyncio",
    "_bisect",
    "_blake2",
    "_bz2",
    "_codecs",
    "_codecs_cn",
    "_codecs_hk",
    "_codecs_iso2022",
    "_codecs_jp",
    "_codecs_kr",
    "_codecs_tw",
    "_collections",
    "_collections_abc",
    "_compat_pickle",
    "_compression",
    "_contextvars",
    "_crypt",
    "_csv",
    "_ctypes",
    "_curses",
    "_curses_panel",
    "_datetime",
    "_dbm",
    "_decimal",
    "_elementtree",
    "_frozen_importlib",
    "_frozen_importlib_external",
    "_functools",
    "_gdbm",
    "_hashlib",
    "_heapq",
    "_imp",
    "_io",
    "_json",
    "_locale",
    "_lsprof",
    "_lzma",
    "_markupbase",
    "_md5",
    "_msi",
    "_multibytecodec",
    "_multiprocessing",
    "_opcode",
    "_operator",
    "_osx_support",
    "_overlapped",
    "_pickle",
    "_posixshmem",
    "_posixsubprocess",
    "_py_abc",
    "_pydatetime",
    "_pydecimal",
    "_pyio",
    "_pylong",
    "_queue",
    "_random",
    "_scproxy",
    "_sha1",
    "_sha2",
    "_sha3",
    "_signal",
    "_sitebuiltins",
    "_socket",
    "_sqlite3",
    "_sre",
    "_ssl",
    "_stat",
    "_statistics",
    "_string",
    "_strptime",
    "_struct",
    "_symtable",
    "_thread",
    "_threading_local",
    "_tkinter",
    "_tokenize",
    "_tracemalloc",
    "_typing",
    "_uuid",
    "_warnings",
    "_weakref",
    "_weakrefset",
    "_winapi",
    "_wmi",
    "_zoneinfo",
    "abc",
    "aifc",
    "antigravity",
    "argparse",
    "array",
    "ast",
    "asyncio",
    "atexit",
    "audioop",
    "base64",
    "bdb",
    "binascii",
    "bisect",
    "builtins",
    "bz2",
    "cProfile",
    "calendar",
    "cgi",
    "cgitb",
    "chunk",
    "cmath",
    "cmd",
    "code",
    "codecs",
    "codeop",
    "collections",
    "colorsys",
    "compileall",
    "concurrent",
    "configparser",
    "contextlib",
    "contextvars",
    "copy",
    "copyreg",
    "crypt",
    "csv",
    "ctypes",
    "curses",
    "dataclasses",
    "datetime",
    "dbm",
    "decimal",
    "difflib",
    "dis",
    "doctest",
    "email",
    "encodings",
    "ensurepip",
    "enum",
    "errno",
    "faulthandler",
    "fcntl",
    "filecmp",
    "fileinput",
    "fnmatch",
    "fractions",
    "ftplib",
    "functools",
    "gc",
    "genericpath",
    "getopt",
    "getpass",
    "gettext",
    "glob",
    "graphlib",
    "grp",
    "gzip",
    "hashlib",
    "heapq",
    "hmac",
    "html",
    "http",
    "idlelib",
    "imaplib",
    "imghdr",
    "importlib",
    "inspect",
    "io",
    "ipaddress",
    "itertools",
    "json",
    "keyword",
    "lib2to3",
    "linecache",
    "locale",
    "logging",
    "lzma",
    "mailbox",
    "mailcap",
    "marshal",
    "math",
    "mimetypes",
    "mmap",
    "modulefinder",
    "msilib",
    "msvcrt",
    "multiprocessing",
    "netrc",
    "nis",
    "nntplib",
    "nt",
    "ntpath",
    "nturl2path",
    "numbers",
    "opcode",
    "operator",
    "optparse",
    "os",
    "ossaudiodev",
    "pathlib",
    "pdb",
    "pickle",
    "pickletools",
    "pipes",
    "pkgutil",
    "platform",
    "plistlib",
    "poplib",
    "posix",
    "posixpath",
    "pprint",
    "profile",
    "pstats",
    "pty",
    "pwd",
    "py_compile",
    "pyclbr",
    "pydoc",
    "pydoc_data",
    "pyexpat",
    "queue",
    "quopri",
    "random",
    "re",
    "readline",
    "reprlib",
    "resource",
    "rlcompleter",
    "runpy",
    "sched",
    "secrets",
    "select",
    "selectors",
    "shelve",
    "shlex",
    "shutil",
    "signal",
    "site",
    "smtplib",
    "sndhdr",
    "socket",
    "socketserver",
    "spwd",
    "sqlite3",
    "sre_compile",
    "sre_constants",
    "sre_parse",
    "ssl",
    "stat",
    "statistics",
    "string",
    "stringprep",
    "struct",
    "subprocess",
    "sunau",
    "symtable",
    "sys",
    "sysconfig",
    "syslog",
    "tabnanny",
    "tarfile",
    "telnetlib",
    "tempfile",
    "termios",
    "textwrap",
    "this",
    "threading",
    "time",
    "timeit",
    "tkinter",
    "token",
    "tokenize",
    "tomllib",
    "trace",
    "traceback",
    "tracemalloc",
    "tty",
    "turtle",
    "turtledemo",
    "types",
    "typing",
    "unicodedata",
    "unittest",
    "urllib",
    "uu",
    "uuid",
    "venv",
    "warnings",
    "wave",
    "weakref",
    "webbrowser",
    "winreg",
    "winsound",
    "wsgiref",
    "xdrlib",
    "xml",
    "xmlrpc",
    "zipapp",
    "zipfile",
    "zipimport",
    "zlib",
    "zoneinfo",
];

/// Rust assertion marks (REQ-T16 b, an open list of families): the standard library's `assert!`, `assert_eq!`,
/// `assert_ne!` and their `debug_` forms, and the `#[should_panic]` attribute.
const RUST_ASSERTION_MARKS: &[&str] = &[
    "assert!",
    "assert_eq!",
    "assert_ne!",
    "debug_assert!",
    "debug_assert_eq!",
    "debug_assert_ne!",
    "#[should_panic",
];

/// The Python assertion keyword (REQ-T16 b): a keyword mark, so an identifier character may not follow it.
const PYTHON_ASSERTION_KEYWORD: &str = "assert";

/// Python assertion marks besides the keyword (REQ-T16 b): pytest's `pytest.raises` and `pytest.fail`, and
/// unittest's `self.assert*` (the prefix covers every `assertX`).
const PYTHON_ASSERTION_MARKS: &[&str] = &["self.assert", "pytest.raises", "pytest.fail"];

/// Go assertion marks (REQ-T16 b), methods of the `*testing.T` receiver: `t.Error` (covers `t.Errorf`) and
/// `t.Fatal` (covers `t.Fatalf`).
const GO_ASSERTION_RECEIVER_MARKS: &[&str] = &["Error", "Fatal"];

/// Go assertion marks of testify, the de facto standard assertion library (REQ-T16 b): `assert.*` and `require.*`.
const GO_TESTIFY_ASSERTION_MARKS: &[&str] = &["assert.", "require."];

/// Java assertion marks (REQ-T16 b): the JUnit / AssertJ family by its `assert` prefix (`assertEquals`,
/// `assertTrue`, `assertNotNull`, `assertThrows`, `assertThat`…) and JUnit's `fail(`.
const JAVA_ASSERTION_MARKS: &[&str] = &["assert", "fail("];

/// The JUnit classes whose static assertions may be called through them (REQ-T16 b): JUnit 4's `Assert.` and JUnit
/// 5's `Assertions.`, also package-qualified (`org.junit.Assert.assertEquals`). A `.assert*` of any other receiver
/// is no assertion.
const JAVA_ASSERTION_CLASSES: &[&str] = &["Assert.", "Assertions."];

/// JavaScript / TypeScript assertion marks (REQ-T16 b): Jest's and Vitest's `expect(` and `expect.*`
/// (`expect.assertions`), and `node:assert`'s `assert(` and `assert.*`.
const JS_ASSERTION_MARKS: &[&str] = &["expect(", "expect.", "assert(", "assert."];

/// C / C++ assertion marks (REQ-T16 b): Catch2's `REQUIRE`/`CHECK` (and their `_FALSE`/`_THROWS` forms) and
/// GoogleTest's `EXPECT_*` and `ASSERT_*`.
const CPP_ASSERTION_MARKS: &[&str] = &["REQUIRE", "CHECK", "EXPECT_", "ASSERT_"];

/// Callees that identify a JavaScript / TypeScript test unit.
const JS_TEST_CALLEES: &[&str] = &[
    "it",
    "test",
    "describe",
    "it.skip",
    "test.skip",
    "describe.skip",
    "xit",
    "xtest",
    "xdescribe",
    "it.each",
    "test.each",
    "describe.each",
];

/// Callees that identify a C / C++ test unit (REQ-T16 a): Catch2's `TEST_CASE` and `SCENARIO` and GoogleTest's
/// `TEST`/`TEST_F`.
const CPP_TEST_CALLEES: &[&str] = &["TEST_CASE", "SCENARIO", "TEST", "TEST_F"];

/// JavaScript / TypeScript callees whose whole header is skipped.
const JS_SKIP_CALLEES: &[&str] = &[
    "it.skip",
    "test.skip",
    "describe.skip",
    "xit",
    "xtest",
    "xdescribe",
];

/// Python decorators that skip a test (REQ-T16d), matched whole (an identifier character may not follow, so a
/// user's own `@pytest.mark.skip_slow` is no skip).
const PYTHON_SKIP_MARKS: &[&str] = &[
    "@pytest.mark.skip",
    "@pytest.mark.skipif",
    "@unittest.skip",
    "@unittest.skipIf",
    "@unittest.skipUnless",
];

/// Java annotations that disable a test or a class (REQ-T16d): JUnit 5 `@Disabled`, JUnit 4 `@Ignore`, matched
/// whole (JUnit 5's conditional `@DisabledOnOs` and kin are not in the contract).
const JAVA_SKIP_MARKS: &[&str] = &["@Disabled", "@Ignore"];

/// Go skip methods of the `*testing.T` receiver (REQ-T16d), with their `(` so the query `t.Skipped()` is none.
const GO_SKIP_RECEIVER_MARKS: &[&str] = &["Skip(", "SkipNow(", "Skipf("];

/// The Catch2 tags that hide a test case (REQ-T16d): `[.]` and `[!hide]`.
const CATCH2_HIDDEN_TAGS: &[&str] = &["[.]", "[!hide]"];

/// Rust skip prefix; the following character must be `]`, `=`, a space or a tab.
const RUST_SKIP_MARK: &str = "#[ignore";

/// Rust test directory name (`tests/**`).
const RUST_TEST_DIRS: &[&str] = &["tests"];

/// Python test directory name (`tests/**`).
const PYTHON_TEST_DIRS: &[&str] = &["tests"];

/// Java test directory name (`test/**`, which covers Maven's `src/test/**`). A Java file outside it is a test by
/// its name: `*Test.java`, `*_Test.java`, or `Test*.java` only when an uppercase letter follows the prefix (a class
/// name: `TestLuhn.java` is a test, `Testimony.java` is not; REQ-T01, declared narrowing of the `Test*` glob).
const JAVA_TEST_DIRS: &[&str] = &["test"];

/// JavaScript / TypeScript test directory name (`__tests__/**`).
const JS_TEST_DIRS: &[&str] = &["__tests__"];

/// C / C++ test directory names.
const CPP_TEST_DIRS: &[&str] = &["test", "tests"];

/// Directory components after a test directory that make a path test infrastructure.
const INFRASTRUCTURE_COMPONENTS: &[&str] = &["support", "fixtures"];

/// Rust path segments that name the standard library or special pseudo-modules and must be ignored.
const RUST_SKIP_SEGMENTS: &[&str] = &[
    "std",
    "core",
    "alloc",
    "proc_macro",
    "test",
    "super",
    "self",
];

/// The JUnit annotation that marks a test method (`@Test`, JUnit 4 and 5); `@TestFactory` is not it.
const JAVA_TEST_ANNOTATION: &str = "@Test";

/// The packages of the Java platform (`java.`, `javax.`, `jdk.`, `sun.`), never a repository module (REQ-T02c).
const JAVA_STDLIB_PREFIXES: &[&str] = &["java.", "javax.", "jdk.", "sun."];

/// JavaScript / TypeScript import extensions to strip from relative specifiers (the module file extensions Node.js
/// and TypeScript resolve).
const JS_IMPORT_EXTENSIONS: &[&str] = &["js", "mjs", "cjs", "ts", "mts", "cts", "jsx", "tsx"];

/// A language with a test convention. `c` and `cpp` share one convention, as do `javascript` and `typescript`; the
/// variant also selects the lexical rules of the view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TestLanguage {
    /// Rust conventions (Cargo integration tests, `#[test]`, `#[ignore]`).
    Rust,
    /// Python conventions (`pytest`/`unittest`, `test_*.py`, decorators).
    Python,
    /// Go conventions (`*_test.go`, `testing.T`).
    Go,
    /// Java conventions (Maven/Gradle `test/` and `*Test` classes, JUnit).
    Java,
    /// JavaScript conventions (Jest-style `*.test.js`, `it`/`describe`).
    JavaScript,
    /// TypeScript conventions (same as JavaScript, with TypeScript lexer rules).
    TypeScript,
    /// C conventions (Catch2/GoogleTest, `test_*`/`utest_*`).
    C,
    /// C++ conventions (same as C, with C++ lexer rules).
    Cpp,
}

impl TestLanguage {
    /// The language of an extractor's `language_id` (`"rust"`, `"python"`, `"go"`, `"java"`, `"javascript"`,
    /// `"typescript"`, `"c"`, `"cpp"`); `None` for any other id.
    pub(crate) fn from_language_id(id: &str) -> Option<Self> {
        match id {
            "rust" => Some(Self::Rust),
            "python" => Some(Self::Python),
            "go" => Some(Self::Go),
            "java" => Some(Self::Java),
            "javascript" => Some(Self::JavaScript),
            "typescript" => Some(Self::TypeScript),
            "c" => Some(Self::C),
            "cpp" => Some(Self::Cpp),
            _ => None,
        }
    }

    /// Classifies `path` as production code, test code or test infrastructure.
    ///
    /// Runs in O(L) where L is the length of `path`.
    pub(crate) fn test_path_role(self, path: &str) -> TestPathRole {
        let components: Vec<&str> = path.split('/').collect();
        let file = components.last().copied().unwrap_or(path);
        if self.is_infrastructure(&components, file) {
            return TestPathRole::Infrastructure;
        }
        if self.is_test_path_by_dir_or_name(&components, file) {
            return TestPathRole::Test;
        }
        TestPathRole::Code
    }

    /// Returns the module name a test file is conventionally named after, or `None` if it is not a test path.
    pub(crate) fn test_base_name(self, test_path: &str) -> Option<String> {
        if self.test_path_role(test_path) != TestPathRole::Test {
            return None;
        }
        let parts = split_path(test_path)?;
        let base = match self {
            TestLanguage::Rust => parts.stem.to_string(),
            TestLanguage::Python => remove_python_mark(parts.stem),
            TestLanguage::Go => parts
                .stem
                .strip_suffix("_test")
                .unwrap_or(parts.stem)
                .to_string(),
            TestLanguage::Java => remove_java_mark(parts.stem),
            TestLanguage::JavaScript | TestLanguage::TypeScript => {
                let name = js_module_name(parts.file);
                JS_NAME_MARKS
                    .iter()
                    .find_map(|mark| name.strip_suffix(mark))
                    .unwrap_or(name)
                    .to_string()
            }
            TestLanguage::C | TestLanguage::Cpp => remove_cpp_mark(parts.stem),
        };
        if base.is_empty() {
            None
        } else {
            Some(base)
        }
    }

    /// Returns the conventional test paths of `code_path`.
    ///
    /// Only plain repository paths have candidates: no absolute paths, no `\`, no `.`/`..` components and no empty
    /// components. Each candidate maps back to the code file's stem through `test_base_name`.
    ///
    /// Runs in O(1) in the number of candidates (the table is fixed).
    pub(crate) fn candidate_test_paths(self, code_path: &str) -> Vec<String> {
        if !is_plain_repository_path(code_path) {
            return Vec::new();
        }
        let parts = match split_path(code_path) {
            Some(p) => p,
            None => return Vec::new(),
        };
        let ext = match parts.ext {
            Some(e) => e,
            None => return Vec::new(),
        };
        let mut cands = Vec::new();
        match self {
            TestLanguage::Rust => {
                push_cand(&mut cands, "tests", &format!("{}.rs", parts.stem));
            }
            TestLanguage::Python => {
                for dir in ["tests", "tests/unit"] {
                    push_cand(&mut cands, dir, &format!("test_{}.{}", parts.stem, ext));
                    push_cand(&mut cands, dir, &format!("{}_test.{}", parts.stem, ext));
                    push_cand(&mut cands, dir, &format!("{}.{}", parts.stem, ext));
                }
                push_cand(
                    &mut cands,
                    parts.dir,
                    &format!("test_{}.{}", parts.stem, ext),
                );
                push_cand(
                    &mut cands,
                    parts.dir,
                    &format!("{}_test.{}", parts.stem, ext),
                );
            }
            TestLanguage::Go => {
                push_cand(&mut cands, parts.dir, &format!("{}_test.go", parts.stem));
            }
            TestLanguage::Java => {
                let test_dir = if parts.dir == "src/main" || parts.dir.starts_with("src/main/") {
                    let rest = parts.dir.strip_prefix("src/main").unwrap_or("");
                    format!("src/test{rest}")
                } else if parts.dir == "src" || parts.dir.starts_with("src/") {
                    let rest = parts.dir.strip_prefix("src").unwrap_or("");
                    format!("test{rest}")
                } else {
                    String::new()
                };
                let names: [Option<String>; 4] = [
                    Some(format!("{}Test", parts.stem)),
                    Some(format!("{}_Test", parts.stem)),
                    java_test_prefix_name(parts.stem),
                    Some(parts.stem.to_string()),
                ];
                if !test_dir.is_empty() {
                    for name in names.iter().flatten() {
                        push_cand(&mut cands, &test_dir, &format!("{}.{}", name, ext));
                    }
                }
                for name in names.iter().take(3).flatten() {
                    push_cand(&mut cands, parts.dir, &format!("{}.{}", name, ext));
                }
            }
            TestLanguage::JavaScript | TestLanguage::TypeScript => {
                let name = js_module_name(parts.file);
                for mark in JS_NAME_MARKS {
                    push_cand(&mut cands, parts.dir, &format!("{name}{mark}.{ext}"));
                }
                push_cand(&mut cands, parts.dir, &format!("__tests__/{name}.{ext}"));
            }
            TestLanguage::C | TestLanguage::Cpp => {
                for dir in ["test", "tests"] {
                    push_cand(&mut cands, dir, &format!("test_{}.{}", parts.stem, ext));
                    push_cand(&mut cands, dir, &format!("utest_{}.{}", parts.stem, ext));
                    push_cand(&mut cands, dir, &format!("{}_test.{}", parts.stem, ext));
                    push_cand(&mut cands, dir, &format!("{}.{}", parts.stem, ext));
                }
                push_cand(
                    &mut cands,
                    parts.dir,
                    &format!("{}_test.{}", parts.stem, ext),
                );
                push_cand(
                    &mut cands,
                    parts.dir,
                    &format!("test_{}.{}", parts.stem, ext),
                );
                push_cand(
                    &mut cands,
                    parts.dir,
                    &format!("utest_{}.{}", parts.stem, ext),
                );
            }
        }
        cands
    }

    /// Returns `true` when `unit` is a test unit according to this language's convention.
    pub(crate) fn is_test_unit(self, unit: &SemanticUnit) -> bool {
        let view = code_only_view(self.lexical_rules(), &unit.content);
        match self {
            TestLanguage::Rust => rust_is_test_unit(&view, unit),
            TestLanguage::Python => python_is_test_unit(&view, unit),
            TestLanguage::Go => go_is_test_unit(unit),
            TestLanguage::Java => java_is_test_unit(&view, unit),
            TestLanguage::JavaScript | TestLanguage::TypeScript => js_is_test_unit(&view),
            TestLanguage::C | TestLanguage::Cpp => cpp_is_test_unit(&view),
        }
    }

    /// Returns `true` when `text` contains an assertion mark in code (not in a comment or string).
    pub(crate) fn has_assertion(self, text: &str) -> bool {
        let view = code_only_view(self.lexical_rules(), text);
        match self {
            TestLanguage::Rust => has_any_mark(&view, RUST_ASSERTION_MARKS, false),
            TestLanguage::Python => python_has_assertion(&view),
            TestLanguage::Go => go_has_assertion(&view),
            TestLanguage::Java => java_has_assertion(&view),
            TestLanguage::JavaScript | TestLanguage::TypeScript => {
                has_any_mark(&view, JS_ASSERTION_MARKS, false)
            }
            TestLanguage::C | TestLanguage::Cpp => has_any_mark(&view, CPP_ASSERTION_MARKS, false),
        }
    }

    /// Returns the repository modules imported by `text`, in text order, without duplicates.
    ///
    /// Standard-library imports are dropped; relative specifiers keep their relativity.
    pub(crate) fn imported_modules(self, text: &str) -> Vec<String> {
        let rules = self.lexical_rules();
        let view = code_only_view(rules, text);
        match self {
            TestLanguage::Rust => rust_imports(&view),
            TestLanguage::Python => python_imports(&view),
            TestLanguage::Java => java_imports(&view),
            TestLanguage::JavaScript | TestLanguage::TypeScript => js_imports(&view, text),
            TestLanguage::C | TestLanguage::Cpp => c_imports(&view, text),
            TestLanguage::Go => Vec::new(),
        }
    }

    /// Returns `true` when `text` (a test unit including its decorator lines) is marked as skipped.
    pub(crate) fn is_skipped_test(self, text: &str) -> bool {
        let rules = self.lexical_rules();
        let view = code_only_view(rules, text);
        match self {
            TestLanguage::Rust => rust_is_skipped(&view),
            TestLanguage::Python => python_is_skipped(&view),
            TestLanguage::Go => go_is_skipped(&view),
            TestLanguage::Java => java_is_skipped(&view),
            TestLanguage::JavaScript | TestLanguage::TypeScript => js_is_skipped(&view),
            TestLanguage::C | TestLanguage::Cpp => cpp_is_skipped(&view, text),
        }
    }

    /// Returns the inclusive 1-based line ranges of scopes whose tests are skipped by language-wide marks.
    ///
    /// Only Java and Python have such scopes; other languages return an empty vector.
    pub(crate) fn skipped_scopes(self, file_text: &str) -> Vec<(u32, u32)> {
        let view = code_only_view(self.lexical_rules(), file_text);
        match self {
            TestLanguage::Java => java_skipped_scopes(&view),
            TestLanguage::Python => python_skipped_scopes(&view),
            _ => Vec::new(),
        }
    }

    /// Returns the lexical rules needed to build a code-only view for this language.
    fn lexical_rules(self) -> LexicalRules {
        match self {
            TestLanguage::Rust => LexicalRules::rust(),
            TestLanguage::Python => LexicalRules::python(),
            TestLanguage::Go => LexicalRules::go(),
            TestLanguage::Java => LexicalRules::java(),
            TestLanguage::JavaScript => LexicalRules::javascript(),
            TestLanguage::TypeScript => LexicalRules::typescript(),
            TestLanguage::C => LexicalRules::c(),
            TestLanguage::Cpp => LexicalRules::cpp(),
        }
    }

    /// Returns the index of the first test-directory component, if any.
    fn test_dir_index(self, components: &[&str]) -> Option<usize> {
        let dirs = match self {
            TestLanguage::Rust => RUST_TEST_DIRS,
            TestLanguage::Python => PYTHON_TEST_DIRS,
            TestLanguage::Java => JAVA_TEST_DIRS,
            TestLanguage::JavaScript | TestLanguage::TypeScript => JS_TEST_DIRS,
            TestLanguage::C | TestLanguage::Cpp => CPP_TEST_DIRS,
            TestLanguage::Go => return None,
        };
        components.iter().position(|c| dirs.contains(c))
    }

    /// Returns `true` when the path has a test-directory component followed by infrastructure markers.
    fn is_infrastructure(self, components: &[&str], file: &str) -> bool {
        let Some(idx) = self.test_dir_index(components) else {
            return false;
        };
        let after = components.get(idx.saturating_add(1)..).unwrap_or(&[]);
        let has_support = after.iter().any(|c| INFRASTRUCTURE_COMPONENTS.contains(c));
        match self {
            TestLanguage::Python => file == "conftest.py" || file == "__init__.py" || has_support,
            _ => has_support,
        }
    }

    /// Returns `true` when the path is a test path by directory or file-name mark.
    fn is_test_path_by_dir_or_name(self, components: &[&str], file: &str) -> bool {
        if self.test_dir_index(components).is_some() {
            return true;
        }
        self.has_name_mark(file)
    }

    /// Returns `true` when the file name carries this language's test-name mark.
    fn has_name_mark(self, file: &str) -> bool {
        let parts = match split_path(file) {
            Some(p) => p,
            None => return false,
        };
        match self {
            TestLanguage::Rust => false,
            TestLanguage::Python => {
                parts.stem.starts_with("test_") || parts.stem.ends_with("_test")
            }
            TestLanguage::Go => parts.stem.ends_with("_test"),
            TestLanguage::Java => {
                parts.stem.ends_with("_Test")
                    || parts.stem.ends_with("Test")
                    || parts
                        .stem
                        .strip_prefix("Test")
                        .is_some_and(|s| s.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
            }
            TestLanguage::JavaScript | TestLanguage::TypeScript => {
                file.contains(".test.") || file.contains(".spec.")
            }
            TestLanguage::C | TestLanguage::Cpp => {
                parts.stem.starts_with("utest_")
                    || parts.stem.starts_with("test_")
                    || parts.stem.ends_with("_test")
            }
        }
    }
}

/// The JavaScript / TypeScript test marks of a file name (REQ-T01, T02), right before its extension:
/// `foo.test.ts`, `foo.spec.js`.
const JS_NAME_MARKS: &[&str] = &[".test", ".spec"];

/// A JavaScript / TypeScript file name without its last extension: `pay.service.ts` gives `pay.service`, and
/// `pay.service.spec.ts` gives `pay.service.spec` (its mark is stripped by the caller, [`JS_NAME_MARKS`]). O(n).
fn js_module_name(file: &str) -> &str {
    file.rsplit_once('.').map_or(file, |(name, _)| name)
}

/// Splits a plain path into its directory, file name, stem (before the first `.`) and extension (after the last `.`).
fn split_path(path: &str) -> Option<PathParts<'_>> {
    let (dir, file) = match path.rfind('/') {
        Some(i) => (
            path.get(..i)?,
            path.get(i.saturating_add(1)..).unwrap_or(""),
        ),
        None => ("", path),
    };
    let stem = file.split_once('.').map_or(file, |(a, _)| a);
    let ext = if file.contains('.') {
        file.rsplit_once('.').map(|(_, b)| b)
    } else {
        None
    };
    Some(PathParts {
        dir,
        file,
        stem,
        ext,
    })
}

/// Components of a path returned by [`split_path`].
struct PathParts<'a> {
    dir: &'a str,
    file: &'a str,
    stem: &'a str,
    ext: Option<&'a str>,
}

/// Returns `true` when `path` is a relative, `/`-separated repository path with no empty, `.` or `..` components.
fn is_plain_repository_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') {
        return false;
    }
    for comp in path.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." {
            return false;
        }
    }
    true
}

/// Pushes `dir/file` (or just `file` when `dir` is empty) into `cands` if it is not already present.
fn push_cand(cands: &mut Vec<String>, dir: &str, file: &str) {
    let path = if dir.is_empty() {
        file.to_string()
    } else {
        format!("{dir}/{file}")
    };
    push_if_new(cands, path);
}

/// Pushes `s` into `out` only if it is not already present.
fn push_if_new(out: &mut Vec<String>, s: String) {
    if !out.contains(&s) {
        out.push(s);
    }
}

/// Removes Python's test-name mark from `stem`.
fn remove_python_mark(stem: &str) -> String {
    if let Some(rest) = stem.strip_prefix("test_") {
        return rest.to_string();
    }
    if let Some(rest) = stem.strip_suffix("_test") {
        return rest.to_string();
    }
    stem.to_string()
}

/// Removes Java's test-name mark from `stem`.
fn remove_java_mark(stem: &str) -> String {
    if let Some(rest) = stem.strip_suffix("_Test") {
        return rest.to_string();
    }
    if let Some(rest) = stem.strip_suffix("Test") {
        return rest.to_string();
    }
    if let Some(rest) = stem.strip_prefix("Test") {
        return rest.to_string();
    }
    stem.to_string()
}

/// Removes C / C++'s test-name mark from `stem`, preferring `utest_` over `test_`.
fn remove_cpp_mark(stem: &str) -> String {
    if let Some(rest) = stem.strip_prefix("utest_") {
        return rest.to_string();
    }
    if let Some(rest) = stem.strip_prefix("test_") {
        return rest.to_string();
    }
    if let Some(rest) = stem.strip_suffix("_test") {
        return rest.to_string();
    }
    stem.to_string()
}

/// Returns the `Test{s}` candidate name only when `s` starts with an ASCII uppercase letter.
fn java_test_prefix_name(stem: &str) -> Option<String> {
    let first = stem.chars().next()?;
    if first.is_ascii_uppercase() {
        Some(format!("Test{stem}"))
    } else {
        None
    }
}

/// Returns `true` when `c` is a character that can appear in an identifier for boundary checks.
fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '$'
}

/// Returns `true` when `mark` occurs in `view` at an identifier boundary (the previous character is not an
/// identifier character and is not `.`). If `needs_word_after` is `true`, the character immediately after the
/// mark must also not be an identifier character.
///
/// This is the single mark-matching function shared by assertions and skip detection.
fn mark_matches(view: &str, mark: &str, needs_word_after: bool) -> bool {
    if mark.is_empty() {
        return false;
    }
    for (idx, _) in view.match_indices(mark) {
        let prev = view.get(..idx).and_then(|s| s.chars().next_back());
        let before_ok = prev.is_none_or(|c| !is_ident_char(c) && c != '.');
        if !before_ok {
            continue;
        }
        if needs_word_after {
            let next = view
                .get(idx.saturating_add(mark.len())..)
                .and_then(|s| s.chars().next());
            if next.is_some_and(is_ident_char) {
                continue;
            }
        }
        return true;
    }
    false
}

/// Returns `true` when any mark in `marks` matches in `view`.
fn has_any_mark(view: &str, marks: &[&str], needs_word_after: bool) -> bool {
    marks
        .iter()
        .any(|m| mark_matches(view, m, needs_word_after))
}

/// Returns `true` when `view` has balanced braces and at least one opening brace.
fn brace_balanced_with_open(view: &str) -> bool {
    let mut open = 0usize;
    let mut close = 0usize;
    for ch in view.chars() {
        match ch {
            '{' => open = open.saturating_add(1),
            '}' => close = close.saturating_add(1),
            _ => {}
        }
    }
    open > 0 && open == close
}

/// Returns the callee read from the start of `view`: the longest run of identifier/`$`/`.` characters followed,
/// after optional spaces, by `(`.
fn read_callee(view: &str) -> Option<&str> {
    let trimmed = view.trim_start();
    let end = trimmed
        .char_indices()
        .find(|(_, c)| !is_callee_char(*c))
        .map(|(i, _)| i)
        .unwrap_or(trimmed.len());
    if end == 0 {
        return None;
    }
    let callee = trimmed.get(..end)?;
    let after = trimmed.get(end..).map(|s| s.trim_start())?;
    if after.starts_with('(') {
        Some(callee)
    } else {
        None
    }
}

/// Returns `true` when `c` can appear in a callee run.
fn is_callee_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '$' || c == '.'
}

/// Rust test-unit detection.
fn rust_is_test_unit(view: &str, unit: &SemanticUnit) -> bool {
    match unit.kind {
        UnitKind::Function | UnitKind::Method => mark_matches(view, "#[test]", false),
        UnitKind::Module => {
            (unit.name == "tests" || mark_matches(view, "#[cfg(test)]", false))
                && brace_balanced_with_open(view)
        }
        _ => false,
    }
}

/// Python test-unit detection.
fn python_is_test_unit(view: &str, unit: &SemanticUnit) -> bool {
    match unit.kind {
        UnitKind::Function | UnitKind::Method => {
            unit.name == "test" || unit.name.starts_with("test_")
        }
        UnitKind::Class => unit.name.starts_with("Test") && mark_matches(view, "def test_", false),
        _ => false,
    }
}

/// Go test-unit detection.
fn go_is_test_unit(unit: &SemanticUnit) -> bool {
    if !matches!(unit.kind, UnitKind::Function | UnitKind::Method) {
        return false;
    }
    let Some(after) = unit.name.strip_prefix("Test") else {
        return false;
    };
    if after.is_empty() {
        return true;
    }
    !after.chars().next().is_some_and(|c| c.is_ascii_lowercase())
}

/// Java test-unit detection.
fn java_is_test_unit(view: &str, unit: &SemanticUnit) -> bool {
    match unit.kind {
        UnitKind::Function | UnitKind::Method => mark_matches(view, JAVA_TEST_ANNOTATION, true),
        UnitKind::Class => {
            let mut depth = 0i32;
            for (idx, ch) in view.char_indices() {
                if ch == '{' {
                    depth = depth.saturating_add(1);
                } else if ch == '}' {
                    depth = depth.saturating_sub(1);
                }
                if ch == '@'
                    && depth == 1
                    && view
                        .get(idx..)
                        .is_some_and(|s| s.starts_with(JAVA_TEST_ANNOTATION))
                    && !view
                        .get(idx.saturating_add(JAVA_TEST_ANNOTATION.len())..)
                        .and_then(|s| s.chars().next())
                        .is_some_and(is_ident_char)
                {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

/// JavaScript / TypeScript test-unit detection.
fn js_is_test_unit(view: &str) -> bool {
    let Some(callee) = read_callee(view) else {
        return false;
    };
    JS_TEST_CALLEES.contains(&callee)
}

/// C / C++ test-unit detection.
fn cpp_is_test_unit(view: &str) -> bool {
    let Some(callee) = read_callee(view) else {
        return false;
    };
    CPP_TEST_CALLEES.contains(&callee)
}

/// Python assertion detection.
fn python_has_assertion(view: &str) -> bool {
    mark_matches(view, PYTHON_ASSERTION_KEYWORD, true)
        || has_any_mark(view, PYTHON_ASSERTION_MARKS, false)
}

/// Java assertion detection.
fn java_has_assertion(view: &str) -> bool {
    has_any_mark(view, JAVA_ASSERTION_MARKS, false)
        || JAVA_ASSERTION_CLASSES.iter().any(|class| {
            view.match_indices(class).any(|(idx, _)| {
                // The class may be qualified by its package (`org.junit.Assert.`), so only an identifier character
                // before it rules it out (`MyAssert.`).
                let free = view
                    .get(..idx)
                    .and_then(|s| s.chars().next_back())
                    .is_none_or(|c| !is_ident_char(c));
                let call = view.get(idx.saturating_add(class.len())..).unwrap_or("");
                free && JAVA_ASSERTION_MARKS
                    .iter()
                    .any(|mark| call.starts_with(mark))
            })
        })
}

/// Go assertion detection.
fn go_has_assertion(view: &str) -> bool {
    for receiver in go_receivers(view) {
        for mark in GO_ASSERTION_RECEIVER_MARKS {
            if mark_matches(view, &format!("{receiver}.{mark}"), false) {
                return true;
            }
        }
    }
    has_any_mark(view, GO_TESTIFY_ASSERTION_MARKS, false)
}

/// Returns every `*testing.T` receiver name found in `view`, defaulting to `t`.
fn go_receivers(view: &str) -> Vec<String> {
    let mut names = Vec::new();
    for (idx, ch) in view.char_indices() {
        if ch != '*' {
            continue;
        }
        let after = view.get(idx.saturating_add(1)..).unwrap_or("");
        if !after.trim_start().starts_with("testing.T") {
            continue;
        }
        let before = view.get(..idx).unwrap_or("").trim_end();
        let mut collected = Vec::new();
        for c in before.chars().rev() {
            if c.is_ascii_alphanumeric() || c == '_' {
                collected.push(c);
            } else {
                break;
            }
        }
        if collected.is_empty() {
            continue;
        }
        let name: String = collected.into_iter().rev().collect();
        if !names.contains(&name) {
            names.push(name);
        }
    }
    if names.is_empty() {
        names.push("t".to_string());
    }
    names
}

/// Rust skip detection.
fn rust_is_skipped(view: &str) -> bool {
    for (idx, _) in view.match_indices(RUST_SKIP_MARK) {
        let after = view
            .get(idx.saturating_add(RUST_SKIP_MARK.len())..)
            .and_then(|s| s.chars().next());
        if after.is_some_and(|c| c == ']' || c == '=' || c == ' ' || c == '\t') {
            return true;
        }
    }
    false
}

/// Python skip detection.
fn python_is_skipped(view: &str) -> bool {
    has_any_mark(view, PYTHON_SKIP_MARKS, true)
}

/// Go skip detection.
fn go_is_skipped(view: &str) -> bool {
    for receiver in go_receivers(view) {
        if GO_SKIP_RECEIVER_MARKS
            .iter()
            .any(|mark| mark_matches(view, &format!("{receiver}.{mark}"), false))
        {
            return true;
        }
    }
    false
}

/// Java skip detection.
fn java_is_skipped(view: &str) -> bool {
    has_any_mark(view, JAVA_SKIP_MARKS, true)
}

/// JavaScript / TypeScript skip detection (header-only callee rule).
fn js_is_skipped(view: &str) -> bool {
    let Some(callee) = read_callee(view) else {
        return false;
    };
    JS_SKIP_CALLEES.contains(&callee)
}

/// C / C++ skip detection.
fn cpp_is_skipped(view: &str, text: &str) -> bool {
    let Some(callee) = read_callee(view) else {
        return false;
    };
    let is_catch = matches!(callee, "TEST_CASE" | "SCENARIO");
    let is_gtest = matches!(callee, "TEST" | "TEST_F");
    if !is_catch && !is_gtest {
        return false;
    }
    let Some(open_idx) = view.find('(') else {
        return false;
    };
    let after_open = view.get(open_idx.saturating_add(1)..).unwrap_or("");
    let mut depth = 1i32;
    let mut string_offsets: Vec<usize> = Vec::new();
    let mut args: Vec<String> = Vec::new();
    let mut arg_start = open_idx.saturating_add(1);
    for (rel, ch) in after_open.char_indices() {
        let abs = open_idx.saturating_add(1).saturating_add(rel);
        match ch {
            '(' => depth = depth.saturating_add(1),
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    if is_gtest {
                        let arg = view.get(arg_start..abs).unwrap_or("").to_string();
                        args.push(arg);
                    }
                    break;
                }
            }
            ',' if depth == 1 && is_gtest => {
                let arg = view.get(arg_start..abs).unwrap_or("").to_string();
                args.push(arg);
                arg_start = abs.saturating_add(1);
            }
            '"' if depth == 1 && is_catch => string_offsets.push(abs),
            _ => {}
        }
    }
    if is_catch {
        if let Some(&second) = string_offsets.get(1) {
            if let Some(tags) = raw_string_between_quotes(text, second, '"') {
                if CATCH2_HIDDEN_TAGS.iter().any(|tag| tags.contains(tag)) {
                    return true;
                }
            }
        }
    }
    if is_gtest {
        for arg in &args {
            if arg.trim_start().trim_end().starts_with("DISABLED_") {
                return true;
            }
        }
    }
    false
}

/// Returns the raw text between `open_off` (an opening quote) and the matching unescaped closing quote.
fn raw_string_between_quotes(text: &str, open_off: usize, quote: char) -> Option<&str> {
    let start = open_off.saturating_add(quote.len_utf8());
    for (rel, ch) in text.get(start..)?.char_indices() {
        if ch == quote {
            let prefix = text.get(start..start.saturating_add(rel)).unwrap_or("");
            let backslashes = prefix.chars().rev().take_while(|&c| c == '\\').count();
            if backslashes % 2 == 0 {
                return text.get(start..start.saturating_add(rel));
            }
        }
    }
    None
}

/// The Java keyword that declares a class, matched as a whole word in [`java_skipped_scopes`].
const JAVA_CLASS_KEYWORD: &str = "class";

/// The Python name of a module-wide mark list (pytest's `pytestmark`), read in [`pytestmark_skips`].
const PYTEST_MODULE_MARK_NAME: &str = "pytestmark";

/// The pytest mark that skips (covers `skipif`) when it appears in a module's `pytestmark` value.
const PYTEST_MODULE_SKIP_MARKS: &[&str] = &["pytest.mark.skip", "pytest.mark.skipif"];

/// The lines of `view` as `str::lines` gives them (a CRLF line without its `\r`), each with the byte offset where it
/// starts in `view`. O(F) in the view's bytes.
fn lines_with_offsets(view: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    for segment in view.split_inclusive('\n') {
        let body = segment
            .strip_suffix('\n')
            .map_or(segment, |l| l.strip_suffix('\r').unwrap_or(l));
        out.push((offset, body));
        offset = offset.saturating_add(segment.len());
    }
    out
}

/// The 1-based line number of the 0-based line `index`, saturating at `u32::MAX` (a reviewed file holds far fewer
/// lines). O(1).
fn line_number(index: usize) -> u32 {
    u32::try_from(index.saturating_add(1)).unwrap_or(u32::MAX)
}

/// How many of the lines right above line `i` satisfy `is_decoration`, counting upwards and stopping at the first
/// that does not. O(k) for the k lines counted.
fn decoration_lines_above(
    lines: &[(usize, &str)],
    i: usize,
    is_decoration: impl Fn(&str) -> bool,
) -> usize {
    lines
        .get(..i)
        .unwrap_or(&[])
        .iter()
        .rev()
        .take_while(|(_, l)| is_decoration(l))
        .count()
}

/// Java skipped scopes: the block of every class whose annotations (on the lines directly above, or before the
/// `class` keyword on its own line) hold one of [`JAVA_SKIP_MARKS`], from its first annotation line to the line that
/// closes its block. Nested classes fall inside the outer range. O(F + c·k) for c classes of k lines each.
fn java_skipped_scopes(view: &str) -> Vec<(u32, u32)> {
    let lines = lines_with_offsets(view);
    let last_line = line_number(lines.len().saturating_sub(1));
    let mut scopes = Vec::new();
    for (i, &(start, line)) in lines.iter().enumerate() {
        for (rel, _) in line.match_indices(JAVA_CLASS_KEYWORD) {
            let before = line.get(..rel).unwrap_or("");
            let after = line
                .get(rel.saturating_add(JAVA_CLASS_KEYWORD.len())..)
                .unwrap_or("");
            // A declaration names its class right after the keyword; `E.class` (a class literal) has a `.` before
            // it and is no declaration.
            if before
                .chars()
                .next_back()
                .is_some_and(|c| is_ident_char(c) || c == '.')
                || after.chars().next().is_some_and(is_ident_char)
                || !after.trim_start().starts_with(is_ident_char)
            {
                continue;
            }
            let above = decoration_lines_above(&lines, i, |l| l.trim_start().starts_with('@'));
            let first = i.saturating_sub(above);
            let annotations = lines.get(first..i).unwrap_or(&[]);
            let marked = std::iter::once(before)
                .chain(annotations.iter().map(|&(_, l)| l))
                .any(|t| has_any_mark(t, JAVA_SKIP_MARKS, true));
            if !marked {
                continue;
            }
            let keyword_end = start
                .saturating_add(rel)
                .saturating_add(JAVA_CLASS_KEYWORD.len());
            scopes.push((
                line_number(first),
                find_java_class_close(view, keyword_end, line_number(i), last_line),
            ));
        }
    }
    scopes
}

/// The line that closes the block of a Java class whose `class` keyword ends at byte `class_end_abs` of `view` on
/// line `class_line`: the first `{` after the keyword opens it, braces are followed to the matching `}`; an
/// unclosed block runs to `last_line`. O(n) in the bytes read.
fn find_java_class_close(view: &str, class_end_abs: usize, class_line: u32, last_line: u32) -> u32 {
    let rest = view.get(class_end_abs..).unwrap_or("");
    let mut depth = 0u32;
    let mut opened = false;
    let mut line = class_line;
    for ch in rest.chars() {
        match ch {
            '\n' => line = line.saturating_add(1),
            '{' => {
                opened = true;
                depth = depth.saturating_add(1);
            }
            '}' if opened => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return line;
                }
            }
            _ => {}
        }
    }
    last_line
}

/// Python skipped scopes: the whole file when a top-level `pytestmark` skips ([`pytestmark_skips`]); otherwise the
/// block of every class whose decorators directly above hold one of [`PYTHON_SKIP_MARKS`], from its first decorator
/// line to the last non-blank line of its body. O(F + c·k) for c classes of k lines each.
fn python_skipped_scopes(view: &str) -> Vec<(u32, u32)> {
    let lines = lines_with_offsets(view);
    let last_line = line_number(lines.len().saturating_sub(1));
    if lines
        .iter()
        .enumerate()
        .any(|(i, _)| pytestmark_skips(&lines, i))
    {
        return vec![(1, last_line)];
    }
    let mut scopes = Vec::new();
    for (i, &(_, line)) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if !(trimmed.starts_with("class ") || trimmed.starts_with("class\t")) {
            continue;
        }
        let indent = leading_spaces(line);
        let above = decoration_lines_above(&lines, i, |l| {
            l.trim_start().starts_with('@') && leading_spaces(l) == indent
        });
        let first = i.saturating_sub(above);
        let decorators = lines.get(first..i).unwrap_or(&[]);
        if !decorators
            .iter()
            .any(|&(_, l)| has_any_mark(l, PYTHON_SKIP_MARKS, true))
        {
            continue;
        }
        let mut end = i;
        for (k, &(_, next)) in lines.iter().enumerate().skip(i.saturating_add(1)) {
            if next.trim().is_empty() {
                continue;
            }
            if leading_spaces(next) <= indent {
                break;
            }
            end = k;
        }
        scopes.push((line_number(first), line_number(end)));
    }
    scopes
}

/// Returns the number of leading whitespace characters (spaces or tabs) in `line`. O(n).
fn leading_spaces(line: &str) -> usize {
    line.chars().take_while(|c| *c == ' ' || *c == '\t').count()
}

/// Whether line `i` is a top-level `pytestmark = …` assignment (no indentation, a single `=`) whose value, read to
/// the end of the line or past it while a bracket it opened is unclosed, holds one of [`PYTEST_MODULE_SKIP_MARKS`] (which
/// covers `skipif`; `xfail` and other marks do not). O(k) for the k lines of the value.
fn pytestmark_skips(lines: &[(usize, &str)], i: usize) -> bool {
    let Some(value) = lines
        .get(i)
        .and_then(|&(_, l)| l.strip_prefix(PYTEST_MODULE_MARK_NAME))
        .map(str::trim_start)
        .and_then(|rest| rest.strip_prefix('='))
        .filter(|rest| !rest.starts_with('='))
    else {
        return false;
    };
    let mut depth = 0i64;
    let mut text = String::new();
    let continuation = lines
        .get(i.saturating_add(1)..)
        .unwrap_or(&[])
        .iter()
        .map(|&(_, l)| l);
    for part in std::iter::once(value).chain(continuation) {
        for ch in part.chars() {
            match ch {
                '(' | '[' | '{' => depth = depth.saturating_add(1),
                ')' | ']' | '}' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
        text.push_str(part);
        text.push('\n');
        if depth <= 0 {
            break;
        }
    }
    has_any_mark(&text, PYTEST_MODULE_SKIP_MARKS, true)
}

/// Rust import extraction.
fn rust_imports(view: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let use_rel = view.get(pos..).and_then(|s| s.find("use"));
        let mod_rel = view.get(pos..).and_then(|s| s.find("mod"));
        let use_abs = use_rel.map(|i| pos.saturating_add(i));
        let mod_abs = mod_rel.map(|i| pos.saturating_add(i));
        let (kind, idx) = match (use_abs, mod_abs) {
            (Some(u), Some(m)) => {
                if u < m {
                    ('u', u)
                } else {
                    ('m', m)
                }
            }
            (Some(u), None) => ('u', u),
            (None, Some(m)) => ('m', m),
            (None, None) => break,
        };
        if kind == 'u' {
            if is_word_at(view, idx, "use")
                && before_boundary(view, idx)
                && is_word_boundary_after(view, idx.saturating_add(3))
            {
                if let Some(semi_rel) = view.get(idx.saturating_add(3)..).and_then(|s| s.find(';'))
                {
                    let semi_abs = idx.saturating_add(3).saturating_add(semi_rel);
                    let content = view
                        .get(idx.saturating_add(3)..semi_abs)
                        .unwrap_or("")
                        .trim();
                    expand_use_groups("", content, &mut out);
                    pos = semi_abs.saturating_add(1);
                    continue;
                }
            }
            pos = idx.saturating_add(1);
        } else {
            if is_word_at(view, idx, "mod")
                && before_boundary(view, idx)
                && is_word_boundary_after(view, idx.saturating_add(3))
            {
                if let Some(end_rel) = view.get(idx..).and_then(|s| s.find('\n')) {
                    let end_abs = idx.saturating_add(end_rel);
                    let line = view.get(idx..end_abs).unwrap_or("");
                    if !line.contains('{') && line.contains(';') {
                        let after = line.get(3..).unwrap_or("").trim_start();
                        if let Some(name) = after
                            .split_whitespace()
                            .next()
                            .and_then(|t| t.strip_suffix(';'))
                        {
                            push_if_new(&mut out, name.to_string());
                            pos = end_abs.saturating_add(1);
                            continue;
                        }
                    }
                }
            }
            pos = idx.saturating_add(1);
        }
    }
    out
}

/// Expands a Rust `use` path, recursively handling brace groups, and pushes resulting modules into `out`.
fn expand_use_groups(prefix: &str, path: &str, out: &mut Vec<String>) {
    let components = split_top_level_double_colon(path);
    let mut current = prefix.to_string();
    let mut saw_group = false;
    for comp in components {
        let comp = comp.trim();
        if comp.is_empty() {
            continue;
        }
        if is_group(comp) {
            saw_group = true;
            let inner = unwrap_group(comp);
            let items = split_top_level_commas(inner);
            for item in items {
                let item = item.trim();
                if item.is_empty() {
                    continue;
                }
                expand_use_groups(&current, item, out);
            }
        } else {
            let first = comp.split_whitespace().next().unwrap_or(comp);
            if first == "self" || first == "*" {
                push_rust_module(out, &current);
            } else if !first.is_empty() {
                current = if current.is_empty() {
                    first.to_string()
                } else {
                    format!("{current}/{first}")
                };
            }
        }
    }
    if !saw_group {
        push_rust_module(out, &current);
    }
}

/// Pushes a Rust module path, dropping a leading `crate` segment and skipping standard-library segments.
fn push_rust_module(out: &mut Vec<String>, full: &str) {
    if full.is_empty() {
        return;
    }
    let without_crate = full.strip_prefix("crate/").unwrap_or(full);
    if without_crate.is_empty() {
        return;
    }
    let first = without_crate.split('/').next().unwrap_or("");
    if RUST_SKIP_SEGMENTS.contains(&first) {
        return;
    }
    push_if_new(out, without_crate.to_string());
}

/// Splits `s` on `::` that are not inside Rust brace groups.
fn split_top_level_double_colon(s: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut start = 0usize;
    let mut depth = 0i32;
    let mut chars = s.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '{' => depth = depth.saturating_add(1),
            '}' => depth = depth.saturating_sub(1),
            ':' if depth == 0 && chars.peek().is_some_and(|&(_, c)| c == ':') => {
                tokens.push(s.get(start..idx).unwrap_or(""));
                start = idx.saturating_add(2);
                chars.next();
            }
            _ => {}
        }
    }
    tokens.push(s.get(start..s.len()).unwrap_or(""));
    tokens
}

/// Returns `true` when `s` is a brace group with balanced outer braces.
fn is_group(s: &str) -> bool {
    let t = s.trim();
    if !t.starts_with('{') || !t.ends_with('}') {
        return false;
    }
    let mut depth = 0i32;
    for ch in t.chars() {
        match ch {
            '{' => depth = depth.saturating_add(1),
            '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth < 0 {
            return false;
        }
    }
    depth == 0
}

/// Returns the content of a brace group without its outer braces.
fn unwrap_group(s: &str) -> &str {
    let t = s.trim();
    t.get(1..t.len().saturating_sub(1)).unwrap_or("")
}

/// Python import extraction.
fn python_imports(view: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in view.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("import ") {
            for token in parse_comma_list(rest) {
                let name = token.split_whitespace().next().unwrap_or("");
                if name.is_empty() {
                    continue;
                }
                let module = name.replace('.', "/");
                if !is_python_stdlib_first(&module) {
                    push_if_new(&mut out, module);
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("from ") {
            let mut chars = rest.chars();
            let module_token: String = chars.by_ref().take_while(|c| !c.is_whitespace()).collect();
            let after = chars.collect::<String>();
            let after_trim = after.trim_start();
            let Some(names_rest) = after_trim.strip_prefix("import ") else {
                continue;
            };
            let dots = module_token.chars().take_while(|&c| c == '.').count();
            let rest_module = module_token.get(dots..).unwrap_or("");
            if dots == 0 {
                let module = rest_module.replace('.', "/");
                if !module.is_empty() && !is_python_stdlib_first(&module) {
                    push_if_new(&mut out, module);
                }
            } else if rest_module.is_empty() {
                for token in parse_comma_list(names_rest) {
                    let name = token.split_whitespace().next().unwrap_or("");
                    if name.is_empty() {
                        continue;
                    }
                    let module = format!("{}{}", relative_prefix(dots), name.replace('.', "/"));
                    push_if_new(&mut out, module);
                }
            } else {
                let module = format!("{}{}", relative_prefix(dots), rest_module.replace('.', "/"));
                push_if_new(&mut out, module);
            }
        }
    }
    out
}

/// Returns `true` when the first segment of `module` is in the Python standard-library table.
fn is_python_stdlib_first(module: &str) -> bool {
    let first = module.split('/').next().unwrap_or("");
    PYTHON_STDLIB_MODULES.contains(&first)
}

/// Returns the relative prefix for `dots` leading dots (`./`, `../`, `../../`...).
fn relative_prefix(dots: usize) -> String {
    match dots {
        0 => String::new(),
        1 => "./".to_string(),
        _ => "../".repeat(dots.saturating_sub(1)),
    }
}

/// Splits `s` on commas that are not inside `()`, `[]` or `{}`.
fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut start = 0usize;
    let mut depth = 0i32;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' | '[' | '{' => depth = depth.saturating_add(1),
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                tokens.push(s.get(start..idx).unwrap_or(""));
                start = idx.saturating_add(ch.len_utf8());
            }
            _ => {}
        }
    }
    tokens.push(s.get(start..s.len()).unwrap_or(""));
    tokens
}

/// Recursively unwraps outer parentheses and splits on top-level commas.
fn parse_comma_list(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for t in split_top_level_commas(s) {
        let t = t.trim();
        if t.is_empty() {
            continue;
        }
        if balanced_parens(t) {
            if let Some(inner) = t.get(1..t.len().saturating_sub(1)) {
                out.extend(parse_comma_list(inner));
                continue;
            }
        }
        out.push(t);
    }
    out
}

/// Returns `true` when `s` is a balanced parenthesized expression.
fn balanced_parens(s: &str) -> bool {
    if !s.starts_with('(') || !s.ends_with(')') {
        return false;
    }
    let mut depth = 0i32;
    for ch in s.chars() {
        match ch {
            '(' => depth = depth.saturating_add(1),
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth < 0 {
            return false;
        }
    }
    depth == 0
}

/// Java import extraction.
fn java_imports(view: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in view.lines() {
        let trimmed = line.trim_start();
        let rest = if let Some(r) = trimmed.strip_prefix("import static ") {
            r
        } else if let Some(r) = trimmed.strip_prefix("import ") {
            r
        } else {
            continue;
        };
        let content = rest.trim_end();
        let Some(content) = content.strip_suffix(';') else {
            continue;
        };
        let content = content.trim();
        if JAVA_STDLIB_PREFIXES.iter().any(|p| content.starts_with(p)) {
            continue;
        }
        let content = content.strip_suffix(".*").unwrap_or(content);
        push_if_new(&mut out, content.replace('.', "/"));
    }
    out
}

/// JavaScript / TypeScript import extraction.
fn js_imports(view: &str, text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < view.len() {
        let from_rel = view.get(pos..).and_then(|s| s.find("from"));
        let import_rel = view.get(pos..).and_then(|s| s.find("import"));
        let require_rel = view.get(pos..).and_then(|s| s.find("require"));
        let from_abs = from_rel.map(|i| pos.saturating_add(i));
        let import_abs = import_rel.map(|i| pos.saturating_add(i));
        let require_abs = require_rel.map(|i| pos.saturating_add(i));
        let next = [(from_abs, 'f'), (import_abs, 'i'), (require_abs, 'r')]
            .into_iter()
            .filter_map(|(o, k)| o.map(|a| (a, k)))
            .min_by_key(|(a, _)| *a);
        let Some((idx, kind)) = next else { break };
        match kind {
            'f' => {
                if is_word_at(view, idx, "from")
                    && before_boundary(view, idx)
                    && is_word_boundary_after(view, idx.saturating_add(4))
                {
                    if let Some((q_off, q_char)) = next_nonspace_quote(view, idx.saturating_add(4))
                    {
                        if let Some(spec) = raw_string_between_quotes(text, q_off, q_char) {
                            add_js_module(&mut out, spec);
                        }
                        pos = after_raw_quote(text, q_off, q_char);
                        continue;
                    }
                }
            }
            'i' => {
                if is_word_at(view, idx, "import")
                    && before_boundary(view, idx)
                    && is_word_boundary_after(view, idx.saturating_add(6))
                {
                    if let Some(next_idx) = next_nonspace_char(view, idx.saturating_add(6)) {
                        if view.get(next_idx..next_idx.saturating_add(1)) == Some("(") {
                            if let Some((q_off, q_char)) =
                                next_nonspace_quote(view, next_idx.saturating_add(1))
                            {
                                if let Some(spec) = raw_string_between_quotes(text, q_off, q_char) {
                                    add_js_module(&mut out, spec);
                                }
                                pos = after_raw_quote(text, q_off, q_char);
                                continue;
                            }
                        } else if let Some(q_char) = quote_at(view, next_idx) {
                            if let Some(spec) = raw_string_between_quotes(text, next_idx, q_char) {
                                add_js_module(&mut out, spec);
                            }
                            pos = after_raw_quote(text, next_idx, q_char);
                            continue;
                        }
                    }
                }
            }
            'r' if is_word_at(view, idx, "require")
                && before_boundary(view, idx)
                && is_word_boundary_after(view, idx.saturating_add(7)) =>
            {
                if let Some(next_idx) = next_nonspace_char(view, idx.saturating_add(7)) {
                    if view.get(next_idx..next_idx.saturating_add(1)) == Some("(") {
                        if let Some((q_off, q_char)) =
                            next_nonspace_quote(view, next_idx.saturating_add(1))
                        {
                            if let Some(spec) = raw_string_between_quotes(text, q_off, q_char) {
                                add_js_module(&mut out, spec);
                            }
                            pos = after_raw_quote(text, q_off, q_char);
                            continue;
                        }
                    }
                }
            }
            _ => {}
        }
        pos = idx.saturating_add(1);
    }
    out
}

/// Returns the character at `idx` if it is a JS/TS string quote.
fn quote_at(view: &str, idx: usize) -> Option<char> {
    view.get(idx..)
        .and_then(|s| s.chars().next())
        .filter(|&c| is_quote(c))
}

/// Returns `true` when `c` is a JS/TS string quote.
fn is_quote(c: char) -> bool {
    c == '"' || c == '\'' || c == '`'
}

/// Returns the offset and character of the first non-whitespace quote at or after `start`.
fn next_nonspace_quote(view: &str, start: usize) -> Option<(usize, char)> {
    let idx = next_nonspace_char(view, start)?;
    let c = view.get(idx..).and_then(|s| s.chars().next())?;
    if is_quote(c) {
        Some((idx, c))
    } else {
        None
    }
}

/// Returns the offset of the first non-whitespace character at or after `start`.
fn next_nonspace_char(view: &str, start: usize) -> Option<usize> {
    for (idx, ch) in view.get(start..)?.char_indices() {
        if !ch.is_whitespace() {
            return Some(start.saturating_add(idx));
        }
    }
    None
}

/// Returns the byte offset just after the closing quote that matches the quote at `open_off`.
fn after_raw_quote(text: &str, open_off: usize, quote: char) -> usize {
    let start = open_off.saturating_add(quote.len_utf8());
    for (rel, ch) in text.get(start..).unwrap_or("").char_indices() {
        if ch == quote {
            let prefix = text.get(start..start.saturating_add(rel)).unwrap_or("");
            let backslashes = prefix.chars().rev().take_while(|&c| c == '\\').count();
            if backslashes % 2 == 0 {
                return start.saturating_add(rel).saturating_add(quote.len_utf8());
            }
        }
    }
    start
}

/// Adds a JS/TS import specifier as a repository module when it is relative.
fn add_js_module(out: &mut Vec<String>, spec: &str) {
    if !(spec.starts_with("./") || spec.starts_with("../")) {
        return;
    }
    let without_leading = spec.strip_prefix("./").unwrap_or(spec);
    let stripped = strip_js_extension(without_leading);
    push_if_new(out, stripped);
}

/// Strips a known JS/TS extension from the last segment of `path`.
fn strip_js_extension(path: &str) -> String {
    if let Some((stem, ext)) = path.rsplit_once('.') {
        if JS_IMPORT_EXTENSIONS.contains(&ext) {
            return stem.to_string();
        }
    }
    path.to_string()
}

/// C / C++ import extraction.
fn c_imports(view: &str, text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    for line in view.split('\n') {
        if let Some(q_idx) = line.find('"') {
            let prefix = line.get(..q_idx).unwrap_or("").trim();
            if is_include_directive(prefix) {
                let abs = offset.saturating_add(q_idx);
                if let Some(path) = raw_string_between_quotes(text, abs, '"') {
                    let normalized = path.replace('\\', "/");
                    let module = strip_last_extension(&normalized);
                    push_if_new(&mut out, module);
                }
            }
        }
        offset = offset.saturating_add(line.len()).saturating_add(1);
    }
    out
}

/// Returns `true` when `prefix` is a C preprocessor `#include` directive (whitespace tolerant after `#`).
fn is_include_directive(prefix: &str) -> bool {
    let trimmed = prefix.trim_start();
    let Some(after_hash) = trimmed.strip_prefix('#') else {
        return false;
    };
    let after = after_hash.trim_start();
    after.starts_with("include")
}

/// Strips the extension of the last segment of `path`.
fn strip_last_extension(path: &str) -> String {
    if let Some((dir, file)) = path.rsplit_once('/') {
        let stripped = file.rsplit_once('.').map(|(a, _)| a).unwrap_or(file);
        if dir.is_empty() {
            stripped.to_string()
        } else {
            format!("{dir}/{stripped}")
        }
    } else {
        path.rsplit_once('.')
            .map(|(a, _)| a.to_string())
            .unwrap_or_else(|| path.to_string())
    }
}

/// Returns `true` when `view` starts with `word` at byte offset `idx`.
fn is_word_at(view: &str, idx: usize, word: &str) -> bool {
    view.get(idx..idx.saturating_add(word.len())) == Some(word)
}

/// Returns `true` when the character immediately before `idx` is not an identifier character and is not `.`.
fn before_boundary(view: &str, idx: usize) -> bool {
    view.get(..idx)
        .and_then(|s| s.chars().next_back())
        .is_none_or(|c| !is_ident_char(c) && c != '.')
}

/// Returns `true` when the character immediately after `idx` is not an identifier character (or `idx` is at the end).
fn is_word_boundary_after(view: &str, idx: usize) -> bool {
    view.get(idx..)
        .and_then(|s| s.chars().next())
        .is_none_or(|c| !is_ident_char(c))
}
