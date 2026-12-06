// Author: Julian Bolivar
// Version: 0.27.0
// Date: 2026-12-06

//! Test conventions per language (REQ-T01, T01b, T02, T02b, T02c, T16, T16d): which paths are tests or test
//! infrastructure, the module a test file is named after, the conventional test paths of a code file, which units
//! are tests, whether a text asserts or is skipped, and which modules a text imports. Pure functions over `const`
//! tables; every text is read through the code-only view of the language's lexer
//! ([`code_only_view`]), so a mark inside a comment or a string never counts.

use std::collections::HashSet;

use super::scanner::{code_only_view, read_callee, read_callee_before, LexicalRules};
use super::{SemanticUnit, TestPathRole, UnitKind};
use crate::review::source::MAX_REVIEW_FILE_BYTES;

/// Python modules shipped with CPython 3.12 (`sys.stdlib_module_names`), less `test` and `__phello__`: a repository's
/// own `test` package must stay importable. The reviewed repository's Python version is not known here: regenerate
/// the list when a new CPython release adds a standard module. A stale entry only drops an import (a pair still
/// needs a call), and a missing one leaves the import as a repository path, which resolves to nothing unless the
/// reviewed repository has a same-named top-level file; it can then pair with that file, and only for a test that
/// also calls one of its units (REQ-T16 c); absolute imports whose first
/// segment is in this list are ignored.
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

/// The prefixes of a Rust assertion macro's name (REQ-T16 b, a family rule): a macro invocation (`name!(`, `name![`,
/// `name!{`) whose last `::` segment starts with one of them is an assertion, so the standard `assert!`, `assert_eq!`,
/// `assert_ne!` and `debug_` forms count, and so do `assert_matches!`, `insta::assert_snapshot!` and proptest's
/// `prop_assert_eq!` ([`rust_has_assertion`]). A function named like one (`my_assert(`) or a variable (`assertion`)
/// is not a macro and does not count. The `#[should_panic]` attribute is [`RUST_SHOULD_PANIC_MARK`].
const RUST_ASSERTION_MACRO_PREFIXES: &[&str] = &["assert", "debug_assert", "prop_assert"];

/// The characters that open a Rust macro invocation's arguments after its `!` ([`RUST_ASSERTION_MACRO_PREFIXES`]).
const RUST_MACRO_OPENERS: [char; 3] = ['(', '[', '{'];

/// The Rust `#[should_panic]` attribute (REQ-T16 b): an assertion only as a whole attribute, so the next
/// non-whitespace character after it must be one of [`RUST_ATTRIBUTE_ENDS`] (`#[should_panic_on_ci]` is another
/// attribute).
const RUST_SHOULD_PANIC_MARK: &str = "#[should_panic";

/// What may follow a Rust attribute mark written without its closing bracket ([`RUST_SHOULD_PANIC_MARK`],
/// [`RUST_TEST_ATTRIBUTES`]): the attribute's end or its argument list (`expected = "..."`, `flavor = "..."`), so a
/// longer attribute name (`#[should_panic_on_ci]`, `#[rstest_reuse]`) is another attribute.
const RUST_ATTRIBUTE_ENDS: [char; 2] = [']', '('];

/// The C assertion macro of `<assert.h>` / `<cassert>` (REQ-T16 b): an assertion when it is called, a `(` after
/// optional whitespace ([`C_ASSERT_CALL_OPEN`]), and not part of a longer name (`static_assert(`, `my_assert(`).
const C_ASSERT_MARK: &str = "assert";

/// What must follow [`C_ASSERT_MARK`] for it to be a call.
const C_ASSERT_CALL_OPEN: [char; 1] = ['('];

/// The Python assertion keyword (REQ-T16 b): a keyword mark, so an identifier character may not follow it.
const PYTHON_ASSERTION_KEYWORD: &str = "assert";

/// Python assertion marks besides the keyword (REQ-T16 b): pytest's `pytest.raises` and `pytest.fail`, and
/// unittest's `self.assert*` (the prefix covers every `assertX`) and `self.fail(`.
const PYTHON_ASSERTION_MARKS: &[&str] =
    &["self.assert", "self.fail(", "pytest.raises", "pytest.fail"];

/// Go assertion marks (REQ-T16 b), methods of the `*testing.T` receiver: `t.Error` (covers `t.Errorf`),
/// `t.Fatal` (covers `t.Fatalf`), `t.Fail()` and `t.FailNow()`, the last two with their `(` so the query
/// `t.Failed()` is none.
const GO_ASSERTION_RECEIVER_MARKS: &[&str] = &["Error", "Fatal", "Fail(", "FailNow("];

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
/// GoogleTest's `EXPECT_*` and `ASSERT_*`. A mark names a family of macros: what follows it must continue the
/// family (`_`, or anything after a mark that already ends in `_`) or end the word (`CHECK(`), so `CHECKSUM(`
/// and `REQUIREMENTS(` are no assertions ([`cpp_mark_matches`]).
const CPP_ASSERTION_MARKS: &[&str] = &["REQUIRE", "CHECK", "EXPECT_", "ASSERT_"];

/// The character that continues a C / C++ assertion family after its mark (`CHECK_FALSE`, `REQUIRE_THROWS_AS`).
const CPP_FAMILY_SEPARATOR: char = '_';

/// Callees that open a JavaScript / TypeScript test unit (REQ-T16 a): Jest's, Vitest's and Mocha's `it`, `test`
/// and `describe`, their focused `.only` forms, their skip forms ([`JS_SKIP_CALLEES`]) and their parameterized
/// `.each` forms, also combined (`it.skip.each`, `it.only.each`).
const JS_TEST_CALLEES: &[&str] = &[
    "it",
    "test",
    "describe",
    "it.only",
    "test.only",
    "describe.only",
    "it.skip",
    "test.skip",
    "describe.skip",
    "xit",
    "xtest",
    "xdescribe",
    "it.each",
    "test.each",
    "describe.each",
    "it.skip.each",
    "test.skip.each",
    "describe.skip.each",
    "it.only.each",
    "test.only.each",
    "describe.only.each",
];

/// Catch2's test-case macros (REQ-T16 a): `TEST_CASE`, its BDD form `SCENARIO`, its fixture form
/// `TEST_CASE_METHOD(Fixture, "name", "[tags]")` and its typed form `TEMPLATE_TEST_CASE("name", "[tags]", types…)`.
/// Their second string argument holds the tags read by [`cpp_is_skipped`].
const CATCH2_TEST_CALLEES: &[&str] = &[
    "TEST_CASE",
    "SCENARIO",
    "TEST_CASE_METHOD",
    "TEMPLATE_TEST_CASE",
];

/// GoogleTest's test macros (REQ-T16 a): `TEST`, `TEST_F`, the value-parameterized `TEST_P` and the typed
/// `TYPED_TEST` and `TYPED_TEST_P`. A name argument starting with [`GTEST_DISABLED_PREFIX`] disables the test.
const GTEST_TEST_CALLEES: &[&str] = &["TEST", "TEST_F", "TEST_P", "TYPED_TEST", "TYPED_TEST_P"];

/// GoogleTest's disable prefix (REQ-T16d): a suite or test name starting with it is not run.
const GTEST_DISABLED_PREFIX: &str = "DISABLED_";

/// JavaScript / TypeScript callees whose whole unit is skipped (REQ-T16d): Jest's, Vitest's and Mocha's `.skip`
/// forms, their parameterized `.skip.each` forms and their `x` aliases.
const JS_SKIP_CALLEES: &[&str] = &[
    "it.skip",
    "test.skip",
    "describe.skip",
    "it.skip.each",
    "test.skip.each",
    "describe.skip.each",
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

/// The Rust attribute that skips a test (REQ-T16d), without its closing bracket so `#[ignore = "…"]` matches too;
/// one of [`RUST_SKIP_MARK_FOLLOWERS`] must follow it.
const RUST_SKIP_MARK: &str = "#[ignore";

/// The characters that may follow [`RUST_SKIP_MARK`] once the blanks after it are skipped (spaces, tabs, line
/// breaks): the attribute's `]` or the `=` of its reason. Any other character makes another attribute
/// (`#[ignored_by_tool]`).
const RUST_SKIP_MARK_FOLLOWERS: &[char] = &[']', '='];

/// The Rust attributes of a test function (REQ-T16 a), each without its closing bracket and followed by one of
/// [`RUST_ATTRIBUTE_ENDS`]: the standard `#[test]`, the async runtimes' `#[tokio::test]` and `#[async_std::test]`
/// (also with arguments, `#[tokio::test(flavor = "multi_thread")]`), and the parameterized `#[rstest]` and
/// `#[test_case(…)]`. A runtime's `#[tokio::main]` or a longer attribute name (`#[rstest_reuse::template]`) is none.
const RUST_TEST_ATTRIBUTES: &[&str] = &[
    "#[test",
    "#[tokio::test",
    "#[async_std::test",
    "#[rstest",
    "#[test_case",
];

/// The Rust attribute of a test module (REQ-T16 a): `#[cfg(test)] mod …`.
const RUST_TEST_CFG_ATTRIBUTE: &str = "#[cfg(test)]";

/// The conventional name of a Rust test module (REQ-T16 a): `mod tests`.
const RUST_TEST_MODULE_NAME: &str = "tests";

/// Cargo's integration-test directory (REQ-T01): every file under it is a test, and a code file's candidate is
/// `tests/{name}.rs` (REQ-T15).
const RUST_TEST_DIR: &str = "tests";

/// Rust test directory names (`tests/**`).
const RUST_TEST_DIRS: &[&str] = &[RUST_TEST_DIR];

/// The stem of a Rust module file named after its folder (`pay/mod.rs` is module `pay`): the Rust reference's
/// module-file layout.
const RUST_MODULE_FILE_STEM: &str = "mod";

/// The extension of a Rust source file: what a Rust candidate test is named with, and what makes a
/// `mod.rs` a module file.
const RUST_EXTENSION: &str = "rs";

/// Cargo's source directory: the package root is its parent, where the package's [`RUST_TEST_DIR`] lives.
const RUST_SOURCE_DIR: &str = "src";

/// The conventional Python test directory (REQ-T01): pytest's and unittest's `tests/**`.
const PYTHON_TEST_DIR: &str = "tests";

/// Python test directory names (`tests/**`).
const PYTHON_TEST_DIRS: &[&str] = &[PYTHON_TEST_DIR];

/// The directories where a Python code file's tests are looked for (REQ-T15): `tests/` and its common `unit/`
/// subdirectory.
const PYTHON_CANDIDATE_TEST_DIRS: &[&str] = &[PYTHON_TEST_DIR, "tests/unit"];

/// The start of a pytest / unittest test function or method name (REQ-T16 a): the contract names `def test_*`;
/// `test` alone and `test` followed by an uppercase letter or a digit (`testPay`, `test1`) count too, because
/// pytest's default `python_functions = "test"` and unittest's `testMethodPrefix` are prefixes. A lowercase
/// continuation (`testing_helper`) is read as a helper ([`is_python_test_name`]).
const PYTHON_TEST_NAME_PREFIX: &str = "test";

/// The prefix of a pytest test class name (REQ-T16 a): `class Test*`.
const PYTHON_TEST_CLASS_PREFIX: &str = "Test";

/// The keyword of a Python function or method definition, with its space: a class is a test container only when
/// a direct member `def` carries a test name ([`python_has_direct_test_method`]).
const PYTHON_DEF_KEYWORD: &str = "def ";

/// Python files under a test directory that hold no tests (REQ-T01b): pytest's `conftest.py` and a package's
/// `__init__.py`.
const PYTHON_INFRASTRUCTURE_FILES: &[&str] = &["conftest.py", "__init__.py"];

/// The Python keyword that declares a class, read in [`python_skipped_scopes`].
const PYTHON_CLASS_KEYWORD: &str = "class";

/// The keyword that opens a Python `import a, b` statement, followed by any whitespace.
const PYTHON_IMPORT_KEYWORD: &str = "import";

/// The keyword that opens a Python `from a import b` statement, followed by any whitespace.
const PYTHON_FROM_KEYWORD: &str = "from";

/// The separator of the statements of one Python line.
const PYTHON_STATEMENT_SEPARATOR: char = ';';

/// The prefix of a Go test function name (REQ-T16 a): `func TestXxx`, where the next character is not lowercase.
const GO_TEST_FUNCTION_PREFIX: &str = "Test";

/// The type of a Go test function's parameter (`t *testing.T`), whose name is the receiver of the assertion and skip
/// marks.
const GO_TEST_RECEIVER_TYPE: &str = "testing.T";

/// The receiver name assumed when a text declares no `*testing.T` parameter: the conventional `t`.
const GO_DEFAULT_TEST_RECEIVER: &str = "t";

/// Java test directory name (`test/**`, which covers Maven's `src/test/**`). A Java file outside it is a test by
/// its name: `*Test.java`, `*_Test.java`, or `Test*.java` only when an uppercase letter follows the prefix (a class
/// name: `TestLuhn.java` is a test, `Testimony.java` is not; REQ-T01, declared narrowing of the `Test*` glob).
const JAVA_TEST_DIRS: &[&str] = &["test"];

/// Java source roots and the test root each maps to (REQ-T15), tried in order: Maven's and Gradle's
/// `src/main/**` → `src/test/**`, then a plain `src/**` → `test/**`.
const JAVA_SOURCE_TO_TEST_ROOTS: &[(&str, &str)] = &[("src/main", "src/test"), ("src", "test")];

/// The keyword that opens a Java `import a.b.C;` statement, followed by any blank (a space or a tab).
const JAVA_IMPORT_KEYWORD: &str = "import";

/// The keyword after [`JAVA_IMPORT_KEYWORD`] of a Java `import static a.b.C.m;` statement, followed by any blank.
const JAVA_STATIC_KEYWORD: &str = "static";

/// The suffix of a Java wildcard import (`import a.b.*;`), dropped so the package is the module.
const JAVA_WILDCARD_SUFFIX: &str = ".*";

/// Jest's test directory (REQ-T01): every file under `__tests__/` is a test, and a code file's candidate is
/// `__tests__/{name}.{ext}` beside it (REQ-T15).
const JS_TEST_DIR: &str = "__tests__";

/// JavaScript / TypeScript test directory names (`__tests__/**`).
const JS_TEST_DIRS: &[&str] = &[JS_TEST_DIR];

/// C / C++ test directory names (REQ-T01): CMake projects' `test/` and `tests/`. Also the directories where a code
/// file's tests are looked for (REQ-T15).
const CPP_TEST_DIRS: &[&str] = &["test", "tests"];

/// The C preprocessor directive read for imports (REQ-T02c): `#include "…"`.
const C_INCLUDE_DIRECTIVE: &str = "include";

/// Directory components after a test directory that make a path test infrastructure (REQ-T01b).
const INFRASTRUCTURE_COMPONENTS: &[&str] = &["support", "fixtures"];

/// Rust path segments that name the standard library or special pseudo-modules and must be ignored.
const RUST_SKIP_SEGMENTS: &[&str] = &[
    "std",
    "core",
    "alloc",
    "proc_macro",
    "test",
    "super",
    RUST_SELF_SEGMENT,
];

/// The Rust keyword of an import (`use a::b;`).
const RUST_USE_KEYWORD: &str = "use";

/// The Rust keyword of a module declaration (`mod a;`).
const RUST_MOD_KEYWORD: &str = "mod";

/// The leading `crate` segment of a Rust path, already `/`-separated, dropped so the module is relative to the
/// crate root.
const RUST_CRATE_PREFIX: &str = "crate/";

/// The prefix that marks a Rust module as relative to the importing file's own folder: a `mod name;` declaration
/// and a `use crate::…` path. Imports are paired only for a test file, where `crate` is the test crate itself (an
/// integration test under `tests/` is its own crate), so both name modules beside that file (`tests/name.rs` or
/// `tests/name/mod.rs`), never a same-named module elsewhere in the repository. Same form as a JS/TS or Python
/// relative import.
const RUST_RELATIVE_PREFIX: &str = "./";

/// The `self` segment of a Rust `use` group (`use a::{self, b}`): it imports the group's own path.
const RUST_SELF_SEGMENT: &str = "self";

/// The glob segment of a Rust `use` path (`use a::*`): it imports the path before it.
const RUST_GLOB_SEGMENT: &str = "*";

/// The JUnit annotations of a test method (REQ-T16 a), matched whole: JUnit 4 and 5 `@Test`, and JUnit 5's
/// `@ParameterizedTest`, `@RepeatedTest`, `@TestFactory` and `@TestTemplate` (`@Tested`, `@TestInstance` are
/// not).
const JAVA_TEST_ANNOTATIONS: &[&str] = &[
    "@Test",
    "@ParameterizedTest",
    "@RepeatedTest",
    "@TestFactory",
    "@TestTemplate",
];

/// The packages of the Java platform (`java.`, `javax.`, `jdk.`, `sun.`), never a repository module (REQ-T02c).
const JAVA_STDLIB_PREFIXES: &[&str] = &["java.", "javax.", "jdk.", "sun."];

/// JavaScript / TypeScript import extensions to strip from relative specifiers (the module file extensions Node.js
/// and TypeScript resolve).
const JS_IMPORT_EXTENSIONS: &[&str] = &["js", "mjs", "cjs", "ts", "mts", "cts", "jsx", "tsx"];

/// The JavaScript / TypeScript keywords that bring a module in: `import … from "…"`, `import "…"`, `import("…")`
/// and `require("…")`.
const JS_FROM_KEYWORD: &str = "from";

/// See [`JS_FROM_KEYWORD`].
const JS_IMPORT_KEYWORD: &str = "import";

/// See [`JS_FROM_KEYWORD`].
const JS_REQUIRE_KEYWORD: &str = "require";

/// The prefix of a module path relative to the importing file's directory (`./a`), in JavaScript / TypeScript
/// specifiers and in the paths built for Python's single-dot relative imports.
const CURRENT_DIR_PREFIX: &str = "./";

/// The prefix of a module path relative to the parent directory (`../a`), in JavaScript / TypeScript specifiers and
/// in the paths built for Python's relative imports of two or more dots.
const PARENT_DIR_PREFIX: &str = "../";

/// A test mark of a file name, written before or after the name of the module it marks (REQ-T01, T02).
#[derive(Debug, Clone, Copy)]
enum NameMark {
    /// A mark written before the module name: `test_` in `test_foo.py`.
    Prefix(&'static str),
    /// A mark written after the module name: `_test` in `foo_test.go`.
    Suffix(&'static str),
}

impl NameMark {
    /// The module name `stem` carries under this mark.
    ///
    /// # Arguments
    ///
    /// * `stem` - A file name without its extension.
    ///
    /// # Returns
    ///
    /// `stem` with the mark stripped (possibly empty when `stem` is the mark alone), or `None` when `stem` does
    /// not carry the mark at its end. O(m) in the mark.
    fn strip(self, stem: &str) -> Option<&str> {
        match self {
            Self::Prefix(mark) => stem.strip_prefix(mark),
            Self::Suffix(mark) => stem.strip_suffix(mark),
        }
    }

    /// Whether this mark goes after the module name.
    fn is_suffix(self) -> bool {
        matches!(self, Self::Suffix(_))
    }

    /// The file name of `module` with this mark and the extension `ext`: `test_foo.py`, `foo_test.go`. O(n).
    fn file_name(self, module: &str, ext: &str) -> String {
        match self {
            Self::Prefix(mark) => format!("{mark}{module}.{ext}"),
            Self::Suffix(mark) => format!("{module}{mark}.{ext}"),
        }
    }
}

/// The `test_` file-name prefix (REQ-T01): Python's `test_*.py` and C / C++'s `test_*`.
const TEST_PREFIX: NameMark = NameMark::Prefix("test_");

/// The `_test` file-name suffix (REQ-T01): Python's `*_test.py`, Go's `*_test.go` and C / C++'s `*_test`.
const TEST_SUFFIX: NameMark = NameMark::Suffix("_test");

/// The `utest_` file-name prefix of C / C++ unit tests (REQ-T01, surveyed in real projects).
const UTEST_PREFIX: NameMark = NameMark::Prefix("utest_");

/// The `Test` class-name suffix of Java (REQ-T01): `FooTest.java`.
const JAVA_TEST_SUFFIX: NameMark = NameMark::Suffix("Test");

/// The `_Test` class-name suffix of Java (REQ-T01): `Foo_Test.java`.
const JAVA_UNDERSCORE_TEST_SUFFIX: NameMark = NameMark::Suffix("_Test");

/// The `Test` class-name prefix of Java (REQ-T01): `TestFoo.java`, a test only when an uppercase letter follows.
const JAVA_TEST_PREFIX: NameMark = NameMark::Prefix("Test");

/// Python's file-name marks, in the order a test name is stripped (REQ-T02).
const PYTHON_NAME_MARKS: &[NameMark] = &[TEST_PREFIX, TEST_SUFFIX];

/// Go's file-name mark (REQ-T02).
const GO_NAME_MARKS: &[NameMark] = &[TEST_SUFFIX];

/// Java's class-name marks, in the order a test name is stripped (REQ-T02). The [`JAVA_TEST_PREFIX`] mark counts
/// only when an uppercase letter follows it, when classifying and when stripping alike: a file that is a test by
/// its directory alone (`src/test/Testimony.java`) keeps its whole name as its base name.
const JAVA_NAME_MARKS: &[NameMark] = &[
    JAVA_UNDERSCORE_TEST_SUFFIX,
    JAVA_TEST_SUFFIX,
    JAVA_TEST_PREFIX,
];

/// C / C++'s file-name marks, in the order a test name is stripped (REQ-T02): `utest_` before `test_`, which it
/// contains.
const CPP_NAME_MARKS: &[NameMark] = &[UTEST_PREFIX, TEST_PREFIX, TEST_SUFFIX];

/// The JavaScript / TypeScript test marks of a file name (REQ-T01, T02), right before its extension:
/// `foo.test.ts`, `foo.spec.js`.
const JS_NAME_MARKS: &[&str] = &[".test", ".spec"];

/// A language with a test convention. `c` and `cpp` share one convention, as do `javascript` and `typescript`; the
/// variant also selects the lexical rules of the view.
///
/// Every method is a pure function of its arguments and the language's `const` tables. A method that reads a text
/// reads it through the code-only view of the language's lexer ([`code_only_view`]), so a mark inside a comment or
/// a string never counts.
///
/// # Examples
///
/// ```text
/// let py = TestLanguage::from_language_id("python").unwrap();
/// py.test_path_role("tests/test_pay.py")      // TestPathRole::Test
/// py.test_base_name("tests/test_pay.py")      // Some("pay")
/// py.candidate_test_paths("pay.py")           // ["tests/test_pay.py", "tests/pay_test.py", …]
/// py.has_assertion("assert pay(1) == 2")      // true
/// py.has_assertion("# assert pay(1) == 2")    // false: a comment
/// ```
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
    /// The language of an extractor's `language_id`.
    ///
    /// # Arguments
    ///
    /// * `id` - `"rust"`, `"python"`, `"go"`, `"java"`, `"javascript"`, `"typescript"`, `"c"` or `"cpp"`.
    ///
    /// # Returns
    ///
    /// The language, or `None` for any other id (a language with no test convention). O(1).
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

    /// Classifies `path` as production code, test code or test infrastructure (REQ-T01, T01b).
    ///
    /// Infrastructure wins over a test directory: `tests/support/helpers.py` and `tests/conftest.py` are
    /// infrastructure. A path is a test by a test-directory component anywhere in it or by its file-name mark.
    ///
    /// # Arguments
    ///
    /// * `path` - A repository path, `/`-separated and case-sensitive; a `\` is no separator.
    ///
    /// # Returns
    ///
    /// The path's role. O(L) in the length of `path`.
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

    /// The module name a test file is conventionally named after (REQ-T02): its stem (its first-dot stem; in
    /// JavaScript / TypeScript, its name without the last extension) with the language's first matching name mark
    /// stripped.
    ///
    /// # Arguments
    ///
    /// * `test_path` - A repository path.
    ///
    /// # Returns
    ///
    /// The module name, or `None` when `test_path` is not a [`TestPathRole::Test`] path or the name is empty once
    /// the mark is stripped. O(L) in the length of `test_path`.
    ///
    /// # Examples
    ///
    /// ```text
    /// TestLanguage::Go.test_base_name("pay/pay_test.go")                     // Some("pay")
    /// TestLanguage::TypeScript.test_base_name("src/pay.service.spec.ts")     // Some("pay.service")
    /// TestLanguage::Rust.test_base_name("src/pay.rs")                        // None: not a test path
    /// ```
    pub(crate) fn test_base_name(self, test_path: &str) -> Option<String> {
        if self.test_path_role(test_path) != TestPathRole::Test {
            return None;
        }
        let parts = split_path(test_path)?;
        let base = match self {
            TestLanguage::JavaScript | TestLanguage::TypeScript => {
                let name = js_module_name(parts.file);
                JS_NAME_MARKS
                    .iter()
                    .find_map(|mark| name.strip_suffix(mark))
                    .unwrap_or(name)
            }
            _ => self.strip_name_mark(parts.stem).unwrap_or(parts.stem),
        };
        if base.is_empty() {
            None
        } else {
            Some(base.to_string())
        }
    }

    /// The conventional test paths of `code_path` (REQ-T02, T15), where an unchanged test of it is looked for.
    ///
    /// Only plain repository paths have candidates: no absolute paths, no `\`, no `.`/`..` components and no empty
    /// components; a path with no extension has none either. Each candidate maps back to the code file's module
    /// through [`Self::test_base_name`].
    ///
    /// - Rust: `{p}tests/{s}.rs`, `{p}` being the path before the code file's nearest `src/` ancestor (the
    ///   package root, Cargo's layout; empty without one) and `{s}` the folder name for a `mod.rs` (none for a
    ///   `mod.rs` without a folder).
    /// - Python: `test_{s}`, `{s}_test` and `{s}` under `tests/` and `tests/unit/`, then the siblings `test_{s}`
    ///   and `{s}_test`.
    /// - Go: the sibling `{s}_test.go`.
    /// - Java: under the mapped test root ([`JAVA_SOURCE_TO_TEST_ROOTS`]) `{s}Test`, `{s}_Test`, `Test{s}` (only
    ///   when `{s}` starts with an uppercase letter) and `{s}`, then the same marked names as siblings.
    /// - JavaScript / TypeScript: the siblings `{s}.test.{e}`, `{s}.spec.{e}` and `__tests__/{s}.{e}`, `{s}` being
    ///   the file name without its last extension.
    /// - C / C++: `test_{s}`, `utest_{s}`, `{s}_test` and `{s}` under `test/` and `tests/`, then the siblings
    ///   `{s}_test`, `test_{s}` and `utest_{s}`.
    ///
    /// # Arguments
    ///
    /// * `code_path` - The repository path of a code file.
    ///
    /// # Returns
    ///
    /// The candidates in that order, without duplicates. O(1) in their number (the tables are fixed), O(L) each.
    pub(crate) fn candidate_test_paths(self, code_path: &str) -> Vec<String> {
        if !is_plain_repository_path(code_path) {
            return Vec::new();
        }
        let Some(parts) = split_path(code_path) else {
            return Vec::new();
        };
        let Some(ext) = parts.ext else {
            return Vec::new();
        };
        let stem = parts.stem;
        let plain = format!("{stem}.{ext}");
        let mut cands = UniqueStrings::new();
        match self {
            TestLanguage::Rust => {
                if let Some(name) = rust_module_name(&parts) {
                    push_cand(
                        &mut cands,
                        &rust_test_dir(parts.dir),
                        &format!("{name}.{RUST_EXTENSION}"),
                    );
                }
            }
            TestLanguage::Python => {
                for dir in PYTHON_CANDIDATE_TEST_DIRS {
                    for mark in PYTHON_NAME_MARKS {
                        push_cand(&mut cands, dir, &mark.file_name(stem, ext));
                    }
                    push_cand(&mut cands, dir, &plain);
                }
                for mark in PYTHON_NAME_MARKS {
                    push_cand(&mut cands, parts.dir, &mark.file_name(stem, ext));
                }
            }
            TestLanguage::Go => {
                push_cand(&mut cands, parts.dir, &TEST_SUFFIX.file_name(stem, ext));
            }
            TestLanguage::Java => {
                let marked: Vec<String> = [
                    JAVA_TEST_SUFFIX,
                    JAVA_UNDERSCORE_TEST_SUFFIX,
                    JAVA_TEST_PREFIX,
                ]
                .into_iter()
                .filter(|mark| mark.is_suffix() || starts_with_uppercase(stem))
                .map(|mark| mark.file_name(stem, ext))
                .collect();
                if let Some(test_dir) = java_test_dir(parts.dir) {
                    for name in marked.iter().chain(std::iter::once(&plain)) {
                        push_cand(&mut cands, &test_dir, name);
                    }
                }
                for name in &marked {
                    push_cand(&mut cands, parts.dir, name);
                }
            }
            TestLanguage::JavaScript | TestLanguage::TypeScript => {
                let name = js_module_name(parts.file);
                for mark in JS_NAME_MARKS {
                    push_cand(&mut cands, parts.dir, &format!("{name}{mark}.{ext}"));
                }
                push_cand(
                    &mut cands,
                    parts.dir,
                    &format!("{JS_TEST_DIR}/{name}.{ext}"),
                );
            }
            TestLanguage::C | TestLanguage::Cpp => {
                for dir in CPP_TEST_DIRS {
                    for mark in [TEST_PREFIX, UTEST_PREFIX, TEST_SUFFIX] {
                        push_cand(&mut cands, dir, &mark.file_name(stem, ext));
                    }
                    push_cand(&mut cands, dir, &plain);
                }
                for mark in [TEST_SUFFIX, TEST_PREFIX, UTEST_PREFIX] {
                    push_cand(&mut cands, parts.dir, &mark.file_name(stem, ext));
                }
            }
        }
        cands.into_vec()
    }

    /// Whether `unit` is a test unit by this language's convention (REQ-T16 a); see
    /// `LanguageExtractor::is_test_unit` for the rules.
    ///
    /// # Arguments
    ///
    /// * `unit` - A unit an extractor of this language returned.
    ///
    /// # Returns
    ///
    /// `true` for a test function, method or block, or an unsplit test container. O(n) in the unit's text.
    pub(crate) fn is_test_unit(self, unit: &SemanticUnit) -> bool {
        let view = code_only_view(self.lexical_rules(), &unit.content);
        match self {
            TestLanguage::Rust => rust_is_test_unit(&view, unit),
            // pytest collects only from test files: in a production file a `test_*` is code.
            TestLanguage::Python => {
                self.is_collected_path(&unit.file) && python_is_test_unit(&view, unit)
            }
            // `go test` collects only from `_test.go` files, as pytest does from test files.
            TestLanguage::Go => {
                self.test_path_role(&unit.file) == TestPathRole::Test
                    && go_is_test_unit(&view, unit)
            }
            TestLanguage::Java => java_is_test_unit(&view, unit),
            // Jest, Mocha and Vitest collect only from test files; an in-source Vitest test sits inside an
            // `if (import.meta.vitest)` block, never a top-level unit.
            TestLanguage::JavaScript | TestLanguage::TypeScript => {
                self.is_collected_path(&unit.file) && js_is_test_unit(&view)
            }
            TestLanguage::C | TestLanguage::Cpp => cpp_is_test_unit(&view),
        }
    }

    /// Whether `text` holds an assertion mark of this language in code, not in a comment or a string
    /// (REQ-T16 b); see `LanguageExtractor::has_assertion` for the matching rule.
    ///
    /// # Arguments
    ///
    /// * `text` - A test's text.
    ///
    /// # Returns
    ///
    /// `true` when a mark matches. O(n·k) for a text of n bytes and the k marks of the table (a fixed handful).
    pub(crate) fn has_assertion(self, text: &str) -> bool {
        let view = code_only_view(self.lexical_rules(), text);
        match self {
            TestLanguage::Rust => rust_has_assertion(&view),
            TestLanguage::Python => python_has_assertion(&view),
            TestLanguage::Go => go_has_assertion(&view),
            TestLanguage::Java => java_has_assertion(&view),
            TestLanguage::JavaScript | TestLanguage::TypeScript => {
                has_any_mark(&view, JS_ASSERTION_MARKS, false)
            }
            TestLanguage::C | TestLanguage::Cpp => {
                CPP_ASSERTION_MARKS
                    .iter()
                    .any(|mark| cpp_mark_matches(&view, mark))
                    || mark_then(&view, C_ASSERT_MARK, &C_ASSERT_CALL_OPEN)
            }
        }
    }

    /// The repository modules imported by `text` (REQ-T02b, T02c).
    ///
    /// Standard-library imports are dropped (Python by [`PYTHON_STDLIB_MODULES`], Java by
    /// [`JAVA_STDLIB_PREFIXES`], Rust by [`RUST_SKIP_SEGMENTS`]); JavaScript / TypeScript keeps only relative
    /// specifiers, C / C++ only quoted includes. Relative imports keep their relativity (`./`, `../`). Go has no
    /// import reading.
    ///
    /// # Arguments
    ///
    /// * `text` - The text of a test file.
    ///
    /// # Returns
    ///
    /// The module paths, `/`-separated, in text order, without duplicates; no path is kept once
    /// the file's budget ([`import_budget`]) of path bytes was built, duplicates included (the first read are kept;
    /// some readers still scan the rest of the text, linearly). Linear in the text for Python, Java and
    /// C / C++, duplicates dropped through a hash set ([`UniqueStrings`], O(L) expected per module of L bytes);
    /// see [`rust_imports`] and [`js_imports`] for theirs.
    ///
    /// # Examples
    ///
    /// ```text
    /// TestLanguage::Python.imported_modules("import os\nfrom pkg.audit import run\n")  // ["pkg/audit", "pkg/audit/run"]
    /// TestLanguage::Cpp.imported_modules("#include <vector>\n#include \"my_lib.h\"\n") // ["my_lib"]
    /// ```
    pub(crate) fn imported_modules(self, text: &str) -> Vec<String> {
        let view = code_only_view(self.lexical_rules(), text);
        match self {
            TestLanguage::Rust => rust_imports(&view),
            TestLanguage::Python => python_imports(&view),
            TestLanguage::Java => java_imports(&view),
            TestLanguage::JavaScript | TestLanguage::TypeScript => js_imports(&view, text),
            TestLanguage::C | TestLanguage::Cpp => c_imports(&view, text),
            TestLanguage::Go => Vec::new(),
        }
    }

    /// Whether a test unit is marked as skipped or disabled (REQ-T16d); see
    /// `LanguageExtractor::is_skipped_test` for the marks and the rules.
    ///
    /// # Arguments
    ///
    /// * `text` - The test unit's text preceded by its attribute or decorator lines.
    ///
    /// # Returns
    ///
    /// `true` when a skip mark matches. O(n·k) for a text of n bytes and the k marks of the table.
    pub(crate) fn is_skipped_test(self, text: &str) -> bool {
        let view = code_only_view(self.lexical_rules(), text);
        match self {
            TestLanguage::Rust => rust_is_skipped(&view),
            TestLanguage::Python => python_is_skipped(&view),
            TestLanguage::Go => go_is_skipped(&view),
            TestLanguage::Java => java_is_skipped(&view),
            TestLanguage::JavaScript | TestLanguage::TypeScript => js_is_skipped(&view),
            TestLanguage::C | TestLanguage::Cpp => cpp_is_skipped(&view, text),
        }
    }

    /// The line ranges of a file whose tests an enclosing scope's skip mark covers (REQ-T16d): Java's disabled
    /// classes ([`java_skipped_scopes`]) and Python's skipped classes or module ([`python_skipped_scopes`]).
    ///
    /// # Arguments
    ///
    /// * `file_text` - The whole text of a test file.
    ///
    /// # Returns
    ///
    /// Inclusive, 1-based line ranges; empty for every other language. O(F·k) for a file of F bytes and the k skip
    /// marks of the language's table (a fixed handful): each line is read a bounded number of times.
    pub(crate) fn skipped_scopes(self, file_text: &str) -> Vec<(u32, u32)> {
        let view = code_only_view(self.lexical_rules(), file_text);
        match self {
            TestLanguage::Java => java_skipped_scopes(&view),
            TestLanguage::Python => python_skipped_scopes(&view),
            _ => Vec::new(),
        }
    }

    /// The code-only view of `text` under this language's lexical rules: the one view the test
    /// conventions read marks and assertions on, and the one `test_assoc` reads calls on
    /// (`ExtractorKind::code_only_view` delegates here), so the two can never read different
    /// views. O(bytes of `text`).
    pub(crate) fn code_only_view(self, text: &str) -> String {
        code_only_view(self.lexical_rules(), text)
    }

    /// The lexical rules of this language's code-only view. O(1).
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

    /// The file-name marks of this language, in stripping order; empty for Rust (no name mark) and for
    /// JavaScript / TypeScript (their marks sit before the extension, [`JS_NAME_MARKS`]). O(1).
    fn name_marks(self) -> &'static [NameMark] {
        match self {
            TestLanguage::Python => PYTHON_NAME_MARKS,
            TestLanguage::Go => GO_NAME_MARKS,
            TestLanguage::Java => JAVA_NAME_MARKS,
            TestLanguage::C | TestLanguage::Cpp => CPP_NAME_MARKS,
            TestLanguage::Rust | TestLanguage::JavaScript | TestLanguage::TypeScript => &[],
        }
    }

    /// The index of the first test-directory component of `components`, if any; Go has no test directory. O(c)
    /// for c components.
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

    /// Whether a path lies under a test directory and is infrastructure there (REQ-T01b): under a
    /// [`INFRASTRUCTURE_COMPONENTS`] directory, or, in Python, one of [`PYTHON_INFRASTRUCTURE_FILES`]. O(c).
    fn is_infrastructure(self, components: &[&str], file: &str) -> bool {
        let Some(idx) = self.test_dir_index(components) else {
            return false;
        };
        let after = components.get(idx.saturating_add(1)..).unwrap_or(&[]);
        let has_support = after.iter().any(|c| INFRASTRUCTURE_COMPONENTS.contains(c));
        match self {
            TestLanguage::Python => PYTHON_INFRASTRUCTURE_FILES.contains(&file) || has_support,
            _ => has_support,
        }
    }

    /// Whether a test runner collects tests from `path`: a [`TestPathRole::Test`] file, or an infrastructure file
    /// whose name carries the language's test-name mark (`tests/support/test_flow.py`, `__tests__/fixtures/a.test.js`:
    /// pytest and Jest collect by name wherever the file sits). `helpers.py`, `conftest.py` and `__init__.py` carry
    /// no mark and are not collected. The file still never pairs by path (REQ-T01b); reading its test units only
    /// keeps a unit it calls from being declared untested (REQ-T14c). O(L) in the path.
    fn is_collected_path(self, path: &str) -> bool {
        match self.test_path_role(path) {
            TestPathRole::Test => true,
            TestPathRole::Infrastructure => {
                self.has_name_mark(path.rsplit('/').next().unwrap_or(path))
            }
            TestPathRole::Code => false,
        }
    }

    /// Whether a path is a test by a test-directory component or by its file name's mark. O(L).
    fn is_test_path_by_dir_or_name(self, components: &[&str], file: &str) -> bool {
        if self.test_dir_index(components).is_some() {
            return true;
        }
        self.has_name_mark(file)
    }

    /// Whether the file name carries this language's test-name mark (REQ-T01). O(n) in the name.
    fn has_name_mark(self, file: &str) -> bool {
        let Some(parts) = split_path(file) else {
            return false;
        };
        match self {
            TestLanguage::JavaScript | TestLanguage::TypeScript => holds_js_name_mark(file),
            _ => self.strip_name_mark(parts.stem).is_some(),
        }
    }

    /// The module name `stem` carries under the first of this language's [`Self::name_marks`] it holds. A Java
    /// `Test` prefix counts only when an uppercase letter follows it (`TestLuhn` gives `Luhn`, `Testimony` holds no
    /// mark), so classification and stripping follow one rule.
    ///
    /// # Returns
    ///
    /// The stripped name, or `None` when `stem` carries no mark. O(m·k) for k marks of length m.
    fn strip_name_mark(self, stem: &str) -> Option<&str> {
        self.name_marks().iter().find_map(|mark| {
            mark.strip(stem).filter(|rest| {
                self != TestLanguage::Java || mark.is_suffix() || starts_with_uppercase(rest)
            })
        })
    }
}

/// Whether a JavaScript / TypeScript file name carries a [`JS_NAME_MARKS`] mark right before its last extension:
/// `foo.test.ts`, `foo.spec.js`, `pay.service.spec.ts`, but not `webpack.test.config.js` (Jest matches
/// `*.(test|spec).[jt]s`). O(n) in the name.
fn holds_js_name_mark(file: &str) -> bool {
    let name = js_module_name(file);
    JS_NAME_MARKS.iter().any(|mark| name.ends_with(mark))
}

/// A JavaScript / TypeScript file name without its last extension: `pay.service.ts` gives `pay.service`, and
/// `pay.service.spec.ts` gives `pay.service.spec` (its mark is stripped by the caller, [`JS_NAME_MARKS`]). O(n).
fn js_module_name(file: &str) -> &str {
    file.rsplit_once('.').map_or(file, |(name, _)| name)
}

/// The test directory of a Java source directory under [`JAVA_SOURCE_TO_TEST_ROOTS`]: `src/main/a` gives
/// `src/test/a`, `src/a` gives `test/a`.
///
/// # Arguments
///
/// * `dir` - The directory of a code file.
///
/// # Returns
///
/// The mapped directory, or `None` when `dir` lies under no source root. O(n).
fn java_test_dir(dir: &str) -> Option<String> {
    JAVA_SOURCE_TO_TEST_ROOTS.iter().find_map(|(source, test)| {
        dir.strip_prefix(source)
            .filter(|rest| rest.is_empty() || rest.starts_with('/'))
            .map(|rest| format!("{test}{rest}"))
    })
}

/// Whether `s` starts with an ASCII uppercase letter, as a Java class name does. O(1).
fn starts_with_uppercase(s: &str) -> bool {
    s.chars().next().is_some_and(|c| c.is_ascii_uppercase())
}

/// Splits a plain path into its directory, file name, stem and extension.
///
/// # Arguments
///
/// * `path` - A `/`-separated path.
///
/// # Returns
///
/// The parts: the directory is empty for a bare file name, the stem ends at the file name's first `.` and the
/// extension starts after its last one (`None` without a `.`). `None` is never returned for a valid UTF-8 path;
/// the `Option` only spares an index. O(n).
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

/// Components of a path returned by [`split_path`], borrowed from it.
struct PathParts<'a> {
    /// The directory, without a trailing `/`; empty for a bare file name.
    dir: &'a str,
    /// The file name.
    file: &'a str,
    /// The file name up to its first `.`.
    stem: &'a str,
    /// The file name after its last `.`, if it has one.
    ext: Option<&'a str>,
}

/// Whether `path` is a relative, `/`-separated repository path with no empty, `.` or `..` components and no `\`
/// (REQ-T15): the only kind of path that gets candidates. O(n).
fn is_plain_repository_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') {
        return false;
    }
    path.split('/')
        .all(|comp| !(comp.is_empty() || comp == "." || comp == ".."))
}

/// The module name a Rust code file's candidate test is named after: its stem, or for a `mod.rs`
/// ([`RUST_MODULE_FILE_STEM`]) the name of its folder; `None` for a `mod.rs` with no folder or
/// whose folder is the package's [`RUST_SOURCE_DIR`] (it names no module). O(n).
fn rust_module_name<'a>(parts: &PathParts<'a>) -> Option<&'a str> {
    if parts.stem != RUST_MODULE_FILE_STEM {
        return Some(parts.stem);
    }
    let folder = parts.dir.rsplit('/').next().unwrap_or("");
    (!folder.is_empty() && folder != RUST_SOURCE_DIR).then_some(folder)
}

/// The module path of a Rust `…/name/mod.rs`: its folder `…/name`, which names the module
/// ([`rust_module_name`]); `None` for any other file and for a `mod.rs` that names no module
/// (no folder, or the package's [`RUST_SOURCE_DIR`]). What pairing by path keys such a file by, so
/// it agrees with [`LanguageExtractor::candidate_test_paths`](super::LanguageExtractor::candidate_test_paths).
/// O(n).
pub(crate) fn rust_module_folder(path: &str) -> Option<&str> {
    let parts = split_path(path)?;
    if parts.stem != RUST_MODULE_FILE_STEM || parts.ext != Some(RUST_EXTENSION) {
        return None;
    }
    rust_module_name(&parts).map(|_| parts.dir)
}

/// The integration-test directory of the Rust package holding a code file in `dir`: [`RUST_TEST_DIR`] beside the
/// nearest [`RUST_SOURCE_DIR`] ancestor (`crates/a/src/net` gives `crates/a/tests`), or at the repository root when
/// no ancestor is named so. O(n).
fn rust_test_dir(dir: &str) -> String {
    let components: Vec<&str> = dir.split('/').collect();
    let package = components
        .iter()
        .rposition(|&c| c == RUST_SOURCE_DIR)
        .and_then(|i| components.get(..i))
        .unwrap_or(&[]);
    if package.is_empty() {
        RUST_TEST_DIR.to_string()
    } else {
        format!("{}/{RUST_TEST_DIR}", package.join("/"))
    }
}

/// Pushes `dir/file` (or `file` alone when `dir` is empty) into `cands` unless it is already there. O(L) expected
/// for a path of L bytes.
fn push_cand(cands: &mut UniqueStrings, dir: &str, file: &str) {
    let path = if dir.is_empty() {
        file.to_string()
    } else {
        format!("{dir}/{file}")
    };
    cands.push(path);
}

/// Strings in first-seen order without duplicates: the import and candidate lists. A hash set beside the list
/// answers whether a string is already kept in O(L) expected for a string of L bytes, so m pushes cost O(m·L) in
/// total instead of comparing each new string with every one kept (quadratic in m, a denial of service on a test
/// file of many distinct imports). The set uses the standard library's randomly keyed hasher, so crafted names
/// cannot force collisions; the order of the result comes from the list alone and stays deterministic.
struct UniqueStrings {
    /// The strings kept, in first-seen order.
    items: Vec<String>,
    /// The same strings, for the membership test.
    seen: HashSet<String>,
    /// The bytes of every string charged ([`Self::charge`]): kept or a duplicate.
    bytes: usize,
    /// The most bytes the list may charge.
    budget: usize,
    /// Whether a string was refused for the budget: every later one is refused too.
    full: bool,
}

impl UniqueStrings {
    /// An empty list without a byte budget: the candidate lists, a handful of paths per file. O(1).
    fn new() -> Self {
        Self::bounded(usize::MAX)
    }

    /// An empty list that charges at most `budget` bytes of strings, duplicates included: the import lists
    /// ([`import_budget`]). O(1).
    fn bounded(budget: usize) -> Self {
        Self {
            items: Vec::new(),
            seen: HashSet::new(),
            bytes: 0,
            budget,
            full: false,
        }
    }

    /// Charges a string of `len` bytes that a reader is about to build against the budget, and answers whether
    /// it fits. Every string built is charged, a duplicate too: a duplicate keeps no bytes but still costs its
    /// building and hashing, so charging only the kept ones let a long path repeated many times cost quadratic
    /// work. The first answer `false` fills the list: nothing later is kept, so a reader asks before it builds a
    /// string and stops once the list is full. O(1).
    fn charge(&mut self, len: usize) -> bool {
        if !self.full && self.bytes.saturating_add(len) <= self.budget {
            self.bytes = self.bytes.saturating_add(len);
            return true;
        }
        self.full = true;
        false
    }

    /// Whether the list refused a string for its budget. O(1).
    fn is_full(&self) -> bool {
        self.full
    }

    /// Charges `s` ([`Self::charge`]) and pushes it when it fits and is not already kept. O(L) expected for a
    /// string of L bytes.
    fn push(&mut self, s: String) {
        if self.charge(s.len()) {
            self.insert(s);
        }
    }

    /// Pushes `s`, already charged by the caller, unless it is already kept, keeping first-seen order. O(L)
    /// expected for a string of L bytes.
    fn insert(&mut self, s: String) {
        if !self.seen.contains(&s) {
            self.seen.insert(s.clone());
            self.items.push(s);
        }
    }

    /// The strings in first-seen order. O(1).
    fn into_vec(self) -> Vec<String> {
        self.items
    }
}

/// Whether `c` is an identifier character for boundary checks: alphanumeric in Unicode (every language here
/// accepts non-ASCII letters in identifiers, so `caféassert` holds no `assert`), `_` or `$`. O(1).
fn is_ident_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '$'
}

/// Whether `mark` occurs in `view` at an identifier boundary: the character before it is neither an identifier
/// character nor a `.` ([`before_boundary`]). This is the matching rule of assertion and skip marks, except
/// `#[ignore` ([`rust_is_skipped`]), whose `#` no identifier character can precede.
///
/// # Arguments
///
/// * `view` - A code-only view.
/// * `mark` - The mark as written; an empty mark never matches.
/// * `needs_word_after` - Whether the character after the mark must not be an identifier character either (a
///   keyword or a whole annotation: Python `assert`, `@Disabled` but not `@DisabledOnOs`).
///
/// # Returns
///
/// `true` at the first occurrence that satisfies the boundaries. O(n) in the view per mark.
fn mark_matches(view: &str, mark: &str, needs_word_after: bool) -> bool {
    if mark.is_empty() {
        return false;
    }
    view.match_indices(mark).any(|(idx, _)| {
        before_boundary(view, idx)
            && (!needs_word_after || is_word_boundary_after(view, idx.saturating_add(mark.len())))
    })
}

/// Rust assertions (REQ-T16 b): a macro invocation whose name (the identifier right before its `!`, so the last `::`
/// segment of a path) starts with one of [`RUST_ASSERTION_MACRO_PREFIXES`] and whose `!` is followed by one of
/// [`RUST_MACRO_OPENERS`], or [`RUST_SHOULD_PANIC_MARK`] followed by one of [`RUST_ATTRIBUTE_ENDS`] ([`mark_then`]).
/// O(n): each `!` reads back over one identifier.
fn rust_has_assertion(view: &str) -> bool {
    view.match_indices('!').any(|(bang, _)| {
        let opens = view
            .get(bang.saturating_add(1)..)
            // Rust allows whitespace (even a line break) between `!` and the opener, as `mark_then` also reads it.
            .and_then(|rest| rest.trim_start().chars().next())
            .is_some_and(|c| RUST_MACRO_OPENERS.contains(&c));
        let before = view.get(..bang).unwrap_or("");
        let name_start = before
            .char_indices()
            .rev()
            .take_while(|&(_, c)| is_ident_char(c))
            .last()
            .map_or(before.len(), |(i, _)| i);
        let name = before.get(name_start..).unwrap_or("");
        opens
            && RUST_ASSERTION_MACRO_PREFIXES
                .iter()
                .any(|prefix| name.starts_with(prefix))
    }) || mark_then(view, RUST_SHOULD_PANIC_MARK, &RUST_ATTRIBUTE_ENDS)
}

/// Whether `mark` occurs in `view` at the left boundary of [`mark_matches`] with, after optional whitespace, one
/// of `ends` next: a mark written without its closing character (`#[should_panic` then `]` or `(`, C `assert`
/// then `(`). O(n) in the view.
fn mark_then(view: &str, mark: &str, ends: &[char]) -> bool {
    if mark.is_empty() {
        return false;
    }
    view.match_indices(mark).any(|(idx, _)| {
        before_boundary(view, idx)
            && view
                .get(idx.saturating_add(mark.len())..)
                .and_then(|rest| rest.trim_start().chars().next())
                .is_some_and(|c| ends.contains(&c))
    })
}

/// Whether any mark of `marks` matches in `view` ([`mark_matches`]). O(n·k) for k marks.
fn has_any_mark(view: &str, marks: &[&str], needs_word_after: bool) -> bool {
    marks
        .iter()
        .any(|m| mark_matches(view, m, needs_word_after))
}

/// Whether `view` opens at least one brace and closes as many as it opens, as a module that holds its body
/// does. O(n).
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

/// Rust test units (REQ-T16 a): a function or method carrying one of [`RUST_TEST_ATTRIBUTES`], or a module named
/// [`RUST_TEST_MODULE_NAME`] or carrying [`RUST_TEST_CFG_ATTRIBUTE`] that holds its braced body. The attributes are
/// read in the item's own header only ([`rust_header`]): a production module that holds a `#[cfg(test)] mod tests`
/// is not a test. O(n).
fn rust_is_test_unit(view: &str, unit: &SemanticUnit) -> bool {
    let header = rust_header(view);
    match unit.kind {
        UnitKind::Function | UnitKind::Method => RUST_TEST_ATTRIBUTES
            .iter()
            .any(|mark| mark_then(header, mark, &RUST_ATTRIBUTE_ENDS)),
        UnitKind::Module => {
            (unit.name == RUST_TEST_MODULE_NAME
                || mark_matches(header, RUST_TEST_CFG_ATTRIBUTE, false))
                && brace_balanced_with_open(view)
        }
        _ => false,
    }
}

/// Whether `name` is a Python test name ([`PYTHON_TEST_NAME_PREFIX`]): `test` alone, or followed by `_`, an
/// uppercase letter or a digit. O(1).
fn is_python_test_name(name: &str) -> bool {
    name.strip_prefix(PYTHON_TEST_NAME_PREFIX)
        .is_some_and(|rest| {
            rest.chars()
                .next()
                .is_none_or(|c| c == '_' || c.is_uppercase() || c.is_ascii_digit())
        })
}

/// Python test units (REQ-T16 a): a function or method with a test name ([`is_python_test_name`]), or a class
/// starting with [`PYTHON_TEST_CLASS_PREFIX`] that holds a test method among its direct members. Counts only in a
/// test file, as pytest collects; the caller (`TestLanguage::is_test_unit`) checks the file's role. O(n).
fn python_is_test_unit(view: &str, unit: &SemanticUnit) -> bool {
    match unit.kind {
        UnitKind::Function | UnitKind::Method => is_python_test_name(&unit.name),
        UnitKind::Class => {
            unit.name.starts_with(PYTHON_TEST_CLASS_PREFIX) && python_has_direct_test_method(view)
        }
        _ => false,
    }
}

/// Whether the Python class opening `view` has a test method ([`is_python_test_name`]) among its direct members: a
/// `def test_…` (or `async def`, `def testPay`, `def test`) at the indentation of the class body's first line, so one
/// nested in another
/// method's body does not count. A `class Test*` among the direct members is read the same way, to
/// [`MAX_NESTED_TEST_CLASS_DEPTH`] levels, as pytest collects it; a nested class of another name is not read. The
/// header of each class, wrapped or not, is skipped ([`python_class_header_end`]). Reading stops at the first line
/// indented no deeper than the class. One pass with a stack of the open test classes: O(n).
fn python_has_direct_test_method(view: &str) -> bool {
    let lines = lines_with_offsets(view);
    let Some(header) = lines.iter().position(|&(_, l)| is_python_class_line(l)) else {
        return false;
    };
    let class_indent = lines.get(header).map_or(0, |&(_, l)| leading_spaces(l));
    // Each open class: its own indentation and the indentation of its first body line, once seen.
    let mut scopes: Vec<(usize, Option<usize>)> = vec![(class_indent, None)];
    let mut next = python_class_header_end(&lines, header).saturating_add(1);
    while let Some(&(_, line)) = lines.get(next) {
        let at = next;
        next = next.saturating_add(1);
        if line.trim().is_empty() {
            continue;
        }
        let indent = leading_spaces(line);
        while scopes.last().is_some_and(|&(open, _)| indent <= open) {
            scopes.pop();
        }
        let Some((_, member_indent)) = scopes.last_mut() else {
            break;
        };
        if indent != *member_indent.get_or_insert(indent) {
            continue;
        }
        let text = line.trim_start();
        let def = text.strip_prefix(PYTHON_ASYNC_KEYWORD).unwrap_or(text);
        if def.strip_prefix(PYTHON_DEF_KEYWORD).is_some_and(|rest| {
            is_python_test_name(rest.split(|c: char| !is_ident_char(c)).next().unwrap_or(""))
        }) {
            return true;
        }
        if scopes.len() < MAX_NESTED_TEST_CLASS_DEPTH
            && is_python_class_line(line)
            && python_class_name(text).starts_with(PYTHON_TEST_CLASS_PREFIX)
        {
            scopes.push((indent, None));
            next = python_class_header_end(&lines, at).saturating_add(1);
        }
    }
    false
}

/// The most classes open at once in [`python_has_direct_test_method`], the outermost included. A security bound on
/// untrusted text, not a measurement: a test class nests a few levels at most, and this starting point leaves wide
/// headroom; a class nested deeper is not read.
const MAX_NESTED_TEST_CLASS_DEPTH: usize = 8;

/// The name a Python class line declares: the identifier after `class`. Empty when none follows. O(n).
fn python_class_name(trimmed_line: &str) -> &str {
    let after = trimmed_line
        .strip_prefix(PYTHON_CLASS_KEYWORD)
        .unwrap_or(trimmed_line)
        .trim_start();
    let end = after
        .find(|c: char| !is_ident_char(c))
        .unwrap_or(after.len());
    after.get(..end).unwrap_or("")
}

/// The most lines a class header is read over to find where its brackets close. A security bound on untrusted text,
/// not a measurement: a formatter wraps a base list over a few lines, and this starting point leaves wide headroom.
const MAX_CLASS_HEADER_LINES: usize = 64;

/// The index of the last line of the class header that starts at line `header`: the first line, from `header` on,
/// where the parentheses, brackets and braces it opened are all closed (`class T(\n    Base,\n):` ends on `):`), or
/// the line `MAX_CLASS_HEADER_LINES` lines in when they never close. It reads the code-only view, so brackets in
/// comments and strings are blanked and do not count. O(k) for the k lines read, k at most
/// [`MAX_CLASS_HEADER_LINES`].
fn python_class_header_end(lines: &[(usize, &str)], header: usize) -> usize {
    let mut balance = 0isize;
    let mut end = header;
    for (k, &(_, line)) in lines
        .iter()
        .enumerate()
        .skip(header)
        .take(MAX_CLASS_HEADER_LINES)
    {
        for ch in line.chars() {
            match ch {
                '(' | '[' | '{' => balance = balance.saturating_add(1),
                ')' | ']' | '}' => balance = balance.saturating_sub(1),
                _ => {}
            }
        }
        end = k;
        if balance <= 0 {
            break;
        }
    }
    end
}

/// The keyword that may precede `def` in an `async def` method, followed by its space. From the Python grammar.
const PYTHON_ASYNC_KEYWORD: &str = "async ";

/// The keyword that opens a Go function or method declaration.
const GO_FUNC_KEYWORD: &str = "func";

/// Whether the Go declaration in `view` (the unit's code-only view) is a method: its first line that opens with
/// [`GO_FUNC_KEYWORD`] has a `(` right after it, the receiver (`func (s S) TestFoo(`). The extractor reports a
/// method as a function, so the receiver is read from the text. O(n).
fn go_has_receiver(view: &str) -> bool {
    view.lines()
        .filter_map(|line| line.trim_start().strip_prefix(GO_FUNC_KEYWORD))
        .find(|rest| rest.starts_with(|c: char| c.is_whitespace() || c == '('))
        .is_some_and(|rest| rest.trim_start().starts_with('('))
}

/// Go test units (REQ-T16 a): a top-level function (never a method with a receiver) named
/// [`GO_TEST_FUNCTION_PREFIX`], alone or followed by a character that is not lowercase (`TestPay`, `Test_pay`;
/// `Testable` and `Testé` are not, as `go test` reads it: any Unicode lowercase letter). The caller checks that the
/// file is a test file. O(n).
fn go_is_test_unit(view: &str, unit: &SemanticUnit) -> bool {
    if unit.kind != UnitKind::Function || go_has_receiver(view) {
        return false;
    }
    let Some(after) = unit.name.strip_prefix(GO_TEST_FUNCTION_PREFIX) else {
        return false;
    };
    !after.chars().next().is_some_and(char::is_lowercase)
}

/// Java test units (REQ-T16 a): a method with one of [`JAVA_TEST_ANNOTATIONS`] in its header ([`java_header`]), or a class
/// with such an annotation at its first brace level (JUnit allows these annotations only on methods, so this is a
/// method among its direct members; a nested test class does not make its outer class a test). O(n).
fn java_is_test_unit(view: &str, unit: &SemanticUnit) -> bool {
    match unit.kind {
        UnitKind::Function | UnitKind::Method => {
            has_any_mark(java_header(view), JAVA_TEST_ANNOTATIONS, true)
        }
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
                    && JAVA_TEST_ANNOTATIONS.iter().any(|annotation| {
                        view.get(idx..).is_some_and(|s| s.starts_with(annotation))
                            && is_word_boundary_after(view, idx.saturating_add(annotation.len()))
                    })
                {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

/// JavaScript / TypeScript test units (REQ-T16 a): a unit whose text opens with a [`JS_TEST_CALLEES`] call. O(n).
fn js_is_test_unit(view: &str) -> bool {
    js_test_callee(view).is_some_and(|callee| JS_TEST_CALLEES.contains(&&*callee))
}

/// The suffix of a Jest parameterized callee (`it.each`, `it.skip.each`): only such a callee takes a tagged
/// template ([`JS_TAGGED_TEMPLATE_OPENER`]).
const JS_EACH_SUFFIX: &str = ".each";

/// The character that opens a tagged template right after its tag (`` it.each`a | b` ``).
const JS_TAGGED_TEMPLATE_OPENER: char = '`';

/// The callee that opens a JavaScript / TypeScript unit: a call (`it(`, `it.each([…])(`) or a Jest `.each` callee
/// tagging a template table (`` it.each`a | b`(…) ``). O(n).
fn js_test_callee(view: &str) -> Option<std::borrow::Cow<'_, str>> {
    read_callee(view).or_else(|| {
        read_callee_before(view, JS_TAGGED_TEMPLATE_OPENER)
            .filter(|callee| callee.ends_with(JS_EACH_SUFFIX))
    })
}

/// C / C++ test units (REQ-T16 a): a unit whose text opens with a Catch2 ([`CATCH2_TEST_CALLEES`]) or GoogleTest
/// ([`GTEST_TEST_CALLEES`]) macro. O(n).
fn cpp_is_test_unit(view: &str) -> bool {
    read_callee(view).is_some_and(|callee| {
        CATCH2_TEST_CALLEES.contains(&&*callee) || GTEST_TEST_CALLEES.contains(&&*callee)
    })
}

/// Whether the C / C++ assertion `mark` occurs in `view` as a macro of its family: at the left boundary of
/// [`mark_matches`], and followed by [`CPP_FAMILY_SEPARATOR`], by a non-identifier character or by nothing, unless
/// the mark itself ends with the separator (`EXPECT_` is followed by `EQ`). O(n) in the view.
fn cpp_mark_matches(view: &str, mark: &str) -> bool {
    if mark.is_empty() {
        return false;
    }
    let open_family = mark.ends_with(CPP_FAMILY_SEPARATOR);
    view.match_indices(mark).any(|(idx, _)| {
        let after = idx.saturating_add(mark.len());
        before_boundary(view, idx)
            && (open_family
                || is_word_boundary_after(view, after)
                || view
                    .get(after..)
                    .is_some_and(|rest| rest.starts_with(CPP_FAMILY_SEPARATOR)))
    })
}

/// Python assertions (REQ-T16 b): the [`PYTHON_ASSERTION_KEYWORD`] as a whole word, or a
/// [`PYTHON_ASSERTION_MARKS`] mark. O(n).
fn python_has_assertion(view: &str) -> bool {
    mark_matches(view, PYTHON_ASSERTION_KEYWORD, true)
        || has_any_mark(view, PYTHON_ASSERTION_MARKS, false)
}

/// Java assertions (REQ-T16 b): a free [`JAVA_ASSERTION_MARKS`] mark, or one called through a
/// [`JAVA_ASSERTION_CLASSES`] class, which may be package-qualified (`org.junit.Assert.`) but not part of a longer
/// name (`MyAssert.`). O(n·k).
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

/// Go assertions (REQ-T16 b): a [`GO_ASSERTION_RECEIVER_MARKS`] method on any receiver of [`go_receivers`], or a
/// testify mark ([`GO_TESTIFY_ASSERTION_MARKS`]). O(n·k) for the k marks, whatever the number of receivers.
fn go_has_assertion(view: &str) -> bool {
    go_has_receiver_mark(view, GO_ASSERTION_RECEIVER_MARKS)
        || has_any_mark(view, GO_TESTIFY_ASSERTION_MARKS, false)
}

/// Whether `view` calls one of `methods` on a `*testing.T` receiver of [`go_receivers`] (`t.Error`,
/// `tt.Skip(`).
///
/// One pass per method, never one per receiver: every occurrence of `.`+method reads back the identifier right
/// before its `.` ([`go_receiver_before`]) and looks it up in the receiver set. A hostile test declaring thousands
/// of `*testing.T` names therefore costs no more than one that declares a single one.
///
/// # Complexity
///
/// O(n·k) for the k methods: the identifiers read back before two occurrences of the same method never overlap
/// (each occurrence starts with a `.`, which ends the read of the next one), and a set lookup is O(1) on average.
fn go_has_receiver_mark(view: &str, methods: &[&str]) -> bool {
    let receivers = go_receivers(view);
    methods.iter().any(|method| {
        let call = format!(".{method}");
        view.match_indices(call.as_str()).any(|(dot, _)| {
            go_receiver_before(view, dot).is_some_and(|name| receivers.contains(name))
        })
    })
}

/// The Go identifier that ends at byte `dot` of `view` (Unicode letters and digits and `_`, read back as in
/// [`go_receivers`]), when the character before it is not an identifier character ([`is_ident_char`]). A `.` is
/// accepted there, unlike [`before_boundary`]: a `*testing.T` held in a field is called as `h.t.Error(`, and the
/// receiver is still the whole name `t` (`st.Error(` reads `st`, never `t`). `None` for an empty identifier or a
/// refused boundary. O(m) for the m bytes of the identifier.
fn go_receiver_before(view: &str, dot: usize) -> Option<&str> {
    let before = view.get(..dot)?;
    let start = before
        .char_indices()
        .rev()
        .take_while(|&(_, c)| c.is_alphanumeric() || c == '_')
        .last()
        .map(|(i, _)| i)?;
    let free = before
        .get(..start)
        .and_then(|s| s.chars().next_back())
        .is_none_or(|c| !is_ident_char(c));
    if !free {
        return None;
    }
    before.get(start..)
}

/// Every name declared with the type `*`[`GO_TEST_RECEIVER_TYPE`] in `view` (`tt *testing.T` gives `tt`), as a
/// set; [`GO_DEFAULT_TEST_RECEIVER`] when there is none. A name is read back as a Go identifier: Unicode letters
/// and digits and `_` (`té`). Every name of a list sharing the type is a receiver (`a, b *testing.T` gives `a` and
/// `b`): the read continues back over `, name` and stops at anything else, or at a name that follows a `.`, which
/// is the end of a type (`a *testing.T, b *testing.T` never gives `T`). O(n): each `*` reads back only the blanks
/// and names between it and the previous type or the opening `(`, which no other `*` reads, and each insertion is
/// O(1) on average.
fn go_receivers(view: &str) -> HashSet<String> {
    let mut names = HashSet::new();
    for (idx, ch) in view.char_indices() {
        if ch != '*' {
            continue;
        }
        let after = view.get(idx.saturating_add(1)..).unwrap_or("");
        if !after.trim_start().starts_with(GO_TEST_RECEIVER_TYPE) {
            continue;
        }
        let mut rest = view.get(..idx).unwrap_or("");
        let mut first = true;
        while let Some((name, head)) = go_name_before(rest) {
            if !first && head.ends_with('.') {
                break;
            }
            names.insert(name.to_string());
            first = false;
            match head.strip_suffix(',') {
                Some(prev) => rest = prev,
                None => break,
            }
        }
    }
    if names.is_empty() {
        names.insert(GO_DEFAULT_TEST_RECEIVER.to_string());
    }
    names
}

/// The Go identifier that ends `text` after its trailing blanks are dropped, with the text before it, itself
/// without trailing blanks; `None` when no identifier ends there. A helper of [`go_receivers`]. O(m) for the m
/// bytes of the blanks and the identifier.
fn go_name_before(text: &str) -> Option<(&str, &str)> {
    let trimmed = text.trim_end();
    let start = trimmed
        .char_indices()
        .rev()
        .take_while(|&(_, c)| c.is_alphanumeric() || c == '_')
        .last()
        .map(|(i, _)| i)?;
    let name = trimmed.get(start..)?;
    let head = trimmed.get(..start)?.trim_end();
    Some((name, head))
}

/// Rust skips (REQ-T16d): [`RUST_SKIP_MARK`] followed, after any blanks, by one of [`RUST_SKIP_MARK_FOLLOWERS`], in
/// the item's own header ([`rust_header`]): an `#[ignore]` on an item nested inside it never skips it. O(n): the
/// blanks read after a mark end before the next mark starts, so no byte is read twice.
fn rust_is_skipped(view: &str) -> bool {
    let view = rust_header(view);
    view.match_indices(RUST_SKIP_MARK).any(|(idx, _)| {
        view.get(idx.saturating_add(RUST_SKIP_MARK.len())..)
            .and_then(|s| s.chars().find(|c| !c.is_whitespace()))
            .is_some_and(|c| RUST_SKIP_MARK_FOLLOWERS.contains(&c))
    })
}

/// Python skips (REQ-T16d): a whole [`PYTHON_SKIP_MARKS`] decorator. O(n·k).
fn python_is_skipped(view: &str) -> bool {
    has_any_mark(view, PYTHON_SKIP_MARKS, true)
}

/// Go skips (REQ-T16d): a [`GO_SKIP_RECEIVER_MARKS`] call on a `*testing.T` receiver. O(n·k), whatever the number
/// of receivers ([`go_has_receiver_mark`]).
fn go_is_skipped(view: &str) -> bool {
    go_has_receiver_mark(view, GO_SKIP_RECEIVER_MARKS)
}

/// Java skips (REQ-T16d): a whole [`JAVA_SKIP_MARKS`] annotation in the unit's header ([`java_header`]); one in
/// the body (an annotated method of an anonymous class) never counts. O(n·k).
fn java_is_skipped(view: &str) -> bool {
    has_any_mark(java_header(view), JAVA_SKIP_MARKS, true)
}

/// The header of a Java declaration: the annotations and signature before its body, that is, `view` up to the
/// first `{` outside parentheses (an annotation argument may hold braces: `@ValueSource(ints = {1})`). The whole
/// `view` when it has no body. A security bound on untrusted text: one pass, O(n).
fn java_header(view: &str) -> &str {
    let mut parens = 0usize;
    for (idx, ch) in view.char_indices() {
        match ch {
            '(' => parens = parens.saturating_add(1),
            ')' => parens = parens.saturating_sub(1),
            '{' if parens == 0 => return view.get(..idx).unwrap_or(view),
            _ => {}
        }
    }
    view
}

/// The header of a Rust item: its attributes and signature before its body, that is, `view` up to the first `{`
/// outside parentheses and brackets (an attribute argument may hold braces: `#[test_case(|x| { x })]`). The whole
/// `view` when it has no body. A security bound on untrusted text: one pass, O(n).
fn rust_header(view: &str) -> &str {
    let mut depth = 0usize;
    for (idx, ch) in view.char_indices() {
        match ch {
            '(' | '[' => depth = depth.saturating_add(1),
            ')' | ']' => depth = depth.saturating_sub(1),
            '{' if depth == 0 => return view.get(..idx).unwrap_or(view),
            _ => {}
        }
    }
    view
}

/// JavaScript / TypeScript skips (REQ-T16d): the unit's header, the callee that opens it, is one of
/// [`JS_SKIP_CALLEES`]; a mark in the body never counts. O(n).
fn js_is_skipped(view: &str) -> bool {
    js_test_callee(view).is_some_and(|callee| JS_SKIP_CALLEES.contains(&&*callee))
}

/// C / C++ skips (REQ-T16d), read in the header call of the unit only.
///
/// A Catch2 header ([`CATCH2_TEST_CALLEES`]) is skipped when its second string argument, its tags, holds a
/// [`CATCH2_HIDDEN_TAGS`] tag; the tags are read in the raw text at the offset the view gives, the one place a
/// mark inside a string counts. A GoogleTest header ([`GTEST_TEST_CALLEES`]) is skipped when one of its arguments
/// starts with [`GTEST_DISABLED_PREFIX`].
///
/// # Arguments
///
/// * `view` - The code-only view of `text`, the same length.
/// * `text` - The raw text, read for the tags string.
///
/// # Returns
///
/// `true` for a hidden or disabled test. O(n).
fn cpp_is_skipped(view: &str, text: &str) -> bool {
    let Some(callee) = read_callee(view) else {
        return false;
    };
    let is_catch = CATCH2_TEST_CALLEES.contains(&&*callee);
    let is_gtest = GTEST_TEST_CALLEES.contains(&&*callee);
    if !is_catch && !is_gtest {
        return false;
    }
    let Some(open_idx) = view.find('(') else {
        return false;
    };
    let after_open = view.get(open_idx.saturating_add(1)..).unwrap_or("");
    let mut depth = 1i32;
    let mut string_offsets: Vec<usize> = Vec::new();
    let mut args: Vec<&str> = Vec::new();
    let mut arg_start = open_idx.saturating_add(1);
    for (rel, ch) in after_open.char_indices() {
        let abs = open_idx.saturating_add(1).saturating_add(rel);
        match ch {
            '(' => depth = depth.saturating_add(1),
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    if is_gtest {
                        args.push(view.get(arg_start..abs).unwrap_or(""));
                    }
                    break;
                }
            }
            ',' if depth == 1 && is_gtest => {
                args.push(view.get(arg_start..abs).unwrap_or(""));
                arg_start = abs.saturating_add(1);
            }
            '"' if depth == 1 && is_catch => string_offsets.push(abs),
            _ => {}
        }
    }
    if is_catch {
        let hidden = string_offsets
            .get(1)
            .and_then(|&tags_open| raw_string_between_quotes(text, tags_open, '"'))
            .is_some_and(|tags| CATCH2_HIDDEN_TAGS.iter().any(|tag| tags.contains(tag)));
        if hidden {
            return true;
        }
    }
    is_gtest
        && args
            .iter()
            .any(|arg| arg.trim().starts_with(GTEST_DISABLED_PREFIX))
}

/// The raw text between the quote at `open_off` and the next unescaped `quote` (one preceded by an even number of
/// backslashes).
///
/// # Returns
///
/// The string's content, or `None` when it is unclosed. O(n·b) for b backslashes before a quote, in practice O(n).
fn raw_string_between_quotes(text: &str, open_off: usize, quote: char) -> Option<&str> {
    let start = open_off.saturating_add(quote.len_utf8());
    let close = closing_quote(text, start, quote)?;
    text.get(start..close)
}

/// The byte offset of the first unescaped `quote` at or after `start`, or `None`. O(n·b) as
/// [`raw_string_between_quotes`].
fn closing_quote(text: &str, start: usize, quote: char) -> Option<usize> {
    text.get(start..)?
        .char_indices()
        .filter(|&(_, ch)| ch == quote)
        .map(|(rel, _)| start.saturating_add(rel))
        .find(|&abs| {
            let prefix = text.get(start..abs).unwrap_or("");
            prefix.chars().rev().take_while(|&c| c == '\\').count() % 2 == 0
        })
}

/// The Java keyword that declares a class, matched as a whole word in [`java_skipped_scopes`].
const JAVA_CLASS_KEYWORD: &str = "class";

/// The Python name of a module-wide mark list (pytest's `pytestmark`), read in [`pytestmark_skips`].
const PYTEST_MODULE_MARK_NAME: &str = "pytestmark";

/// The pytest marks that skip when they appear in a module's `pytestmark` value (REQ-T16d), matched whole.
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

/// Java skipped scopes (REQ-T16d): the block of every class whose annotations (on the lines directly above, or
/// before the `class` keyword on its own line) hold one of [`JAVA_SKIP_MARKS`], from its first annotation line to the
/// line that closes its block. Nested classes fall inside the outer range. A class literal (`E.class`) is no
/// declaration.
///
/// # Arguments
///
/// * `view` - The code-only view of a Java file.
///
/// # Returns
///
/// Inclusive, 1-based line ranges in declaration order. O(F·k) for the k skip marks: every line is read a bounded
/// number of times, whatever the classes declared, unclosed or nested ([`BraceBlocks`], [`annotation_runs`]); each
/// declaration finds the first mark after the previous one on its line by binary search over the line's sorted
/// marks and `{`/`}`/`;` separators ([`java_separator_ends`]), so a line of d declarations, m marks and s
/// separators costs O((d + m + s)·log(m + s)) besides the marks' own scan.
fn java_skipped_scopes(view: &str) -> Vec<(u32, u32)> {
    let lines = lines_with_offsets(view);
    let last_line = line_number(lines.len().saturating_sub(1));
    let blocks = BraceBlocks::of(view);
    let runs = annotation_runs(&lines);
    let mut scopes = Vec::new();
    for (i, &(start, line)) in lines.iter().enumerate() {
        let mut line_mark_ends: Option<Vec<usize>> = None;
        let mut line_separator_ends: Option<Vec<usize>> = None;
        let mut previous_end = 0usize;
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
            let (above, run_marked) = runs.get(i).copied().unwrap_or((0, false));
            let first = i.saturating_sub(above);
            // A mark before the keyword lies wholly before it, and after both the previous declaration of the line
            // and the last `{`, `}` or `;` before the keyword (a mark covers the declaration that follows it, never
            // one past a member or a class body: `class A { @Disabled int f; } class B`); the annotation lines above
            // cover the line's first declaration only, and only when nothing of that kind precedes it. The line's
            // marks and separators are computed once, so many declarations on one line never reread it.
            let mark_ends = line_mark_ends.get_or_insert_with(|| mark_ends(line, JAVA_SKIP_MARKS));
            let separators = line_separator_ends.get_or_insert_with(|| java_separator_ends(line));
            let last_separator = separators
                .partition_point(|&end| end <= rel)
                .checked_sub(1)
                .and_then(|k| separators.get(k))
                .copied();
            let lower = previous_end.max(last_separator.unwrap_or(0));
            let marked = (previous_end == 0 && last_separator.is_none() && run_marked)
                || mark_ends
                    .get(mark_ends.partition_point(|&end| end <= lower))
                    .is_some_and(|&end| end <= rel);
            previous_end = rel.saturating_add(JAVA_CLASS_KEYWORD.len());
            if !marked {
                continue;
            }
            let keyword_end = start
                .saturating_add(rel)
                .saturating_add(JAVA_CLASS_KEYWORD.len());
            scopes.push((
                line_number(first),
                blocks.close_line_after(keyword_end).unwrap_or(last_line),
            ));
        }
    }
    scopes
}

/// Every `{` of a text with the line of the `}` that closes it, matched in one pass with a stack: the block a
/// declaration opens is found by a binary search instead of a walk to its end, so many unclosed blocks never reread
/// the text. A `}` with no open block is ignored; an unclosed block has no close.
struct BraceBlocks {
    /// The byte offset of every `{`, ascending.
    opens: Vec<usize>,
    /// The 1-based line of the `}` closing the block opened at the same index of `opens`, `None` when unclosed.
    closes: Vec<Option<u32>>,
}

impl BraceBlocks {
    /// Matches the braces of `view`. O(n) in its bytes.
    fn of(view: &str) -> Self {
        let mut opens = Vec::new();
        let mut closes: Vec<Option<u32>> = Vec::new();
        let mut open_blocks: Vec<usize> = Vec::new();
        let mut line = 1u32;
        for (offset, ch) in view.char_indices() {
            match ch {
                '\n' => line = line.saturating_add(1),
                '{' => {
                    open_blocks.push(opens.len());
                    opens.push(offset);
                    closes.push(None);
                }
                '}' => {
                    if let Some(close) = open_blocks.pop().and_then(|block| closes.get_mut(block)) {
                        *close = Some(line);
                    }
                }
                _ => {}
            }
        }
        Self { opens, closes }
    }

    /// The line closing the block opened by the first `{` at or after byte `from`: the block of a Java class whose
    /// `class` keyword ends at `from`. `None` when no `{` follows or its block is unclosed. O(log b) for b braces.
    fn close_line_after(&self, from: usize) -> Option<u32> {
        let block = self.opens.partition_point(|&offset| offset < from);
        self.closes.get(block).copied().flatten()
    }
}

/// The characters that end a Java member or a block when they stand outside parentheses: a line that holds one after
/// its annotations is a declaration (`@Disabled void old() {}`, `@Disabled int f;`, `@Disabled int f = 1`), not an
/// annotation of the class below it ([`annotation_runs`], [`java_separator_ends`]).
const JAVA_MEMBER_ENDS: &[char] = &['{', '}', ';', '='];

/// The byte offsets just past every `{`, `}` or `;` of `line` that stands outside parentheses (an annotation's
/// array argument, `@SuppressWarnings({"a"})`, is inside them), ascending: the points past which a mark written
/// earlier on the line no longer covers a later class declaration ([`java_skipped_scopes`]). O(n) in the line.
fn java_separator_ends(line: &str) -> Vec<usize> {
    let mut depth = 0usize;
    let mut ends = Vec::new();
    for (idx, ch) in line.char_indices() {
        match ch {
            '(' => depth = depth.saturating_add(1),
            ')' => depth = depth.saturating_sub(1),
            '{' | '}' | ';' if depth == 0 => ends.push(idx.saturating_add(ch.len_utf8())),
            _ => {}
        }
    }
    ends
}

/// For each line of `lines`, how many lines directly above it belong to an annotation run (counted upwards to the
/// first line that does not), and whether one of them holds a [`JAVA_SKIP_MARKS`] mark. A line starting with `@`
/// opens an annotation; while its parentheses stay open the following lines are its arguments and keep the run
/// (`@Disabled(\n  "reason")`), for at most [`MAX_PYTESTMARK_VALUE_LINES`] lines, so an unclosed `(` never swallows the
/// file. A run line holding one of [`JAVA_MEMBER_ENDS`] outside parentheses is an annotated declaration on its own
/// line (`@Disabled void old() {}`): it ends the run, and the line after it starts with none. A blank line, or a
/// comment-only one (blank in the code-only view), keeps an open run and counts in it. One pass, so a long
/// run of annotation lines is never recounted per declaration. O(F·k) for the k marks.
fn annotation_runs(lines: &[(usize, &str)]) -> Vec<(usize, bool)> {
    let mut runs = Vec::with_capacity(lines.len());
    let mut run = (0usize, false);
    let mut depth = 0i32;
    let mut open_lines = 0usize;
    for &(_, line) in lines {
        runs.push(run);
        let continues = depth > 0 && open_lines < MAX_PYTESTMARK_VALUE_LINES;
        if continues || line.trim_start().starts_with('@') {
            if !continues {
                depth = 0;
                open_lines = 0;
            }
            let mut member = false;
            for ch in line.chars() {
                match ch {
                    '(' => depth = depth.saturating_add(1),
                    ')' => depth = depth.saturating_sub(1),
                    c if depth <= 0 && JAVA_MEMBER_ENDS.contains(&c) => member = true,
                    _ => {}
                }
            }
            if member {
                depth = 0;
                open_lines = 0;
                run = (0, false);
                continue;
            }
            open_lines = if depth > 0 {
                open_lines.saturating_add(1)
            } else {
                0
            };
            run = (
                run.0.saturating_add(1),
                run.1 || has_any_mark(line, JAVA_SKIP_MARKS, true),
            );
        } else if run.0 > 0 && line.trim().is_empty() {
            // A blank line, or a comment-only one (blank in the code-only view), inside a run keeps it, as Python's
            // decorators do: `@Disabled`, an empty line, then `class PayTest {` is still a disabled class.
            run = (run.0.saturating_add(1), run.1);
        } else {
            depth = 0;
            open_lines = 0;
            run = (0, false);
        }
    }
    runs
}

/// The byte offsets just past every match of any mark of `marks` in `view` ([`mark_matches`]'s rule, a word required
/// after it), ascending. O(n·k) for k marks.
fn mark_ends(view: &str, marks: &[&str]) -> Vec<usize> {
    let mut ends: Vec<usize> = marks
        .iter()
        .flat_map(|mark| {
            view.match_indices(mark)
                .map(|(idx, _)| idx)
                .filter(|&idx| {
                    before_boundary(view, idx)
                        && is_word_boundary_after(view, idx.saturating_add(mark.len()))
                })
                .map(|idx| idx.saturating_add(mark.len()))
        })
        .collect();
    ends.sort_unstable();
    ends
}

/// Python skipped scopes (REQ-T16d): the whole file when a top-level `pytestmark` skips ([`pytestmark_skips`]);
/// otherwise the block of every class whose decorators above (at its own indentation, blank and comment lines and
/// multi-line arguments between them allowed, [`python_first_decorator`]) hold one of
/// [`PYTHON_SKIP_MARKS`], from its first decorator line to the last non-blank line of its body.
///
/// # Arguments
///
/// * `view` - The code-only view of a Python file.
///
/// # Returns
///
/// Inclusive, 1-based line ranges in declaration order. O(F·k) for the k marks: each `pytestmark` value is read
/// up to [`MAX_PYTESTMARK_VALUE_LINES`] lines, and class bodies come from one pass ([`python_class_body_ends`]).
fn python_skipped_scopes(view: &str) -> Vec<(u32, u32)> {
    let lines = lines_with_offsets(view);
    let last_line = line_number(lines.len().saturating_sub(1));
    if (0..lines.len()).any(|i| pytestmark_skips(&lines, i)) {
        return vec![(1, last_line)];
    }
    let body_ends = python_class_body_ends(&lines);
    let decorator_ends = python_decorator_ends(&lines);
    let mut scopes = Vec::new();
    for (i, &(_, line)) in lines.iter().enumerate() {
        if !is_python_class_line(line) {
            continue;
        }
        let first = python_first_decorator(&lines, &decorator_ends, i);
        let decorators = lines.get(first..i).unwrap_or(&[]);
        if !decorators
            .iter()
            .any(|&(_, l)| has_any_mark(l, PYTHON_SKIP_MARKS, true))
        {
            continue;
        }
        let end = body_ends.get(i).copied().flatten().unwrap_or(i);
        scopes.push((line_number(first), line_number(end)));
    }
    scopes
}

/// For each line, `Some(start)` when a decorator (a line starting with `@`) that began on line `start` ends on it: the
/// line itself, or the one where its bracketed arguments close (Black lays a long argument list over several lines).
/// A decorator whose brackets stay open past [`MAX_PYTESTMARK_VALUE_LINES`] lines ends on its first line.
/// O(F·[`MAX_PYTESTMARK_VALUE_LINES`]).
fn python_decorator_ends(lines: &[(usize, &str)]) -> Vec<Option<usize>> {
    let mut ends = vec![None; lines.len()];
    for (start, &(_, line)) in lines.iter().enumerate() {
        if !line.trim_start().starts_with('@') {
            continue;
        }
        let mut depth = 0i32;
        let mut end = start;
        for (k, &(_, l)) in lines
            .iter()
            .enumerate()
            .skip(start)
            .take(MAX_PYTESTMARK_VALUE_LINES)
        {
            for ch in l.chars() {
                match ch {
                    '(' | '[' | '{' => depth = depth.saturating_add(1),
                    ')' | ']' | '}' => depth = depth.saturating_sub(1),
                    _ => {}
                }
            }
            if depth <= 0 {
                end = k;
                break;
            }
        }
        if let Some(slot) = ends.get_mut(end) {
            *slot = Some(start);
        }
    }
    ends
}

/// The index of the first line of the decorator run right above the class on line `class_line`: decorators at the
/// class's own indentation, each ending on the last non-blank line before the next one, blank lines and comment
/// lines (blank in the code-only view) in between. `class_line` itself when no decorator reaches it. Reads at most
/// [`MAX_PYTESTMARK_VALUE_LINES`] lines upward. O([`MAX_PYTESTMARK_VALUE_LINES`]).
fn python_first_decorator(
    lines: &[(usize, &str)],
    decorator_ends: &[Option<usize>],
    class_line: usize,
) -> usize {
    let indent = lines.get(class_line).map_or(0, |&(_, l)| leading_spaces(l));
    let mut first = class_line;
    let mut budget = MAX_PYTESTMARK_VALUE_LINES;
    let mut cursor = class_line;
    while budget > 0 && cursor > 0 {
        cursor = cursor.saturating_sub(1);
        budget = budget.saturating_sub(1);
        let Some(&(_, line)) = lines.get(cursor) else {
            break;
        };
        if line.trim().is_empty() {
            continue;
        }
        match decorator_ends.get(cursor).copied().flatten() {
            Some(start)
                if lines
                    .get(start)
                    .is_some_and(|&(_, l)| leading_spaces(l) == indent) =>
            {
                first = start;
                cursor = start;
            }
            _ => break,
        }
    }
    first
}

/// Whether `line` declares a Python class: `class` followed by a space or a tab, after its indentation. O(n).
fn is_python_class_line(line: &str) -> bool {
    line.trim_start()
        .strip_prefix(PYTHON_CLASS_KEYWORD)
        .is_some_and(|rest| rest.starts_with([' ', '\t']))
}

/// For each class line of `lines` ([`is_python_class_line`]), the index of the last non-blank line of its body: the
/// last non-blank line before the first later non-blank line indented no deeper than the class, or the class line
/// itself. One pass with a stack of the classes still open, so nested classes never reread the lines they share.
///
/// # Returns
///
/// One entry per line, `Some` only on class lines. O(F) in the lines' bytes.
fn python_class_body_ends(lines: &[(usize, &str)]) -> Vec<Option<usize>> {
    let mut ends = vec![None; lines.len()];
    let mut open: Vec<(usize, usize)> = Vec::new();
    let mut last_non_blank: Option<usize> = None;
    for (k, &(_, line)) in lines.iter().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let indent = leading_spaces(line);
        while let Some(&(class_indent, class_line)) = open.last() {
            if indent > class_indent {
                break;
            }
            if let Some(end) = ends.get_mut(class_line) {
                *end = Some(last_non_blank.unwrap_or(class_line));
            }
            open.pop();
        }
        if is_python_class_line(line) {
            open.push((indent, k));
        }
        last_non_blank = Some(k);
    }
    for (_, class_line) in open {
        if let Some(end) = ends.get_mut(class_line) {
            *end = Some(last_non_blank.unwrap_or(class_line));
        }
    }
    ends
}

/// The most lines read for one value of a mark or annotation, its first line included: a `pytestmark = …` value, a
/// Python decorator span (`python_decorator_ends`, `python_first_decorator`) and a Java annotation's argument
/// continuation (`annotation_runs`). A bound on untrusted text, not a measurement: a real mark list spans a few
/// lines, and this starting point leaves wide headroom. A value whose bracket is still open past it is read only
/// that far, so many unclosed assignments never reread the file.
const MAX_PYTESTMARK_VALUE_LINES: usize = 64;

/// The number of leading whitespace characters (spaces or tabs) of `line`. O(n).
fn leading_spaces(line: &str) -> usize {
    line.chars().take_while(|c| *c == ' ' || *c == '\t').count()
}

/// Whether line `i` is a top-level `pytestmark = …` assignment (no indentation, a single `=`) whose value, read to
/// the end of the line or past it while a bracket it opened is unclosed, holds one of [`PYTEST_MODULE_SKIP_MARKS`]
/// (`xfail` and other marks do not count). At most [`MAX_PYTESTMARK_VALUE_LINES`] lines are read. O(k) for the k
/// lines of the value.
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
    for part in std::iter::once(value)
        .chain(continuation)
        .take(MAX_PYTESTMARK_VALUE_LINES)
    {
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

/// The first maximal run of identifier characters ([`is_ident_char`]) of `view` at or after byte `from`, with its
/// offset. `from` must not fall inside such a run (it is 0 or follows a non-identifier character or the end of a
/// run), so the run returned is a whole word.
///
/// # Returns
///
/// `(offset, word)`, or `None` when no identifier character is left. O(d) for the d bytes read.
fn next_word(view: &str, from: usize) -> Option<(usize, &str)> {
    let rest = view.get(from..)?;
    let start = rest.find(is_ident_char)?;
    let word = rest.get(start..)?;
    let len = word.find(|c: char| !is_ident_char(c)).unwrap_or(word.len());
    Some((from.saturating_add(start), word.get(..len)?))
}

/// Rust imports (REQ-T02c): every `use` statement, its brace groups expanded ([`expand_use_groups`]), and every
/// `mod name;` declaration (a `mod` with a body is not an import). A keyword counts only as a whole word not
/// preceded by a `.`.
///
/// # Arguments
///
/// * `view` - The code-only view of a Rust file.
///
/// # Returns
///
/// The module paths, `/`-separated, in text order, without duplicates. A `mod name;` and a path under `crate` are
/// relative to the file ([`RUST_RELATIVE_PREFIX`]); any other `use` path is not. The text is
/// read word by word once and the `;`, line break and `{` searches never reread it ([`NextChar`]): O(n), plus each
/// statement's expansion ([`expand_use_groups`]) and O(L) expected per module of L bytes kept
/// ([`UniqueStrings`]), at most the file's budget ([`import_budget`]) in all: reading stops once it is reached.
fn rust_imports(view: &str) -> Vec<String> {
    let mut out = UniqueStrings::bounded(import_budget(view));
    let mut semicolons = NextChar::new(view, ';');
    let mut line_ends = NextChar::new(view, '\n');
    let mut braces = NextChar::new(view, '{');
    let mut path = String::new();
    let mut pos = 0usize;
    while let Some((idx, word)) = next_word(view, pos) {
        if out.is_full() {
            break;
        }
        let end = idx.saturating_add(word.len());
        pos = end;
        if !before_boundary(view, idx) {
            continue;
        }
        if word == RUST_USE_KEYWORD {
            if let Some(semi_abs) = semicolons.at_or_after(end) {
                let content = view.get(end..semi_abs).unwrap_or("").trim();
                expand_use_groups(&mut path, content, 0, &mut out);
                pos = semi_abs.saturating_add(1);
            }
        } else if word == RUST_MOD_KEYWORD {
            if let Some(end_abs) = line_ends.at_or_after(idx) {
                let opens_body = braces.at_or_after(idx).is_some_and(|b| b < end_abs);
                let ends_with_semicolon = semicolons.at_or_after(idx).is_some_and(|s| s < end_abs);
                if !opens_body && ends_with_semicolon {
                    // `mod a ;` (a space before `;`) and a second `mod` on the same line are not read; a
                    // `mod` names a file beside the test, never a code file, so no pair is lost.
                    let line = view.get(idx..end_abs).unwrap_or("");
                    let declared = line
                        .get(RUST_MOD_KEYWORD.len()..)
                        .unwrap_or("")
                        .split_whitespace()
                        .next()
                        .and_then(|t| t.strip_suffix(';'));
                    if let Some(name) = declared {
                        out.push(format!("{RUST_RELATIVE_PREFIX}{name}"));
                        pos = end_abs.saturating_add(1);
                    }
                }
            }
        }
    }
    out.into_vec()
}

/// The next occurrence of one character in a text, for searches whose start never moves backwards: the last
/// position found is reused while it still lies at or after the start, and a failed search is final. Each byte is
/// therefore searched at most once over all calls, so many statements that lack their terminator never reread the
/// text. O(n) in total for a text of n bytes.
struct NextChar<'a> {
    /// The text searched.
    text: &'a str,
    /// The character searched for.
    target: char,
    /// The last position found, when one was.
    found: Option<usize>,
    /// Whether a search found no occurrence up to the end of the text.
    exhausted: bool,
}

impl<'a> NextChar<'a> {
    /// A search for `target` in `text`. O(1).
    fn new(text: &'a str, target: char) -> Self {
        Self {
            text,
            target,
            found: None,
            exhausted: false,
        }
    }

    /// The byte offset of the first `target` at or after `start`, or `None`. Every call's `start` must be at or
    /// after the previous call's, on a character boundary. Amortized O(1) beyond the bytes not yet searched.
    fn at_or_after(&mut self, start: usize) -> Option<usize> {
        if self.exhausted {
            return None;
        }
        if let Some(found) = self.found.filter(|&found| found >= start) {
            return Some(found);
        }
        let rest = self.text.get(start..)?;
        match rest.find(self.target) {
            Some(rel) => {
                let found = start.saturating_add(rel);
                self.found = Some(found);
                Some(found)
            }
            None => {
                self.exhausted = true;
                None
            }
        }
    }
}

/// Expands a Rust `use` path below the prefix held in `current`, recursing into brace groups, and pushes each
/// imported module into `out` ([`push_rust_module`]): the path itself, or, for a group, each item's path; a
/// [`RUST_SELF_SEGMENT`] or [`RUST_GLOB_SEGMENT`] item imports the path before it. The path is built in place in
/// `current`, which is restored to the prefix on return, so a segment costs its own bytes, never a copy of the
/// prefix. `depth` counts the groups already entered; a group past [`MAX_IMPORT_GROUP_DEPTH`] is ignored. The
/// expansion stops once `out` is full ([`import_budget`]). O(n·d) for a path of n bytes nested d groups
/// deep, d at most the bound, plus the bytes of the modules kept, at most the budget.
fn expand_use_groups(current: &mut String, path: &str, depth: usize, out: &mut UniqueStrings) {
    let base = current.len();
    let mut saw_group = false;
    for comp in split_top_level_double_colon(path) {
        if out.is_full() {
            break;
        }
        let comp = comp.trim();
        if comp.is_empty() {
            continue;
        }
        if is_group(comp) {
            saw_group = true;
            if depth >= MAX_IMPORT_GROUP_DEPTH {
                continue;
            }
            for item in split_top_level_commas(unwrap_group(comp)) {
                let item = item.trim();
                if !item.is_empty() {
                    expand_use_groups(current, item, depth.saturating_add(1), out);
                }
                if out.is_full() {
                    break;
                }
            }
        } else {
            let first = comp.split_whitespace().next().unwrap_or(comp);
            if first == RUST_SELF_SEGMENT || first == RUST_GLOB_SEGMENT {
                push_rust_module(out, current);
            } else if !first.is_empty() {
                if !current.is_empty() {
                    current.push('/');
                }
                current.push_str(first);
            }
        }
    }
    if !saw_group {
        push_rust_module(out, current);
    }
    current.truncate(base);
}

/// Pushes a Rust module path into `out`, skipping a path that is empty or starts with a [`RUST_SKIP_SEGMENTS`]
/// segment. A leading [`RUST_CRATE_PREFIX`] is replaced by [`RUST_RELATIVE_PREFIX`]: the path is relative to the
/// importing file. Every path built is charged to the budget of `out`, a duplicate too, and a path that no longer
/// fits is never built ([`UniqueStrings::charge`]). O(n) expected ([`UniqueStrings`]).
fn push_rust_module(out: &mut UniqueStrings, full: &str) {
    if full.is_empty() {
        return;
    }
    let (without_crate, in_test_crate) = match full.strip_prefix(RUST_CRATE_PREFIX) {
        Some(rest) => (rest, true),
        None => (full, false),
    };
    if without_crate.is_empty() {
        return;
    }
    let first = without_crate.split('/').next().unwrap_or("");
    if RUST_SKIP_SEGMENTS.contains(&first) {
        return;
    }
    if in_test_crate {
        let len = RUST_RELATIVE_PREFIX
            .len()
            .saturating_add(without_crate.len());
        if out.charge(len) {
            out.insert(format!("{RUST_RELATIVE_PREFIX}{without_crate}"));
        }
    } else if out.charge(without_crate.len()) {
        out.insert(without_crate.to_string());
    }
}

/// The deepest nesting of import groups expanded: Rust `use` brace groups and Python parenthesized import lists. A
/// security bound on untrusted text, not a measurement: real `use` trees nest 2 to 4 levels and Python import lists
/// one, so this starting point leaves wide headroom. A group nested deeper is ignored, which leaves its import
/// unpaired (the unit can end undetermined, never a crash), and keeps the recursion and the rescans it costs bounded.
const MAX_IMPORT_GROUP_DEPTH: usize = 32;

/// The most bytes of module paths the import reader builds for one test file
/// ([`TestLanguage::imported_modules`]), duplicates included: twice [`MAX_REVIEW_FILE_BYTES`], the largest file a
/// review reads. A security bound on untrusted text, not a measurement: a path can repeat a prefix it already read
/// (each item of a Rust `use a::…::{b, c, …}` group, each name of a Python `from a.….x import b, c, …`), so without
/// a bound the paths of one 8 MiB file grow with the square of its size, terabytes before any model call. A
/// duplicate is charged like a kept path: it keeps no bytes but costs its building and hashing, so the bound caps
/// the work as well as the output. Real test files emit a few kilobytes; a reader that reaches the bound keeps the
/// paths it read first and drops the rest, never building a path that would not fit.
///
/// Dropping imports is the safe direction. An import pairs a test only with the units of the imported file that
/// the test calls, the call condition of the reference route (REQ-T04): for a rare name the reference route
/// makes the same pair without the import, and a common name leaves the unit undetermined (silent) anyway. A
/// dropped import therefore loses at most a pair, never turns a search complete, and can never produce a false
/// "no test" line.
const MAX_IMPORT_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

// The import budget stays twice the file cap: raising the cap raises the budget with it, or the build fails.
const _: () = assert!(MAX_IMPORT_OUTPUT_BYTES as u64 == MAX_REVIEW_FILE_BYTES.saturating_mul(2));

/// The most bytes of module paths the import reader builds per byte of one test file's text, duplicates included
/// ([`import_budget`]). A security bound on untrusted text, not a measurement: a real import block emits about its
/// own size in paths, and the rest of a test file (its tests) emits none, so this starting point leaves wide
/// headroom. Without it the budget was a fixed [`MAX_IMPORT_OUTPUT_BYTES`] per file, so a 16 KB file
/// (`use <8 KB prefix>::{b0, …, b1999};`) built 16 MiB of distinct paths, kept until the review ends, and a review
/// of many such files requested hundreds of gigabytes before any model call. With it, the paths a review keeps are
/// at most this many times the bytes it reads. Past the budget imports are dropped, the safe direction
/// ([`MAX_IMPORT_OUTPUT_BYTES`]).
const IMPORT_OUTPUT_BYTES_PER_INPUT_BYTE: usize = 4;

/// The import budget of one test file whose code-only view is `view` (the same length as its text):
/// [`IMPORT_OUTPUT_BYTES_PER_INPUT_BYTE`] times its length, never more than [`MAX_IMPORT_OUTPUT_BYTES`]. O(1).
fn import_budget(view: &str) -> usize {
    view.len()
        .saturating_mul(IMPORT_OUTPUT_BYTES_PER_INPUT_BYTE)
        .min(MAX_IMPORT_OUTPUT_BYTES)
}

/// Splits `s` on the `::` that are not inside a brace group. O(n).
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

/// Whether `s`, trimmed, is one brace group: it opens with `{`, closes with `}` and its braces never go negative
/// and balance. O(n).
fn is_group(s: &str) -> bool {
    let t = s.trim();
    t.starts_with('{') && t.ends_with('}') && balanced(t, '{', '}')
}

/// The content of a brace group without its outer braces. O(n).
fn unwrap_group(s: &str) -> &str {
    let t = s.trim();
    t.get(1..t.len().saturating_sub(1)).unwrap_or("")
}

/// Python imports (REQ-T02b, T02c): `import a.b, c` gives `a/b` and `c`; `from a.b import x, y as z` gives
/// `a/b`, `a/b/x` and `a/b/y` (each name may be a module of the package; one that is a symbol falls back to `a/b`
/// through the association's suffix search), `from a import *` gives `a` alone; `from . import x` gives `./x`;
/// `from ..a import x` gives `../a`. A parenthesized name list may span lines. An absolute import whose first
/// segment is a standard-library module ([`PYTHON_STDLIB_MODULES`]) is dropped.
///
/// # Arguments
///
/// * `view` - The code-only view of a Python file.
///
/// # Returns
///
/// The module paths in text order, without duplicates. O(n): the duplicate check of each pushed path is O(L)
/// expected for L bytes ([`UniqueStrings`]), at most the file's budget ([`import_budget`]) in all: reading stops
/// once the budget is reached, and a path that would not fit is never built.
fn python_imports(view: &str) -> Vec<String> {
    let mut out = UniqueStrings::bounded(import_budget(view));
    let mut lines = view.lines();
    while let Some(line) = lines.next() {
        if out.is_full() {
            break;
        }
        // A line may hold several statements (`import os; import pkg.mod`).
        for statement in line.split(PYTHON_STATEMENT_SEPARATOR) {
            python_statement_imports(statement.trim_start(), &mut lines, &mut out);
        }
    }
    out.into_vec()
}

/// The text after `keyword` in `text` when `keyword` opens it as a whole word followed by whitespace (`import\tx`,
/// `from  x`), its leading whitespace off; `None` for a longer word (`importer`) or the keyword alone. Shared by the
/// Python and Java import readers. O(1).
fn after_keyword<'t>(text: &'t str, keyword: &str) -> Option<&'t str> {
    let rest = text.strip_prefix(keyword)?;
    rest.starts_with(char::is_whitespace)
        .then(|| rest.trim_start())
}

/// Reads the imports of one Python statement (`trimmed`, its leading whitespace off) into `out`
/// ([`python_imports`]); a parenthesized `from` list that continues on the next lines consumes them from `lines`.
/// O(n) in the statement and the lines it consumes.
fn python_statement_imports(
    trimmed: &str,
    lines: &mut std::str::Lines<'_>,
    out: &mut UniqueStrings,
) {
    if let Some(rest) = after_keyword(trimmed, PYTHON_IMPORT_KEYWORD) {
        for token in parse_comma_list(rest, 0) {
            let name = token.split_whitespace().next().unwrap_or("");
            if name.is_empty() {
                continue;
            }
            let module = name.replace('.', "/");
            if !is_python_stdlib_first(&module) {
                out.push(module);
            }
        }
    } else if let Some(rest) = after_keyword(trimmed, PYTHON_FROM_KEYWORD) {
        let mut chars = rest.chars();
        let module_token: String = chars.by_ref().take_while(|c| !c.is_whitespace()).collect();
        let after = chars.collect::<String>();
        let Some(names_rest) = after_keyword(after.trim_start(), PYTHON_IMPORT_KEYWORD) else {
            return;
        };
        let names = python_from_names(names_rest, lines);
        let dots = module_token.chars().take_while(|&c| c == '.').count();
        let rest_module = module_token.get(dots..).unwrap_or("");
        if dots == 0 {
            let module = rest_module.replace('.', "/");
            if !module.is_empty() && !is_python_stdlib_first(&module) {
                out.push(module.clone());
                for name in python_imported_names(&names) {
                    if !out.charge(module.len().saturating_add(1).saturating_add(name.len())) {
                        break;
                    }
                    out.insert(format!("{module}/{name}"));
                }
            }
        } else if rest_module.is_empty() {
            let prefix = relative_prefix(dots);
            for name in python_imported_names(&names) {
                if !out.charge(prefix.len().saturating_add(name.len())) {
                    break;
                }
                out.insert(format!("{prefix}{name}"));
            }
        } else {
            let module = format!("{}{}", relative_prefix(dots), rest_module.replace('.', "/"));
            out.push(module);
        }
    }
}

/// The name list of a `from … import` whose text after `import` on its line is `first`: `first` itself, or,
/// when it opens a parenthesized list it does not close, `first` joined with the following lines of `lines` up
/// to and including the one that closes it (or the end of the text). The lines joined are consumed, so each
/// line of the file is read once. O(bytes of the list).
fn python_from_names(first: &str, lines: &mut std::str::Lines<'_>) -> String {
    let mut names = first.to_string();
    if !first.trim_start().starts_with('(') || first.contains(')') {
        return names;
    }
    for next in lines.by_ref() {
        names.push(' ');
        names.push_str(next);
        if next.contains(')') {
            break;
        }
    }
    names
}

/// The names a `from … import` list binds: the first word of each top-level entry (an `as` alias is dropped),
/// kept only when it is an identifier, so `*` and stray punctuation name nothing. O(bytes of the list).
fn python_imported_names(names: &str) -> impl Iterator<Item = &str> {
    parse_comma_list(names, 0).into_iter().filter_map(|token| {
        let name = token.split_whitespace().next()?;
        name.chars().all(is_ident_char).then_some(name)
    })
}

/// Whether the first segment of `module` is in [`PYTHON_STDLIB_MODULES`]. O(s) for the table's s names.
fn is_python_stdlib_first(module: &str) -> bool {
    let first = module.split('/').next().unwrap_or("");
    PYTHON_STDLIB_MODULES.contains(&first)
}

/// The path prefix of a Python relative import with `dots` leading dots: [`CURRENT_DIR_PREFIX`] for one,
/// [`PARENT_DIR_PREFIX`] repeated `dots - 1` times for more, empty for none. O(dots).
fn relative_prefix(dots: usize) -> String {
    match dots {
        0 => String::new(),
        1 => CURRENT_DIR_PREFIX.to_string(),
        _ => PARENT_DIR_PREFIX.repeat(dots.saturating_sub(1)),
    }
}

/// Splits `s` on the commas that are not inside `()`, `[]` or `{}`. O(n).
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

/// The trimmed, non-empty items of a comma list, a parenthesized item unwrapped and split again
/// (`(a, b), c` gives `a`, `b`, `c`). `depth` counts the parentheses already unwrapped; an item nested past
/// [`MAX_IMPORT_GROUP_DEPTH`] is dropped. O(n·d) for d nesting levels, d at most the bound.
fn parse_comma_list(s: &str, depth: usize) -> Vec<&str> {
    let mut out = Vec::new();
    for t in split_top_level_commas(s) {
        let t = t.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with('(') && t.ends_with(')') && balanced(t, '(', ')') {
            if depth >= MAX_IMPORT_GROUP_DEPTH {
                continue;
            }
            if let Some(inner) = t.get(1..t.len().saturating_sub(1)) {
                out.extend(parse_comma_list(inner, depth.saturating_add(1)));
                continue;
            }
        }
        out.push(t);
    }
    out
}

/// Whether the `open`/`close` pairs of `s` never close more than they opened and balance at the end. O(n).
fn balanced(s: &str, open: char, close: char) -> bool {
    let mut depth = 0i32;
    for ch in s.chars() {
        if ch == open {
            depth = depth.saturating_add(1);
        } else if ch == close {
            depth = depth.saturating_sub(1);
        }
        if depth < 0 {
            return false;
        }
    }
    depth == 0
}

/// Java imports (REQ-T02c): `import a.b.C;` and `import static a.b.C.m;` give `a/b/C` and `a/b/C/m`, a wildcard
/// import its package; [`JAVA_STDLIB_PREFIXES`] packages are dropped. O(n) expected, duplicates dropped through
/// [`UniqueStrings`].
fn java_imports(view: &str) -> Vec<String> {
    let mut out = UniqueStrings::bounded(import_budget(view));
    for line in view.lines() {
        let trimmed = line.trim_start();
        let Some(after_import) = after_keyword(trimmed, JAVA_IMPORT_KEYWORD) else {
            continue;
        };
        let rest = after_keyword(after_import, JAVA_STATIC_KEYWORD).unwrap_or(after_import);
        let Some(content) = rest.trim_end().strip_suffix(';') else {
            continue;
        };
        let content = content.trim();
        if JAVA_STDLIB_PREFIXES.iter().any(|p| content.starts_with(p)) {
            continue;
        }
        let content = content
            .strip_suffix(JAVA_WILDCARD_SUFFIX)
            .unwrap_or(content);
        out.push(content.replace('.', "/"));
    }
    out.into_vec()
}

/// JavaScript / TypeScript imports (REQ-T02c): the specifier of `… from "x"`, `import "x"`, `import("x")` and
/// `require("x")`, kept only when relative ([`add_js_module`]). The keywords are found on the code-only view, as
/// whole words not preceded by a `.`; the specifier, blanked there, is read from `text` at the same offset.
///
/// # Arguments
///
/// * `view` - The code-only view of `text`, the same length.
/// * `text` - The raw text.
///
/// # Returns
///
/// The module paths in text order, without duplicates. The text is read word by word once, O(n), plus each
/// specifier string read and O(L) expected per module of L bytes kept ([`UniqueStrings`]).
fn js_imports(view: &str, text: &str) -> Vec<String> {
    let mut out = UniqueStrings::bounded(import_budget(view));
    let mut pos = 0usize;
    while let Some((idx, word)) = next_word(view, pos) {
        let end = idx.saturating_add(word.len());
        pos = end;
        if !before_boundary(view, idx) {
            continue;
        }
        let specifier = match word {
            JS_FROM_KEYWORD => next_nonspace_quote(view, end),
            JS_IMPORT_KEYWORD => next_nonspace_char(view, end).and_then(|next| {
                if is_open_paren_at(view, next) {
                    next_nonspace_quote(view, next.saturating_add(1))
                } else {
                    quote_at(view, next).map(|quote| (next, quote))
                }
            }),
            JS_REQUIRE_KEYWORD => next_nonspace_char(view, end)
                .filter(|&next| is_open_paren_at(view, next))
                .and_then(|next| next_nonspace_quote(view, next.saturating_add(1))),
            _ => None,
        };
        if let Some((q_off, q_char)) = specifier {
            if let Some(spec) = raw_string_between_quotes(text, q_off, q_char) {
                add_js_module(&mut out, spec);
            }
            pos = after_raw_quote(text, q_off, q_char);
        }
    }
    out.into_vec()
}

/// Whether the byte at `idx` of `view` is a `(`. O(1).
fn is_open_paren_at(view: &str, idx: usize) -> bool {
    view.get(idx..idx.saturating_add(1)) == Some("(")
}

/// The character at `idx` of `view` when it is a JavaScript / TypeScript string quote. O(1).
fn quote_at(view: &str, idx: usize) -> Option<char> {
    view.get(idx..)
        .and_then(|s| s.chars().next())
        .filter(|&c| is_quote(c))
}

/// Whether `c` is a JavaScript / TypeScript string quote: `"`, `'` or `` ` ``. O(1).
fn is_quote(c: char) -> bool {
    c == '"' || c == '\'' || c == '`'
}

/// The offset and character of the first non-whitespace character at or after `start`, when it is a quote. O(d)
/// for the d bytes skipped.
fn next_nonspace_quote(view: &str, start: usize) -> Option<(usize, char)> {
    let idx = next_nonspace_char(view, start)?;
    quote_at(view, idx).map(|quote| (idx, quote))
}

/// The offset of the first non-whitespace character at or after `start`. O(d) for the d bytes skipped.
fn next_nonspace_char(view: &str, start: usize) -> Option<usize> {
    view.get(start..)?
        .char_indices()
        .find(|&(_, ch)| !ch.is_whitespace())
        .map(|(idx, _)| start.saturating_add(idx))
}

/// The byte offset just past the closing quote of the string opened at `open_off`; for an unclosed string, the
/// offset just past the opening quote. O(n·b) as [`raw_string_between_quotes`].
fn after_raw_quote(text: &str, open_off: usize, quote: char) -> usize {
    let start = open_off.saturating_add(quote.len_utf8());
    closing_quote(text, start, quote).map_or(start, |close| close.saturating_add(quote.len_utf8()))
}

/// Pushes a JavaScript / TypeScript import specifier as a repository module when it is relative (starts with
/// [`CURRENT_DIR_PREFIX`] or [`PARENT_DIR_PREFIX`]): the prefix is kept, so the caller resolves it against the test's
/// folder and never by a repository-wide suffix, and a known extension ([`JS_IMPORT_EXTENSIONS`]) is stripped. A
/// package specifier (`react`, `node:fs`) is no repository module. O(n) expected ([`UniqueStrings`]).
fn add_js_module(out: &mut UniqueStrings, spec: &str) {
    if !(spec.starts_with(CURRENT_DIR_PREFIX) || spec.starts_with(PARENT_DIR_PREFIX)) {
        return;
    }
    out.push(strip_js_extension(spec));
}

/// `path` without its last extension when that extension is in [`JS_IMPORT_EXTENSIONS`]. O(n).
fn strip_js_extension(path: &str) -> String {
    match path.rsplit_once('.') {
        Some((stem, ext)) if JS_IMPORT_EXTENSIONS.contains(&ext) => stem.to_string(),
        _ => path.to_string(),
    }
}

/// C / C++ imports (REQ-T02c): the path of each `#include "…"` (angle-bracket includes are system headers), `\`
/// normalized to `/` and its extension stripped (`my_lib.h` gives `my_lib`). The directive is found on the
/// code-only view; the path, blanked there, is read from `text` at the same offset.
///
/// # Arguments
///
/// * `view` - The code-only view of `text`, the same length.
/// * `text` - The raw text.
///
/// # Returns
///
/// The module paths in text order, without duplicates. O(n) expected, duplicates dropped through
/// [`UniqueStrings`].
fn c_imports(view: &str, text: &str) -> Vec<String> {
    let mut out = UniqueStrings::bounded(import_budget(view));
    let mut offset = 0usize;
    for line in view.split('\n') {
        if let Some(q_idx) = line.find('"') {
            let prefix = line.get(..q_idx).unwrap_or("").trim();
            if is_include_directive(prefix) {
                let abs = offset.saturating_add(q_idx);
                if let Some(path) = raw_string_between_quotes(text, abs, '"') {
                    let normalized = path.replace('\\', "/");
                    out.push(strip_last_extension(&normalized));
                }
            }
        }
        offset = offset.saturating_add(line.len()).saturating_add(1);
    }
    out.into_vec()
}

/// Whether `prefix`, the text of a line before its first `"`, is a C preprocessor [`C_INCLUDE_DIRECTIVE`]
/// directive: blanks allowed after the `#`, and only blanks between the directive's name and the quote, so a longer
/// directive (`#include_next`) is another one. O(n).
fn is_include_directive(prefix: &str) -> bool {
    prefix
        .trim_start()
        .strip_prefix('#')
        .and_then(|after| after.trim_start().strip_prefix(C_INCLUDE_DIRECTIVE))
        .is_some_and(|rest| rest.chars().all(char::is_whitespace))
}

/// `path` with the extension of its last segment stripped (`a/b.h` gives `a/b`; a dot in a directory name is
/// kept). O(n).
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

/// Whether the character right before byte `idx` of `view` is neither an identifier character nor a `.` (or `idx`
/// is the start): the left boundary of a mark or a keyword. O(1).
fn before_boundary(view: &str, idx: usize) -> bool {
    view.get(..idx)
        .and_then(|s| s.chars().next_back())
        .is_none_or(|c| !is_ident_char(c) && c != '.')
}

/// Whether the character at byte `idx` of `view` is not an identifier character (or `idx` is the end): the right
/// boundary of a keyword. O(1).
fn is_word_boundary_after(view: &str, idx: usize) -> bool {
    view.get(idx..)
        .and_then(|s| s.chars().next())
        .is_none_or(|c| !is_ident_char(c))
}
