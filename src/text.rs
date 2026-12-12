// Author: Julian Bolivar
// Version: 0.28.0
// Date: 2026-12-12

//! Small text predicates shared by the library and the binary.

/// Keeps a value only when it is not blank: a `trim()`-empty string (Unicode whitespace
/// included) counts as absent, and the value comes back **untrimmed**.
///
/// Single source of the "blank means absent" rule; `config::non_blank` in the binary wraps it
/// and additionally trims the value it keeps.
///
/// Complexity: O(n) in the length of the text (one scan for non-whitespace).
///
/// # Arguments
/// * `raw` - The optional text.
///
/// # Returns
/// `raw` when it has any non-whitespace character, `None` otherwise.
///
/// # Examples
/// ```
/// use magi_rs::text::non_blank;
///
/// assert_eq!(non_blank(Some("  ")), None);
/// assert_eq!(non_blank(Some(" a ")), Some(" a "));
/// ```
pub fn non_blank(raw: Option<&str>) -> Option<&str> {
    raw.filter(|s| !s.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::non_blank;

    #[test]
    fn a_whitespace_only_value_is_absent() {
        assert_eq!(non_blank(Some("   \t\n")), None);
        assert_eq!(non_blank(Some("\u{00a0}\u{2003}\r\n")), None);
        assert_eq!(non_blank(Some("")), None);
        assert_eq!(non_blank(None), None);
    }

    #[test]
    fn a_present_value_comes_back_untrimmed() {
        assert_eq!(non_blank(Some("  k  ")), Some("  k  "));
    }
}
