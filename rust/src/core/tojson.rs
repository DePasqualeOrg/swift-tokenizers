// Copyright © Anthony DePasquale

//! The `tojson` filter as Python transformers defines it for chat templates.
//!
//! minijinja's own filter escapes `<`, `>`, `&` and `'` for HTML and rejects every
//! argument but `indent`. Transformers calls `json.dumps` instead, so models are
//! trained on its output.

use std::io;

use minijinja::value::{Kwargs, Value};
use minijinja::{Error, ErrorKind};
use serde::Serialize;
use serde_json::ser::{CompactFormatter, Formatter, Serializer};

/// `json.dumps(value, ensure_ascii, indent, separators, sort_keys)`, with the
/// defaults transformers uses. minijinja's maps are already sorted by key, so
/// `sort_keys` changes nothing.
pub(crate) fn tojson(value: &Value, options: Kwargs) -> Result<Value, Error> {
    let ensure_ascii = options
        .get::<Option<bool>>("ensure_ascii")?
        .unwrap_or(false);
    let indent = options.get::<Option<usize>>("indent")?;
    let separators = options.get::<Option<Vec<String>>>("separators")?;
    options.get::<Option<bool>>("sort_keys")?;
    options.assert_all_used()?;

    let [item_separator, key_separator] = match separators {
        Some(separators) => separators.try_into().map_err(|_| {
            Error::new(
                ErrorKind::InvalidOperation,
                "separators must be an (item, key) pair",
            )
        })?,
        None if indent.is_some() => [",".to_owned(), ": ".to_owned()],
        None => [", ".to_owned(), ": ".to_owned()],
    };
    let mut json = Vec::new();
    value
        .serialize(&mut Serializer::with_formatter(
            &mut json,
            PythonFormatter {
                ensure_ascii,
                indent,
                item_separator,
                key_separator,
                depth: 0,
                has_value: false,
            },
        ))
        .map_err(|error| {
            Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON").with_source(error)
        })?;
    let json = String::from_utf8(json).expect("serde_json writes UTF-8");
    Ok(Value::from_safe_string(json))
}

struct PythonFormatter {
    ensure_ascii: bool,
    indent: Option<usize>,
    item_separator: String,
    key_separator: String,
    depth: usize,
    /// Whether the innermost container has a value, so that empty ones stay on one line.
    has_value: bool,
}

impl PythonFormatter {
    fn begin<W: ?Sized + io::Write>(&mut self, writer: &mut W, open: &[u8]) -> io::Result<()> {
        self.depth += 1;
        self.has_value = false;
        writer.write_all(open)
    }

    fn end<W: ?Sized + io::Write>(&mut self, writer: &mut W, close: &[u8]) -> io::Result<()> {
        self.depth -= 1;
        if self.has_value {
            self.write_line_break(writer)?;
        }
        self.has_value = true;
        writer.write_all(close)
    }

    fn begin_item<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if !first {
            writer.write_all(self.item_separator.as_bytes())?;
        }
        self.write_line_break(writer)
    }

    fn write_line_break<W: ?Sized + io::Write>(&self, writer: &mut W) -> io::Result<()> {
        match self.indent {
            Some(indent) => write!(writer, "\n{:width$}", "", width = indent * self.depth),
            None => Ok(()),
        }
    }
}

impl Formatter for PythonFormatter {
    fn begin_array<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.begin(writer, b"[")
    }

    fn end_array<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.end(writer, b"]")
    }

    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_item(writer, first)
    }

    fn end_array_value<W: ?Sized + io::Write>(&mut self, _writer: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }

    fn begin_object<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.begin(writer, b"{")
    }

    fn end_object<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.end(writer, b"}")
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_item(writer, first)
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(self.key_separator.as_bytes())
    }

    fn end_object_value<W: ?Sized + io::Write>(&mut self, _writer: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }

    fn write_f64<W: ?Sized + io::Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        // Python writes exponents below 1e-4 and pads them to two digits.
        if value != 0.0 && value.abs() < 1e-4 {
            let text = format!("{value:e}");
            let (mantissa, exponent) = text.split_once("e-").expect("negative exponent");
            return write!(writer, "{mantissa}e-{exponent:0>2}");
        }
        CompactFormatter.write_f64(writer, value)
    }

    fn write_string_fragment<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        fragment: &str,
    ) -> io::Result<()> {
        if !self.ensure_ascii {
            return writer.write_all(fragment.as_bytes());
        }
        for character in fragment.chars() {
            if matches!(character, ' '..='~') {
                write!(writer, "{character}")?;
            } else {
                for unit in character.encode_utf16(&mut [0; 2]) {
                    write!(writer, "\\u{unit:04x}")?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::core::template::{make_environment, render};

    /// Each expected string is what Python's `json.dumps` returns for the same call.
    #[test]
    fn matches_json_dumps() {
        let context = serde_json::json!({
            "tool": { "a": "the user's <b> & \"é😀\"\n", "b": [1, 2.5, true, null], "c": {}, "d": [] },
        });
        for (arguments, expected) in [
            (
                "",
                r#"{"a": "the user's <b> & \"é😀\"\n", "b": [1, 2.5, true, null], "c": {}, "d": []}"#,
            ),
            (
                "(ensure_ascii=False, sort_keys=True)",
                r#"{"a": "the user's <b> & \"é😀\"\n", "b": [1, 2.5, true, null], "c": {}, "d": []}"#,
            ),
            (
                "(ensure_ascii=True)",
                r#"{"a": "the user's <b> & \"\u00e9\ud83d\ude00\"\n", "b": [1, 2.5, true, null], "c": {}, "d": []}"#,
            ),
            (
                "(separators=(',', ':'))",
                r#"{"a":"the user's <b> & \"é😀\"\n","b":[1,2.5,true,null],"c":{},"d":[]}"#,
            ),
            (
                "(indent=2)",
                r#"{
  "a": "the user's <b> & \"é😀\"\n",
  "b": [
    1,
    2.5,
    true,
    null
  ],
  "c": {},
  "d": []
}"#,
            ),
        ] {
            let template = format!("{{{{ tool | tojson{arguments} }}}}");
            let rendered = render(&make_environment(), &template, &context)
                .unwrap_or_else(|error| panic!("{template}: {error}"));
            assert_eq!(rendered, expected, "{template}");
        }
    }

    /// The expected string is what Python's `json.dumps` returns.
    #[test]
    fn writes_floats_like_python() {
        let context = serde_json::json!({
            "values": [0.0, 1.0, 0.0001, 1e-5, -1.234e-5, 2.5e-7, 1e-100, 1e15, 1e16, 1.5e300],
        });
        assert_eq!(
            render(&make_environment(), "{{ values | tojson }}", &context).unwrap(),
            "[0.0, 1.0, 0.0001, 1e-05, -1.234e-05, 2.5e-07, 1e-100, 1000000000000000.0, 1e+16, 1.5e+300]"
        );
    }

    #[test]
    fn rejects_unknown_arguments() {
        let context = serde_json::json!({ "tool": {} });
        for arguments in ["(colour=1)", "(separators=[','])"] {
            let template = format!("{{{{ tool | tojson{arguments} }}}}");
            assert!(render(&make_environment(), &template, &context).is_err());
        }
    }
}
