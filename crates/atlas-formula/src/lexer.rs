//! 词法：把公式源切成带位置的 token。
//!
//! 错误带字符位置与 kind，不把语法问题糊成一句 `ValueError`。

use crate::FormulaError;

/// 一个 token。
#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    /// 标识符（关键字也是标识符，由 parser 判别）。
    Ident(String),
    /// 数值字面量：f64 读数 + 源文本原样（精确有理语义按源文本，不按 f64 舍入）。
    Number(f64, String),
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `,`
    Comma,
    /// `:`
    Colon,
    /// `->`
    Arrow,
    /// `=`
    Eq,
    /// `;`
    Semicolon,
    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `*`
    Star,
    /// `.*`
    DotStar,
    /// `/`
    Slash,
    /// `<`
    Lt,
    /// `>`
    Gt,
    /// `<=`
    Le,
    /// `>=`
    Ge,
    /// `==`
    EqEq,
    /// `!=`
    Ne,
    /// `@`（属性前缀）。
    At,
    /// 字符串字面量（双引号，用于属性值 `@op="parameter.norm"`）。
    Str(String),
    /// 结束
    Eof,
}

/// 带位置的 token。
#[derive(Debug, Clone, PartialEq)]
pub struct Spanned {
    /// token 本体。
    pub tok: Tok,
    /// 起始字节偏移。
    pub pos: usize,
}

/// 切词。
pub fn lex(source: &str) -> Result<Vec<Spanned>, FormulaError> {
    let bytes = source.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let byte = bytes[i];
        if byte.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if byte == b'/' && bytes.get(i + 1) == Some(&b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if byte == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        if byte.is_ascii_digit()
            || (byte == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            let end_before = i;
            let value = number(source, &mut i)?;
            let raw = source[end_before..i].to_string();
            out.push(Spanned { tok: Tok::Number(value, raw), pos: start });
            continue;
        }
        match byte {
            b'(' => push(&mut out, Tok::LParen, start, &mut i),
            b')' => push(&mut out, Tok::RParen, start, &mut i),
            b'[' => push(&mut out, Tok::LBracket, start, &mut i),
            b']' => push(&mut out, Tok::RBracket, start, &mut i),
            b',' => push(&mut out, Tok::Comma, start, &mut i),
            b':' => push(&mut out, Tok::Colon, start, &mut i),
            b'=' => {
                i += 1;
                if bytes.get(i) == Some(&b'=') {
                    i += 1;
                    out.push(Spanned { tok: Tok::EqEq, pos: start });
                } else {
                    out.push(Spanned { tok: Tok::Eq, pos: start });
                }
            }
            b';' => push(&mut out, Tok::Semicolon, start, &mut i),
            b'+' => push(&mut out, Tok::Plus, start, &mut i),
            b'<' => {
                i += 1;
                if bytes.get(i) == Some(&b'=') {
                    i += 1;
                    out.push(Spanned { tok: Tok::Le, pos: start });
                } else {
                    out.push(Spanned { tok: Tok::Lt, pos: start });
                }
            }
            b'>' => {
                i += 1;
                if bytes.get(i) == Some(&b'=') {
                    i += 1;
                    out.push(Spanned { tok: Tok::Ge, pos: start });
                } else {
                    out.push(Spanned { tok: Tok::Gt, pos: start });
                }
            }
            b'!' => {
                i += 1;
                if bytes.get(i) == Some(&b'=') {
                    i += 1;
                    out.push(Spanned { tok: Tok::Ne, pos: start });
                } else {
                    return Err(FormulaError::new(
                        "syntax",
                        start,
                        "单独的 `!` 不是运算符；不等于请写 `!=`",
                    ));
                }
            }
            b'*' => push(&mut out, Tok::Star, start, &mut i),
            b'/' => push(&mut out, Tok::Slash, start, &mut i),
            b'-' => {
                i += 1;
                if bytes.get(i) == Some(&b'>') {
                    i += 1;
                    out.push(Spanned {
                        tok: Tok::Arrow,
                        pos: start,
                    });
                } else {
                    out.push(Spanned {
                        tok: Tok::Minus,
                        pos: start,
                    });
                }
            }
            b'.' => {
                i += 1;
                if bytes.get(i) == Some(&b'*') {
                    i += 1;
                    out.push(Spanned {
                        tok: Tok::DotStar,
                        pos: start,
                    });
                } else {
                    return Err(FormulaError::new(
                        "syntax",
                        start,
                        "单独的 `.` 不是运算符；逐元素乘请写 `.*`",
                    ));
                }
            }
            b'@' => push(&mut out, Tok::At, start, &mut i),
            b'"' => {
                let text = quoted_string(source, &mut i)?;
                out.push(Spanned {
                    tok: Tok::Str(text),
                    pos: start,
                });
            }
            b'`' => {
                let name = quoted_name(source, &mut i)?;
                out.push(Spanned {
                    tok: Tok::Ident(name),
                    pos: start,
                });
            }
            _ if is_ident_start(byte) => {
                while i < bytes.len() && is_ident_body(bytes[i]) {
                    i += 1;
                }
                out.push(Spanned {
                    tok: Tok::Ident(source[start..i].to_string()),
                    pos: start,
                });
            }
            _ => {
                return Err(FormulaError::new(
                    "syntax",
                    start,
                    format!("不认识的字符 `{}`", source[start..].chars().next().unwrap_or('?')),
                ))
            }
        }
    }
    out.push(Spanned {
        tok: Tok::Eof,
        pos: bytes.len(),
    });
    Ok(out)
}

fn number(source: &str, index: &mut usize) -> Result<f64, FormulaError> {
    let bytes = source.as_bytes();
    let start = *index;
    while bytes.get(*index).is_some_and(u8::is_ascii_digit) {
        *index += 1;
    }
    if bytes.get(*index) == Some(&b'.') && bytes.get(*index + 1) != Some(&b'*') {
        *index += 1;
        while bytes.get(*index).is_some_and(u8::is_ascii_digit) {
            *index += 1;
        }
    }
    let mantissa_end = *index;
    if matches!(bytes.get(*index), Some(b'e' | b'E')) {
        *index += 1;
        if matches!(bytes.get(*index), Some(b'+' | b'-')) {
            *index += 1;
        }
        let digits = *index;
        while bytes.get(*index).is_some_and(u8::is_ascii_digit) {
            *index += 1;
        }
        if digits == *index {
            return Err(FormulaError::new("syntax", start, "科学计数法的指数需要数字"));
        }
    }
    let text = &source[start..*index];
    let value = text.parse::<f64>().map_err(|_| {
        FormulaError::new("syntax", start, format!("`{text}` 不是合法数字"))
    })?;
    let nonzero_mantissa = bytes[start..mantissa_end].iter().any(|digit| matches!(digit, b'1'..=b'9'));
    if !value.is_finite() || (value == 0.0 && nonzero_mantissa) {
        return Err(FormulaError::new("syntax", start, format!("`{text}` 超出有限 f64 的表示范围")));
    }
    Ok(value)
}

fn quoted_name(source: &str, index: &mut usize) -> Result<String, FormulaError> {    let bytes = source.as_bytes();
    let start = *index;
    *index += 1;
    let mut segment = *index;
    let mut name = String::new();
    while *index < bytes.len() {
        if bytes[*index] != b'`' {
            *index += 1;
            continue;
        }
        name.push_str(&source[segment..*index]);
        *index += 1;
        if bytes.get(*index) == Some(&b'`') {
            name.push('`');
            *index += 1;
            segment = *index;
        } else if name.is_empty() {
            return Err(FormulaError::new("syntax", start, "引用的名称不能为空"));
        } else {
            return Ok(name);
        }
    }
    Err(FormulaError::new("syntax", start, "引用的名称缺少结束反引号"))
}

/// 双引号字符串字面量（属性值用）；支持 `\\` 与 `\"` 转义，其余按字节原样保留。
fn quoted_string(source: &str, index: &mut usize) -> Result<String, FormulaError> {
    let bytes = source.as_bytes();
    let start = *index;
    // 跳过起始引号。
    *index += 1;
    let mut text = String::new();
    while *index < bytes.len() {
        let byte = bytes[*index];
        if byte == b'\\' {
            let escaped = bytes.get(*index + 1).copied();
            match escaped {
                Some(b'"') => text.push('"'),
                Some(b'\\') => text.push('\\'),
                Some(b'n') => text.push('\n'),
                Some(b't') => text.push('\t'),
                other => {
                    return Err(FormulaError::new(
                        "syntax",
                        start,
                        format!("字符串里不认识的反斜杠转义 `\\{}`", other.map(char::from).unwrap_or('?')),
                    ))
                }
            }
            *index += 2;
            continue;
        }
        if byte == b'"' {
            *index += 1;
            return Ok(text);
        }
        // 其余按 UTF-8 逐字符推进，保留多字节字符。
        let ch = source[*index..].chars().next().unwrap_or('\0');
        text.push(ch);
        *index += ch.len_utf8();
    }
    Err(FormulaError::new(
        "syntax",
        start,
        "字符串字面量缺少结束双引号",
    ))
}

fn push(out: &mut Vec<Spanned>, tok: Tok, pos: usize, i: &mut usize) {
    out.push(Spanned { tok, pos });
    *i += 1;
}

fn is_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

fn is_ident_body(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}
