//! SenseVoice token post-processing: strip language/emotion/event control tags
//! and normalize punctuation/whitespace into clean readable text.

use regex::Regex;
use std::sync::OnceLock;

fn tag_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<\|[^|>]*\|>").unwrap())
}

fn multi_space() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[ \t]{2,}").unwrap())
}

/// Remove SenseVoice control tokens such as `<|zh|>`, `<|NEUTRAL|>`,
/// `<|Speech|>`, `<|withitn|>`, `<|en|>`, `<|HAPPY|>`, `<|BGM|>` etc.
pub fn strip_control_tags(raw: &str) -> String {
    tag_regex().replace_all(raw, "").into_owned()
}

/// Convert sentencepiece word-boundary markers and tidy whitespace.
pub fn normalize_text(raw: &str) -> String {
    let no_tags = strip_control_tags(raw);
    // SentencePiece uses U+2581 (▁) as word boundary marker.
    let replaced = no_tags.replace('▁', " ");
    let mut out = String::with_capacity(replaced.len());
    let mut prev_space = false;
    for ch in replaced.chars() {
        if ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    // Remove spaces adjacent to CJK punctuation, and trim.
    let mut cleaned = String::with_capacity(out.len());
    let mut chars = out.chars().peekable();
    while let Some(c) = chars.next() {
        if c == ' ' {
            let prev = cleaned.chars().last();
            let next = chars.peek().copied();
            let drop_space = match (prev, next) {
                (Some(p), Some(n)) => {
                    (is_cjk(p) && is_cjk(n))
                        || is_cjk_punct(p)
                        || is_cjk_punct(n)
                }
                (Some(p), None) => is_cjk_punct(p),
                (None, Some(n)) => is_cjk_punct(n),
                (None, None) => true,
            };
            if drop_space {
                continue;
            }
            cleaned.push(' ');
        } else {
            cleaned.push(c);
        }
    }
    multi_space().replace_all(cleaned.trim(), " ").into_owned()
}

fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF // CJK unified ideographs
            | 0x3400..=0x4DBF // CJK extension A
    )
}

fn is_cjk_punct(c: char) -> bool {
    matches!(
        c as u32,
        0x3000..=0x303F // CJK symbols and punctuation
            | 0xFF00..=0xFFEF // full-width forms (，！？ etc.)
    )
}

/// Full cleanup pipeline used after greedy decoding.
pub fn clean_transcript(raw: &str) -> String {
    normalize_text(raw)
}

/// Parse a tokenizer `tokens.txt` file. Supports both `<token> <id>` and
/// `<id> <token>` line orders (sherpa-onnx / FunASR styles).
pub fn parse_tokens_file(content: &str) -> Vec<String> {
    let mut entries: Vec<(usize, String)> = Vec::new();
    for line in content.lines() {
        let line = line.trim_end_matches(['\r', '\n']);
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 2 {
            continue;
        }
        let last_id = parts.last().and_then(|p| p.parse::<usize>().ok());
        let first_id = parts[0].parse::<usize>().ok();
        if let Some(id) = last_id {
            // Token-first (`▁the 3`, `0 9690`): the numeric token "0" must NOT
            // be mistaken for an id-first line, otherwise ids 0..9 get
            // overwritten with unrelated token ids (e.g. "the" id 3 becomes
            // "9693").
            let token = parts[..parts.len() - 1].join(" ");
            entries.push((id, token));
        } else if let Some(id) = first_id {
            // Id-first (`3 ▁the`): token is non-numeric so last_id is None.
            let token = parts[1..].join(" ");
            entries.push((id, token));
        }
    }
    let max_id = entries.iter().map(|(id, _)| *id).max().unwrap_or(0);
    let mut tokens = vec![String::new(); max_id + 1];
    for (id, tok) in entries {
        tokens[id] = tok;
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_sensevoice_control_prefixes_and_keeps_punctuation() {
        let raw = "<|zh|><|NEUTRAL|><|Speech|><|withitn|>今天天气不错，我们一起去公园散步吧。";
        assert_eq!(clean_transcript(raw), "今天天气不错，我们一起去公园散步吧。");
    }

    #[test]
    fn strips_all_tag_kinds_and_sentencepiece_markers() {
        let raw = "<|en|><|HAPPY|><|BGM|>▁hello ▁world <|woitn|>▁how▁are▁you";
        assert_eq!(clean_transcript(raw), "hello world how are you");
    }

    #[test]
    fn removes_spaces_between_cjk_characters_but_keeps_en_spaces() {
        let raw = "<|zh|>你 好 世 界 hello world 你 好";
        assert_eq!(clean_transcript(raw), "你好世界 hello world 你好");
        let raw2 = "<|zh|><|NEUTRAL|>你好 ， 世界 ！";
        assert_eq!(clean_transcript(raw2), "你好，世界！");
    }

    #[test]
    fn trims_and_collapses_whitespace() {
        assert_eq!(clean_transcript("   a   b  "), "a b");
        assert_eq!(clean_transcript("<|zh|>"), "");
    }

    #[test]
    fn parses_tokenizer_both_orders_and_blank() {
        let content = "<blank> 0\n<unk> 1\n你好 2\n▁hello 3\n";
        let toks = parse_tokens_file(content);
        assert_eq!(toks, vec!["<blank>", "<unk>", "你好", "▁hello"]);

        let content2 = "0 <blank>\n1 <unk>\n2 你好\n3 world\n";
        let toks2 = parse_tokens_file(content2);
        assert_eq!(toks2, vec!["<blank>", "<unk>", "你好", "world"]);
    }

    #[test]
    fn parses_numeric_tokens_without_confusing_them_for_ids() {
        // Real sherpa-onnx tokens.txt contains digit tokens like `0 9690`;
        // a naive "first field is numeric => id-first" parser overwrote ids
        // 0..9 and turned English `the` (id 3) into "9693".
        let mut content = String::from("<unk> 0\n<s> 1\n</s> 2\n▁the 3\ns 4\n");
        for i in 0..10 {
            content.push_str(&format!("{i} {}\n", 9690 + i));
        }
        let toks = parse_tokens_file(&content);
        assert_eq!(toks[0], "<unk>");
        assert_eq!(toks[3], "▁the");
        assert_eq!(toks[4], "s");
        assert_eq!(toks[9690], "0");
        assert_eq!(toks[9693], "3");
        assert_eq!(toks[9699], "9");
    }
}
