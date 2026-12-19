//! Offline rule-based Japanese grammar checker for common beginner (N5/N4) mistakes.
//!
//! Designed as a fast, zero-download baseline checker. For deeper explanations,
//! users can optionally attach a local GGUF model via `crate::ai`.

use wana_kana::ConvertJapanese;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Error,
    Tip,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrammarIssue {
    pub severity: Severity,
    pub title: String,
    pub explanation: String,
    pub suggestion: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrammarReport {
    pub register: String,
    pub kana_preview: String,
    pub issues: Vec<GrammarIssue>,
}

/// Convert romaji input to hiragana if the input is mostly Latin letters,
/// so beginners without a Japanese IME can still type sentences to check.
pub fn normalize_input(input: &str) -> String {
    let trimmed = input.trim();
    let latin = trimmed.chars().filter(|c| c.is_ascii_alphabetic()).count();
    let total = trimmed.chars().filter(|c| !c.is_whitespace()).count();
    if total > 0 && latin * 2 >= total {
        trimmed.to_hiragana()
    } else {
        trimmed.to_string()
    }
}

/// Check a Japanese sentence (or romaji sentence) for common beginner grammar mistakes.
pub fn check(raw_input: &str) -> GrammarReport {
    let trimmed = raw_input.trim();
    if trimmed.is_empty() {
        return GrammarReport {
            register: "—".into(),
            kana_preview: String::new(),
            issues: vec![],
        };
    }

    let text = normalize_input(trimmed);
    let kana_preview = if text != trimmed {
        text.clone()
    } else {
        String::new()
    };

    let mut issues = Vec::new();

    // 1. Check register (polite です/ます vs casual だ)
    let has_polite = text.contains("です")
        || text.contains("ます")
        || text.contains("ません")
        || text.contains("ました")
        || text.contains("でした")
        || text.contains("ください");
    let has_plain_da = ends_with_plain_da(&text) || text.contains("だった");

    let register = match (has_polite, has_plain_da) {
        (true, true) => "Mixed (polite + casual)".to_string(),
        (true, false) => "Polite (です/ます)".to_string(),
        (false, true) => "Casual (plain)".to_string(),
        (false, false) => "Neutral / fragment".to_string(),
    };

    if has_polite && has_plain_da {
        issues.push(GrammarIssue {
            severity: Severity::Tip,
            title: "Mixed polite and casual forms".into(),
            explanation: "This mixes polite forms (です/ます) with casual だ/だった. For work or study in Japan, stick to polite です/ます throughout.".into(),
            suggestion: "Replace だ with です (or だった with でした).".into(),
        });
    }

    // 2. Topic particle written as わ instead of は after common pronouns/demonstratives
    for (wrong, right) in [
        ("わたしわ", "わたしは"),
        ("私わ", "私は"),
        ("ぼくわ", "ぼくは"),
        ("これわ", "これは"),
        ("それわ", "それは"),
        ("あれわ", "あれは"),
        ("きょうわ", "きょうは"),
        ("今日わ", "今日は"),
        ("あしたわ", "あしたは"),
        ("明日わ", "明日は"),
        ("ここわ", "ここは"),
    ] {
        if text.contains(wrong) {
            issues.push(GrammarIssue {
                severity: Severity::Error,
                title: format!("Topic particle: use は instead of わ in 「{wrong}」"),
                explanation: "Even though the topic particle is pronounced 'wa', it is always written with the hiragana は (ha).".into(),
                suggestion: text.replace(wrong, right),
            });
        }
    }

    // 3. Combining ます directly with です (common beginner slip)
    for bad in ["ますです", "ましたです", "ませんです"] {
        if text.contains(bad) {
            let fixed = bad.trim_end_matches("です");
            issues.push(GrammarIssue {
                severity: Severity::Error,
                title: format!("Do not combine 「{bad}」"),
                explanation: "Polite verb endings (ます / ました / ません) are already polite on their own and never take です afterward (except the set phrase ませんでした).".into(),
                suggestion: text.replace(bad, fixed),
            });
        }
    }

    // 4. Plain だ after common い-adjectives
    for adj in [
        "おいしい", "美味しい", "たかい", "高い", "やすい", "安い", "おおきい", "大きい",
        "ちいさい", "小さい", "あつい", "暑い", "さむい", "寒い", "たのしい", "楽しい",
        "むずかしい", "難しい", "やさしい", "あたらしい", "新しい", "ふるい", "古い",
        "いそがしい", "忙しい", "いい", "良い",
    ] {
        let bad = format!("{adj}だ");
        if text.contains(&bad) {
            issues.push(GrammarIssue {
                severity: Severity::Error,
                title: format!("No だ after い-adjective 「{adj}」"),
                explanation: "い-adjectives cannot be followed by だ. Use です for polite speech, or drop だ for casual speech.".into(),
                suggestion: text.replace(&bad, &format!("{adj}です")),
            });
        }
    }

    // 5. Dictionary-form verb + です (e.g. 食べるです -> 食べます)
    for (bad, polite) in [
        ("食べるです", "食べます"),
        ("たべるです", "たべます"),
        ("飲むです", "飲みます"),
        ("のむです", "のみます"),
        ("行くです", "行きます"),
        ("いくです", "いきます"),
        ("来るです", "来ます"),
        ("くるです", "きます"),
        ("見るです", "見ます"),
        ("みるです", "みます"),
        ("書くです", "書きます"),
        ("かくです", "かきます"),
        ("読むです", "読みます"),
        ("よむです", "よみます"),
        ("するです", "します"),
    ] {
        if text.contains(bad) {
            issues.push(GrammarIssue {
                severity: Severity::Error,
                title: format!("Use polite verb form instead of 「{bad}」"),
                explanation: "Do not attach です directly to a plain verb. Conjugate the verb into its ます form instead.".into(),
                suggestion: text.replace(bad, polite),
            });
        }
    }

    // 6. Repeated particle typo
    for dup in ["をを", "にに", "でで", "がが", "のの"] {
        if text.contains(dup) {
            let single = &dup[..dup.len() / 2];
            issues.push(GrammarIssue {
                severity: Severity::Error,
                title: format!("Repeated particle 「{dup}」"),
                explanation: "It looks like the same particle was typed twice in a row.".into(),
                suggestion: text.replace(dup, single),
            });
        }
    }

    // 7. Polite question with ? but missing か
    if (text.ends_with('?') || text.ends_with('？'))
        && (text.contains("です") || text.contains("ます") || text.contains("ました"))
        && !text.contains("か?")
        && !text.contains("か？")
    {
        let stripped = text.trim_end_matches(['?', '？']);
        issues.push(GrammarIssue {
            severity: Severity::Tip,
            title: "Polite questions usually end with か".into(),
            explanation: "In polite Japanese (です/ます), add the question particle か at the end instead of relying only on a question mark.".into(),
            suggestion: format!("{stripped}か。"),
        });
    }

    // 8. Existence verbs (あります/います) or 好き with は instead of が (gentle tip)
    for pat in ["質問はあります", "しつもんはあります", "時間はあります", "じかんはあります"] {
        if text.contains(pat) {
            issues.push(GrammarIssue {
                severity: Severity::Tip,
                title: "Consider が instead of は with あります".into(),
                explanation: "Neutral statements of having/existence usually take が (e.g. 質問があります — 'I have a question'). は adds contrast.".into(),
                suggestion: text.replace(pat, &pat.replace('は', "が")),
            });
        }
    }

    GrammarReport { register, kana_preview, issues }
}

fn ends_with_plain_da(text: &str) -> bool {
    let s = text.trim_end_matches(['。', '！', '!', '？', '?', '.', ' ']);
    s.ends_with('だ') && !s.ends_with("まだ") && !s.ends_with("ただ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_polite_sentence_passes() {
        let r = check("私は日本語を勉強しています。");
        assert!(r.issues.is_empty(), "unexpected: {:?}", r.issues);
        assert_eq!(r.register, "Polite (です/ます)");
    }

    #[test]
    fn catches_wa_instead_of_ha() {
        let r = check("わたしわ学生です。");
        assert!(r.issues.iter().any(|i| i.severity == Severity::Error && i.suggestion.contains("わたしは")));
    }

    #[test]
    fn catches_masu_desu_and_i_adj_da() {
        let r1 = check("水を飲みますです。");
        assert!(r1.issues.iter().any(|i| i.suggestion.contains("飲みます。")));

        let r2 = check("これは美味しいだ。");
        assert!(r2.issues.iter().any(|i| i.suggestion.contains("美味しいです")));
    }

    #[test]
    fn catches_verb_plus_desu_and_missing_ka() {
        let r1 = check("明日行くです。");
        assert!(r1.issues.iter().any(|i| i.suggestion.contains("行きます")));

        let r2 = check("これは本です？");
        assert!(r2.issues.iter().any(|i| i.suggestion == "これは本ですか。"));
    }

    #[test]
    fn converts_romaji_and_checks() {
        let r = check("watashi wa gakusei desu");
        assert!(!r.kana_preview.is_empty());
        assert_eq!(r.register, "Polite (です/ます)");
    }
}
