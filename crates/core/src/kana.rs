//! Hiragana and katakana tables, grouped into lesson-sized chunks.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Script {
    Hiragana,
    Katakana,
}

impl Script {
    pub fn id_prefix(self) -> &'static str {
        match self {
            Script::Hiragana => "hira",
            Script::Katakana => "kata",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kana {
    pub hira: &'static str,
    pub kata: &'static str,
    /// Main (Hepburn-style) romaji.
    pub romaji: &'static str,
}

impl Kana {
    pub fn glyph(&self, script: Script) -> &'static str {
        match script {
            Script::Hiragana => self.hira,
            Script::Katakana => self.kata,
        }
    }

    /// Stable id used for SRS cards and stats, e.g. `hira:あ`.
    pub fn id(&self, script: Script) -> String {
        format!("{}:{}", script.id_prefix(), self.glyph(script))
    }

    /// Does a typed answer match? Accepts common alternative spellings.
    pub fn accepts(&self, input: &str) -> bool {
        let t = input.trim().to_lowercase();
        if t.is_empty() {
            return false;
        }
        t == self.romaji || alternatives(self.hira).contains(&t.as_str())
    }
}

/// Extra accepted spellings (Kunrei / keyboard style), keyed by the hiragana glyph.
fn alternatives(hira: &str) -> &'static [&'static str] {
    match hira {
        "し" => &["si"],
        "ち" => &["ti"],
        "つ" => &["tu"],
        "ふ" => &["hu"],
        "じ" => &["zi"],
        "ぢ" => &["ji", "zi"],
        "づ" => &["zu"],
        "を" => &["o"],
        "ん" => &["nn", "n'"],
        "しゃ" => &["sya"],
        "しゅ" => &["syu"],
        "しょ" => &["syo"],
        "ちゃ" => &["tya"],
        "ちゅ" => &["tyu"],
        "ちょ" => &["tyo"],
        "じゃ" => &["zya", "jya"],
        "じゅ" => &["zyu", "jyu"],
        "じょ" => &["zyo", "jyo"],
        _ => &[],
    }
}

pub struct KanaGroup {
    pub name: &'static str,
    pub kana: Vec<Kana>,
}

/// `(group name, "hiragana katakana romaji, ...")`. Order is the teaching order.
const DATA: &[(&str, &str)] = &[
    ("Vowels", "あ ア a, い イ i, う ウ u, え エ e, お オ o"),
    ("K", "か カ ka, き キ ki, く ク ku, け ケ ke, こ コ ko"),
    ("S", "さ サ sa, し シ shi, す ス su, せ セ se, そ ソ so"),
    ("T", "た タ ta, ち チ chi, つ ツ tsu, て テ te, と ト to"),
    ("N", "な ナ na, に ニ ni, ぬ ヌ nu, ね ネ ne, の ノ no"),
    ("H", "は ハ ha, ひ ヒ hi, ふ フ fu, へ ヘ he, ほ ホ ho"),
    ("M", "ま マ ma, み ミ mi, む ム mu, め メ me, も モ mo"),
    ("Y", "や ヤ ya, ゆ ユ yu, よ ヨ yo"),
    ("R", "ら ラ ra, り リ ri, る ル ru, れ レ re, ろ ロ ro"),
    ("W and N", "わ ワ wa, を ヲ wo, ん ン n"),
    ("G", "が ガ ga, ぎ ギ gi, ぐ グ gu, げ ゲ ge, ご ゴ go"),
    ("Z", "ざ ザ za, じ ジ ji, ず ズ zu, ぜ ゼ ze, ぞ ゾ zo"),
    ("D", "だ ダ da, ぢ ヂ di, づ ヅ du, で デ de, ど ド do"),
    ("B", "ば バ ba, び ビ bi, ぶ ブ bu, べ ベ be, ぼ ボ bo"),
    ("P", "ぱ パ pa, ぴ ピ pi, ぷ プ pu, ぺ ペ pe, ぽ ポ po"),
    ("KY and GY", "きゃ キャ kya, きゅ キュ kyu, きょ キョ kyo, ぎゃ ギャ gya, ぎゅ ギュ gyu, ぎょ ギョ gyo"),
    ("SH and J", "しゃ シャ sha, しゅ シュ shu, しょ ショ sho, じゃ ジャ ja, じゅ ジュ ju, じょ ジョ jo"),
    ("CH and NY", "ちゃ チャ cha, ちゅ チュ chu, ちょ チョ cho, にゃ ニャ nya, にゅ ニュ nyu, にょ ニョ nyo"),
    ("HY, BY, PY", "ひゃ ヒャ hya, ひゅ ヒュ hyu, ひょ ヒョ hyo, びゃ ビャ bya, びゅ ビュ byu, びょ ビョ byo, ぴゃ ピャ pya, ぴゅ ピュ pyu, ぴょ ピョ pyo"),
    ("MY and RY", "みゃ ミャ mya, みゅ ミュ myu, みょ ミョ myo, りゃ リャ rya, りゅ リュ ryu, りょ リョ ryo"),
];

pub fn groups() -> &'static [KanaGroup] {
    static GROUPS: OnceLock<Vec<KanaGroup>> = OnceLock::new();
    GROUPS.get_or_init(|| {
        DATA.iter()
            .map(|(name, body)| KanaGroup {
                name,
                kana: body
                    .split(", ")
                    .map(|entry| {
                        let mut it = entry.split(' ');
                        Kana {
                            hira: it.next().expect("hiragana"),
                            kata: it.next().expect("katakana"),
                            romaji: it.next().expect("romaji"),
                        }
                    })
                    .collect(),
            })
            .collect()
    })
}

/// Number of lesson groups (rows).
pub fn total_groups() -> usize {
    groups().len()
}

/// All kana from the first `n` groups.
pub fn first_groups(n: usize) -> Vec<Kana> {
    groups().iter().take(n).flat_map(|g| g.kana.iter().copied()).collect()
}

/// Look up a kana by its stable id (e.g. `hira:あ` or `kata:ア`).
pub fn from_id(id: &str) -> Option<(Script, Kana)> {
    let (prefix, glyph) = id.split_once(':')?;
    let script = match prefix {
        "hira" => Script::Hiragana,
        "kata" => Script::Katakana,
        _ => return None,
    };
    for g in groups() {
        for &k in &g.kana {
            if k.glyph(script) == glyph {
                return Some((script, k));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_are_right() {
        let all = first_groups(usize::MAX);
        // 46 basic + 25 dakuten/handakuten + 33 combos
        assert_eq!(all.len(), 46 + 25 + 33);
        assert_eq!(groups()[0].kana.len(), 5);
    }

    #[test]
    fn ids_are_unique() {
        let all = first_groups(usize::MAX);
        let mut ids: Vec<String> = all.iter().map(|k| k.id(Script::Hiragana)).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), all.len());
    }

    #[test]
    fn from_id_roundtrips() {
        let k = groups()[0].kana[0];
        assert_eq!(from_id(&k.id(Script::Hiragana)), Some((Script::Hiragana, k)));
        assert_eq!(from_id(&k.id(Script::Katakana)), Some((Script::Katakana, k)));
        assert_eq!(from_id("unknown:あ"), None);
        assert_eq!(from_id("hira:nope"), None);
    }

    #[test]
    fn typed_answers() {
        let si = groups()[2].kana[1];
        assert!(si.accepts("shi") && si.accepts(" SI "));
        assert!(!si.accepts("sa") && !si.accepts(""));
        let wo = groups()[9].kana[1];
        assert!(wo.accepts("wo") && wo.accepts("o"));
    }
}
