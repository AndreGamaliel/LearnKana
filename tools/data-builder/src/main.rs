//! Build `dictionary.db` for LearnKana from downloaded open datasets:
//! - JMdict (`JMdict_e` XML) — EDRDG, CC BY-SA 4.0
//! - KANJIDIC2 (`kanjidic2.xml`) — EDRDG, CC BY-SA 4.0
//! - Tatoeba (`jpn_sentences.tsv`, `eng_sentences.tsv`, `links.csv`) — CC BY 2.0 FR
//!
//! Never commit raw downloaded files or generated `.db` files to git.
//! See `PC_SETUP.md` for download links and step-by-step commands.

use learnkana_core::dictionary::Dictionary;
use quick_xml::{events::Event, Reader};
use rusqlite::{params, Connection};
use std::{
    collections::HashMap,
    env,
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};
use wana_kana::ConvertJapanese;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Args {
    jmdict: Option<PathBuf>,
    kanjidic: Option<PathBuf>,
    tatoeba_jpn: Option<PathBuf>,
    tatoeba_eng: Option<PathBuf>,
    tatoeba_links: Option<PathBuf>,
    max_sentences: usize,
    out: PathBuf,
}

fn print_help() {
    println!(
        "learnkana-data-builder — build offline dictionary.db for LearnKana

USAGE:
  cargo run --release -p learnkana-data-builder -- [OPTIONS]

OPTIONS:
  --out <PATH>            Output SQLite file (default: dictionary.db)
  --jmdict <PATH>         Path to uncompressed JMdict_e XML
  --kanjidic <PATH>       Path to uncompressed kanjidic2.xml
  --tatoeba-jpn <PATH>    Path to Tatoeba Japanese sentences TSV (id\\tlang\\ttext)
  --tatoeba-eng <PATH>    Path to Tatoeba English sentences TSV (id\\tlang\\ttext)
  --tatoeba-links <PATH>  Path to Tatoeba links TSV (jpn_id\\teng_id)
  --max-sentences <N>     Max Tatoeba sentence pairs to import (default: 5000)
  --help                  Show this help message

See PC_SETUP.md for official dataset URLs and licensing details."
    );
}

fn parse_args() -> Result<Option<Args>> {
    let mut args = Args {
        jmdict: None,
        kanjidic: None,
        tatoeba_jpn: None,
        tatoeba_eng: None,
        tatoeba_links: None,
        max_sentences: 5000,
        out: PathBuf::from("dictionary.db"),
    };
    let mut it = env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--help" | "-h" => {
                print_help();
                return Ok(None);
            }
            "--out" => args.out = PathBuf::from(it.next().ok_or("missing --out value")?),
            "--jmdict" => args.jmdict = Some(PathBuf::from(it.next().ok_or("missing --jmdict")?)),
            "--kanjidic" => {
                args.kanjidic = Some(PathBuf::from(it.next().ok_or("missing --kanjidic")?))
            }
            "--tatoeba-jpn" => {
                args.tatoeba_jpn = Some(PathBuf::from(it.next().ok_or("missing --tatoeba-jpn")?))
            }
            "--tatoeba-eng" => {
                args.tatoeba_eng = Some(PathBuf::from(it.next().ok_or("missing --tatoeba-eng")?))
            }
            "--tatoeba-links" => {
                args.tatoeba_links =
                    Some(PathBuf::from(it.next().ok_or("missing --tatoeba-links")?))
            }
            "--max-sentences" => {
                args.max_sentences = it
                    .next()
                    .ok_or("missing --max-sentences")?
                    .parse()
                    .map_err(|_| "invalid --max-sentences")?;
            }
            other => return Err(format!("unknown argument: {other} (try --help)").into()),
        }
    }
    Ok(Some(args))
}

fn priority_rank(tags: &[String]) -> u32 {
    let mut best = 999_999u32;
    for t in tags {
        let r = if let Some(n) = t.strip_prefix("nf").and_then(|s| s.parse::<u32>().ok()) {
            n * 500
        } else {
            match t.as_str() {
                "ichi1" | "news1" | "spec1" => 1000,
                "ichi2" | "news2" | "spec2" => 5000,
                "gai1" => 2500,
                "gai2" => 8000,
                _ => 999_999,
            }
        };
        best = best.min(r);
    }
    best
}

/// Stream-parse JMdict XML into `words`.
pub fn import_jmdict<R: BufRead>(reader_in: R, conn: &mut Connection) -> Result<usize> {
    let mut reader = Reader::from_reader(reader_in);
    reader.config_mut().trim_text(true);
    // JMdict defines XML entity references for POS tags (e.g. &n; &v1;); keep raw text cleanly.
    reader.config_mut().expand_empty_elements = false;

    let mut buf = Vec::new();
    let mut tag = String::new();
    let mut kanji = String::new();
    let mut reading = String::new();
    let mut glosses: Vec<String> = Vec::new();
    let mut pos: Vec<String> = Vec::new();
    let mut pri: Vec<String> = Vec::new();
    let mut in_entry = false;
    let mut count = 0usize;

    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare(
            "INSERT INTO words (kanji, reading, romaji, meaning, pos, jlpt, topic, freq_rank)
             VALUES (?1, ?2, ?3, ?4, ?5, 0, '', ?6)",
        )?;

        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(e)) => {
                    let name = String::from_utf8_lossy(e.name().as_ref()).into_owned();
                    if name == "entry" {
                        in_entry = true;
                        kanji.clear();
                        reading.clear();
                        glosses.clear();
                        pos.clear();
                        pri.clear();
                    }
                    tag = name;
                }
                Ok(Event::Text(e)) if in_entry => {
                    let val = String::from_utf8_lossy(e.as_ref()).trim().to_string();
                    if val.is_empty() {
                        buf.clear();
                        continue;
                    }
                    match tag.as_str() {
                        "keb" if kanji.is_empty() => kanji = val,
                        "reb" if reading.is_empty() => reading = val,
                        "gloss" => glosses.push(val),
                        "pos" if pos.len() < 2 => {
                            let cleaned = val.trim_matches(['&', ';']).to_string();
                            if !cleaned.is_empty() {
                                pos.push(cleaned);
                            }
                        }
                        "ke_pri" | "re_pri" => pri.push(val),
                        _ => {}
                    }
                }
                Ok(Event::End(e)) => {
                    if e.name().as_ref() == b"entry" && in_entry {
                        if !reading.is_empty() && !glosses.is_empty() {
                            let romaji = reading.to_romaji();
                            let meaning = glosses.join("; ");
                            let pos_str = pos.join(", ");
                            let rank = priority_rank(&pri);
                            stmt.execute(params![kanji, reading, romaji, meaning, pos_str, rank])?;
                            count += 1;
                        }
                        in_entry = false;
                    }
                    tag.clear();
                }
                Ok(Event::Eof) => break,
                Err(e) => return Err(format!("JMdict XML error: {e}").into()),
                _ => {}
            }
            buf.clear();
        }
    }
    tx.commit()?;
    Ok(count)
}

/// Stream-parse KANJIDIC2 XML into `kanji`.
pub fn import_kanjidic<R: BufRead>(reader_in: R, conn: &mut Connection) -> Result<usize> {
    let mut reader = Reader::from_reader(reader_in);
    reader.config_mut().trim_text(true);

    let mut buf = Vec::new();
    let mut tag = String::new();
    let mut r_type = String::new();
    let mut is_en_meaning = false;
    let mut in_char = false;

    let mut literal = String::new();
    let mut meanings: Vec<String> = Vec::new();
    let mut on_r: Vec<String> = Vec::new();
    let mut kun_r: Vec<String> = Vec::new();
    let mut strokes: u8 = 0;
    let mut jlpt: u8 = 0;
    let mut count = 0usize;

    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare(
            "INSERT OR REPLACE INTO kanji (literal, meanings, on_readings, kun_readings, strokes, jlpt)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )?;

        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(e)) => {
                    let name = String::from_utf8_lossy(e.name().as_ref()).into_owned();
                    r_type.clear();
                    is_en_meaning = false;
                    if name == "character" {
                        in_char = true;
                        literal.clear();
                        meanings.clear();
                        on_r.clear();
                        kun_r.clear();
                        strokes = 0;
                        jlpt = 0;
                    } else if name == "reading" {
                        for a in e.attributes().flatten() {
                            if a.key.as_ref() == b"r_type" {
                                r_type = String::from_utf8_lossy(&a.value).into_owned();
                            }
                        }
                    } else if name == "meaning" {
                        is_en_meaning = !e.attributes().flatten().any(|a| a.key.as_ref() == b"m_lang");
                    }
                    tag = name;
                }
                Ok(Event::Text(e)) if in_char => {
                    let val = String::from_utf8_lossy(e.as_ref()).trim().to_string();
                    if val.is_empty() {
                        buf.clear();
                        continue;
                    }
                    match tag.as_str() {
                        "literal" => literal = val,
                        "meaning" if is_en_meaning => meanings.push(val),
                        "reading" if r_type == "ja_on" => on_r.push(val),
                        "reading" if r_type == "ja_kun" => kun_r.push(val),
                        "stroke_count" if strokes == 0 => {
                            strokes = val.parse().unwrap_or(0);
                        }
                        "jlpt" => {
                            // Old JLPT 4 -> N5, 3 -> N4, 2 -> N2, 1 -> N1
                            jlpt = match val.as_str() {
                                "4" => 5,
                                "3" => 4,
                                "2" => 2,
                                "1" => 1,
                                _ => 0,
                            };
                        }
                        _ => {}
                    }
                }
                Ok(Event::End(e)) => {
                    if e.name().as_ref() == b"character" && in_char {
                        if !literal.is_empty() && !meanings.is_empty() {
                            stmt.execute(params![
                                literal,
                                meanings.join("; "),
                                on_r.join(", "),
                                kun_r.join(", "),
                                strokes,
                                jlpt
                            ])?;
                            count += 1;
                        }
                        in_char = false;
                    }
                    tag.clear();
                }
                Ok(Event::Eof) => break,
                Err(e) => return Err(format!("KANJIDIC2 XML error: {e}").into()),
                _ => {}
            }
            buf.clear();
        }
    }
    tx.commit()?;
    Ok(count)
}

/// Import short Japanese–English sentence pairs from Tatoeba TSV exports.
pub fn import_tatoeba<R1: BufRead, R2: BufRead, R3: BufRead>(
    jpn_in: R1,
    eng_in: R2,
    links_in: R3,
    max_sentences: usize,
    conn: &mut Connection,
) -> Result<usize> {
    let mut jpn = HashMap::new();
    for line in jpn_in.lines() {
        let line = line?;
        let mut parts = line.splitn(3, '\t');
        let (Some(id), Some(lang), Some(text)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        if lang == "jpn" {
            let len = text.chars().count();
            if (4..=36).contains(&len) {
                jpn.insert(id.to_string(), text.trim().to_string());
            }
        }
    }

    let mut eng = HashMap::new();
    for line in eng_in.lines() {
        let line = line?;
        let mut parts = line.splitn(3, '\t');
        let (Some(id), Some(lang), Some(text)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        if lang == "eng" {
            eng.insert(id.to_string(), text.trim().to_string());
        }
    }

    let mut seen_jpn = HashMap::new();
    let mut pairs: Vec<(String, String)> = Vec::new();
    for line in links_in.lines() {
        let line = line?;
        let mut parts = line.splitn(2, '\t');
        let (Some(a), Some(b)) = (parts.next(), parts.next()) else {
            continue;
        };
        if let (Some(j), Some(e)) = (jpn.get(a), eng.get(b)) {
            if !seen_jpn.contains_key(a) {
                seen_jpn.insert(a.to_string(), ());
                pairs.push((j.clone(), e.clone()));
            }
        }
    }

    // Prefer polite sentences (です/ます) and shorter beginner-friendly ones first.
    pairs.sort_by_key(|(j, _)| {
        let polite_bonus = if j.contains("です") || j.contains("ます") || j.contains("ください") {
            0usize
        } else {
            1
        };
        (polite_bonus, j.chars().count())
    });
    pairs.truncate(max_sentences);

    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare(
            "INSERT INTO sentences (japanese, reading, romaji, english, topic, jlpt, attribution)
             VALUES (?1, ?2, ?3, ?4, 'Everyday', 5, 'Tatoeba (CC BY 2.0 FR)')",
        )?;
        for (j, e) in &pairs {
            let romaji = j.to_romaji();
            stmt.execute(params![j, j, romaji, e])?;
        }
    }
    tx.commit()?;
    Ok(pairs.len())
}

fn open_buf(path: &Path) -> Result<BufReader<File>> {
    Ok(BufReader::new(File::open(path)?))
}

fn main() -> Result<()> {
    let Some(args) = parse_args()? else {
        return Ok(());
    };
    if args.jmdict.is_none() && args.kanjidic.is_none() && args.tatoeba_jpn.is_none() {
        eprintln!("No input files specified. Run with --help for usage.");
        return Ok(());
    }
    if args.out.exists() {
        std::fs::remove_file(&args.out)?;
    }
    let mut conn = Connection::open(&args.out)?;
    Dictionary::create_schema(&conn)?;

    if let Some(p) = &args.jmdict {
        let n = import_jmdict(open_buf(p)?, &mut conn)?;
        println!("Imported {n} JMdict word entries.");
    }
    if let Some(p) = &args.kanjidic {
        let n = import_kanjidic(open_buf(p)?, &mut conn)?;
        println!("Imported {n} KANJIDIC2 kanji entries.");
    }
    if let (Some(jpn), Some(eng), Some(links)) =
        (&args.tatoeba_jpn, &args.tatoeba_eng, &args.tatoeba_links)
    {
        let n = import_tatoeba(
            open_buf(jpn)?,
            open_buf(eng)?,
            open_buf(links)?,
            args.max_sentences,
            &mut conn,
        )?;
        println!("Imported {n} Tatoeba sentence pairs.");
    }

    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('licenses', 'JMdict/KANJIDIC2: CC BY-SA 4.0 (EDRDG); Tatoeba: CC BY 2.0 FR')",
        [],
    )?;
    Dictionary::rebuild_fts(&conn)?;
    println!("Built {}", args.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parses_jmdict_kanjidic_and_tatoeba_into_working_db() {
        let dir = std::env::temp_dir().join(format!("learnkana-dbtest-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("dictionary.db");
        let mut conn = Connection::open(&db_path).unwrap();
        Dictionary::create_schema(&conn).unwrap();

        let jmdict = r#"<JMdict>
            <entry>
                <k_ele><keb>食べる</keb><ke_pri>ichi1</ke_pri></k_ele>
                <r_ele><reb>たべる</reb></r_ele>
                <sense><pos>&v1;</pos><gloss>to eat</gloss></sense>
            </entry>
            <entry>
                <r_ele><reb>ありがとう</reb><re_pri>nf01</re_pri></r_ele>
                <sense><gloss>thank you</gloss></sense>
            </entry>
        </JMdict>"#;
        assert_eq!(import_jmdict(Cursor::new(jmdict), &mut conn).unwrap(), 2);

        let kanjidic = r#"<kanjidic2>
            <character>
                <literal>日</literal>
                <misc><stroke_count>4</stroke_count><jlpt>4</jlpt></misc>
                <reading_meaning><rmgroup>
                    <reading r_type="ja_on">ニチ</reading>
                    <reading r_type="ja_kun">ひ</reading>
                    <meaning>day</meaning>
                    <meaning m_lang="fr">jour</meaning>
                </rmgroup></reading_meaning>
            </character>
        </kanjidic2>"#;
        assert_eq!(import_kanjidic(Cursor::new(kanjidic), &mut conn).unwrap(), 1);

        let jpn = "1\tjpn\tお水をください。\n2\tjpn\t猫。\n";
        let eng = "10\teng\tWater, please.\n20\teng\tCat.\n";
        let links = "1\t10\n2\t20\n";
        assert_eq!(
            import_tatoeba(
                Cursor::new(jpn),
                Cursor::new(eng),
                Cursor::new(links),
                10,
                &mut conn
            )
            .unwrap(),
            1
        );

        Dictionary::rebuild_fts(&conn).unwrap();
        drop(conn);

        // Verify LearnKana's Dictionary opens and searches the built DB cleanly.
        let dict = Dictionary::open(&db_path).unwrap();
        assert!(!dict.is_starter());
        assert_eq!(dict.word_count().unwrap(), 2);
        assert_eq!(dict.sentence_count().unwrap(), 1);
        let res = dict.search_words("taberu", 5).unwrap();
        assert_eq!(res[0].kanji, "食べる");
        let _ = std::fs::remove_dir_all(dir);
    }
}
