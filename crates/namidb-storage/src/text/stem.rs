//! Language stemmers and stop-word lists for the full-text language
//! analyzers ([`super::TextAnalyzer::Spanish`], [`super::TextAnalyzer::English`]).
//!
//! Both stemmers implement the Snowball algorithms (<https://snowballstem.org>,
//! BSD-licensed algorithm descriptions) and run on the **folded** token the
//! analyzer already produced: lowercase, accents removed. That keeps accent
//! folding working with stemming: `jubilación`, `jubilacion`, `JUBILACIONES`
//! all reach the stemmer as plain ASCII and leave it as the same stem, so a
//! query typed without accents finds text written with them and vice versa.
//!
//! **Spanish on folded input.** The Snowball Spanish suffix lists contain
//! accented suffixes (`ación`, `logía`, `ió`, `ía`, `erá`, …). Folded, most of
//! them are harmless and are kept (`acion`, `logia`, `ucion`, the `-éis`,
//! `-ían`, `-ábamos` verb endings, …). A few collide with frequent noun and
//! adjective endings once the accent is gone, and stemming them would split
//! a singular from its plural or a masculine from its feminine form
//! (`servicio`/`servicios`, `secretaria`/`secretario`, `primera`/`primero`):
//! the folded forms of `ió`, `ía`, `ías`, `aría`, `arías`, `ería`, `erías`,
//! `iría`, `irías`, `erá`, `erás`, `irá` and `irás` are therefore left to the
//! residual step, exactly as Snowball treats the unaccented spelling of those
//! words; for the same reason the residual step does not strip a final `i`
//! (Snowball's `í`), which would turn `secretarias` into `secretar` while
//! `secretaria` stays `secretari`.
//!
//! The stemmers only touch tokens made entirely of ASCII letters; numbers,
//! mixed alphanumerics, other scripts and CJK bigrams pass through unchanged.
//!
//! Changing either algorithm changes the terms an index holds: bump the
//! analyzer's [`super::TextAnalyzer::version`] so existing generations are
//! rebuilt instead of being read with the new rules.

/// Spanish stop words (the Snowball list), folded like the analyzer folds.
pub(super) const SPANISH_STOPWORDS: &[&str] = &[
    "a",
    "al",
    "algo",
    "algunas",
    "algunos",
    "ante",
    "antes",
    "como",
    "con",
    "contra",
    "cual",
    "cuando",
    "de",
    "del",
    "desde",
    "donde",
    "durante",
    "e",
    "el",
    "ella",
    "ellas",
    "ellos",
    "en",
    "entre",
    "era",
    "erais",
    "eramos",
    "eran",
    "eras",
    "eres",
    "es",
    "esa",
    "esas",
    "ese",
    "eso",
    "esos",
    "esta",
    "estaba",
    "estabais",
    "estabamos",
    "estaban",
    "estabas",
    "estad",
    "estada",
    "estadas",
    "estado",
    "estados",
    "estais",
    "estamos",
    "estan",
    "estando",
    "estar",
    "estara",
    "estaran",
    "estaras",
    "estare",
    "estareis",
    "estaremos",
    "estaria",
    "estariais",
    "estariamos",
    "estarian",
    "estarias",
    "estas",
    "este",
    "esteis",
    "estemos",
    "esten",
    "estes",
    "esto",
    "estos",
    "estoy",
    "estuve",
    "estuviera",
    "estuvierais",
    "estuvieramos",
    "estuvieran",
    "estuvieras",
    "estuvieron",
    "estuviese",
    "estuvieseis",
    "estuviesemos",
    "estuviesen",
    "estuvieses",
    "estuvimos",
    "estuviste",
    "estuvisteis",
    "estuvo",
    "fue",
    "fuera",
    "fuerais",
    "fueramos",
    "fueran",
    "fueras",
    "fueron",
    "fuese",
    "fueseis",
    "fuesemos",
    "fuesen",
    "fueses",
    "fui",
    "fuimos",
    "fuiste",
    "fuisteis",
    "ha",
    "habeis",
    "habia",
    "habiais",
    "habiamos",
    "habian",
    "habias",
    "habida",
    "habidas",
    "habido",
    "habidos",
    "habiendo",
    "habra",
    "habran",
    "habras",
    "habre",
    "habreis",
    "habremos",
    "habria",
    "habriais",
    "habriamos",
    "habrian",
    "habrias",
    "han",
    "has",
    "hasta",
    "hay",
    "haya",
    "hayais",
    "hayamos",
    "hayan",
    "hayas",
    "he",
    "hemos",
    "hube",
    "hubiera",
    "hubierais",
    "hubieramos",
    "hubieran",
    "hubieras",
    "hubieron",
    "hubiese",
    "hubieseis",
    "hubiesemos",
    "hubiesen",
    "hubieses",
    "hubimos",
    "hubiste",
    "hubisteis",
    "hubo",
    "la",
    "las",
    "le",
    "les",
    "lo",
    "los",
    "me",
    "mi",
    "mia",
    "mias",
    "mio",
    "mios",
    "mis",
    "mucho",
    "muchos",
    "muy",
    "mas",
    "nada",
    "ni",
    "no",
    "nos",
    "nosotras",
    "nosotros",
    "nuestra",
    "nuestras",
    "nuestro",
    "nuestros",
    "o",
    "os",
    "otra",
    "otras",
    "otro",
    "otros",
    "para",
    "pero",
    "poco",
    "por",
    "porque",
    "que",
    "quien",
    "quienes",
    "se",
    "sea",
    "seais",
    "seamos",
    "sean",
    "seas",
    "sera",
    "seran",
    "seras",
    "sere",
    "sereis",
    "seremos",
    "seria",
    "seriais",
    "seriamos",
    "serian",
    "serias",
    "si",
    "sido",
    "siendo",
    "sin",
    "sobre",
    "sois",
    "somos",
    "son",
    "soy",
    "su",
    "sus",
    "suya",
    "suyas",
    "suyo",
    "suyos",
    "tambien",
    "tanto",
    "te",
    "tendra",
    "tendran",
    "tendras",
    "tendre",
    "tendreis",
    "tendremos",
    "tendria",
    "tendriais",
    "tendriamos",
    "tendrian",
    "tendrias",
    "tened",
    "teneis",
    "tenemos",
    "tenga",
    "tengais",
    "tengamos",
    "tengan",
    "tengas",
    "tengo",
    "tenia",
    "teniais",
    "teniamos",
    "tenian",
    "tenias",
    "tenida",
    "tenidas",
    "tenido",
    "tenidos",
    "teniendo",
    "ti",
    "tiene",
    "tienen",
    "tienes",
    "todo",
    "todos",
    "tu",
    "tus",
    "tuve",
    "tuviera",
    "tuvierais",
    "tuvieramos",
    "tuvieran",
    "tuvieras",
    "tuvieron",
    "tuviese",
    "tuvieseis",
    "tuviesemos",
    "tuviesen",
    "tuvieses",
    "tuvimos",
    "tuviste",
    "tuvisteis",
    "tuvo",
    "tuya",
    "tuyas",
    "tuyo",
    "tuyos",
    "un",
    "una",
    "uno",
    "unos",
    "vosotras",
    "vosotros",
    "vuestra",
    "vuestras",
    "vuestro",
    "vuestros",
    "y",
    "ya",
    "yo",
];

/// English stop words (the Snowball list, apostrophe forms omitted: the
/// tokenizer splits on apostrophes).
pub(super) const ENGLISH_STOPWORDS: &[&str] = &[
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "ought",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "with",
    "would",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
];

/// `true` when `word` is in `list`.
pub(super) fn is_stopword(list: &'static [&'static str], word: &str) -> bool {
    // The lists are short; a linear scan of byte-equal candidates costs less
    // than building a set per call and needs no global state.
    word.len() <= 12 && list.contains(&word)
}

/// `true` when the stemmers may rewrite `token`: ASCII letters only.
pub(super) fn stemmable(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|b| b.is_ascii_lowercase())
}

/// Every ending the stemmer of a language removes or rewrites, spelled as it
/// appears in a word (folded): what a typed prefix may be the beginning of.
/// Used by the prefix completion of `parse_query_with`; a superset is
/// harmless there (it only yields stems of further words that start with the
/// typed prefix), a missing ending only loses that completion. Built once.
pub(super) fn completion_suffixes(spanish: bool) -> &'static [String] {
    static SPANISH: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    static ENGLISH: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    if spanish {
        SPANISH.get_or_init(spanish_completion_suffixes)
    } else {
        ENGLISH.get_or_init(english_completion_suffixes)
    }
}

fn spanish_completion_suffixes() -> Vec<String> {
    let mut out = std::collections::BTreeSet::new();
    let lists: [&[&str]; 14] = [
        ES_PRONOUNS,
        ES_STEP1_DELETE,
        ES_STEP1_IC,
        ES_STEP1_LOG,
        ES_STEP1_U,
        ES_STEP1_ENTE,
        ES_STEP1_AMENTE,
        ES_STEP1_MENTE,
        ES_STEP1_IDAD,
        ES_STEP1_IV,
        ES_STEP2A,
        ES_STEP2B_GU,
        ES_STEP2B_DELETE,
        &["os", "a", "o", "e", "iendo", "ando", "ar", "er", "ir", "yendo"],
    ];
    for list in lists {
        out.extend(list.iter().map(|s| (*s).to_owned()));
    }
    // Step-1 endings that take a further ending off before them.
    for s in ES_STEP1_IC {
        out.insert(format!("ic{s}"));
    }
    for s in ES_STEP1_IDAD {
        for before in ["abil", "ic", "iv"] {
            out.insert(format!("{before}{s}"));
        }
    }
    for s in ES_STEP1_IV {
        out.insert(format!("at{s}"));
    }
    for before in ["iv", "ativ", "os", "ic", "ad"] {
        out.insert(format!("{before}amente"));
    }
    for before in ["ante", "able", "ible"] {
        out.insert(format!("{before}mente"));
    }
    // A verb ending followed by an attached pronoun.
    for verb in ["iendo", "ando", "ar", "er", "ir"] {
        for pronoun in ES_PRONOUNS {
            out.insert(format!("{verb}{pronoun}"));
        }
    }
    out.into_iter().collect()
}

fn english_completion_suffixes() -> Vec<String> {
    let mut internal = std::collections::BTreeSet::new();
    internal.extend(
        [
            "sses", "ied", "ies", "s", "us", "ss", "eed", "eedly", "ed", "edly", "ing", "ingly",
            "y", "e", "l", "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
            "ment", "ent", "ism", "ate", "iti", "ous", "ive", "ize", "ion",
        ]
        .map(str::to_owned),
    );
    for (suffix, _) in EN_STEP2_RULES.iter().chain(EN_STEP3_RULES) {
        internal.insert((*suffix).to_owned());
    }
    // Surface spellings: a stem-internal `i` is a `y` or `ies` in the word
    // (`aliti` ← `ality`/`alities`, `li` ← `ly`), and each ending may carry
    // a plural or verb `s`.
    let mut out = std::collections::BTreeSet::new();
    for suffix in internal {
        if let Some(head) = suffix.strip_suffix('i') {
            out.insert(format!("{head}y"));
            out.insert(format!("{head}ies"));
        }
        out.insert(format!("{suffix}s"));
        out.insert(suffix);
    }
    out.into_iter().collect()
}

// ───────────────────────────── helpers ──────────────────────────────────

fn ends_with(w: &[u8], suffix: &str) -> bool {
    w.ends_with(suffix.as_bytes())
}

/// The longest of `suffixes` that `w` ends with.
fn longest<'a>(w: &[u8], suffixes: &[&'a str]) -> Option<&'a str> {
    suffixes
        .iter()
        .copied()
        .filter(|s| ends_with(w, s))
        .max_by_key(|s| s.len())
}

/// The longest of `suffixes` that `w` ends with and that starts at or after
/// `limit` (a suffix search restricted to a region, Snowball `setlimit`).
fn longest_in<'a>(w: &[u8], suffixes: &[&'a str], limit: usize) -> Option<&'a str> {
    suffixes
        .iter()
        .copied()
        .filter(|s| ends_with(w, s) && w.len() - s.len() >= limit)
        .max_by_key(|s| s.len())
}

fn replace_suffix(w: &mut Vec<u8>, suffix_len: usize, with: &str) {
    let keep = w.len() - suffix_len;
    w.truncate(keep);
    w.extend_from_slice(with.as_bytes());
}

/// Snowball R1/R2 start: the position after the first non-vowel that follows
/// a vowel, searching from `from`.
fn region_after(w: &[u8], from: usize, vowel: fn(u8) -> bool) -> usize {
    let mut i = from;
    while i < w.len() && !vowel(w[i]) {
        i += 1;
    }
    while i < w.len() && vowel(w[i]) {
        i += 1;
    }
    if i < w.len() {
        i + 1
    } else {
        w.len()
    }
}

// ───────────────────────────── Spanish ──────────────────────────────────

fn es_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

/// Snowball RV for Spanish.
fn es_rv(w: &[u8]) -> usize {
    let len = w.len();
    if len < 2 {
        return len;
    }
    if !es_vowel(w[1]) {
        // Second letter a consonant: after the next vowel.
        (2..len).find(|&i| es_vowel(w[i])).map_or(len, |i| i + 1)
    } else if es_vowel(w[0]) {
        // Two vowels: after the next consonant.
        (2..len).find(|&i| !es_vowel(w[i])).map_or(len, |i| i + 1)
    } else {
        // Consonant then vowel: after the third letter.
        len.min(3)
    }
}

const ES_PRONOUNS: &[&str] = &[
    "me", "se", "sela", "selo", "selas", "selos", "la", "le", "lo", "las", "les", "los", "nos",
];

const ES_STEP1_DELETE: &[&str] = &[
    "anza", "anzas", "ico", "ica", "icos", "icas", "ismo", "ismos", "able", "ables", "ible",
    "ibles", "ista", "istas", "oso", "osa", "osos", "osas", "amiento", "amientos", "imiento",
    "imientos",
];
const ES_STEP1_IC: &[&str] = &[
    "adora", "ador", "acion", "adoras", "adores", "aciones", "ante", "antes", "ancia", "ancias",
];
const ES_STEP1_LOG: &[&str] = &["logia", "logias"];
const ES_STEP1_U: &[&str] = &["ucion", "uciones"];
const ES_STEP1_ENTE: &[&str] = &["encia", "encias"];
const ES_STEP1_AMENTE: &[&str] = &["amente"];
const ES_STEP1_MENTE: &[&str] = &["mente"];
const ES_STEP1_IDAD: &[&str] = &["idad", "idades"];
const ES_STEP1_IV: &[&str] = &["iva", "ivo", "ivas", "ivos"];

const ES_STEP2A: &[&str] = &[
    "ya", "ye", "yan", "yen", "yeron", "yendo", "yo", "yas", "yes", "yais", "yamos",
];

/// Step 2b suffixes deleted after a `gu` keeps its `g` only.
const ES_STEP2B_GU: &[&str] = &["en", "es", "eis", "emos"];

/// Step 2b suffixes deleted outright (folded; see the module docs for the
/// accent-only endings left out).
const ES_STEP2B_DELETE: &[&str] = &[
    "arian", "aran", "aras", "ariais", "areis", "ariamos", "aremos", "ara", "are", "erian", "eran",
    "eriais", "ereis", "eriamos", "eremos", "ere", "irian", "iran", "iriais", "ireis", "iriamos",
    "iremos", "ire", "aba", "ada", "ida", "iera", "ad", "ed", "id", "ase", "iese", "aste", "iste",
    "an", "aban", "ian", "ieran", "asen", "iesen", "aron", "ieron", "ado", "ido", "ando", "iendo",
    "ar", "er", "ir", "as", "abas", "adas", "idas", "ieras", "ases", "ieses", "is", "ais", "abais",
    "iais", "arais", "ierais", "aseis", "ieseis", "asteis", "isteis", "ados", "idos", "amos",
    "abamos", "iamos", "imos", "aramos", "ieramos", "iesemos", "asemos",
];

/// Snowball Spanish stemmer over a folded, all-ASCII-lowercase word.
pub(super) fn spanish(word: &str) -> String {
    let mut w = word.as_bytes().to_vec();
    let rv = es_rv(&w);
    let r1 = region_after(&w, 0, es_vowel);
    let r2 = region_after(&w, r1, es_vowel);

    es_attached_pronoun(&mut w, rv);
    if !es_standard_suffix(&mut w, r1, r2) && !es_y_verb_suffix(&mut w, rv) {
        es_verb_suffix(&mut w, rv);
    }
    es_residual_suffix(&mut w, rv);
    // Only ASCII bytes were ever written.
    String::from_utf8(w).unwrap_or_else(|_| word.to_owned())
}

fn es_attached_pronoun(w: &mut Vec<u8>, rv: usize) {
    let Some(pronoun) = longest(w, ES_PRONOUNS) else {
        return;
    };
    let before = &w[..w.len() - pronoun.len()];
    let Some(verb) = longest(before, &["iendo", "ando", "ar", "er", "ir", "yendo"]) else {
        return;
    };
    let verb_start = before.len() - verb.len();
    if verb_start < rv {
        return;
    }
    if verb == "yendo" && (verb_start == 0 || before[verb_start - 1] != b'u') {
        return;
    }
    let keep = w.len() - pronoun.len();
    w.truncate(keep);
}

/// Step 1. Returns `true` when a suffix was removed.
fn es_standard_suffix(w: &mut Vec<u8>, r1: usize, r2: usize) -> bool {
    let groups: [&[&str]; 9] = [
        ES_STEP1_DELETE,
        ES_STEP1_IC,
        ES_STEP1_LOG,
        ES_STEP1_U,
        ES_STEP1_ENTE,
        ES_STEP1_AMENTE,
        ES_STEP1_MENTE,
        ES_STEP1_IDAD,
        ES_STEP1_IV,
    ];
    // The longest suffix of any group decides; its condition failing means
    // step 1 removed nothing (no fallback to a shorter suffix).
    let mut best: Option<(usize, &str)> = None;
    for (group, suffixes) in groups.iter().enumerate() {
        if let Some(s) = longest(w, suffixes) {
            if best.is_none_or(|(_, b)| s.len() > b.len()) {
                best = Some((group, s));
            }
        }
    }
    let Some((group, suffix)) = best else {
        return false;
    };
    let start = w.len() - suffix.len();
    match group {
        // Delete if in R2.
        0 => {
            if start < r2 {
                return false;
            }
            w.truncate(start);
        }
        // Delete if in R2; then a preceding `ic` in R2 too.
        1 => {
            if start < r2 {
                return false;
            }
            w.truncate(start);
            delete_if_in(w, "ic", r2);
        }
        2 => {
            if start < r2 {
                return false;
            }
            replace_suffix(w, suffix.len(), "log");
        }
        3 => {
            if start < r2 {
                return false;
            }
            replace_suffix(w, suffix.len(), "u");
        }
        4 => {
            if start < r2 {
                return false;
            }
            replace_suffix(w, suffix.len(), "ente");
        }
        // `amente`: delete if in R1; then `iv` (and a further `at`), or
        // `os`, `ic`, `ad`, each if in R2.
        5 => {
            if start < r1 {
                return false;
            }
            w.truncate(start);
            if let Some(s) = longest(w, &["iv", "os", "ic", "ad"]) {
                let at = w.len() - s.len();
                if at >= r2 {
                    w.truncate(at);
                    if s == "iv" {
                        delete_if_in(w, "at", r2);
                    }
                }
            }
        }
        // `mente`: delete if in R2; then `ante`, `able`, `ible` if in R2.
        6 => {
            if start < r2 {
                return false;
            }
            w.truncate(start);
            if let Some(s) = longest(w, &["ante", "able", "ible"]) {
                delete_if_in(w, s, r2);
            }
        }
        // `idad(es)`: delete if in R2; then `abil`, `ic`, `iv` if in R2.
        7 => {
            if start < r2 {
                return false;
            }
            w.truncate(start);
            if let Some(s) = longest(w, &["abil", "ic", "iv"]) {
                delete_if_in(w, s, r2);
            }
        }
        // `iva`, `ivo`, …: delete if in R2; then `at` if in R2.
        _ => {
            if start < r2 {
                return false;
            }
            w.truncate(start);
            delete_if_in(w, "at", r2);
        }
    }
    true
}

/// Delete a trailing `suffix` when it starts at or after `region`.
fn delete_if_in(w: &mut Vec<u8>, suffix: &str, region: usize) {
    if ends_with(w, suffix) && w.len() - suffix.len() >= region {
        let keep = w.len() - suffix.len();
        w.truncate(keep);
    }
}

/// Step 2a. Returns `true` when a suffix was removed.
fn es_y_verb_suffix(w: &mut Vec<u8>, rv: usize) -> bool {
    let Some(suffix) = longest_in(w, ES_STEP2A, rv) else {
        return false;
    };
    let start = w.len() - suffix.len();
    if start == 0 || w[start - 1] != b'u' {
        return false;
    }
    w.truncate(start);
    true
}

/// Step 2b.
fn es_verb_suffix(w: &mut Vec<u8>, rv: usize) {
    let gu = longest_in(w, ES_STEP2B_GU, rv);
    let plain = longest_in(w, ES_STEP2B_DELETE, rv);
    let (suffix, is_gu) = match (gu, plain) {
        (Some(g), Some(p)) if g.len() >= p.len() => (g, true),
        (_, Some(p)) => (p, false),
        (Some(g), None) => (g, true),
        (None, None) => return,
    };
    let mut start = w.len() - suffix.len();
    if is_gu && start >= 2 && &w[start - 2..start] == b"gu" {
        start -= 1;
    }
    w.truncate(start);
}

/// Step 3.
fn es_residual_suffix(w: &mut Vec<u8>, rv: usize) {
    let Some(suffix) = longest(w, &["os", "a", "o", "e"]) else {
        return;
    };
    let start = w.len() - suffix.len();
    if start < rv {
        return;
    }
    w.truncate(start);
    if suffix == "e" && start >= 2 && w[start - 1] == b'u' && w[start - 2] == b'g' && start > rv {
        w.truncate(start - 1);
    }
}

// ───────────────────────────── English ──────────────────────────────────

/// Porter2 vowels; `Y` (a consonant `y`) is not one.
fn en_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

/// A short syllable ending at `end` (exclusive): non-vowel (not w, x, Y) +
/// vowel + non-vowel, or vowel + non-vowel at the start of the word.
fn en_short_syllable_at(w: &[u8], end: usize) -> bool {
    if end >= 3 {
        let (a, b, c) = (w[end - 3], w[end - 2], w[end - 1]);
        if !en_vowel(a) && en_vowel(b) && !en_vowel(c) && !matches!(c, b'w' | b'x' | b'Y') {
            return true;
        }
    }
    end == 2 && en_vowel(w[0]) && !en_vowel(w[1])
}

const EN_EXCEPTIONS: &[(&str, &str)] = &[
    ("skis", "ski"),
    ("skies", "sky"),
    ("dying", "die"),
    ("lying", "lie"),
    ("tying", "tie"),
    ("idly", "idl"),
    ("gently", "gentl"),
    ("ugly", "ugli"),
    ("early", "earli"),
    ("only", "onli"),
    ("singly", "singl"),
    ("sky", "sky"),
    ("news", "news"),
    ("howe", "howe"),
    ("atlas", "atlas"),
    ("cosmos", "cosmos"),
    ("bias", "bias"),
    ("andes", "andes"),
];

const EN_EXCEPTIONS_AFTER_1A: &[&str] = &[
    "inning", "outing", "canning", "herring", "earring", "proceed", "exceed", "succeed",
];

/// Snowball English (Porter2) stemmer over an all-ASCII-lowercase word.
pub(super) fn english(word: &str) -> String {
    if let Some((_, stem)) = EN_EXCEPTIONS.iter().find(|(w, _)| *w == word) {
        return (*stem).to_owned();
    }
    if word.len() < 3 {
        return word.to_owned();
    }
    let mut w = word.as_bytes().to_vec();
    // Prelude: initial `y`, and `y` after a vowel, are consonants.
    if w[0] == b'y' {
        w[0] = b'Y';
    }
    for i in 1..w.len() {
        if w[i] == b'y' && en_vowel(w[i - 1]) {
            w[i] = b'Y';
        }
    }
    let p1 = ["gener", "commun", "arsen"]
        .iter()
        .find(|prefix| w.starts_with(prefix.as_bytes()))
        .map_or_else(|| region_after(&w, 0, en_vowel), |prefix| prefix.len());
    let p2 = region_after(&w, p1, en_vowel);

    en_step_1a(&mut w);
    if !EN_EXCEPTIONS_AFTER_1A
        .iter()
        .any(|e| w.as_slice() == e.as_bytes())
    {
        en_step_1b(&mut w, p1);
        en_step_1c(&mut w);
        en_step_2(&mut w, p1);
        en_step_3(&mut w, p1, p2);
        en_step_4(&mut w, p2);
        en_step_5(&mut w, p1, p2);
    }
    for b in &mut w {
        if *b == b'Y' {
            *b = b'y';
        }
    }
    String::from_utf8(w).unwrap_or_else(|_| word.to_owned())
}

fn en_step_1a(w: &mut Vec<u8>) {
    let Some(suffix) = longest(w, &["sses", "ied", "ies", "s", "us", "ss"]) else {
        return;
    };
    let len = w.len();
    match suffix {
        "sses" => replace_suffix(w, 4, "ss"),
        "ied" | "ies" => {
            if len > 4 {
                replace_suffix(w, 3, "i");
            } else {
                replace_suffix(w, 3, "ie");
            }
        }
        "s" => {
            // Delete when the part before the letter preceding the `s`
            // contains a vowel.
            if len >= 2 && w[..len - 2].iter().any(|&b| en_vowel(b)) {
                w.truncate(len - 1);
            }
        }
        _ => {}
    }
}

fn en_step_1b(w: &mut Vec<u8>, p1: usize) {
    let Some(suffix) = longest(w, &["eed", "eedly", "ed", "edly", "ing", "ingly"]) else {
        return;
    };
    let start = w.len() - suffix.len();
    if suffix == "eed" || suffix == "eedly" {
        if start >= p1 {
            replace_suffix(w, suffix.len(), "ee");
        }
        return;
    }
    if !w[..start].iter().any(|&b| en_vowel(b)) {
        return;
    }
    w.truncate(start);
    if ends_with(w, "at") || ends_with(w, "bl") || ends_with(w, "iz") {
        w.push(b'e');
    } else if w.len() >= 2
        && w[w.len() - 1] == w[w.len() - 2]
        && matches!(
            w[w.len() - 1],
            b'b' | b'd' | b'f' | b'g' | b'm' | b'n' | b'p' | b'r' | b't'
        )
    {
        w.pop();
    } else if p1 >= w.len() && en_short_syllable_at(w, w.len()) {
        w.push(b'e');
    }
}

fn en_step_1c(w: &mut [u8]) {
    let len = w.len();
    if len >= 3 && matches!(w[len - 1], b'y' | b'Y') && !en_vowel(w[len - 2]) {
        w[len - 1] = b'i';
    }
}

const EN_STEP2_RULES: &[(&str, &str)] = &[
    ("tional", "tion"),
    ("enci", "ence"),
    ("anci", "ance"),
    ("abli", "able"),
    ("entli", "ent"),
    ("izer", "ize"),
    ("ization", "ize"),
    ("ational", "ate"),
    ("ation", "ate"),
    ("ator", "ate"),
    ("alism", "al"),
    ("aliti", "al"),
    ("alli", "al"),
    ("fulness", "ful"),
    ("ousli", "ous"),
    ("ousness", "ous"),
    ("iveness", "ive"),
    ("iviti", "ive"),
    ("biliti", "ble"),
    ("bli", "ble"),
    ("ogi", "og"),
    ("fulli", "ful"),
    ("lessli", "less"),
    ("li", ""),
];

fn en_step_2(w: &mut Vec<u8>, p1: usize) {
    const RULES: &[(&str, &str)] = EN_STEP2_RULES;
    let Some(&(suffix, with)) = RULES
        .iter()
        .filter(|(s, _)| ends_with(w, s))
        .max_by_key(|(s, _)| s.len())
    else {
        return;
    };
    let start = w.len() - suffix.len();
    if start < p1 {
        return;
    }
    match suffix {
        "ogi" => {
            if start >= 1 && w[start - 1] == b'l' {
                replace_suffix(w, suffix.len(), with);
            }
        }
        "li" => {
            if start >= 1
                && matches!(
                    w[start - 1],
                    b'c' | b'd' | b'e' | b'g' | b'h' | b'k' | b'm' | b'n' | b'r' | b't'
                )
            {
                w.truncate(start);
            }
        }
        _ => replace_suffix(w, suffix.len(), with),
    }
}

const EN_STEP3_RULES: &[(&str, &str)] = &[
    ("tional", "tion"),
    ("ational", "ate"),
    ("alize", "al"),
    ("icate", "ic"),
    ("iciti", "ic"),
    ("ical", "ic"),
    ("ful", ""),
    ("ness", ""),
    ("ative", ""),
];

fn en_step_3(w: &mut Vec<u8>, p1: usize, p2: usize) {
    const RULES: &[(&str, &str)] = EN_STEP3_RULES;
    let Some(&(suffix, with)) = RULES
        .iter()
        .filter(|(s, _)| ends_with(w, s))
        .max_by_key(|(s, _)| s.len())
    else {
        return;
    };
    let start = w.len() - suffix.len();
    if start < p1 || (suffix == "ative" && start < p2) {
        return;
    }
    replace_suffix(w, suffix.len(), with);
}

fn en_step_4(w: &mut Vec<u8>, p2: usize) {
    let Some(suffix) = longest(
        w,
        &[
            "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ism",
            "ate", "iti", "ous", "ive", "ize", "ion",
        ],
    ) else {
        return;
    };
    let start = w.len() - suffix.len();
    if start < p2 {
        return;
    }
    if suffix == "ion" && !(start >= 1 && matches!(w[start - 1], b's' | b't')) {
        return;
    }
    w.truncate(start);
}

fn en_step_5(w: &mut Vec<u8>, p1: usize, p2: usize) {
    let len = w.len();
    if len == 0 {
        return;
    }
    let start = len - 1;
    match w[start] {
        b'e' => {
            if start >= p2 || (start >= p1 && !en_short_syllable_at(w, start)) {
                w.truncate(start);
            }
        }
        b'l' if start >= p2 && start >= 1 && w[start - 1] == b'l' => {
            w.truncate(start);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spanish_snowball_reference_words() {
        // Words whose Snowball stem is the same with or without accents.
        for (word, stem) in [
            ("jubilacion", "jubil"),
            ("jubilaciones", "jubil"),
            ("pension", "pension"),
            ("pensiones", "pension"),
            ("trabajadores", "trabaj"),
            ("trabajador", "trabaj"),
            ("trabajando", "trabaj"),
            ("trabajar", "trabaj"),
            ("trabajo", "trabaj"),
            ("cantando", "cant"),
            ("cantaban", "cant"),
            ("rapidamente", "rapid"),
            ("metodologia", "metodolog"),
            ("metodologias", "metodolog"),
            ("solucion", "solucion"),
            ("soluciones", "solucion"),
            ("independencia", "independent"),
            ("posibilidad", "posibil"),
            ("comprandolo", "compr"),
            ("casa", "cas"),
            ("casas", "cas"),
            ("a", "a"),
        ] {
            assert_eq!(spanish(word), stem, "{word}");
        }
    }

    #[test]
    fn spanish_folded_input_keeps_number_and_gender_together() {
        for group in [
            &["servicio", "servicios"][..],
            &["secretaria", "secretario", "secretarias", "secretarios"][..],
            &["primero", "primera", "primeros", "primeras"][..],
            &["historia", "historias"][..],
            &["beneficiario", "beneficiaria", "beneficiarios"][..],
            &["derecho", "derechos"][..],
            &["ley", "leyes"][..],
        ] {
            let stems: Vec<String> = group.iter().map(|w| spanish(w)).collect();
            assert!(
                stems.windows(2).all(|pair| pair[0] == pair[1]),
                "{group:?} -> {stems:?}"
            );
        }
    }

    #[test]
    fn english_porter2_reference_words() {
        for (word, stem) in [
            ("caresses", "caress"),
            ("ponies", "poni"),
            ("ties", "tie"),
            ("cats", "cat"),
            ("running", "run"),
            ("hoped", "hope"),
            ("agreed", "agre"),
            ("feed", "feed"),
            ("happily", "happili"),
            ("relational", "relat"),
            ("generalization", "general"),
            ("connection", "connect"),
            ("connections", "connect"),
            ("connected", "connect"),
            ("connecting", "connect"),
            ("cry", "cri"),
            ("say", "say"),
            ("skies", "sky"),
            ("news", "news"),
            ("innings", "inning"),
            ("controlling", "control"),
            ("generously", "generous"),
            ("by", "by"),
        ] {
            assert_eq!(english(word), stem, "{word}");
        }
    }

    #[test]
    fn stop_lists_are_folded_ascii() {
        for word in SPANISH_STOPWORDS.iter().chain(ENGLISH_STOPWORDS) {
            assert!(stemmable(word), "{word}");
            assert!(word.len() <= 12, "{word}");
        }
        assert!(is_stopword(SPANISH_STOPWORDS, "de"));
        assert!(!is_stopword(SPANISH_STOPWORDS, "pension"));
        assert!(is_stopword(ENGLISH_STOPWORDS, "the"));
    }
}
