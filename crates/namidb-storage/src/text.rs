//! Shared BM25 text-scoring primitives.
//!
//! These pure functions are the common ground between two consumers that must
//! agree exactly on tokenization and the scoring formula:
//!
//! - the `bm25` Cypher scalar and the `CALL search.bm25` procedure in
//!   `namidb-query`, which scan a label's text property at query time; and
//! - the persistent full-text index (`sst::text`, feature `text-index`), which
//!   precomputes postings + corpus statistics during compaction and scores
//!   queries against them.
//!
//! Keeping the math here (rather than duplicated across the storage/query
//! boundary) guarantees the index and the flat scan return identical scores for
//! the same corpus. The same goes for the query **syntax**: [`parse_query`]
//! turns a raw query string into a [`TextQuery`] — quoted phrases (adjacency
//! constraints), trailing-`*` prefixes (bounded vocabulary expansion), plain
//! bag-of-words terms — that both consumers interpret with the same rules.
//!
//! **The BM25 model.** For query term `t` in document `d`:
//!
//! ```text
//! score(d, t) = idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 - b + b·|d|/avgdl))
//! idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
//! ```
//!
//! with `k1 = 1.5`, `b = 0.75`, `N` the document count, `df(t)` the number of
//! documents containing `t`, and `avgdl` the average document length. The `+1`
//! inside the IDF log is the Lucene form that keeps IDF non-negative.
//!
//! **Analyzers.** Every index and query names a [`TextAnalyzer`]. The default,
//! [`TextAnalyzer::Folded`], applies Unicode compatibility decomposition
//! (NFKD), drops the generic combining diacritics it exposes and lowercases,
//! so `jubilación`, `jubilacion` and `JUBILACIÓN` are one term.
//! [`TextAnalyzer::Exact`] is the lowercase-only analyzer every index created
//! before 3.5.2 was built with; such an index keeps answering with it until it
//! is rebuilt, and an index can opt into it explicitly. Index and query must
//! use the same analyzer: the catalog signature of a search generation covers
//! the analyzer version, so a generation can never be read with another one.
//! The language analyzers ([`TextAnalyzer::Spanish`], [`TextAnalyzer::English`],
//! optionally dropping stop words) fold like the default and then stem each
//! folded token with the Snowball stemmer of their language; an index that
//! uses one raises the namespace's storage format (see [`crate::format`]).

use std::collections::{BTreeSet, HashMap};
use std::convert::Infallible;

use serde::{Deserialize, Serialize};

/// BM25 `k1` — term-frequency saturation point.
pub const K1: f64 = 1.5;
/// BM25 `b` — field-length normalization strength.
pub const B: f64 = 0.75;

/// Cap on how many vocabulary terms one `foo*` prefix pattern may expand to:
/// the lexicographically-first N matching terms, picked identically on the
/// index path (postings `BTreeMap` range) and the flat scan (sorted corpus
/// vocabulary), so both paths score the same expansion. Bounded so a short
/// prefix over a large vocabulary cannot blow one query up into thousands of
/// scored terms.
pub const PREFIX_EXPANSION_LIMIT: usize = 64;

/// How text is turned into terms, identically at index and at query time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextAnalyzer {
    /// Unicode lowercasing only: `jubilación` and `jubilacion` are distinct
    /// terms. The analyzer of every full-text index created before 3.5.2.
    Exact,
    /// Unicode NFKD, generic combining diacritics removed, lowercased, plus a
    /// few Latin letters that have no decomposition (`ß`→`ss`, `œ`→`oe`,
    /// `ø`→`o`, …): accent- and case-insensitive matching. Also accepted as
    /// `standard`.
    #[default]
    Folded,
    /// [`TextAnalyzer::Folded`] followed by the Snowball Spanish stemmer:
    /// `pensión`, `pensiones`, `PENSION` share a term, as do `trabajar`,
    /// `trabajando`, `trabajadores`.
    Spanish,
    /// [`TextAnalyzer::Spanish`] that also drops Spanish stop words.
    SpanishStopwords,
    /// [`TextAnalyzer::Folded`] followed by the Snowball English (Porter2)
    /// stemmer.
    English,
    /// [`TextAnalyzer::English`] that also drops English stop words.
    EnglishStopwords,
}

/// Turn the `NAMIDB_TEXT_LANGUAGE_ANALYZERS=0` escape hatch into a check:
/// with it, `CREATE FULLTEXT INDEX … OPTIONS {analyzer: 'spanish'}` (or
/// `'english'`) is refused, so a namespace never gains an index that needs a
/// 3.6 reader. Indexes that already use one keep serving.
pub fn language_analyzers_enabled() -> bool {
    !matches!(
        std::env::var("NAMIDB_TEXT_LANGUAGE_ANALYZERS").as_deref(),
        Ok("0") | Ok("false") | Ok("off")
    )
}

static LANGUAGE_ANALYZER_QUERIES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Full-text queries parsed with a language (stemming) analyzer since start.
pub fn language_analyzer_queries() -> u64 {
    LANGUAGE_ANALYZER_QUERIES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Stop-word list and stemmer of a language analyzer.
type LanguageRules = (&'static [&'static str], fn(&str) -> String);

impl TextAnalyzer {
    /// Every analyzer name a user may give, for diagnostics.
    pub const NAMES: [&'static str; 5] = ["folded", "standard", "exact", "spanish", "english"];

    /// Stable analyzer version mixed into search catalog signatures.
    /// `Exact` keeps the historical version 1 so that generations built
    /// before analyzers were selectable stay valid. A change to a stemmer or
    /// a stop list must bump its version.
    pub const fn version(self) -> u16 {
        match self {
            TextAnalyzer::Exact => 1,
            TextAnalyzer::Folded => 2,
            TextAnalyzer::Spanish => 3,
            TextAnalyzer::SpanishStopwords => 4,
            TextAnalyzer::English => 5,
            TextAnalyzer::EnglishStopwords => 6,
        }
    }

    /// The user-facing name (`OPTIONS {analyzer: '…'}`); the stop-word
    /// variants share their language's name (see [`Self::stopwords`]).
    pub const fn as_str(self) -> &'static str {
        match self {
            TextAnalyzer::Exact => "exact",
            TextAnalyzer::Folded => "folded",
            TextAnalyzer::Spanish | TextAnalyzer::SpanishStopwords => "spanish",
            TextAnalyzer::English | TextAnalyzer::EnglishStopwords => "english",
        }
    }

    /// Parse a user-facing analyzer name, case-insensitively. `standard` is
    /// the folded analyzer.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "folded" | "standard" => Some(TextAnalyzer::Folded),
            "exact" => Some(TextAnalyzer::Exact),
            "spanish" => Some(TextAnalyzer::Spanish),
            "english" => Some(TextAnalyzer::English),
            _ => None,
        }
    }

    /// `true` for the stemming analyzers. An index with one needs a reader
    /// of storage format [`crate::format::TEXT_LANGUAGE_ANALYZER_FORMAT`].
    pub const fn is_language(self) -> bool {
        !matches!(self, TextAnalyzer::Exact | TextAnalyzer::Folded)
    }

    /// `true` when stop words are dropped.
    pub const fn stopwords(self) -> bool {
        matches!(
            self,
            TextAnalyzer::SpanishStopwords | TextAnalyzer::EnglishStopwords
        )
    }

    /// This analyzer with stop-word removal on or off. `None` when asked to
    /// drop stop words from an analyzer without a language.
    pub const fn with_stopwords(self, on: bool) -> Option<Self> {
        Some(match (self, on) {
            (TextAnalyzer::Spanish | TextAnalyzer::SpanishStopwords, true) => {
                TextAnalyzer::SpanishStopwords
            }
            (TextAnalyzer::Spanish | TextAnalyzer::SpanishStopwords, false) => {
                TextAnalyzer::Spanish
            }
            (TextAnalyzer::English | TextAnalyzer::EnglishStopwords, true) => {
                TextAnalyzer::EnglishStopwords
            }
            (TextAnalyzer::English | TextAnalyzer::EnglishStopwords, false) => {
                TextAnalyzer::English
            }
            (other, false) => other,
            (_, true) => return None,
        })
    }

    /// The analyzer the tokens are folded with before any stemming.
    const fn base(self) -> TextAnalyzer {
        match self {
            TextAnalyzer::Exact => TextAnalyzer::Exact,
            _ => TextAnalyzer::Folded,
        }
    }

    /// Stop-word list and stemmer of a language analyzer.
    fn language_rules(self) -> Option<LanguageRules> {
        match self {
            TextAnalyzer::Spanish | TextAnalyzer::SpanishStopwords => {
                Some((stem::SPANISH_STOPWORDS, stem::spanish))
            }
            TextAnalyzer::English | TextAnalyzer::EnglishStopwords => {
                Some((stem::ENGLISH_STOPWORDS, stem::english))
            }
            TextAnalyzer::Exact | TextAnalyzer::Folded => None,
        }
    }
}

mod stem;

/// A folded token after the language step of `analyzer`: `None` when it is
/// a stop word that `analyzer` drops, else the token, stemmed when the
/// analyzer has a stemmer. `keep_stopword` keeps stop words (a `foo*`
/// prefix the user typed is never dropped).
fn language_token(
    analyzer: TextAnalyzer,
    token: &str,
    keep_stopword: bool,
) -> Option<std::borrow::Cow<'_, str>> {
    let Some((stopwords, stemmer)) = analyzer.language_rules() else {
        return Some(std::borrow::Cow::Borrowed(token));
    };
    if !keep_stopword && analyzer.stopwords() && stem::is_stopword(stopwords, token) {
        return None;
    }
    if stem::stemmable(token) {
        Some(std::borrow::Cow::Owned(stemmer(token)))
    } else {
        Some(std::borrow::Cow::Borrowed(token))
    }
}

impl std::fmt::Display for TextAnalyzer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Generic combining diacritics: the marks NFKD splits off Latin, Greek and
/// Cyrillic letters. Script-specific marks (Devanagari vowel signs, Hebrew
/// points, Thai tone marks, …) are deliberately kept: they are part of the
/// word, not an accent on it.
fn is_generic_diacritic(c: char) -> bool {
    matches!(c as u32,
        0x0300..=0x036F     // Combining Diacritical Marks
        | 0x1AB0..=0x1AFF   // Combining Diacritical Marks Extended
        | 0x1DC0..=0x1DFF   // Combining Diacritical Marks Supplement
        | 0x20D0..=0x20FF   // Combining Diacritical Marks for Symbols
        | 0xFE20..=0xFE2F   // Combining Half Marks
    )
}

/// Characters NFKD must not touch: decomposing Hangul syllables into jamo or
/// kana into base + voicing mark would change the CJK bigram segmentation.
fn keep_undecomposed(c: char) -> bool {
    is_cjk(c) || matches!(c as u32, 0x1100..=0x11FF | 0x3130..=0x318F | 0xFF61..=0xFFDC)
}

/// A word character for the folded analyzer: alphanumeric, or a combining
/// mark that survived folding (it belongs to its base letter, so it must not
/// split the word the way it did under the exact analyzer).
fn is_folded_word_char(c: char) -> bool {
    c.is_alphanumeric() || unicode_normalization::char::is_combining_mark(c)
}

/// Push the folded form of one already-lowercased, non-diacritic character.
fn push_folded_letter(c: char, push: &mut impl FnMut(char)) {
    match c {
        'ß' => {
            push('s');
            push('s');
        }
        'æ' => {
            push('a');
            push('e');
        }
        'œ' => {
            push('o');
            push('e');
        }
        'þ' => {
            push('t');
            push('h');
        }
        'ø' => push('o'),
        'ł' => push('l'),
        'ŀ' => push('l'),
        'đ' | 'ð' => push('d'),
        'ħ' => push('h'),
        'ı' => push('i'),
        'ς' => push('σ'),
        other => push(other),
    }
}

/// Fold one input character into zero or more output characters
/// (NFKD → drop generic diacritics → lowercase → letter table).
fn fold_char(c: char, push: &mut impl FnMut(char)) {
    if c.is_ascii() {
        push(c.to_ascii_lowercase());
        return;
    }
    if keep_undecomposed(c) {
        for lower in c.to_lowercase() {
            push(lower);
        }
        return;
    }
    unicode_normalization::char::decompose_compatible(c, |decomposed| {
        if is_generic_diacritic(decomposed) {
            return;
        }
        for lower in decomposed.to_lowercase() {
            if !is_generic_diacritic(lower) {
                push_folded_letter(lower, push);
            }
        }
    });
}

/// The folded form of `text` (no segmentation): what the folded analyzer
/// compares. Exposed for callers that fold a single value outside the
/// tokenizer, e.g. a test or a diagnostic.
pub fn fold_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        fold_char(c, &mut |folded| out.push(folded));
    }
    out
}

/// A parsed full-text query: quoted phrases (position-adjacency required),
/// trailing-`*` prefixes (expanded over the corpus vocabulary), and plain
/// bag-of-words terms. Produced by [`parse_query`], consumed by both the
/// persistent index and the flat-scan fallback so their semantics agree.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TextQuery {
    /// The analyzer the terms below were produced with. An index answers a
    /// query only when it was built with the same analyzer.
    pub analyzer: TextAnalyzer,
    /// Distinct plain terms, sorted — ordinary bag-of-words BM25.
    pub terms: Vec<String>,
    /// Quoted phrases as token sequences. A document must contain every
    /// phrase's tokens at adjacent token positions (a hard constraint on
    /// candidacy); a passing document then scores the phrase's tokens as
    /// ordinary BM25 terms — adjacency gates candidacy, it does not change
    /// the scoring formula.
    pub phrases: Vec<Vec<String>>,
    /// Distinct lowercased prefixes from trailing-`*` patterns, sorted. Each
    /// expands to at most [`PREFIX_EXPANSION_LIMIT`] vocabulary terms scored
    /// normally.
    pub prefixes: Vec<String>,
}

impl TextQuery {
    /// A plain bag-of-words query over pre-tokenized terms (no phrases or
    /// prefixes; duplicates collapse) — the historical search entry point.
    pub fn from_terms(terms: &[String]) -> Self {
        let set: BTreeSet<String> = terms.iter().cloned().collect();
        Self {
            terms: set.into_iter().collect(),
            ..Default::default()
        }
    }

    /// `true` when nothing was parsed — there is nothing to search for.
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty() && self.phrases.is_empty() && self.prefixes.is_empty()
    }

    /// Distinct sorted scored terms before prefix expansion: the plain terms
    /// plus every phrase token. Sorted so both consumers sum per-term score
    /// contributions in the same order (bit-identical floats).
    pub fn base_terms(&self) -> BTreeSet<&str> {
        let mut out: BTreeSet<&str> = self.terms.iter().map(String::as_str).collect();
        for phrase in &self.phrases {
            for t in phrase {
                out.insert(t);
            }
        }
        out
    }
}

/// Parse a raw query string into [`TextQuery`] syntax:
///
/// - `"..."` — a quoted span is a **phrase**: its tokens (via [`tokenize`],
///   so a CJK span becomes adjacent bigrams) must appear at adjacent token
///   positions in a document. A single-token phrase degrades to a required
///   containment constraint. `*` inside quotes is ordinary punctuation. An
///   unclosed quote runs to the end of the string.
/// - `foo*` — a `*` immediately after an alphanumeric run marks the run's
///   **last** emitted token as a prefix pattern (for a Latin word, the word
///   itself; earlier tokens of the run stay plain terms). A `*` not preceded
///   by an alphanumeric character is ignored.
/// - everything else — plain bag-of-words terms.
///
/// A query with no `"` and no `*` parses to plain terms only, keeping the
/// historical bag-of-words behaviour untouched.
pub fn parse_query(query: &str) -> TextQuery {
    parse_query_with(TextAnalyzer::default(), query)
}

/// [`parse_query`] with an explicit analyzer: the one the index that will
/// answer the query was built with.
pub fn parse_query_with(analyzer: TextAnalyzer, query: &str) -> TextQuery {
    let mut terms: BTreeSet<String> = BTreeSet::new();
    let mut phrases: Vec<Vec<String>> = Vec::new();
    let mut prefixes: BTreeSet<String> = BTreeSet::new();

    if analyzer.is_language() {
        LANGUAGE_ANALYZER_QUERIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let mut in_quotes = false;
    for span in query.split('"') {
        if in_quotes {
            let tokens = tokenize_with(analyzer, span);
            if !tokens.is_empty() {
                phrases.push(tokens);
            }
        } else {
            match analyzer.base() {
                TextAnalyzer::Exact => parse_unquoted_span(
                    analyzer,
                    span,
                    char::is_alphanumeric,
                    &mut terms,
                    &mut prefixes,
                ),
                _ => parse_unquoted_span(
                    analyzer,
                    &fold_text(span),
                    is_folded_word_char,
                    &mut terms,
                    &mut prefixes,
                ),
            }
        }
        in_quotes = !in_quotes;
    }

    TextQuery {
        analyzer,
        terms: terms.into_iter().collect(),
        phrases,
        prefixes: prefixes.into_iter().collect(),
    }
}

/// Split one unquoted span into plain terms and trailing-`*` prefixes. A
/// folded span arrives already folded; combining marks that survive folding
/// stay inside their word, exactly as [`tokenize_with`] keeps them. A
/// language analyzer stems terms and prefixes alike (the vocabulary holds
/// stems, and the stem of a typed prefix is a prefix of the stems of the
/// words it starts) and drops stop-word terms, never a typed prefix.
fn parse_unquoted_span(
    analyzer: TextAnalyzer,
    span: &str,
    is_word: fn(char) -> bool,
    terms: &mut BTreeSet<String>,
    prefixes: &mut BTreeSet<String>,
) {
    let mut flush = |run: &mut String, starred: bool| {
        if run.is_empty() {
            return;
        }
        let mut tokens = Vec::new();
        emit_segment_tokens(run, &mut tokens);
        run.clear();
        if starred {
            if let Some(last) = tokens.pop() {
                if let Some(prefix) = language_token(analyzer, &last, true) {
                    prefixes.insert(prefix.into_owned());
                }
            }
        }
        terms.extend(
            tokens
                .iter()
                .filter_map(|token| language_token(analyzer, token, false))
                .map(std::borrow::Cow::into_owned),
        );
    };
    let mut run = String::new();
    for c in span.chars() {
        if is_word(c) {
            run.push(c);
        } else {
            flush(&mut run, c == '*');
        }
    }
    flush(&mut run, false);
}

/// `true` when `phrase` (a non-empty token sequence) occurs at adjacent token
/// positions in `tokens` — the flat-scan side of the phrase constraint. The
/// persistent index answers the same question from stored posting positions;
/// both operate on the offsets of [`tokenize`]-emitted tokens (CJK bigrams
/// included), so they agree exactly.
pub fn contains_phrase(tokens: &[String], phrase: &[String]) -> bool {
    if phrase.is_empty() {
        return true;
    }
    if tokens.len() < phrase.len() {
        return false;
    }
    tokens.windows(phrase.len()).any(|w| w == phrase)
}

/// `true` for scripts written without spaces between words (CJK ideographs,
/// kana, Hangul), where whitespace/punctuation splitting yields one giant token.
/// Such runs are indexed as overlapping bigrams instead (the Lucene CJKAnalyzer
/// approach: dictionary-free, and symmetric between index and query).
fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x3040..=0x30FF   // Hiragana + Katakana
        | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0xAC00..=0xD7AF // Hangul syllables
        | 0x20000..=0x2A6DF // CJK Unified Ideographs Extension B
    )
}

/// Visit lowercased tokens one at a time, stopping immediately if `visitor`
/// returns an error.
///
/// Unlike [`tokenize`], this never retains a document-sized token vector. It
/// also walks CJK runs with a rolling two-character window, so a giant CJK
/// segment does not first become a `Vec<char>`. The callback's `&str` is valid
/// only for the duration of that callback.
pub fn try_visit_tokens<E>(
    text: &str,
    visitor: impl FnMut(&str) -> Result<(), E>,
) -> Result<usize, E> {
    try_visit_tokens_with(TextAnalyzer::default(), text, visitor)
}

/// [`try_visit_tokens`] with an explicit analyzer.
pub fn try_visit_tokens_with<E>(
    analyzer: TextAnalyzer,
    text: &str,
    visitor: impl FnMut(&str) -> Result<(), E>,
) -> Result<usize, E> {
    if analyzer.is_language() {
        return try_visit_language_tokens(analyzer, text, visitor);
    }
    // ASCII text folds to its ASCII lowercase and has no combining marks, so
    // both analyzers produce exactly the lowercase-only tokens.
    match analyzer {
        TextAnalyzer::Folded if !text.is_ascii() => try_visit_folded_tokens(text, visitor),
        _ => try_visit_exact_tokens(text, visitor),
    }
}

/// A language analyzer: the folded tokens, stop words dropped when the
/// analyzer drops them, then stemmed. Returns the tokens it emitted (the
/// document length BM25 sees), so a dropped stop word neither scores nor
/// counts, and phrase positions are those of the emitted tokens on both the
/// index and the query side.
fn try_visit_language_tokens<E>(
    analyzer: TextAnalyzer,
    text: &str,
    mut visitor: impl FnMut(&str) -> Result<(), E>,
) -> Result<usize, E> {
    let mut emitted = 0usize;
    let folded = |token: &str| -> Result<(), E> {
        if let Some(token) = language_token(analyzer, token, false) {
            emitted = emitted.saturating_add(1);
            visitor(&token)?;
        }
        Ok(())
    };
    if text.is_ascii() {
        try_visit_exact_tokens(text, folded)?;
    } else {
        try_visit_folded_tokens(text, folded)?;
    }
    Ok(emitted)
}

/// The folded analyzer: fold character by character into a segment buffer,
/// cutting segments on folded non-word characters, so a decomposed
/// (NFD) accent never splits its word and nothing document-sized is kept.
fn try_visit_folded_tokens<E>(
    text: &str,
    mut visitor: impl FnMut(&str) -> Result<(), E>,
) -> Result<usize, E> {
    let mut scratch = String::new();
    let mut segment = String::new();
    let mut emitted = 0usize;
    let mut failure: Option<E> = None;
    for c in text.chars() {
        {
            let mut push = |folded: char| {
                if failure.is_some() {
                    return;
                }
                if is_folded_word_char(folded) {
                    segment.push(folded);
                    return;
                }
                if segment.is_empty() {
                    return;
                }
                match try_visit_segment_tokens(&segment, &mut scratch, &mut visitor) {
                    Ok(count) => emitted = emitted.saturating_add(count),
                    Err(error) => failure = Some(error),
                }
                segment.clear();
            };
            fold_char(c, &mut push);
        }
        if let Some(error) = failure.take() {
            return Err(error);
        }
    }
    if !segment.is_empty() {
        emitted = emitted.saturating_add(try_visit_segment_tokens(
            &segment,
            &mut scratch,
            &mut visitor,
        )?);
    }
    Ok(emitted)
}

/// The exact (lowercase-only) analyzer.
fn try_visit_exact_tokens<E>(
    text: &str,
    mut visitor: impl FnMut(&str) -> Result<(), E>,
) -> Result<usize, E> {
    let mut scratch = String::new();
    let mut emitted = 0usize;
    for segment in text.split(|c: char| !c.is_alphanumeric()) {
        if segment.is_empty() {
            continue;
        }
        emitted = emitted.saturating_add(try_visit_segment_tokens(
            segment,
            &mut scratch,
            &mut visitor,
        )?);
    }
    Ok(emitted)
}

/// Infallible streaming token visitor. Returns the emitted document length.
pub fn visit_tokens(text: &str, visitor: impl FnMut(&str)) -> usize {
    visit_tokens_with(TextAnalyzer::default(), text, visitor)
}

/// [`visit_tokens`] with an explicit analyzer.
pub fn visit_tokens_with(
    analyzer: TextAnalyzer,
    text: &str,
    mut visitor: impl FnMut(&str),
) -> usize {
    match try_visit_tokens_with(analyzer, text, |token| {
        visitor(token);
        Ok::<(), Infallible>(())
    }) {
        Ok(emitted) => emitted,
        Err(never) => match never {},
    }
}

/// Tokenize text with the default ([`TextAnalyzer::Folded`]) analyzer: split
/// on non-word runs, fold accents and case; no stemming, no stopwords. See
/// [`tokenize_with`] for the lowercase-only analyzer older indexes use.
///
/// Case folding is Unicode-aware (`to_lowercase`), so `CAFÉ`, `ÜBER`, `ПРИВЕТ`
/// fold to `cafe`, `uber`, `привет` (and, with the exact analyzer, to `café`,
/// `über`, `привет`) and match their lowercase forms. Using
/// `to_ascii_lowercase` left every non-ASCII capital un-folded, so
/// case-insensitive full-text search silently failed for all non-English text.
///
/// CJK/Hangul runs (which carry no word separators) are emitted as overlapping
/// bigrams — `東京大学` → `東京`, `京大`, `大学` — so a query like `東京` matches;
/// otherwise the whole run became one token that no realistic query ever typed.
/// A length-1 CJK run is emitted as a unigram.
///
/// The index and the flat scan call the same analyzer, so they stay in exact
/// agreement; an index built with another analyzer is never read with this
/// one (its catalog signature differs).
pub fn tokenize(text: &str) -> Vec<String> {
    tokenize_with(TextAnalyzer::default(), text)
}

/// [`tokenize`] with an explicit analyzer.
pub fn tokenize_with(analyzer: TextAnalyzer, text: &str) -> Vec<String> {
    let mut out = Vec::new();
    visit_tokens_with(analyzer, text, |token| out.push(token.to_owned()));
    out
}

/// Emit tokens for one maximal alphanumeric segment: non-CJK subruns become one
/// lowercased word each; CJK subruns become overlapping lowercased bigrams.
fn emit_segment_tokens(segment: &str, out: &mut Vec<String>) {
    let mut scratch = String::new();
    match try_visit_segment_tokens(segment, &mut scratch, &mut |token| {
        out.push(token.to_owned());
        Ok::<(), Infallible>(())
    }) {
        Ok(_) => {}
        Err(never) => match never {},
    }
}

/// Visit one maximal alphanumeric segment without materialising its Unicode
/// scalar values. Byte offsets delimit CJK/non-CJK subruns safely.
fn try_visit_segment_tokens<E>(
    segment: &str,
    scratch: &mut String,
    visitor: &mut impl FnMut(&str) -> Result<(), E>,
) -> Result<usize, E> {
    let mut chars = segment.char_indices();
    let Some((_, first)) = chars.next() else {
        return Ok(0);
    };
    let mut run_start = 0usize;
    let mut run_is_cjk = is_cjk(first);
    let mut emitted = 0usize;

    for (offset, current) in chars {
        let current_is_cjk = is_cjk(current);
        if current_is_cjk == run_is_cjk {
            continue;
        }
        emitted = emitted.saturating_add(try_visit_subrun_tokens(
            &segment[run_start..offset],
            run_is_cjk,
            scratch,
            visitor,
        )?);
        run_start = offset;
        run_is_cjk = current_is_cjk;
    }
    emitted = emitted.saturating_add(try_visit_subrun_tokens(
        &segment[run_start..],
        run_is_cjk,
        scratch,
        visitor,
    )?);
    Ok(emitted)
}

fn try_visit_subrun_tokens<E>(
    run: &str,
    cjk: bool,
    scratch: &mut String,
    visitor: &mut impl FnMut(&str) -> Result<(), E>,
) -> Result<usize, E> {
    if !cjk {
        scratch.clear();
        scratch.extend(run.chars().flat_map(|c| c.to_lowercase()));
        visitor(scratch)?;
        return Ok(1);
    }

    let mut chars = run.chars();
    let Some(mut previous) = chars.next() else {
        return Ok(0);
    };
    let Some(mut current) = chars.next() else {
        scratch.clear();
        scratch.extend(previous.to_lowercase());
        visitor(scratch)?;
        return Ok(1);
    };

    let mut emitted = 0usize;
    loop {
        scratch.clear();
        scratch.extend(previous.to_lowercase());
        scratch.extend(current.to_lowercase());
        visitor(scratch)?;
        emitted = emitted.saturating_add(1);

        previous = current;
        let Some(next) = chars.next() else {
            break;
        };
        current = next;
    }
    Ok(emitted)
}

/// Tokenize `text` into a term→count map plus the total token count (document
/// length). The basis for corpus-aware BM25 over a document.
pub fn tokenize_counts(text: &str) -> (HashMap<String, u32>, usize) {
    tokenize_counts_with(TextAnalyzer::default(), text)
}

/// [`tokenize_counts`] with an explicit analyzer.
pub fn tokenize_counts_with(analyzer: TextAnalyzer, text: &str) -> (HashMap<String, u32>, usize) {
    let mut counts: HashMap<String, u32> = HashMap::new();
    let len = visit_tokens_with(analyzer, text, |term| {
        if let Some(count) = counts.get_mut(term) {
            *count = count.saturating_add(1);
        } else {
            counts.insert(term.to_owned(), 1);
        }
    });
    (counts, len)
}

/// BM25 inverse document frequency, Lucene form:
/// `ln(1 + (N - df + 0.5) / (df + 0.5))`.
///
/// The `+1` keeps it non-negative even for a term present in most documents
/// (classic Robertson–Spärck Jones IDF goes negative past N/2). A rarer term
/// (smaller `df`) gets a larger weight.
pub fn bm25_idf(n_docs: usize, doc_freq: usize) -> f64 {
    let n = n_docs as f64;
    let df = doc_freq as f64;
    (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
}

/// One query term's BM25 contribution to a document: the saturated,
/// length-normalized term score scaled by its IDF weight. `tf == 0` → 0.
/// `avg_len` is clamped to ≥ 1.0 so the length factor never divides by zero.
pub fn bm25_term_score(idf: f64, tf: u32, doc_len: usize, avg_len: f64) -> f64 {
    if tf == 0 {
        return 0.0;
    }
    let tf = tf as f64;
    let norm = 1.0 - B + B * (doc_len as f64 / avg_len.max(1.0));
    idf * (tf * (K1 + 1.0)) / (tf + K1 * norm)
}

/// Average document length from a corpus total, with the empty-corpus guard.
pub fn avg_len(total_len: u64, n_docs: usize) -> f64 {
    if n_docs > 0 {
        total_len as f64 / n_docs as f64
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;

    #[test]
    fn idf_rewards_rarer_terms_and_stays_non_negative() {
        let rare = bm25_idf(100, 1);
        let common = bm25_idf(100, 50);
        assert!(rare > common);
        assert!(bm25_idf(100, 100) >= 0.0);
        assert!(common > 0.0);
    }

    #[test]
    fn term_score_zero_when_absent() {
        assert_eq!(bm25_term_score(2.0, 0, 50, 120.0), 0.0);
    }

    #[test]
    fn term_score_scales_with_idf() {
        let low = bm25_term_score(0.5, 3, 100, 120.0);
        let high = bm25_term_score(2.0, 3, 100, 120.0);
        assert!(high > low);
        assert!((high / low - 4.0).abs() < 1e-9);
    }

    #[test]
    fn term_score_saturates_and_normalizes_length() {
        let g_low = bm25_term_score(1.0, 2, 50, 50.0) - bm25_term_score(1.0, 1, 50, 50.0);
        let g_high = bm25_term_score(1.0, 10, 50, 50.0) - bm25_term_score(1.0, 9, 50, 50.0);
        assert!(g_low > g_high);
        let short = bm25_term_score(1.0, 1, 10, 100.0);
        let long = bm25_term_score(1.0, 1, 200, 100.0);
        assert!(short > long);
    }

    #[test]
    fn tokenize_counts_groups_and_measures_length() {
        let (counts, len) = tokenize_counts("Fox fox, FOX! bird");
        assert_eq!(len, 4);
        assert_eq!(counts.get("fox").copied(), Some(3));
        assert_eq!(counts.get("bird").copied(), Some(1));
    }

    #[test]
    fn tokenize_case_folds_non_ascii_letters() {
        // Non-ASCII capitals must fold so case-insensitive search works for
        // non-English text (the ASCII-only fold left É/Ü/П un-folded).
        let exact = |text| tokenize_with(TextAnalyzer::Exact, text);
        assert_eq!(exact("CAFÉ"), vec!["café"]);
        assert_eq!(exact("ÜBER Über über"), vec!["über", "über", "über"]);
        assert_eq!(exact("ПРИВЕТ Привет"), vec!["привет", "привет"]);
        // The folded default also drops the accents.
        assert_eq!(tokenize("CAFÉ"), vec!["cafe"]);
        assert_eq!(tokenize("ÜBER Über über"), vec!["uber", "uber", "uber"]);
        assert_eq!(tokenize("ПРИВЕТ Привет"), vec!["привет", "привет"]);
    }

    fn folded(text: &str) -> Vec<String> {
        tokenize_with(TextAnalyzer::Folded, text)
    }

    #[test]
    fn folded_analyzer_matches_spanish_accent_and_case_variants() {
        for variant in [
            "jubilación",
            "jubilacion",
            "JUBILACIÓN",
            "Jubilación",
            "JUBILACION",
        ] {
            assert_eq!(folded(variant), vec!["jubilacion"], "{variant}");
        }
        // Decomposed (NFD) input: the combining accent must neither survive
        // nor split the word, unlike the exact analyzer.
        assert_eq!(folded("jubilacio\u{301}n"), vec!["jubilacion"]);
        assert_eq!(
            tokenize_with(TextAnalyzer::Exact, "jubilacio\u{301}n"),
            vec!["jubilacio", "n"]
        );
        assert_eq!(
            folded("Derecho a la PENSIÓN de vejez, año 2024; niñez y pingüino"),
            vec![
                "derecho", "a", "la", "pension", "de", "vejez", "ano", "2024", "ninez", "y",
                "pinguino"
            ]
        );
    }

    #[test]
    fn folded_analyzer_matches_portuguese_and_french_variants() {
        // Portuguese: tilde, cedilla, circumflex.
        assert_eq!(
            folded("Ação São Paulo PROTEÇÃO você"),
            vec!["acao", "sao", "paulo", "protecao", "voce"]
        );
        assert_eq!(
            folded("acao sao paulo protecao voce"),
            folded("Ação São Paulo PROTEÇÃO você")
        );
        // French: grave/acute/circumflex/diaeresis and the œ/æ ligatures.
        assert_eq!(
            folded("Élève à l'hôpital, Noël, cœur, Lætitia, ÉTÉ"),
            vec!["eleve", "a", "l", "hopital", "noel", "coeur", "laetitia", "ete"]
        );
        // German/Nordic letters with no decomposition, compatibility forms.
        assert_eq!(
            folded("Straße Øresund Łódź ﬁnal ＡＢＣ"),
            vec!["strasse", "oresund", "lodz", "final", "abc"]
        );
        // Greek accents and final sigma.
        assert_eq!(folded("Άλφα ΛΌΓΟΣ λόγος"), vec!["αλφα", "λογοσ", "λογοσ"]);
    }

    #[test]
    fn folded_analyzer_keeps_cjk_and_script_marks() {
        // CJK bigrams, Hangul syllables and kana are left as the exact
        // analyzer emits them (no jamo / voicing-mark decomposition).
        assert_eq!(folded("東京大学"), vec!["東京", "京大", "大学"]);
        assert_eq!(
            folded("한국어"),
            tokenize_with(TextAnalyzer::Exact, "한국어")
        );
        assert_eq!(
            folded("がっこう"),
            tokenize_with(TextAnalyzer::Exact, "がっこう")
        );
        // Devanagari vowel signs and the nukta are part of their word.
        let tokens = folded("किताब पढ़ो");
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens[1], fold_text("पढ़ो"));
        assert!(tokens[1].contains('\u{93c}'), "{:?}", tokens[1]);
        assert_eq!(folded("किताब").len(), 1);
    }

    #[test]
    fn folded_query_parsing_agrees_with_document_tokens() {
        let q = parse_query_with(
            TextAnalyzer::Folded,
            "\"Jubilación ANTICIPADA\" pensión* Niño",
        );
        assert_eq!(q.analyzer, TextAnalyzer::Folded);
        assert_eq!(q.phrases, vec![strs(&["jubilacion", "anticipada"])]);
        assert_eq!(q.prefixes, strs(&["pension"]));
        assert_eq!(q.terms, strs(&["nino"]));
        let doc = folded("La jubilacion anticipada del nino");
        assert!(contains_phrase(&doc, &q.phrases[0]));
        // Exact parsing keeps the accents.
        let exact = parse_query_with(TextAnalyzer::Exact, "pensión*");
        assert_eq!(exact.prefixes, strs(&["pensión"]));
        assert_eq!(exact.analyzer, TextAnalyzer::Exact);
    }

    #[test]
    fn folded_and_exact_agree_on_ascii_and_streaming_matches_tokenize() {
        let ascii = "The QUICK brown-fox, 42 times! e-mail";
        assert_eq!(folded(ascii), tokenize_with(TextAnalyzer::Exact, ascii));
        let text = "Crème BRÛLÉE — jubilación,東京大学 Ærø";
        let mut streamed = Vec::new();
        let len = visit_tokens_with(TextAnalyzer::Folded, text, |t| streamed.push(t.to_owned()));
        assert_eq!(streamed, folded(text));
        assert_eq!(len, streamed.len());
        let (counts, len) = tokenize_counts_with(TextAnalyzer::Folded, "Pensión pension PENSIÓN");
        assert_eq!(len, 3);
        assert_eq!(counts.get("pension").copied(), Some(3));
    }

    #[test]
    fn folded_fallible_visitor_stops_early() {
        let mut seen = Vec::new();
        let error = try_visit_tokens_with(TextAnalyzer::Folded, "uno dós trés cuatro", |t| {
            seen.push(t.to_owned());
            if t == "dos" {
                Err("stop")
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!(error, "stop");
        assert_eq!(seen, vec!["uno", "dos"]);
    }

    #[test]
    fn analyzer_names_and_versions_are_stable() {
        assert_eq!(TextAnalyzer::Exact.version(), 1);
        assert_eq!(TextAnalyzer::Folded.version(), 2);
        assert_eq!(TextAnalyzer::default(), TextAnalyzer::Folded);
        assert_eq!(
            TextAnalyzer::from_name(" EXACT "),
            Some(TextAnalyzer::Exact)
        );
        assert_eq!(
            TextAnalyzer::from_name("folded"),
            Some(TextAnalyzer::Folded)
        );
        assert_eq!(
            TextAnalyzer::from_name("Standard"),
            Some(TextAnalyzer::Folded)
        );
        assert_eq!(
            TextAnalyzer::from_name("SPANISH"),
            Some(TextAnalyzer::Spanish)
        );
        assert_eq!(
            TextAnalyzer::from_name("english"),
            Some(TextAnalyzer::English)
        );
        assert_eq!(TextAnalyzer::from_name("klingon"), None);
        assert_eq!(
            serde_json::to_string(&TextAnalyzer::Folded).unwrap(),
            "\"folded\""
        );
        // Every analyzer has its own version, so no two share a generation.
        let all = [
            TextAnalyzer::Exact,
            TextAnalyzer::Folded,
            TextAnalyzer::Spanish,
            TextAnalyzer::SpanishStopwords,
            TextAnalyzer::English,
            TextAnalyzer::EnglishStopwords,
        ];
        let versions: BTreeSet<u16> = all.iter().map(|a| a.version()).collect();
        assert_eq!(versions.len(), all.len());
        assert_eq!(
            TextAnalyzer::Spanish.with_stopwords(true),
            Some(TextAnalyzer::SpanishStopwords)
        );
        assert_eq!(TextAnalyzer::Folded.with_stopwords(true), None);
        assert_eq!(
            TextAnalyzer::Folded.with_stopwords(false),
            Some(TextAnalyzer::Folded)
        );
        assert!(!TextAnalyzer::Folded.is_language());
        assert!(TextAnalyzer::EnglishStopwords.is_language());
    }

    fn spanish(text: &str) -> Vec<String> {
        tokenize_with(TextAnalyzer::Spanish, text)
    }

    #[test]
    fn spanish_analyzer_conflates_inflections_and_accents() {
        // Singular / plural, with and without accents, any case.
        for variant in ["jubilación", "jubilacion", "JUBILACIONES", "Jubilaciones"] {
            assert_eq!(spanish(variant), vec!["jubil"], "{variant}");
        }
        for group in [
            &["pensión", "pension", "pensiones", "PENSIONES"][..],
            &[
                "trabajar",
                "trabajando",
                "trabajadores",
                "trabajó",
                "trabajo",
            ][..],
            &["ley", "leyes"][..],
            &[
                "beneficiario",
                "beneficiaria",
                "beneficiarios",
                "BENEFICIARIAS",
            ][..],
            &["artículo", "articulo", "artículos"][..],
        ] {
            let terms: Vec<Vec<String>> = group.iter().map(|w| spanish(w)).collect();
            assert!(
                terms.windows(2).all(|pair| pair[0] == pair[1]),
                "{group:?} -> {terms:?}"
            );
        }
        // Numbers, mixed tokens and CJK pass through untouched.
        assert_eq!(
            spanish("2024 covid19 東京"),
            vec!["2024", "covid19", "東京"]
        );
        // Streaming and counting agree with tokenize.
        let text = "Las pensiones de jubilación anticipada";
        let mut streamed = Vec::new();
        let len = visit_tokens_with(TextAnalyzer::Spanish, text, |t| streamed.push(t.to_owned()));
        assert_eq!(streamed, spanish(text));
        assert_eq!(len, 5);
    }

    #[test]
    fn spanish_queries_match_indexed_inflections() {
        let doc = spanish("Requisitos de las jubilaciones anticipadas de los trabajadores");
        let q = parse_query_with(TextAnalyzer::Spanish, "jubilación ANTICIPADA trabajador");
        assert_eq!(q.analyzer, TextAnalyzer::Spanish);
        for term in &q.terms {
            assert!(doc.contains(term), "{term} not in {doc:?}");
        }
        // Phrases are stemmed too, so an inflected phrase still matches.
        let q = parse_query_with(TextAnalyzer::Spanish, "\"jubilación anticipada\"");
        assert!(contains_phrase(&doc, &q.phrases[0]), "{q:?} {doc:?}");
        // A typed prefix is stemmed like the words it starts.
        let q = parse_query_with(TextAnalyzer::Spanish, "jubila* pensio*");
        assert_eq!(q.prefixes, strs(&["jubil", "pensi"]));
        assert!(doc.iter().any(|t| t.starts_with("jubil")));
        assert!(spanish("pensiones")[0].starts_with(&q.prefixes[1]));
        // The folded analyzer is unchanged: no stemming.
        assert_eq!(folded("jubilaciones"), vec!["jubilaciones"]);
    }

    #[test]
    fn stop_words_are_dropped_only_when_asked() {
        let text = "La pensión de vejez";
        assert_eq!(spanish(text), vec!["la", "pension", "de", "vejez"]);
        let stop = |t| tokenize_with(TextAnalyzer::SpanishStopwords, t);
        assert_eq!(stop(text), vec!["pension", "vejez"]);
        assert_eq!(
            visit_tokens_with(TextAnalyzer::SpanishStopwords, text, |_| {}),
            2
        );
        // Index and query drop the same words, so a phrase across a stop
        // word stays adjacent on both sides.
        let q = parse_query_with(TextAnalyzer::SpanishStopwords, "\"pensión de vejez\" la");
        assert_eq!(q.phrases, vec![strs(&["pension", "vejez"])]);
        assert!(q.terms.is_empty());
        assert!(contains_phrase(&stop(text), &q.phrases[0]));
        // A typed prefix is never dropped.
        let q = parse_query_with(TextAnalyzer::SpanishStopwords, "de*");
        assert_eq!(q.prefixes, strs(&["de"]));
        // English.
        let english = |t| tokenize_with(TextAnalyzer::EnglishStopwords, t);
        assert_eq!(
            english("The connections were connecting"),
            vec!["connect", "connect"]
        );
        assert_eq!(
            tokenize_with(TextAnalyzer::English, "The Runners running"),
            vec!["the", "runner", "run"]
        );
    }

    #[test]
    fn tokenize_cjk_runs_into_overlapping_bigrams() {
        // A CJK run must become overlapping bigrams so a shorter query matches.
        assert_eq!(tokenize("東京大学"), vec!["東京", "京大", "大学"]);
        // A query token is tokenized the same way, so `東京` is findable.
        assert_eq!(tokenize("東京"), vec!["東京"]);
        // A length-1 run stays a unigram.
        assert_eq!(tokenize("犬"), vec!["犬"]);
        // Mixed Latin + CJK in one segment: Latin word + CJK bigrams.
        assert_eq!(tokenize("iPhone東京"), vec!["iphone", "東京"]);
        // Latin words are unaffected.
        assert_eq!(tokenize("hello world"), vec!["hello", "world"]);
    }

    /// Frozen copy of the pre-streaming tokenizer. Keeping the old
    /// `Vec<char>` implementation in tests makes Unicode/CJK compatibility a
    /// direct differential assertion rather than a handful of examples.
    fn reference_tokenize(text: &str) -> Vec<String> {
        fn emit_reference_segment(segment: &str, out: &mut Vec<String>) {
            let chars: Vec<char> = segment.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                if is_cjk(chars[i]) {
                    let start = i;
                    while i < chars.len() && is_cjk(chars[i]) {
                        i += 1;
                    }
                    let run = &chars[start..i];
                    if run.len() == 1 {
                        out.push(run[0].to_lowercase().to_string());
                    } else {
                        for window in run.windows(2) {
                            out.push(window.iter().collect::<String>().to_lowercase());
                        }
                    }
                } else {
                    let start = i;
                    while i < chars.len() && !is_cjk(chars[i]) {
                        i += 1;
                    }
                    out.push(chars[start..i].iter().collect::<String>().to_lowercase());
                }
            }
        }

        let mut out = Vec::new();
        for segment in text.split(|c: char| !c.is_alphanumeric()) {
            if !segment.is_empty() {
                emit_reference_segment(segment, &mut out);
            }
        }
        out
    }

    #[test]
    fn streaming_tokenizer_matches_legacy_reference_on_adversarial_unicode() {
        let mut text = String::from("CAFÉ—ÜBER;ПРИВЕТ iPhone東京 ");
        // One giant run yields thousands of distinct overlapping CJK bigrams.
        for codepoint in 0x3400..0x4400 {
            text.push(char::from_u32(codepoint).unwrap());
        }
        // Thousands of short distinct Latin/digit tokens stress the opposite
        // segmentation shape and Unicode lowercasing between CJK runs.
        for i in 0..4_096 {
            write!(&mut text, " Term{i}あ漢 ").unwrap();
        }

        let expected = reference_tokenize(&text);
        assert_eq!(tokenize_with(TextAnalyzer::Exact, &text), expected);

        let mut streamed = Vec::new();
        let emitted = visit_tokens_with(TextAnalyzer::Exact, &text, |token| {
            streamed.push(token.to_owned())
        });
        assert_eq!(emitted, expected.len());
        assert_eq!(streamed, expected);
    }

    #[test]
    fn fallible_token_visitor_stops_without_scanning_the_tail() {
        let mut visited = Vec::new();
        let error = try_visit_tokens("one two three four", |token| {
            visited.push(token.to_owned());
            if token == "two" {
                Err("stop")
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!(error, "stop");
        assert_eq!(visited, vec!["one", "two"]);
    }

    #[test]
    fn avg_len_guards_empty_corpus() {
        assert_eq!(avg_len(0, 0), 1.0);
        assert_eq!(avg_len(300, 3), 100.0);
    }

    fn strs(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parse_query_plain_matches_tokenize() {
        // No quotes/asterisks → distinct sorted terms, nothing else: the
        // historical bag-of-words path.
        let q = parse_query("Fox common, fox!");
        assert_eq!(q.terms, strs(&["common", "fox"]));
        assert!(q.phrases.is_empty());
        assert!(q.prefixes.is_empty());
        assert!(!q.is_empty());
    }

    #[test]
    fn parse_query_extracts_quoted_phrases() {
        let q = parse_query("\"Graph Database\" fast");
        assert_eq!(q.phrases, vec![strs(&["graph", "database"])]);
        assert_eq!(q.terms, strs(&["fast"]));

        // Unclosed quote runs to the end; empty quotes are ignored.
        let q = parse_query("\"graph database");
        assert_eq!(q.phrases, vec![strs(&["graph", "database"])]);
        assert!(parse_query("\"\"").is_empty());

        // `*` inside quotes is ordinary punctuation, not prefix syntax.
        let q = parse_query("\"data* base\"");
        assert_eq!(q.phrases, vec![strs(&["data", "base"])]);
        assert!(q.prefixes.is_empty());
    }

    #[test]
    fn parse_query_extracts_trailing_star_prefixes() {
        let q = parse_query("data* base");
        assert_eq!(q.prefixes, strs(&["data"]));
        assert_eq!(q.terms, strs(&["base"]));

        // The `*` binds to the last token of the run before it; a bare `*`
        // (no preceding alphanumeric) is ignored.
        let q = parse_query("e-mail* *");
        assert_eq!(q.prefixes, strs(&["mail"]));
        assert_eq!(q.terms, strs(&["e"]));
        assert!(parse_query("*").is_empty());

        // A CJK run before `*`: the last emitted bigram is the prefix.
        let q = parse_query("東京大*");
        assert_eq!(q.prefixes, strs(&["京大"]));
        assert_eq!(q.terms, strs(&["東京"]));
    }

    #[test]
    fn contains_phrase_requires_adjacency() {
        let doc = tokenize("a database of graph paper");
        assert!(!contains_phrase(&doc, &strs(&["graph", "database"])));
        let doc = tokenize("graph database systems");
        assert!(contains_phrase(&doc, &strs(&["graph", "database"])));
        // Single-token phrase = containment; longer-than-doc phrase never hits.
        assert!(contains_phrase(&doc, &strs(&["systems"])));
        assert!(!contains_phrase(
            &tokenize("graph"),
            &strs(&["graph", "database"])
        ));
        // CJK: positions are per emitted bigram, so `東京大` (→ 東京, 京大)
        // matches the contiguous run but not the particle-split one.
        let phrase = tokenize("東京大");
        assert!(contains_phrase(&tokenize("東京大学"), &phrase));
        assert!(!contains_phrase(&tokenize("東京の大学"), &phrase));
    }
}
