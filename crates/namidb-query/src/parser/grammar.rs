//! Cypher grammar — hand-written recursive descent with a Pratt parser for
//! expressions. Targets the v0 subset declared in RFC-004.

use super::ast::*;
use super::error::{ErrorCode, ParseError, ParseResult, SourceSpan};
use super::lexer::{Spanned, Token};
use namidb_storage::text::TextAnalyzer;

pub fn parse_query(src: &str, tokens: Vec<Spanned<Token>>) -> ParseResult<Query> {
    let mut p = Parser::new(src, tokens);
    let q = p.parse_query()?;
    p.expect_eof()?;
    Ok(q)
}

/// Map an identifier to a list-quantifier kind (case-insensitive), or `None`
/// when it is an ordinary function name.
fn quantifier_kind(name: &str) -> Option<QuantifierKind> {
    if name.eq_ignore_ascii_case("all") {
        Some(QuantifierKind::All)
    } else if name.eq_ignore_ascii_case("any") {
        Some(QuantifierKind::Any)
    } else if name.eq_ignore_ascii_case("none") {
        Some(QuantifierKind::None)
    } else if name.eq_ignore_ascii_case("single") {
        Some(QuantifierKind::Single)
    } else {
        None
    }
}

/// Cap on expression-nesting recursion. Deeply nested input (thousands of
/// nested parens / lists / maps) would otherwise overflow the stack and
/// abort the whole process. Every nested expression construct funnels
/// through `parse_expr_bp`, and an evaluated expression can be no deeper
/// than the AST the parser accepted, so this also bounds the
/// expression-evaluation recursion in `exec::expr`. Real queries nest only
/// a handful deep; this is generous yet far below the overflow threshold
/// on a 2 MiB Tokio worker stack (both the parser and the evaluator recurse
/// to at most this depth).
const MAX_EXPRESSION_DEPTH: usize = 128;

/// Cap on the depth of one expression's tree. A chain of binary operators
/// (`a OR b OR ...`, `1 + 1 + ...`) parses in a loop, not by recursion, so
/// [`MAX_EXPRESSION_DEPTH`] does not see it, but it builds a left-deep tree
/// one level per operator, and lowering, planning, evaluating and dropping
/// that tree recurse once per level: a generated 10,000-term `OR` overflowed
/// a 16 MiB stack and aborted the whole process. The depth is counted as
/// the operators of each chain plus the deepest operand nested in it, so a
/// long list of small expressions (`[-1.5, -2.5, ...]`) is not affected.
const MAX_EXPRESSION_TREE_DEPTH: usize = 2_048;

/// Cap on how deep one statement's plan can grow, in [`Parser::spend_depth`]
/// units: one per clause, one more per `WHERE`, `ORDER BY`, `SKIP`, `LIMIT`
/// and aggregating projection, one per pattern part, relationship step past
/// the first of a pattern, label past the first of a node and property past
/// the first of a node's or relationship's property map (not in the
/// patterns a `CREATE` or `MERGE` writes, which one operator writes), one
/// per `UNION`, and one per subquery expression (`EXISTS { … }`,
/// `COUNT { … }`, `COLLECT { … }`). Lowering turns each of these into at
/// least one more level of a chain-shaped plan, and lowering, the optimiser
/// passes, `EXPLAIN`, execution and dropping the plan recurse once per
/// level: 4,096 chained `WITH` clauses overflowed the 16 MiB query stack and
/// aborted the whole process (3.7.0 already did at about 1,350). The units
/// are counted over the whole statement as it is parsed, so the parser
/// itself stops early, before a nested `CALL { … }` or `FOREACH` drives its
/// own recursion any deeper. The server runs statements on 64 MiB stacks,
/// where every shape measured fits this limit at least twice over; 3.7.0
/// answered no statement above about 2,700 units (it overflowed before).
pub const MAX_STATEMENT_DEPTH: usize = 4_096;

/// Cap on the relationship steps of one statement's patterns (outside the
/// patterns a `CREATE` or `MERGE` writes). It was set when planning kept a
/// pattern's relationships distinct with one check per pair (4,000 steps
/// took 18 s and 2.4 GB to plan); planning is linear in the steps now (see
/// [`crate::plan::unique_rels`]), and the cap stays where 3.7.0 stopped:
/// it answered at most 2,048 steps (in a pattern predicate, and in an
/// `EXISTS` of 2,048 one-step parts; it overflowed its stack at 2,112) and
/// 1,344 in a `MATCH`.
pub const MAX_PATTERN_STEPS: usize = 2_048;

/// Binding power above every binary operator: parsing at it reads one
/// operand (a unary `-`/`+` operand), recursion-guarded like any other.
const UNARY_OPERAND_BP: u8 = 17;

/// Optional Vamana build overrides from `CREATE VECTOR INDEX … WITH {…}`:
/// `(r, l_build, alpha)`, each `None` when the key was omitted.
type VectorBuildOverrides = (
    Option<usize>,
    Option<usize>,
    Option<f32>,
    crate::parser::ast::VectorQuantization,
);

struct Parser<'src> {
    src: &'src str,
    tokens: Vec<Spanned<Token>>,
    pos: usize,
    /// Current expression-nesting depth, bounded by [`MAX_EXPRESSION_DEPTH`].
    depth: usize,
    /// One entry per active [`Self::parse_expr_bp`] frame: the deepest tree
    /// among the sub-expressions that frame has finished so far. Bounds the
    /// tree depth by [`MAX_EXPRESSION_TREE_DEPTH`].
    frame_depths: Vec<usize>,
    /// Outcome and end position of every node-like `(` parsed so far, keyed
    /// by `(token position, depth)`; see [`Self::parse_node_like_paren`].
    node_paren_memo: NodeParenMemo,
    /// Numbers the hidden variables comparison chains bind (see
    /// [`build_comparison_chain`]).
    chain_counter: usize,
    /// Plan-depth units the statement has spent so far, bounded by
    /// [`MAX_STATEMENT_DEPTH`] (see [`Self::spend_depth`]).
    statement_depth: usize,
    /// The deepest body of a `COUNT { … }` / `COLLECT { … }` seen so far,
    /// beyond the two units its expression keeps on the statement's chain
    /// ([`Self::parse_subquery_expression`]): a branch of the plan, so it
    /// counts once on top of the chain, not once per sibling.
    branch_reserve: usize,
    /// Parsing the patterns of a `CREATE` or `MERGE` clause: one write
    /// operator writes them all, however many parts and steps they have, so
    /// they spend no depth (expressions inside them still do). 3.7.0 wrote
    /// 8,192-step `CREATE` and `MERGE` paths.
    in_write_patterns: bool,
    /// Relationship steps the statement's patterns have, bounded by
    /// [`MAX_PATTERN_STEPS`].
    pattern_steps: usize,
}

/// Outcome, end position and tree depth (see [`Parser::frame_depths`]) of a
/// node-like paren parse.
type NodeParenMemo =
    std::collections::HashMap<(usize, usize), (Result<Expression, ParseError>, usize, usize)>;

type ReturnTail = (Vec<OrderItem>, Option<Expression>, Option<Expression>);

impl<'src> Parser<'src> {
    fn new(src: &'src str, tokens: Vec<Spanned<Token>>) -> Self {
        Self {
            src,
            tokens,
            pos: 0,
            depth: 0,
            frame_depths: Vec::new(),
            node_paren_memo: NodeParenMemo::new(),
            chain_counter: 0,
            statement_depth: 0,
            branch_reserve: 0,
            in_write_patterns: false,
            pattern_steps: 0,
        }
    }

    /// Spend `units` of the statement's plan-depth budget
    /// ([`MAX_STATEMENT_DEPTH`]); past it the statement is refused (E012).
    ///
    /// Units are counted over the whole statement, not along one path of
    /// its plan, so a text re-parsed while backtracking can only count
    /// again (refusing earlier, never later), and a memoised replay (see
    /// [`Self::parse_node_like_paren`]) was already counted when first
    /// parsed.
    fn spend_depth(&mut self, units: usize) -> Result<(), ParseError> {
        self.statement_depth = self.statement_depth.saturating_add(units);
        if self.statement_depth.saturating_add(self.branch_reserve) > MAX_STATEMENT_DEPTH {
            return Err(ParseError::new(
                ErrorCode::RecursionLimit,
                format!(
                    "statement is too deep: more than {MAX_STATEMENT_DEPTH} levels of clauses, \
                     pattern steps, UNION parts and subqueries; split it into several \
                     statements, or pass long lists of values as a list parameter"
                ),
                self.peek_span(),
            ));
        }
        Ok(())
    }

    /// [`Self::spend_depth`] for a pattern part, step or label, except in the
    /// patterns a `CREATE` or `MERGE` writes.
    fn spend_pattern_depth(&mut self, units: usize) -> Result<(), ParseError> {
        if self.in_write_patterns {
            return Ok(());
        }
        self.spend_depth(units)
    }

    /// One relationship step of a pattern: one of the statement's
    /// [`MAX_PATTERN_STEPS`], and a depth unit unless it is the first step of
    /// its pattern (whose part already spent one: a part reached by one step
    /// plans one level, 3.7.0 answered 2,048 such parts in one `EXISTS`).
    /// Neither in the patterns a `CREATE` or `MERGE` writes.
    fn spend_pattern_step(&mut self, first: bool) -> Result<(), ParseError> {
        if self.in_write_patterns {
            return Ok(());
        }
        self.pattern_steps = self.pattern_steps.saturating_add(1);
        if self.pattern_steps > MAX_PATTERN_STEPS {
            return Err(ParseError::new(
                ErrorCode::RecursionLimit,
                format!(
                    "statement is too deep: its patterns have more than {MAX_PATTERN_STEPS} \
                     relationship steps; use a variable-length relationship (`-[*1..n]->`) \
                     or split the pattern over several statements"
                ),
                self.peek_span(),
            ));
        }
        if first {
            return Ok(());
        }
        self.spend_depth(1)
    }

    /// A projection that aggregates plans an aggregation besides the
    /// projection: one more unit.
    fn spend_aggregation_depth(&mut self, items: &[ProjectionItem]) -> Result<(), ParseError> {
        if items
            .iter()
            .any(|item| expression_aggregates(&item.expression))
        {
            self.spend_depth(1)?;
        }
        Ok(())
    }

    // ──────────────────────────── helpers ────────────────────────────

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos).map(|s| &s.value)
    }

    fn peek_at(&self, offset: usize) -> Option<&Token> {
        self.tokens.get(self.pos + offset).map(|s| &s.value)
    }

    fn peek_span(&self) -> SourceSpan {
        self.tokens
            .get(self.pos)
            .map(|s| s.span)
            .unwrap_or_else(|| SourceSpan::point(self.src.len()))
    }

    fn bump(&mut self) -> Option<Spanned<Token>> {
        let t = self.tokens.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn check(&self, expected: &Token) -> bool {
        matches!(self.peek(), Some(t) if discriminant_eq(t, expected))
    }

    fn eat(&mut self, expected: &Token) -> Option<Spanned<Token>> {
        if self.check(expected) {
            self.bump()
        } else {
            None
        }
    }

    fn expect(&mut self, expected: &Token) -> Result<Spanned<Token>, ParseError> {
        match self.eat(expected) {
            Some(t) => Ok(t),
            None => {
                let actual = self
                    .peek()
                    .map(|t| t.label().to_string())
                    .unwrap_or_else(|| "<eof>".to_string());
                Err(ParseError::new(
                    if self.peek().is_none() {
                        ErrorCode::UnexpectedEof
                    } else {
                        ErrorCode::UnexpectedToken
                    },
                    format!("expected `{}`, found `{}`", expected.label(), actual),
                    self.peek_span(),
                ))
            }
        }
    }

    /// Variant of [`expect`] that attaches a `help:` line describing the
    /// production the parser was in when the token went missing. Lets
    /// "expected `)`" at the end of `MATCH (a:Person {)` surface as
    /// "while parsing node pattern" instead of the bare token name.
    fn expect_in(
        &mut self,
        expected: &Token,
        ctx: &'static str,
    ) -> Result<Spanned<Token>, ParseError> {
        self.expect(expected)
            .map_err(|e| e.with_help(format!("while parsing {ctx}")))
    }

    /// Consume a case-insensitive *soft* keyword — a word the lexer surfaces
    /// as an `Ident` because it is not reserved (`VECTOR`/`INDEX`/`METRIC`/
    /// `DIMENSION`/`WITH`, like `EXPLAIN`). Errors if the next token is not
    /// `Ident(kw)` ignoring case.
    fn expect_soft_keyword(&mut self, kw: &str) -> Result<SourceSpan, ParseError> {
        if let Some(Token::Ident(name)) = self.peek() {
            if name.eq_ignore_ascii_case(kw) {
                let span = self.peek_span();
                self.bump();
                return Ok(span);
            }
        }
        let actual = self
            .peek()
            .map(|t| t.label().to_string())
            .unwrap_or_else(|| "<eof>".to_string());
        Err(ParseError::new(
            if self.peek().is_none() {
                ErrorCode::UnexpectedEof
            } else {
                ErrorCode::UnexpectedToken
            },
            format!("expected `{kw}`, found `{actual}`"),
            self.peek_span(),
        ))
    }

    fn expect_eof(&mut self) -> Result<(), Vec<ParseError>> {
        if let Some(tok) = self.peek() {
            let span = self.peek_span();
            return Err(vec![ParseError::new(
                ErrorCode::UnexpectedToken,
                format!("expected end of input, found `{}`", tok.label()),
                span,
            )]);
        }
        Ok(())
    }

    fn at_eof(&self) -> bool {
        self.pos >= self.tokens.len()
    }

    /// `true` when the next token could legitimately start an identifier —
    /// either a plain or backtick-quoted ident, or a reserved keyword (which
    /// is forwarded to [`expect_identifier`] so it surfaces the dedicated
    /// "reserved keyword" diagnostic instead of a downstream "expected `)`").
    fn peek_is_identifier_slot(&self) -> bool {
        match self.peek() {
            Some(Token::Ident(_)) | Some(Token::QuotedIdent(_)) => true,
            Some(tok) => tok.is_reserved_keyword(),
            None => false,
        }
    }

    fn expect_identifier(&mut self) -> Result<Identifier, ParseError> {
        let next = self.bump().ok_or_else(|| {
            ParseError::new(
                ErrorCode::UnexpectedEof,
                "expected identifier, found end of input",
                SourceSpan::point(self.src.len()),
            )
        })?;
        match next.value {
            Token::Ident(name) => Ok(Identifier::new(name, next.span)),
            Token::QuotedIdent(name) => Ok(Identifier::quoted(name, next.span)),
            other if other.is_reserved_keyword() => {
                let label = other.label();
                Err(ParseError::new(
                    ErrorCode::ReservedKeyword,
                    format!(
                        "`{label}` is a reserved Cypher keyword and cannot be used \
                         as an identifier here"
                    ),
                    next.span,
                )
                .with_help(format!(
                    "quote it as `` `{}` `` to use it as a label or variable name",
                    &self.src[next.span.start..next.span.end]
                )))
            }
            other => Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                format!("expected identifier, found `{}`", other.label()),
                next.span,
            )),
        }
    }

    /// A name that can never be read as a keyword: a property key after `.`
    /// or a map key. Reserved words are taken as the name, spelled exactly as
    /// in the source since keys are case-sensitive, so `e.by` and
    /// `{end: 1}` parse. Variable and label slots keep [`expect_identifier`].
    fn expect_name(&mut self) -> Result<Identifier, ParseError> {
        if self.peek().is_some_and(Token::is_reserved_keyword) {
            let span = self.bump().expect("peeked").span;
            return Ok(Identifier::new(&self.src[span.start..span.end], span));
        }
        self.expect_identifier()
    }

    /// An `AS` alias. A keyword alias is accepted like [`expect_name`], but
    /// it binds a variable that later clauses can only reference in
    /// backticks, so it is marked quoted and displays that way.
    fn expect_alias(&mut self) -> Result<Identifier, ParseError> {
        let reserved = self.peek().is_some_and(Token::is_reserved_keyword);
        let mut alias = self.expect_name()?;
        alias.quoted |= reserved;
        Ok(alias)
    }

    // ─────────────────────────── productions ─────────────────────────

    fn parse_query(&mut self) -> Result<Query, Vec<ParseError>> {
        if self.at_eof() {
            return Err(vec![ParseError::new(
                ErrorCode::UnexpectedEof,
                "query is empty",
                SourceSpan::point(0),
            )]);
        }

        // `EXPLAIN` is parsed as a soft keyword prefix — only recognised
        // when it is the very first token of the query, and not followed
        // by `(` (which would make it a function call). `RAW` (RFC-011
        // §6.2) and `VERBOSE` (RFC-010 §5) are optional follow-up soft
        // keywords. Both are surfaced by the lexer as `Ident`.
        let explain_start = self.peek_span().start;
        let explain = matches!(
        self.peek(),
        Some(Token::Ident(name)) if name.eq_ignore_ascii_case("EXPLAIN")
        ) && !matches!(self.peek_at(1), Some(Token::LParen));
        if explain {
            self.bump();
        }
        let explain_raw = explain
            && matches!(
            self.peek(),
            Some(Token::Ident(name)) if name.eq_ignore_ascii_case("RAW")
            );
        if explain_raw {
            self.bump();
        }
        let explain_verbose = explain
            && matches!(
            self.peek(),
            Some(Token::Ident(name)) if name.eq_ignore_ascii_case("VERBOSE")
            );
        if explain_verbose {
            self.bump();
        }

        let head = self.parse_single_query().map_err(|e| vec![e])?;
        let start = if explain {
            explain_start
        } else {
            head.span.start
        };
        let mut end = head.span.end;
        let mut tail = Vec::new();
        while let Some(Token::Union) = self.peek() {
            let union_start = self.peek_span().start;
            self.spend_depth(1).map_err(|e| vec![e])?;
            self.bump();
            let all = self.eat(&Token::All).is_some();
            let part = self.parse_single_query().map_err(|e| vec![e])?;
            end = part.span.end;
            tail.push(UnionPart {
                all,
                query: part,
                span: SourceSpan::new(union_start, end),
            });
        }
        Ok(Query {
            head,
            tail,
            explain,
            explain_verbose,
            explain_raw,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_single_query(&mut self) -> Result<SingleQuery, ParseError> {
        let mut clauses = Vec::new();
        let start = self.peek_span().start;
        let mut end = start;
        while let Some(tok) = self.peek() {
            if matches!(tok, Token::Union | Token::Semicolon) {
                break;
            }
            let clause = self.parse_clause()?;
            end = clause.span().end;
            clauses.push(clause);
        }
        if clauses.is_empty() {
            return Err(ParseError::new(
                ErrorCode::UnexpectedEof,
                "query has no clauses",
                SourceSpan::new(start, end),
            ));
        }
        // Eat trailing semicolons (Cypher allows `query;`).
        while self.eat(&Token::Semicolon).is_some() {}
        Ok(SingleQuery {
            clauses,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_clause(&mut self) -> Result<Clause, ParseError> {
        self.spend_depth(1)?;
        match self.peek() {
            Some(Token::Match) => self.parse_match_clause(false).map(Clause::Match),
            Some(Token::Optional) => {
                let opt_span = self.peek_span();
                self.bump();
                // 3.8: `OPTIONAL CALL` (Neo4j 5.24) — a procedure or a
                // subquery whose empty answer keeps the row with NULLs.
                if matches!(self.peek(), Some(Token::Ident(n)) if n.eq_ignore_ascii_case("CALL")) {
                    if matches!(self.peek_at(1), Some(Token::LBrace | Token::LParen)) {
                        let mut call = self.parse_call_subquery()?;
                        call.optional = true;
                        call.span = SourceSpan::new(opt_span.start, call.span.end);
                        return Ok(Clause::CallSubquery(call));
                    }
                    let mut call = self.parse_call_clause()?;
                    call.optional = true;
                    call.span = SourceSpan::new(opt_span.start, call.span.end);
                    return Ok(Clause::Call(call));
                }
                if !self.check(&Token::Match) {
                    return Err(ParseError::new(
                        ErrorCode::UnexpectedToken,
                        "expected `MATCH` or `CALL` after `OPTIONAL`",
                        self.peek_span(),
                    ));
                }
                let mut clause = self.parse_match_clause(true)?;
                clause.span = SourceSpan::new(opt_span.start, clause.span.end);
                Ok(Clause::Match(clause))
            }
            Some(Token::Return) => self.parse_return_clause().map(Clause::Return),
            Some(Token::With) => self.parse_with_clause().map(Clause::With),
            Some(Token::Unwind) => self.parse_unwind_clause().map(Clause::Unwind),
            Some(Token::Create) => {
                // `CREATE VECTOR INDEX …` / `CREATE FULLTEXT INDEX …` are schema
                // DDL and parse very differently from a graph `CREATE (pattern)`.
                // VECTOR/FULLTEXT are soft keywords (`Ident`s), so peek one ahead.
                if matches!(
                    self.peek_at(1),
                    Some(Token::Ident(name)) if name.eq_ignore_ascii_case("VECTOR")
                ) {
                    self.parse_create_vector_index()
                        .map(Clause::CreateVectorIndex)
                } else if matches!(
                    self.peek_at(1),
                    Some(Token::Ident(name)) if name.eq_ignore_ascii_case("FULLTEXT")
                ) {
                    self.parse_create_fulltext_index()
                        .map(Clause::CreateFulltextIndex)
                } else if matches!(
                    self.peek_at(1),
                    Some(Token::Ident(name)) if name.eq_ignore_ascii_case("CONSTRAINT")
                ) {
                    self.parse_create_constraint().map(Clause::CreateConstraint)
                } else if matches!(
                    self.peek_at(1),
                    Some(Token::Ident(name)) if name.eq_ignore_ascii_case("INDEX")
                ) {
                    self.parse_create_index().map(Clause::CreateIndex)
                } else {
                    self.parse_create_clause().map(Clause::Create)
                }
            }
            Some(Token::Merge) => self.parse_merge_clause().map(Clause::Merge),
            Some(Token::Set) => self.parse_set_clause().map(Clause::Set),
            Some(Token::Remove) => self.parse_remove_clause().map(Clause::Remove),
            Some(Token::Delete) | Some(Token::Detach) => {
                self.parse_delete_clause().map(Clause::Delete)
            }
            // `CALL` is a soft keyword (a non-reserved `Ident`), so it must be
            // matched before the fall-through "expected a clause keyword" arm.
            Some(Token::Ident(name)) if name.eq_ignore_ascii_case("FOREACH") => {
                self.parse_foreach_clause().map(Clause::Foreach)
            }
            Some(Token::Ident(name)) if name.eq_ignore_ascii_case("CALL") => {
                // `CALL {` or the Neo4j 5 scope form `CALL (a, b) {`.
                if matches!(self.peek_at(1), Some(Token::LBrace | Token::LParen)) {
                    self.parse_call_subquery().map(Clause::CallSubquery)
                } else {
                    self.parse_call_clause().map(Clause::Call)
                }
            }
            Some(Token::Ident(name)) if name.eq_ignore_ascii_case("SHOW") => {
                self.parse_show_schema().map(Clause::ShowSchema)
            }
            // 3.8: `ALTER FULLTEXT INDEX <name> SET OPTIONS {…}`. `ALTER` is a
            // soft keyword like `DROP`.
            Some(Token::Ident(name)) if name.eq_ignore_ascii_case("ALTER") => self
                .parse_alter_fulltext_index()
                .map(Clause::AlterFulltextIndex),
            // `DROP …` is schema DDL only (there is no graph `DROP`). Like
            // `CALL`/`SHOW`, `DROP` is a soft keyword: route off the second
            // token — `VECTOR` → vector index, `INDEX`/`FULLTEXT` → fulltext.
            Some(Token::Ident(name)) if name.eq_ignore_ascii_case("DROP") => {
                if matches!(
                    self.peek_at(1),
                    Some(Token::Ident(n)) if n.eq_ignore_ascii_case("VECTOR")
                ) {
                    self.parse_drop_vector_index().map(Clause::DropVectorIndex)
                } else if matches!(
                    self.peek_at(1),
                    Some(Token::Ident(n)) if n.eq_ignore_ascii_case("CONSTRAINT")
                ) {
                    self.parse_drop_constraint().map(Clause::DropConstraint)
                } else {
                    self.parse_drop_fulltext_index()
                        .map(Clause::DropFulltextIndex)
                }
            }
            Some(other) => Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                format!("expected a clause keyword, found `{}`", other.label()),
                self.peek_span(),
            )),
            None => Err(ParseError::new(
                ErrorCode::UnexpectedEof,
                "expected a clause keyword",
                SourceSpan::point(self.src.len()),
            )),
        }
    }

    fn parse_match_clause(&mut self, optional: bool) -> Result<MatchClause, ParseError> {
        let start = self.peek_span().start;
        self.expect(&Token::Match)?;
        let mut patterns = Vec::new();
        patterns.push(self.parse_pattern_part()?);
        while self.eat(&Token::Comma).is_some() {
            patterns.push(self.parse_pattern_part()?);
        }

        let where_ = if self.eat(&Token::Where).is_some() {
            self.spend_depth(1)?;
            Some(self.parse_expression()?)
        } else {
            None
        };

        let end = where_
            .as_ref()
            .map(|e| e.span.end)
            .unwrap_or_else(|| patterns.last().map(|p| p.span.end).unwrap_or(start));

        Ok(MatchClause {
            optional,
            patterns,
            where_,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_return_clause(&mut self) -> Result<ReturnClause, ParseError> {
        let start = self.peek_span().start;
        self.expect(&Token::Return)?;
        let distinct = self.eat(&Token::Distinct).is_some();
        let items = self.parse_projection_list()?;
        self.spend_aggregation_depth(&items)?;
        let (order_by, skip, limit) = self.parse_return_tail()?;
        let end = limit
            .as_ref()
            .map(|e| e.span.end)
            .or_else(|| skip.as_ref().map(|e| e.span.end))
            .or_else(|| order_by.last().map(|o| o.span.end))
            .unwrap_or_else(|| items.last().map(|i| i.span.end).unwrap_or(start));
        Ok(ReturnClause {
            distinct,
            items,
            order_by,
            skip,
            limit,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_with_clause(&mut self) -> Result<WithClause, ParseError> {
        let start = self.peek_span().start;
        self.expect(&Token::With)?;
        let distinct = self.eat(&Token::Distinct).is_some();
        let items = self.parse_projection_list()?;
        self.spend_aggregation_depth(&items)?;
        let (order_by, skip, limit) = self.parse_return_tail()?;
        let where_ = if self.eat(&Token::Where).is_some() {
            self.spend_depth(1)?;
            Some(self.parse_expression()?)
        } else {
            None
        };
        let end = where_
            .as_ref()
            .map(|e| e.span.end)
            .or_else(|| limit.as_ref().map(|e| e.span.end))
            .or_else(|| skip.as_ref().map(|e| e.span.end))
            .or_else(|| order_by.last().map(|o| o.span.end))
            .unwrap_or_else(|| items.last().map(|i| i.span.end).unwrap_or(start));
        Ok(WithClause {
            distinct,
            items,
            order_by,
            skip,
            limit,
            where_,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_return_tail(&mut self) -> Result<ReturnTail, ParseError> {
        let mut order_by = Vec::new();
        if self.eat(&Token::Order).is_some() {
            self.spend_depth(1)?;
            self.expect(&Token::By)?;
            order_by.push(self.parse_order_item()?);
            while self.eat(&Token::Comma).is_some() {
                order_by.push(self.parse_order_item()?);
            }
        }
        let skip = if self.eat(&Token::Skip).is_some() {
            self.spend_depth(1)?;
            Some(self.parse_expression()?)
        } else {
            None
        };
        let limit = if self.eat(&Token::Limit).is_some() {
            self.spend_depth(1)?;
            Some(self.parse_expression()?)
        } else {
            None
        };
        Ok((order_by, skip, limit))
    }

    fn parse_projection_list(&mut self) -> Result<Vec<ProjectionItem>, ParseError> {
        let mut items = Vec::new();
        items.push(self.parse_projection_item()?);
        while self.eat(&Token::Comma).is_some() {
            items.push(self.parse_projection_item()?);
        }
        Ok(items)
    }

    fn parse_projection_item(&mut self) -> Result<ProjectionItem, ParseError> {
        let expr = self.parse_expression()?;
        let alias = if self.eat(&Token::As).is_some() {
            Some(self.expect_alias()?)
        } else {
            None
        };
        let end = alias.as_ref().map(|a| a.span.end).unwrap_or(expr.span.end);
        let span = SourceSpan::new(expr.span.start, end);
        Ok(ProjectionItem {
            expression: expr,
            alias,
            span,
        })
    }

    fn parse_order_item(&mut self) -> Result<OrderItem, ParseError> {
        let expr = self.parse_expression()?;
        let (direction, dir_end) = if self.eat(&Token::Asc).is_some() {
            (OrderDirection::Asc, self.tokens[self.pos - 1].span.end)
        } else if self.eat(&Token::Desc).is_some() {
            (OrderDirection::Desc, self.tokens[self.pos - 1].span.end)
        } else {
            (OrderDirection::Asc, expr.span.end)
        };
        let span = SourceSpan::new(expr.span.start, dir_end);
        Ok(OrderItem {
            expression: expr,
            direction,
            span,
        })
    }

    fn parse_unwind_clause(&mut self) -> Result<UnwindClause, ParseError> {
        let start = self.peek_span().start;
        self.expect(&Token::Unwind)?;
        let list = self.parse_expression()?;
        self.expect(&Token::As)?;
        let alias = self.expect_identifier()?;
        let end = alias.span.end;
        Ok(UnwindClause {
            list,
            alias,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_create_clause(&mut self) -> Result<CreateClause, ParseError> {
        let start = self.peek_span().start;
        self.expect(&Token::Create)?;
        self.in_write_patterns = true;
        let patterns = self.parse_create_patterns();
        self.in_write_patterns = false;
        let patterns = patterns?;
        let end = patterns.last().map(|p| p.span.end).unwrap_or(start);
        Ok(CreateClause {
            patterns,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_create_patterns(&mut self) -> Result<Vec<PatternPart>, ParseError> {
        let mut patterns = vec![self.parse_pattern_part()?];
        while self.eat(&Token::Comma).is_some() {
            patterns.push(self.parse_pattern_part()?);
        }
        Ok(patterns)
    }

    /// `CREATE VECTOR INDEX <name> [IF NOT EXISTS] ON :<Label>(<property>)
    /// METRIC <m> DIMENSION <n> [WITH { r: …, l_build: …, alpha: … }]`
    /// (RFC-030), or the Neo4j 5 dialect
    /// `CREATE VECTOR INDEX <name> [IF NOT EXISTS] FOR (<var>:<Label>) ON
    /// <var>.<property> OPTIONS {indexConfig: {vector.dimensions: <n>,
    /// vector.similarity_function: '<m>'}}` — drivers and tutorials emit the
    /// Neo4j spelling verbatim, and both forms produce the same clause.
    ///
    /// A standalone schema command — `parse_clause` only routes here for the
    /// `CREATE VECTOR` two-token prefix. The parsed clause never reaches the
    /// lowerer; the server intercepts it via `Query::as_create_vector_index`.
    fn parse_create_vector_index(&mut self) -> Result<CreateVectorIndexClause, ParseError> {
        let start = self.peek_span().start;
        self.expect(&Token::Create)?;
        self.expect_soft_keyword("VECTOR")?;
        self.expect_soft_keyword("INDEX")?;
        let name = self.expect_identifier()?;
        // Optional `IF NOT EXISTS` (after the name, before the target) — the
        // next token is `IF` (Ident), the soft keyword `FOR`, or the hard
        // `Token::On`, so this is unambiguous.
        let if_not_exists = self.parse_if_not_exists()?;
        // Dialect fork: `ON` opens the native target, `FOR` the Neo4j one.
        if matches!(self.peek(), Some(Token::Ident(n)) if n.eq_ignore_ascii_case("FOR")) {
            return self.parse_create_vector_index_neo4j(start, name, if_not_exists);
        }
        self.expect_in(&Token::On, "vector-index target")?;
        self.expect(&Token::Colon)?;
        let label = self.expect_identifier()?;
        self.expect(&Token::LParen)?;
        let property = self
            .expect_name()
            .map_err(|e| e.with_help("vector-index property goes in parentheses"))?;
        self.expect(&Token::RParen)?;
        self.expect_soft_keyword("METRIC")?;
        let metric = self.parse_vector_metric()?;
        self.expect_soft_keyword("DIMENSION")?;
        let dim = self.parse_dimension()?;
        let (r, l_build, alpha, quantization) = self.parse_optional_vector_with()?;
        // `self.pos` now points just past the last consumed token.
        let end = self
            .tokens
            .get(self.pos.wrapping_sub(1))
            .map(|s| s.span.end)
            .unwrap_or(start);
        // int8 quantization is cosine-only (the scale-invariant Int8Space).
        if quantization == crate::parser::ast::VectorQuantization::Int8
            && metric != VectorMetric::Cosine
        {
            return Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                "int8 quantization requires METRIC cosine".to_string(),
                SourceSpan::new(start, end),
            ));
        }
        Ok(CreateVectorIndexClause {
            name,
            label,
            property,
            dim,
            metric,
            r,
            l_build,
            alpha,
            quantization,
            if_not_exists,
            span: SourceSpan::new(start, end),
        })
    }

    /// Tail of the Neo4j-5 vector-index spelling: `FOR (<var>:<Label>) ON
    /// <var>.<property> OPTIONS {…}` (the property is also accepted
    /// parenthesized, matching `CREATE INDEX … ON (n.prop)`). Maps onto the
    /// same [`CreateVectorIndexClause`] as the native form; the metric and
    /// dimension have no defaults, so an OPTIONS map that omits them is an
    /// error rather than a guess. The Vamana build overrides stay at their
    /// engine defaults — Neo4j has no vocabulary for them.
    fn parse_create_vector_index_neo4j(
        &mut self,
        start: usize,
        name: Identifier,
        if_not_exists: bool,
    ) -> Result<CreateVectorIndexClause, ParseError> {
        self.expect_soft_keyword("FOR")?;
        let label = self.parse_ddl_node_target()?;
        self.expect_in(&Token::On, "vector-index target")?;
        let property = if self.eat(&Token::LParen).is_some() {
            let p = self.parse_ddl_property_ref()?;
            self.expect_in(&Token::RParen, "vector-index target")?;
            p
        } else {
            self.parse_ddl_property_ref()?
        };
        let (metric, dim) = self.parse_vector_index_options()?;
        let end = self
            .tokens
            .get(self.pos.wrapping_sub(1))
            .map(|s| s.span.end)
            .unwrap_or(start);
        Ok(CreateVectorIndexClause {
            name,
            label,
            property,
            dim,
            metric,
            r: None,
            l_build: None,
            alpha: None,
            quantization: crate::parser::ast::VectorQuantization::None,
            if_not_exists,
            span: SourceSpan::new(start, end),
        })
    }

    /// `OPTIONS { … }` on the Neo4j vector-index form. The recognised keys —
    /// bare, backtick-quoted, or nested one level under `indexConfig` as
    /// Neo4j writes them — are `vector.dimensions` (an integer) and
    /// `vector.similarity_function` (the native `METRIC` vocabulary). Both
    /// are required, so a missing OPTIONS map is itself the error.
    fn parse_vector_index_options(&mut self) -> Result<(VectorMetric, u32), ParseError> {
        let options_span = self.peek_span();
        let mut metric = None;
        let mut dim = None;
        if matches!(self.peek(), Some(Token::Ident(n)) if n.eq_ignore_ascii_case("OPTIONS")) {
            self.bump(); // OPTIONS
            self.parse_vector_options_map(&mut metric, &mut dim)?;
        }
        match (metric, dim) {
            (Some(m), Some(d)) => Ok((m, d)),
            _ => Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                "vector index needs a dimension and a similarity function",
                options_span,
            )
            .with_help(
                "add OPTIONS {indexConfig: {`vector.dimensions`: <n>, \
                 `vector.similarity_function`: 'cosine'}}, or use the native \
                 `… ON :Label(prop) METRIC <m> DIMENSION <n>` form",
            )),
        }
    }

    /// One `{ … }` map of Neo4j vector-index options; `indexConfig` nests
    /// the real keys one map deeper, so this recurses one level. `{}` is
    /// accepted (the missing-key diagnostic fires afterwards).
    fn parse_vector_options_map(
        &mut self,
        metric: &mut Option<VectorMetric>,
        dim: &mut Option<u32>,
    ) -> Result<(), ParseError> {
        self.expect(&Token::LBrace)?;
        if self.eat(&Token::RBrace).is_some() {
            return Ok(());
        }
        loop {
            let key = self.parse_vector_option_key()?;
            match key.name.to_ascii_lowercase().as_str() {
                "indexconfig" => self.parse_vector_options_map(metric, dim)?,
                "vector.dimensions" => *dim = Some(self.parse_dimension()?),
                "vector.similarity_function" => *metric = Some(self.parse_similarity_function()?),
                other => {
                    return Err(ParseError::new(
                        ErrorCode::UnexpectedToken,
                        format!(
                            "unknown vector-index option `{other}` (expected \
                             indexConfig, vector.dimensions, or \
                             vector.similarity_function)"
                        ),
                        key.span,
                    ));
                }
            }
            if self.eat(&Token::Comma).is_some() {
                continue;
            }
            break;
        }
        self.expect(&Token::RBrace)?;
        Ok(())
    }

    /// A Neo4j option key up to its `:`. The dotted tail of a bare
    /// `vector.dimensions` is folded into one name so it compares equal to
    /// the backtick-quoted spelling (one `QuotedIdent` token).
    fn parse_vector_option_key(&mut self) -> Result<Identifier, ParseError> {
        let mut key = self.expect_name()?;
        while self.eat(&Token::Dot).is_some() {
            let seg = self.expect_name()?;
            key = Identifier::new(
                format!("{}.{}", key.name, seg.name),
                SourceSpan::new(key.span.start, seg.span.end),
            );
        }
        self.expect(&Token::Colon)?;
        Ok(key)
    }

    /// `vector.similarity_function` value — Neo4j writes a quoted string
    /// (`'cosine'`); a bare word is accepted too. Same vocabulary as the
    /// native `METRIC` (see [`parse_vector_metric`](Self::parse_vector_metric)).
    fn parse_similarity_function(&mut self) -> Result<VectorMetric, ParseError> {
        let next = self.bump().ok_or_else(|| {
            ParseError::new(
                ErrorCode::UnexpectedEof,
                "expected a similarity function (cosine, dot, or euclidean), \
                 found end of input",
                SourceSpan::point(self.src.len()),
            )
        })?;
        let word = match &next.value {
            Token::String(s) => Some(s.as_str()),
            Token::Ident(s) => Some(s.as_str()),
            _ => None,
        };
        if let Some(m) = word.and_then(VectorMetric::from_keyword) {
            return Ok(m);
        }
        Err(ParseError::new(
            ErrorCode::UnexpectedToken,
            format!(
                "expected a similarity function (cosine, dot, or euclidean), \
                 found `{}`",
                next.value.label()
            ),
            next.span,
        ))
    }

    /// `CREATE FULLTEXT INDEX <name> [IF NOT EXISTS] ON :Label(prop1[, prop2,
    /// …])`, or the Neo4j 5 dialect `CREATE FULLTEXT INDEX <name> [IF NOT
    /// EXISTS] FOR (<var>:<Label>) ON EACH [<var>.prop1[, <var>.prop2, …]]` —
    /// both forms produce the same clause. Routed here off the `CREATE
    /// FULLTEXT` two-token prefix. Never reaches the lowerer; the server
    /// intercepts it via `Query::as_create_fulltext_index`.
    fn parse_create_fulltext_index(&mut self) -> Result<CreateFulltextIndexClause, ParseError> {
        let start = self.peek_span().start;
        self.expect(&Token::Create)?;
        self.expect_soft_keyword("FULLTEXT")?;
        self.expect_soft_keyword("INDEX")?;
        let name = self.expect_identifier()?;
        // Optional `IF NOT EXISTS` (after the name, before the target).
        let if_not_exists = self.parse_if_not_exists()?;
        // Dialect fork, as for the vector index: `FOR` opens the Neo4j form.
        if matches!(self.peek(), Some(Token::Ident(n)) if n.eq_ignore_ascii_case("FOR")) {
            self.bump(); // FOR
            let label = self.parse_ddl_node_target()?;
            self.expect_in(&Token::On, "fulltext-index target")?;
            self.expect_soft_keyword("EACH")?;
            self.expect(&Token::LBracket)?;
            let mut properties = vec![self.parse_ddl_property_ref()?];
            while self.eat(&Token::Comma).is_some() {
                properties.push(self.parse_ddl_property_ref()?);
            }
            self.expect_in(&Token::RBracket, "fulltext-index property list")?;
            let analyzer = self.parse_fulltext_index_options()?;
            let end = self
                .tokens
                .get(self.pos.wrapping_sub(1))
                .map(|s| s.span.end)
                .unwrap_or(start);
            return Ok(CreateFulltextIndexClause {
                name,
                label,
                properties,
                if_not_exists,
                analyzer,
                span: SourceSpan::new(start, end),
            });
        }
        self.expect_in(&Token::On, "fulltext-index target")?;
        self.expect(&Token::Colon)?;
        let label = self.expect_identifier()?;
        self.expect(&Token::LParen)?;
        // One or more comma-separated text properties.
        let mut properties = vec![self
            .expect_name()
            .map_err(|e| e.with_help("fulltext-index properties go in parentheses"))?];
        while matches!(self.peek(), Some(Token::Comma)) {
            self.bump();
            properties.push(self.expect_name()?);
        }
        self.expect(&Token::RParen)?;
        let analyzer = self.parse_fulltext_index_options()?;
        let end = self
            .tokens
            .get(self.pos.wrapping_sub(1))
            .map(|s| s.span.end)
            .unwrap_or(start);
        Ok(CreateFulltextIndexClause {
            name,
            label,
            properties,
            if_not_exists,
            analyzer,
            span: SourceSpan::new(start, end),
        })
    }

    /// Optional `OPTIONS { … }` after a full-text index target. Recognised:
    /// `analyzer` (`'folded'`, the default, or `'exact'`), the Neo4j nesting
    /// `indexConfig: { `fulltext.analyzer`: …, `fulltext.eventually_consistent`:
    /// <bool> }` (NamiDB indexes are always consistent, so the latter is
    /// accepted and has no effect). Any other key is an error, so a typo can
    /// never silently build an index with the wrong analyzer.
    fn parse_fulltext_index_options(&mut self) -> Result<Option<TextAnalyzer>, ParseError> {
        if !matches!(self.peek(), Some(Token::Ident(n)) if n.eq_ignore_ascii_case("OPTIONS")) {
            return Ok(None);
        }
        let options_span = self.bump().map(|token| token.span); // OPTIONS
        let mut analyzer = None;
        let mut stopwords = None;
        self.parse_fulltext_options_map(&mut analyzer, &mut stopwords, 0)?;
        // `stopwords: true` selects the stop-word variant of a language
        // analyzer; it has no meaning for the others.
        if let Some(on) = stopwords {
            let base = analyzer.unwrap_or_default();
            analyzer = Some(base.with_stopwords(on).ok_or_else(|| {
                ParseError::new(
                    ErrorCode::UnexpectedToken,
                    "full-text option `stopwords` needs a language analyzer \
                     ('spanish' or 'english')",
                    options_span.unwrap_or_else(|| SourceSpan::point(self.src.len())),
                )
            })?);
        }
        Ok(analyzer)
    }

    /// `ALTER FULLTEXT INDEX <name> SET OPTIONS {analyzer: …, stopwords: …}`
    /// (3.8). The options map is parsed exactly like `CREATE FULLTEXT
    /// INDEX`'s (same keys, the Neo4j `indexConfig` nesting, same errors); at
    /// least one of `analyzer` / `stopwords` is required. Never reaches the
    /// lowerer; the server intercepts it via `Query::as_alter_fulltext_index`.
    fn parse_alter_fulltext_index(&mut self) -> Result<AlterFulltextIndexClause, ParseError> {
        let start = self.peek_span().start;
        self.expect_soft_keyword("ALTER")?;
        if !matches!(self.peek(), Some(Token::Ident(n)) if n.eq_ignore_ascii_case("FULLTEXT")) {
            return Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                "expected `FULLTEXT INDEX` after `ALTER` (only full-text indexes can be \
                 altered: `ALTER FULLTEXT INDEX <name> SET OPTIONS {analyzer: …}`)",
                self.peek_span(),
            ));
        }
        self.expect_soft_keyword("FULLTEXT")?;
        self.expect_soft_keyword("INDEX")?;
        let name = self.expect_identifier()?;
        self.expect_in(&Token::Set, "ALTER FULLTEXT INDEX")?;
        if !matches!(self.peek(), Some(Token::Ident(n)) if n.eq_ignore_ascii_case("OPTIONS")) {
            return Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                "expected `OPTIONS {…}` after `SET`",
                self.peek_span(),
            ));
        }
        let options_span = self.peek_span();
        self.bump(); // OPTIONS
        let mut analyzer = None;
        let mut stopwords = None;
        self.parse_fulltext_options_map(&mut analyzer, &mut stopwords, 0)?;
        if analyzer.is_none() && stopwords.is_none() {
            return Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                "ALTER FULLTEXT INDEX … SET OPTIONS needs `analyzer` or `stopwords`",
                options_span,
            ));
        }
        if stopwords == Some(true) && analyzer.is_some_and(|a: TextAnalyzer| !a.is_language()) {
            return Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                "full-text option `stopwords` needs a language analyzer \
                 ('spanish' or 'english')",
                options_span,
            ));
        }
        let end = self
            .tokens
            .get(self.pos.wrapping_sub(1))
            .map(|s| s.span.end)
            .unwrap_or(start);
        Ok(AlterFulltextIndexClause {
            name,
            analyzer,
            stopwords,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_fulltext_options_map(
        &mut self,
        analyzer: &mut Option<TextAnalyzer>,
        stopwords: &mut Option<bool>,
        depth: usize,
    ) -> Result<(), ParseError> {
        self.expect(&Token::LBrace)?;
        if self.eat(&Token::RBrace).is_some() {
            return Ok(());
        }
        loop {
            let key = self.parse_vector_option_key()?;
            match key.name.to_ascii_lowercase().as_str() {
                "indexconfig" if depth == 0 => {
                    self.parse_fulltext_options_map(analyzer, stopwords, 1)?
                }
                "stopwords" | "fulltext.stopwords" => {
                    let next = self.bump();
                    *stopwords = Some(match next.as_ref().map(|token| &token.value) {
                        Some(Token::True) => true,
                        Some(Token::False) => false,
                        _ => {
                            return Err(ParseError::new(
                                ErrorCode::UnexpectedToken,
                                "full-text option `stopwords` must be true or false",
                                next.map(|token| token.span).unwrap_or(key.span),
                            ));
                        }
                    });
                }
                "analyzer" | "fulltext.analyzer" => {
                    let next = self.bump().ok_or_else(|| {
                        ParseError::new(
                            ErrorCode::UnexpectedEof,
                            "expected a full-text analyzer name ('folded', 'exact', \
                             'spanish' or 'english'), found end of input",
                            SourceSpan::point(self.src.len()),
                        )
                    })?;
                    let word = match &next.value {
                        Token::String(s) | Token::Ident(s) => Some(s.as_str()),
                        _ => None,
                    };
                    *analyzer = Some(word.and_then(TextAnalyzer::from_name).ok_or_else(|| {
                        ParseError::new(
                            ErrorCode::UnexpectedToken,
                            format!(
                                "unknown full-text analyzer `{}` (expected one of: {})",
                                word.map(str::to_owned)
                                    .unwrap_or_else(|| next.value.label().to_owned()),
                                TextAnalyzer::NAMES.join(", ")
                            ),
                            next.span,
                        )
                    })?);
                }
                "fulltext.eventually_consistent" => {
                    let next = self.bump();
                    if !matches!(
                        next.as_ref().map(|token| &token.value),
                        Some(Token::True | Token::False)
                    ) {
                        return Err(ParseError::new(
                            ErrorCode::UnexpectedToken,
                            "`fulltext.eventually_consistent` must be true or false",
                            next.map(|token| token.span).unwrap_or(key.span),
                        ));
                    }
                }
                other => {
                    return Err(ParseError::new(
                        ErrorCode::UnexpectedToken,
                        format!(
                            "unknown full-text index option `{other}` (expected analyzer, \
                             stopwords, indexConfig, fulltext.analyzer, fulltext.stopwords, \
                             or fulltext.eventually_consistent)"
                        ),
                        key.span,
                    ));
                }
            }
            if self.eat(&Token::Comma).is_some() {
                continue;
            }
            break;
        }
        self.expect(&Token::RBrace)?;
        Ok(())
    }

    /// `DROP VECTOR INDEX <name> [IF EXISTS]`. Routed here off the
    /// `DROP VECTOR` two-token prefix. Never reaches the lowerer; the server
    /// intercepts it via `Query::as_drop_vector_index`.
    fn parse_drop_vector_index(&mut self) -> Result<DropVectorIndexClause, ParseError> {
        let start = self.peek_span().start;
        self.expect_soft_keyword("DROP")?;
        self.expect_soft_keyword("VECTOR")?;
        self.expect_soft_keyword("INDEX")?;
        let name = self.expect_identifier()?;
        let if_exists = self.parse_if_exists()?;
        let end = self
            .tokens
            .get(self.pos.wrapping_sub(1))
            .map(|s| s.span.end)
            .unwrap_or(start);
        Ok(DropVectorIndexClause {
            name,
            if_exists,
            span: SourceSpan::new(start, end),
        })
    }

    /// `DROP INDEX <name> [IF EXISTS]` / `DROP FULLTEXT INDEX <name>
    /// [IF EXISTS]` — both spellings drop a fulltext index. Routed here off a
    /// `DROP` prefix that is not `DROP VECTOR`. Never reaches the lowerer; the
    /// server intercepts it via `Query::as_drop_fulltext_index`.
    fn parse_drop_fulltext_index(&mut self) -> Result<DropFulltextIndexClause, ParseError> {
        let start = self.peek_span().start;
        self.expect_soft_keyword("DROP")?;
        if matches!(self.peek(), Some(Token::Ident(n)) if n.eq_ignore_ascii_case("FULLTEXT")) {
            self.bump();
        }
        self.expect_soft_keyword("INDEX")?;
        let name = self.expect_identifier()?;
        let if_exists = self.parse_if_exists()?;
        let end = self
            .tokens
            .get(self.pos.wrapping_sub(1))
            .map(|s| s.span.end)
            .unwrap_or(start);
        Ok(DropFulltextIndexClause {
            name,
            if_exists,
            span: SourceSpan::new(start, end),
        })
    }

    /// `DROP CONSTRAINT name [IF EXISTS]` or, by definition,
    /// `DROP CONSTRAINT [name] [IF EXISTS] ON (n:L) ASSERT <props> IS UNIQUE`
    /// (Neo4j 4) / `… FOR (n:L) REQUIRE <props> IS UNIQUE`. `IF EXISTS` is also
    /// accepted right after `CONSTRAINT` and at the end. Never reaches the
    /// lowerer; the server intercepts it via `Query::as_drop_constraint`.
    fn parse_drop_constraint(&mut self) -> Result<DropConstraintClause, ParseError> {
        let start = self.peek_span().start;
        self.expect_soft_keyword("DROP")?;
        self.expect_soft_keyword("CONSTRAINT")?;
        let mut if_exists = self.parse_if_exists()?;
        let name = self.parse_optional_ddl_name();
        if_exists |= self.parse_if_exists()?;
        let mut label = None;
        let mut properties = Vec::new();
        let assert_kw = if self.eat(&Token::On).is_some() {
            Some("ASSERT")
        } else if matches!(self.peek(), Some(Token::Ident(n)) if n.eq_ignore_ascii_case("FOR")) {
            self.bump();
            Some("REQUIRE")
        } else {
            None
        };
        if let Some(assert_kw) = assert_kw {
            label = Some(self.parse_ddl_node_target()?);
            // Accept either spelling after either target keyword.
            if matches!(self.peek(), Some(Token::Ident(n)) if n.eq_ignore_ascii_case("ASSERT") || n.eq_ignore_ascii_case("REQUIRE"))
            {
                self.bump();
            } else {
                self.expect_soft_keyword(assert_kw)?;
            }
            properties = self.parse_ddl_property_refs()?;
            self.expect_in(&Token::Is, "constraint requires `IS UNIQUE`")?;
            self.expect_soft_keyword("UNIQUE")?;
            if_exists |= self.parse_if_exists()?;
        } else if name.is_none() {
            return Err(ParseError::new(
                ErrorCode::UnexpectedEof,
                "DROP CONSTRAINT needs a constraint name or `ON (n:Label) ASSERT n.p IS UNIQUE`",
                self.peek_span(),
            ));
        }
        let end = self
            .tokens
            .get(self.pos.wrapping_sub(1))
            .map(|s| s.span.end)
            .unwrap_or(start);
        Ok(DropConstraintClause {
            name,
            label,
            properties,
            if_exists,
            span: SourceSpan::new(start, end),
        })
    }

    /// Optional `IF EXISTS` (after a DROP target's name) — the DROP-side twin
    /// of [`parse_if_not_exists`](Self::parse_if_not_exists). Consumes both
    /// tokens only when `IF` is present; returns whether the clause was seen.
    fn parse_if_exists(&mut self) -> Result<bool, ParseError> {
        if matches!(self.peek(), Some(Token::Ident(n)) if n.eq_ignore_ascii_case("IF")) {
            self.bump(); // IF
            self.expect_soft_keyword("EXISTS")?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Optional constraint/index name: an identifier that is not a soft keyword
    /// starting the rest of the statement (`FOR` → target, `IF` → `IF NOT
    /// EXISTS`). `ON` is a hard keyword token, so it never reads as a name.
    fn parse_optional_ddl_name(&mut self) -> Option<Identifier> {
        if let Some(Token::Ident(n)) = self.peek() {
            if !n.eq_ignore_ascii_case("FOR") && !n.eq_ignore_ascii_case("IF") {
                return self.expect_identifier().ok();
            }
        }
        None
    }

    /// Optional `IF NOT EXISTS` (after a DDL object's name). Consumes the three
    /// tokens only when all are present; returns whether the clause was seen.
    fn parse_if_not_exists(&mut self) -> Result<bool, ParseError> {
        if matches!(self.peek(), Some(Token::Ident(n)) if n.eq_ignore_ascii_case("IF")) {
            self.bump(); // IF
            self.expect_in(&Token::Not, "`IF NOT EXISTS`")?;
            self.expect_soft_keyword("EXISTS")?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Parse a constraint's property reference(s): either a single `n.prop` or a
    /// parenthesized list `(n.a, n.b, …)` for a composite constraint.
    fn parse_ddl_property_refs(&mut self) -> Result<Vec<Identifier>, ParseError> {
        if self.eat(&Token::LParen).is_some() {
            let mut props = vec![self.parse_ddl_property_ref()?];
            while self.eat(&Token::Comma).is_some() {
                props.push(self.parse_ddl_property_ref()?);
            }
            self.expect_in(&Token::RParen, "constraint property list")?;
            Ok(props)
        } else {
            Ok(vec![self.parse_ddl_property_ref()?])
        }
    }

    /// Parse `(<var>:<Label>)` returning the label identifier (the variable is
    /// only a binding for the `REQUIRE`/`ON` property reference).
    fn parse_ddl_node_target(&mut self) -> Result<Identifier, ParseError> {
        self.expect(&Token::LParen)?;
        let _var = self.expect_identifier()?;
        self.expect(&Token::Colon)?;
        let label = self.expect_identifier()?;
        self.expect(&Token::RParen)?;
        Ok(label)
    }

    /// Parse `()-[<var>:<Type>]-()` (either arrow, or none) returning the
    /// relationship type.
    fn parse_ddl_relationship_target(&mut self) -> Result<Identifier, ParseError> {
        self.expect(&Token::LParen)?;
        self.expect(&Token::RParen)?;
        if self.eat(&Token::ArrowLeft).is_none() {
            self.eat(&Token::Lt);
            self.expect(&Token::Minus)?;
        }
        self.expect(&Token::LBracket)?;
        let _var = self.expect_identifier()?;
        self.expect(&Token::Colon)?;
        let edge_type = self.expect_identifier()?;
        self.expect(&Token::RBracket)?;
        if self.eat(&Token::Arrow).is_none() {
            self.expect(&Token::Minus)?;
            self.eat(&Token::Gt);
        }
        self.expect(&Token::LParen)?;
        self.expect(&Token::RParen)?;
        Ok(edge_type)
    }

    /// Parse a `<var>.<property>` reference, returning the property identifier.
    fn parse_ddl_property_ref(&mut self) -> Result<Identifier, ParseError> {
        let _var = self.expect_identifier()?;
        self.expect(&Token::Dot)?;
        self.expect_name()
    }

    /// `CREATE CONSTRAINT [name] [IF NOT EXISTS] FOR (n:Label) REQUIRE (n.p, …)
    /// IS UNIQUE` (Neo4j 5), or the legacy `ON (n:Label) ASSERT … IS UNIQUE`
    /// (Neo4j 4). The `REQUIRE`/`ASSERT` target is a single `n.prop` or a
    /// parenthesized list for a composite constraint.
    fn parse_create_constraint(&mut self) -> Result<CreateConstraintClause, ParseError> {
        let start = self.peek_span().start;
        self.expect(&Token::Create)?;
        self.expect_soft_keyword("CONSTRAINT")?;
        let name = self.parse_optional_ddl_name();
        let if_not_exists = self.parse_if_not_exists()?;
        // FOR … REQUIRE … (5.x) or ON … ASSERT … (4.x).
        let assert_kw = if self.eat(&Token::On).is_some() {
            "ASSERT"
        } else {
            self.expect_soft_keyword("FOR")?;
            "REQUIRE"
        };
        let label = self.parse_ddl_node_target()?;
        self.expect_soft_keyword(assert_kw)?;
        let properties = self.parse_ddl_property_refs()?;
        self.expect_in(&Token::Is, "constraint requires `IS UNIQUE`")?;
        let end = self.expect_soft_keyword("UNIQUE")?.end;
        Ok(CreateConstraintClause {
            name,
            label,
            properties,
            if_not_exists,
            span: SourceSpan::new(start, end),
        })
    }

    /// `SHOW CONSTRAINT[S]` / `SHOW INDEX[ES]` — schema introspection. Only the
    /// bare form; trailing Neo4j modifiers (`BRIEF`/`VERBOSE`/`YIELD …`) are not
    /// accepted.
    fn parse_show_schema(&mut self) -> Result<ShowSchemaClause, ParseError> {
        let start = self.peek_span().start;
        self.expect_soft_keyword("SHOW")?;
        let span = self.peek_span();
        let kind = match self.peek() {
            Some(Token::Ident(kw))
                if kw.eq_ignore_ascii_case("CONSTRAINTS")
                    || kw.eq_ignore_ascii_case("CONSTRAINT") =>
            {
                ShowKind::Constraints
            }
            Some(Token::Ident(kw))
                if kw.eq_ignore_ascii_case("INDEXES") || kw.eq_ignore_ascii_case("INDEX") =>
            {
                ShowKind::Indexes
            }
            other => {
                return Err(ParseError::new(
                    ErrorCode::UnexpectedToken,
                    format!(
                        "expected `CONSTRAINTS` or `INDEXES` after `SHOW`, found `{}`",
                        other.map(|t| t.label()).unwrap_or("end of input")
                    ),
                    span,
                ));
            }
        };
        self.bump(); // consume the object keyword
        Ok(ShowSchemaClause {
            kind,
            span: SourceSpan::new(start, span.end),
        })
    }

    /// `CREATE INDEX [name] [IF NOT EXISTS] FOR (n:Label) ON (n.prop)` (Neo4j 5),
    /// or the legacy `ON :Label(prop)` (Neo4j 4).
    fn parse_create_index(&mut self) -> Result<CreateIndexClause, ParseError> {
        let start = self.peek_span().start;
        self.expect(&Token::Create)?;
        self.expect_soft_keyword("INDEX")?;
        let name = self.parse_optional_ddl_name();
        let if_not_exists = self.parse_if_not_exists()?;
        let (label, properties, end);
        let mut relationship = false;
        if self.eat(&Token::On).is_some() {
            // Legacy: ON :Label(a[, b, …])
            self.expect(&Token::Colon)?;
            label = self.expect_identifier()?;
            self.expect(&Token::LParen)?;
            let mut props = vec![self.expect_name()?];
            while self.eat(&Token::Comma).is_some() {
                props.push(self.expect_name()?);
            }
            properties = props;
            end = self.expect_in(&Token::RParen, "index target")?.span.end;
        } else {
            // Modern: FOR (n:Label) ON (n.a[, n.b, …]), or a relationship
            // target FOR ()-[r:T]-() ON (r.p).
            self.expect_soft_keyword("FOR")?;
            if matches!(self.peek(), Some(Token::LParen))
                && matches!(self.peek_at(1), Some(Token::RParen))
            {
                relationship = true;
                label = self.parse_ddl_relationship_target()?;
            } else {
                label = self.parse_ddl_node_target()?;
            }
            self.expect_in(&Token::On, "index requires `ON (n.prop)`")?;
            self.expect(&Token::LParen)?;
            let mut props = vec![self.parse_ddl_property_ref()?];
            while self.eat(&Token::Comma).is_some() {
                props.push(self.parse_ddl_property_ref()?);
            }
            properties = props;
            end = self.expect_in(&Token::RParen, "index target")?.span.end;
        }
        if relationship && properties.len() != 1 {
            return Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                "a relationship index covers exactly one property",
                SourceSpan::new(start, end),
            ));
        }
        Ok(CreateIndexClause {
            name,
            label,
            properties,
            if_not_exists,
            span: SourceSpan::new(start, end),
            relationship,
        })
    }

    fn parse_vector_metric(&mut self) -> Result<VectorMetric, ParseError> {
        let next = self.bump().ok_or_else(|| {
            ParseError::new(
                ErrorCode::UnexpectedEof,
                "expected a metric (cosine, dot, or euclidean), found end of input",
                SourceSpan::point(self.src.len()),
            )
        })?;
        if let Token::Ident(name) = &next.value {
            if let Some(m) = VectorMetric::from_keyword(name) {
                return Ok(m);
            }
        }
        Err(ParseError::new(
            ErrorCode::UnexpectedToken,
            format!(
                "expected a metric (cosine, dot, or euclidean), found `{}`",
                next.value.label()
            ),
            next.span,
        ))
    }

    fn parse_dimension(&mut self) -> Result<u32, ParseError> {
        let next = self.bump().ok_or_else(|| {
            ParseError::new(
                ErrorCode::UnexpectedEof,
                "expected DIMENSION integer, found end of input",
                SourceSpan::point(self.src.len()),
            )
        })?;
        if let Token::Integer(n) = next.value {
            return u32::try_from(n).map_err(|_| {
                ParseError::new(
                    ErrorCode::InvalidNumber,
                    format!("DIMENSION must be a non-negative integer that fits in u32, got {n}"),
                    next.span,
                )
            });
        }
        Err(ParseError::new(
            ErrorCode::UnexpectedToken,
            format!("expected DIMENSION integer, found `{}`", next.value.label()),
            next.span,
        ))
    }

    /// Optional `WITH { r: …, l_build: …, alpha: … }` build overrides.
    /// Returns all-`None` when the clause is absent. `WITH` is a reserved
    /// keyword (`Token::With`), unlike the other DDL words which are soft.
    fn parse_optional_vector_with(&mut self) -> Result<VectorBuildOverrides, ParseError> {
        use crate::parser::ast::VectorQuantization;
        if !self.check(&Token::With) {
            return Ok((None, None, None, VectorQuantization::None));
        }
        self.bump(); // WITH
        self.expect(&Token::LBrace)?;
        let mut r = None;
        let mut l_build = None;
        let mut alpha = None;
        let mut quantization = VectorQuantization::None;
        loop {
            let key = self.expect_identifier()?;
            self.expect(&Token::Colon)?;
            match key.name.to_ascii_lowercase().as_str() {
                "r" => {
                    r = Some(self.parse_vector_option_int("r")?);
                }
                "l_build" => {
                    l_build = Some(self.parse_vector_option_int("l_build")?);
                }
                "alpha" => {
                    alpha = Some(self.parse_vector_option_float("alpha")?);
                }
                "quantization" => {
                    let word = self.expect_identifier()?;
                    quantization =
                        VectorQuantization::from_keyword(&word.name).ok_or_else(|| {
                            ParseError::new(
                                ErrorCode::UnexpectedToken,
                                format!(
                                    "unknown quantization `{}` (expected none or int8)",
                                    word.name
                                ),
                                word.span,
                            )
                        })?;
                }
                other => {
                    return Err(ParseError::new(
                        ErrorCode::UnexpectedToken,
                        format!(
                            "unknown vector-index option `{other}` \
                             (expected r, l_build, alpha, or quantization)"
                        ),
                        key.span,
                    ));
                }
            }
            if self.eat(&Token::Comma).is_some() {
                continue;
            }
            break;
        }
        self.expect(&Token::RBrace)?;
        Ok((r, l_build, alpha, quantization))
    }

    fn parse_vector_option_int(&mut self, ctx: &str) -> Result<usize, ParseError> {
        let next = self.bump().ok_or_else(|| {
            ParseError::new(
                ErrorCode::UnexpectedEof,
                format!("expected {ctx} integer, found end of input"),
                SourceSpan::point(self.src.len()),
            )
        })?;
        if let Token::Integer(n) = next.value {
            return usize::try_from(n).map_err(|_| {
                ParseError::new(
                    ErrorCode::InvalidNumber,
                    format!("{ctx} must be a non-negative integer, got {n}"),
                    next.span,
                )
            });
        }
        Err(ParseError::new(
            ErrorCode::UnexpectedToken,
            format!("expected {ctx} integer, found `{}`", next.value.label()),
            next.span,
        ))
    }

    fn parse_vector_option_float(&mut self, ctx: &str) -> Result<f32, ParseError> {
        let next = self.bump().ok_or_else(|| {
            ParseError::new(
                ErrorCode::UnexpectedEof,
                format!("expected {ctx} number, found end of input"),
                SourceSpan::point(self.src.len()),
            )
        })?;
        match next.value {
            Token::Integer(n) => Ok(n as f32),
            Token::Float(x) => Ok(x as f32),
            _ => Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                format!("expected {ctx} number, found `{}`", next.value.label()),
                next.span,
            )),
        }
    }

    /// `CALL <namespace>.<name>([args]) [YIELD <item>, …]` (RFC-008 PR1).
    /// `CALL`/`YIELD` are soft keywords (non-reserved `Ident`s). A leading
    /// source clause; the lowerer turns it into a `LogicalPlan::CallProcedure`.
    /// `FOREACH (<var> IN <list> | <clause>…)`. The inner clauses are parsed
    /// with the same `parse_clause` recursion (so nested FOREACH works); the
    /// lowerer rejects any inner clause that is not an updating clause.
    fn parse_foreach_clause(&mut self) -> Result<ForeachClause, ParseError> {
        let start = self.peek_span().start;
        self.expect_soft_keyword("FOREACH")?;
        self.expect(&Token::LParen)?;
        let variable = self.expect_identifier()?;
        self.expect(&Token::In)?;
        let list = self.parse_expression()?;
        self.expect(&Token::Pipe)?;
        let mut body = Vec::new();
        while !self.check(&Token::RParen) {
            if self.peek().is_none() {
                return Err(ParseError::new(
                    ErrorCode::UnexpectedEof,
                    "unterminated FOREACH: expected `)`",
                    self.peek_span(),
                ));
            }
            body.push(self.parse_clause()?);
        }
        let end = self.expect(&Token::RParen)?.span.end;
        if body.is_empty() {
            return Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                "FOREACH body must contain at least one update clause",
                SourceSpan::new(start, end),
            ));
        }
        Ok(ForeachClause {
            variable,
            list,
            body,
            span: SourceSpan::new(start, end),
        })
    }

    /// `CALL { <query> }` — a subquery block. The body is a full query: one or
    /// more `parse_clause` sequences joined by `UNION` / `UNION ALL`, terminated
    /// by the closing `}`.
    fn parse_call_subquery(&mut self) -> Result<CallSubqueryClause, ParseError> {
        let start = self.peek_span().start;
        self.expect_soft_keyword("CALL")?;
        // Variable scope clause (Neo4j 5): `CALL (a, b) { … }` imports `a`
        // and `b` exactly like a leading `WITH a, b` inside the body;
        // `CALL () { … }` imports nothing; `CALL (*) { … }` (3.8) sees the
        // whole outer scope.
        let mut import_all = false;
        let scope = if self.eat(&Token::LParen).is_some() {
            let mut vars = Vec::new();
            if self.eat(&Token::Star).is_some() {
                import_all = true;
            } else if !self.check(&Token::RParen) {
                vars.push(self.expect_identifier()?);
                while self.eat(&Token::Comma).is_some() {
                    vars.push(self.expect_identifier()?);
                }
            }
            self.expect_in(&Token::RParen, "CALL subquery variable scope")?;
            Some(vars)
        } else {
            None
        };
        self.expect(&Token::LBrace)?;
        let qstart = self.peek_span().start;
        let mut head = self.parse_brace_terminated_single_query()?;
        if let Some(vars) = scope.filter(|vars| !vars.is_empty()) {
            let span = SourceSpan::new(
                vars[0].span.start,
                vars.last().map(|v| v.span.end).unwrap_or(qstart),
            );
            let items = vars
                .into_iter()
                .map(|v| ProjectionItem {
                    span: v.span,
                    expression: Expression {
                        span: v.span,
                        kind: ExpressionKind::Variable(v),
                    },
                    alias: None,
                })
                .collect();
            head.clauses.insert(
                0,
                Clause::With(WithClause {
                    distinct: false,
                    items,
                    order_by: Vec::new(),
                    skip: None,
                    limit: None,
                    where_: None,
                    span,
                }),
            );
        }
        let mut tail = Vec::new();
        while matches!(self.peek(), Some(Token::Union)) {
            let union_start = self.peek_span().start;
            self.bump();
            let all = self.eat(&Token::All).is_some();
            let part = self.parse_brace_terminated_single_query()?;
            let end = part.span.end;
            tail.push(UnionPart {
                all,
                query: part,
                span: SourceSpan::new(union_start, end),
            });
        }
        let rbrace = self.expect(&Token::RBrace)?;
        let qspan = SourceSpan::new(qstart, rbrace.span.start);
        let mut end = rbrace.span.end;
        // `IN TRANSACTIONS [OF <n> ROW[S]]` (3.6).
        let in_transactions = if self.check(&Token::In)
            && matches!(
                self.peek_at(1),
                Some(Token::Ident(n)) if n.eq_ignore_ascii_case("TRANSACTIONS")
            ) {
            let in_span = self.bump().map(|t| t.span).unwrap_or(rbrace.span);
            let mut itx_end = self.bump().map(|t| t.span.end).unwrap_or(in_span.end);
            let batch_rows = if matches!(
                self.peek(),
                Some(Token::Ident(n)) if n.eq_ignore_ascii_case("OF")
            ) {
                self.bump();
                let n = self.parse_expression()?;
                if !matches!(
                    self.peek(),
                    Some(Token::Ident(w))
                        if w.eq_ignore_ascii_case("ROWS") || w.eq_ignore_ascii_case("ROW")
                ) {
                    return Err(ParseError::new(
                        ErrorCode::UnexpectedToken,
                        "expected `ROWS` after `IN TRANSACTIONS OF <n>`",
                        self.peek_span(),
                    ));
                }
                itx_end = self.bump().map(|t| t.span.end).unwrap_or(itx_end);
                Some(n)
            } else {
                None
            };
            end = itx_end;
            Some(InTransactions {
                batch_rows,
                span: SourceSpan::new(in_span.start, itx_end),
            })
        } else {
            None
        };
        Ok(CallSubqueryClause {
            query: Query {
                head,
                tail,
                explain: false,
                explain_verbose: false,
                explain_raw: false,
                span: qspan,
            },
            in_transactions,
            optional: false,
            import_all,
            span: SourceSpan::new(start, end),
        })
    }

    /// Parse one inner query of a CALL block: clauses up to a `UNION` or the
    /// closing `}`. (`parse_single_query` only stops at top-level UNION/`;`.)
    fn parse_brace_terminated_single_query(&mut self) -> Result<SingleQuery, ParseError> {
        let start = self.peek_span().start;
        let mut end = start;
        let mut clauses = Vec::new();
        while !self.check(&Token::RBrace) && !matches!(self.peek(), Some(Token::Union)) {
            if self.peek().is_none() {
                return Err(ParseError::new(
                    ErrorCode::UnexpectedEof,
                    "unterminated CALL subquery: expected `}`",
                    self.peek_span(),
                ));
            }
            let clause = self.parse_clause()?;
            end = clause.span().end;
            clauses.push(clause);
        }
        if clauses.is_empty() {
            return Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                "CALL subquery body must contain at least one clause",
                SourceSpan::new(start, end.max(start)),
            ));
        }
        Ok(SingleQuery {
            clauses,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_call_clause(&mut self) -> Result<CallClause, ParseError> {
        let start = self.peek_span().start;
        self.expect_soft_keyword("CALL")?;
        // Qualified procedure name: <ident> (.<ident>)* → (namespace?, name).
        let mut parts = vec![self.expect_identifier()?.name];
        while self.eat(&Token::Dot).is_some() {
            parts.push(self.expect_name()?.name);
        }
        let (namespace, name) = if parts.len() == 1 {
            (None, parts.pop().unwrap())
        } else {
            let name = parts.pop().unwrap();
            (Some(parts.join(".")), name)
        };
        // Arguments: `( expr, … )`. Empty parens allowed; missing parens = no args.
        let args = if self.eat(&Token::LParen).is_some() {
            let mut a = Vec::new();
            if !self.check(&Token::RParen) {
                a.push(self.parse_expression()?);
                while self.eat(&Token::Comma).is_some() {
                    a.push(self.parse_expression()?);
                }
            }
            self.expect(&Token::RParen)?;
            a
        } else {
            Vec::new()
        };
        // Optional `YIELD <item>, …`.
        let yield_items = if matches!(
            self.peek(),
            Some(Token::Ident(n)) if n.eq_ignore_ascii_case("YIELD")
        ) {
            self.bump();
            // `YIELD *` binds every output column under its own name. The
            // columns must be known here so later clauses can use them.
            if let Some(star) = self.eat(&Token::Star) {
                let star = star.span;
                let qualified = match &namespace {
                    Some(ns) => format!("{ns}.{name}"),
                    None => name.clone(),
                };
                let columns: &[&str] = match qualified.to_ascii_lowercase().as_str() {
                    "search.vector"
                    | "search.bm25"
                    | "search.hybrid"
                    | "db.index.vector.querynodes" => &["node", "score"],
                    _ => {
                        return Err(ParseError::new(
                            ErrorCode::UnexpectedToken,
                            format!(
                                "YIELD * is supported for search.vector, search.bm25, \
                                 search.hybrid and db.index.vector.queryNodes; name the \
                                 columns of {qualified} to yield"
                            ),
                            star,
                        ));
                    }
                };
                columns
                    .iter()
                    .map(|column| YieldItem {
                        name: Identifier {
                            name: (*column).to_string(),
                            span: star,
                            quoted: false,
                        },
                        alias: None,
                        span: star,
                    })
                    .collect()
            } else {
                self.parse_yield_list()?
            }
        } else {
            Vec::new()
        };
        // `YIELD … WHERE <pred>` (3.6): filters the yielded rows. Only after
        // an explicit YIELD, as in Neo4j.
        let where_ = if !yield_items.is_empty() && self.eat(&Token::Where).is_some() {
            Some(self.parse_expression()?)
        } else {
            None
        };
        let end = self
            .tokens
            .get(self.pos.wrapping_sub(1))
            .map(|s| s.span.end)
            .unwrap_or(start);
        Ok(CallClause {
            namespace,
            name,
            args,
            yield_items,
            where_,
            optional: false,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_yield_list(&mut self) -> Result<Vec<YieldItem>, ParseError> {
        let mut items = Vec::new();
        items.push(self.parse_yield_item()?);
        while self.eat(&Token::Comma).is_some() {
            items.push(self.parse_yield_item()?);
        }
        Ok(items)
    }

    fn parse_yield_item(&mut self) -> Result<YieldItem, ParseError> {
        let name = self.expect_identifier()?;
        let alias = if self.eat(&Token::As).is_some() {
            Some(self.expect_alias()?)
        } else {
            None
        };
        let name_start = name.span.start;
        let end = alias.as_ref().map(|a| a.span.end).unwrap_or(name.span.end);
        Ok(YieldItem {
            name,
            alias,
            span: SourceSpan::new(name_start, end),
        })
    }

    fn parse_merge_clause(&mut self) -> Result<MergeClause, ParseError> {
        let start = self.peek_span().start;
        self.expect(&Token::Merge)?;
        self.in_write_patterns = true;
        let pattern = self.parse_pattern_part();
        self.in_write_patterns = false;
        let pattern = pattern?;
        let mut actions = Vec::new();
        let mut end = pattern.span.end;
        while self.eat(&Token::On).is_some() {
            let trigger_span = self.peek_span();
            let on = match self.peek() {
                Some(Token::Create) => {
                    self.bump();
                    MergeTrigger::Create
                }
                Some(Token::Match) => {
                    self.bump();
                    MergeTrigger::Match
                }
                _ => {
                    return Err(ParseError::new(
                        ErrorCode::UnexpectedToken,
                        "expected `MATCH` or `CREATE` after `ON`",
                        trigger_span,
                    ));
                }
            };
            self.expect(&Token::Set)?;
            let items = self.parse_set_items()?;
            let action_end = items
                .last()
                .map(|i| i.span().end)
                .unwrap_or(trigger_span.end);
            end = action_end;
            actions.push(MergeAction {
                on,
                sets: items,
                span: SourceSpan::new(trigger_span.start, action_end),
            });
        }
        Ok(MergeClause {
            pattern,
            actions,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_set_clause(&mut self) -> Result<SetClause, ParseError> {
        let start = self.peek_span().start;
        self.expect(&Token::Set)?;
        let items = self.parse_set_items()?;
        let end = items.last().map(|i| i.span().end).unwrap_or(start);
        Ok(SetClause {
            items,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_set_items(&mut self) -> Result<Vec<SetItem>, ParseError> {
        let mut items = Vec::new();
        items.push(self.parse_set_item()?);
        while self.eat(&Token::Comma).is_some() {
            items.push(self.parse_set_item()?);
        }
        Ok(items)
    }

    fn parse_set_item(&mut self) -> Result<SetItem, ParseError> {
        let id = self.expect_identifier()?;
        let start = id.span.start;
        match self.peek() {
            Some(Token::Dot) => {
                // a.prop = value
                self.bump();
                let key = self.expect_name()?;
                let prop_span = SourceSpan::new(start, key.span.end);
                self.expect(&Token::Eq)?;
                let value = self.parse_expression()?;
                let end = value.span.end;
                Ok(SetItem::Property {
                    target: PropertyAccess {
                        target: Expression {
                            kind: ExpressionKind::Variable(id),
                            span: SourceSpan::new(start, prop_span.end),
                        },
                        key,
                        span: prop_span,
                    },
                    value,
                    span: SourceSpan::new(start, end),
                })
            }
            Some(Token::Eq) => {
                self.bump();
                let value = self.parse_expression()?;
                let end = value.span.end;
                Ok(SetItem::Replace {
                    target: id,
                    value,
                    span: SourceSpan::new(start, end),
                })
            }
            Some(Token::Plus) if matches!(self.peek_at(1), Some(Token::Eq)) => {
                self.bump();
                self.bump();
                let value = self.parse_expression()?;
                let end = value.span.end;
                Ok(SetItem::Merge {
                    target: id,
                    value,
                    span: SourceSpan::new(start, end),
                })
            }
            Some(Token::Colon) => {
                let mut labels = Vec::new();
                while self.eat(&Token::Colon).is_some() {
                    labels.push(self.expect_identifier()?);
                }
                let end = labels.last().map(|l| l.span.end).unwrap_or(id.span.end);
                Ok(SetItem::Labels {
                    target: id,
                    labels,
                    span: SourceSpan::new(start, end),
                })
            }
            _ => Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                "expected `.`, `=`, `+=`, or `:` in SET item",
                self.peek_span(),
            )),
        }
    }

    fn parse_remove_clause(&mut self) -> Result<RemoveClause, ParseError> {
        let start = self.peek_span().start;
        self.expect(&Token::Remove)?;
        let mut items = Vec::new();
        items.push(self.parse_remove_item()?);
        while self.eat(&Token::Comma).is_some() {
            items.push(self.parse_remove_item()?);
        }
        let end = match items.last() {
            Some(RemoveItem::Property(p)) => p.span.end,
            Some(RemoveItem::Labels { span, .. }) => span.end,
            None => start,
        };
        Ok(RemoveClause {
            items,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_remove_item(&mut self) -> Result<RemoveItem, ParseError> {
        let id = self.expect_identifier()?;
        let start = id.span.start;
        match self.peek() {
            Some(Token::Dot) => {
                self.bump();
                let key = self.expect_name()?;
                let span = SourceSpan::new(start, key.span.end);
                Ok(RemoveItem::Property(PropertyAccess {
                    target: Expression {
                        kind: ExpressionKind::Variable(id),
                        span,
                    },
                    key,
                    span,
                }))
            }
            Some(Token::Colon) => {
                let mut labels = Vec::new();
                while self.eat(&Token::Colon).is_some() {
                    labels.push(self.expect_identifier()?);
                }
                let end = labels.last().map(|l| l.span.end).unwrap_or(id.span.end);
                Ok(RemoveItem::Labels {
                    target: id,
                    labels,
                    span: SourceSpan::new(start, end),
                })
            }
            _ => Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                "expected `.` or `:` in REMOVE item",
                self.peek_span(),
            )),
        }
    }

    fn parse_delete_clause(&mut self) -> Result<DeleteClause, ParseError> {
        let start = self.peek_span().start;
        let detach = self.eat(&Token::Detach).is_some();
        self.expect(&Token::Delete)?;
        let mut targets = Vec::new();
        targets.push(self.parse_expression()?);
        while self.eat(&Token::Comma).is_some() {
            targets.push(self.parse_expression()?);
        }
        let end = targets.last().map(|t| t.span.end).unwrap_or(start);
        Ok(DeleteClause {
            detach,
            targets,
            span: SourceSpan::new(start, end),
        })
    }

    // ───────────────────────── patterns ──────────────────────────────

    fn parse_pattern_part(&mut self) -> Result<PatternPart, ParseError> {
        self.spend_pattern_depth(1)?;
        let start = self.peek_span().start;
        let binding = if matches!(
            self.peek(),
            Some(Token::Ident(_)) | Some(Token::QuotedIdent(_))
        ) && matches!(self.peek_at(1), Some(Token::Eq))
        {
            let id = self.expect_identifier()?;
            self.expect(&Token::Eq)?;
            Some(id)
        } else {
            None
        };
        // RFC-023: shortestPath / allShortestPaths wrap a single
        // pattern. The function name is parser-special so we don't
        // confuse it with a user-defined function call.
        let shortest_path = if let Some(Token::Ident(name)) = self.peek() {
            if name.eq_ignore_ascii_case("shortestPath") {
                self.bump();
                self.expect(&Token::LParen)?;
                Some(ShortestPathMode::First)
            } else if name.eq_ignore_ascii_case("allShortestPaths") {
                self.bump();
                self.expect(&Token::LParen)?;
                Some(ShortestPathMode::All)
            } else {
                None
            }
        } else {
            None
        };
        let element = self.parse_pattern_element()?;
        if shortest_path.is_some() {
            self.expect(&Token::RParen)?;
        }
        let end = element.span.end;
        Ok(PatternPart {
            binding,
            element,
            span: SourceSpan::new(start, end),
            shortest_path,
        })
    }

    /// Heuristic lookahead used by `parse_primary` to distinguish a paren
    /// expression `(a + b)` from a pattern predicate `(a)-[:KNOWS]-(b)`.
    /// Assumes `peek()` is `LParen`.
    fn starts_pattern_node(&self) -> bool {
        let t1 = self.peek_at(1);
        let t2 = self.peek_at(2);
        let t3 = self.peek_at(3);
        match (t1, t2) {
            // (:Label ...)
            (Some(Token::Colon), _) => true,
            // (a:Label ...)
            (Some(Token::Ident(_)) | Some(Token::QuotedIdent(_)), Some(Token::Colon)) => true,
            // (a {props})
            (Some(Token::Ident(_)) | Some(Token::QuotedIdent(_)), Some(Token::LBrace)) => true,
            // (a) — only a pattern if followed by a relationship arrow.
            (Some(Token::Ident(_)) | Some(Token::QuotedIdent(_)), Some(Token::RParen)) => {
                matches!(t3, Some(Token::Minus) | Some(Token::ArrowLeft))
            }
            // () — anonymous; same rule.
            (Some(Token::RParen), _) => {
                matches!(t2, Some(Token::Minus) | Some(Token::ArrowLeft))
            }
            _ => false,
        }
    }

    /// A `(` that opens like a node pattern: a pattern predicate when a
    /// relationship follows, else a parenthesised expression (`(n:A OR n:B)`,
    /// `(n {k: v})` as a map projection), else a lone node pattern.
    ///
    /// Trying both alternatives parses the text inside twice, and the inner
    /// text can itself hold such parens (`(n {a: (n {a: …})})`), so without
    /// care the work doubles with every nesting level. The outcome at a given
    /// token position and depth never changes, so it is parsed once and
    /// replayed: polynomial in the query length whatever the nesting, where
    /// re-parsing was exponential in it.
    fn parse_node_like_paren(&mut self) -> Result<Expression, ParseError> {
        let key = (self.pos, self.depth);
        if let Some((result, end, tree_depth)) = self.node_paren_memo.get(&key) {
            let (result, end, tree_depth) = (result.clone(), *end, *tree_depth);
            self.pos = end;
            self.note_tree_depth(tree_depth);
            return result;
        }
        // Measure the depth this paren adds to the enclosing frame on its
        // own, so a replay can add the same.
        let outer = self.frame_depths.last_mut().map(std::mem::take);
        let result = self.parse_node_like_paren_uncached();
        let tree_depth = match (self.frame_depths.last_mut(), outer) {
            (Some(top), Some(outer)) => {
                let inner = *top;
                *top = inner.max(outer);
                inner
            }
            _ => 0,
        };
        self.node_paren_memo
            .insert(key, (result.clone(), self.pos, tree_depth));
        result
    }

    fn parse_node_like_paren_uncached(&mut self) -> Result<Expression, ParseError> {
        // `(n:A OR n:B)` and `(n:A AND n.x = 1)` open like a node
        // pattern but are parenthesised label predicates. A
        // pattern predicate needs at least one relationship, so
        // a lone node pattern — or one that does not parse —
        // falls back to a paren expression when that parses.
        let (pos, depth) = (self.pos, self.depth);
        let pattern = self.parse_pattern_element();
        // A pattern past the statement's limits is refused as such, not
        // re-read as a parenthesised expression that then fails on its
        // first arrow.
        if let Err(error) = &pattern {
            if error.code == ErrorCode::RecursionLimit {
                return Err(error.clone());
            }
        }
        if let Ok(element) = &pattern {
            if !element.chain.is_empty() {
                let element = pattern?;
                let span = element.span;
                return Ok(Expression {
                    kind: ExpressionKind::Exists(Box::new(element)),
                    span,
                });
            }
        }
        let (after_pattern, depth_after) = (self.pos, self.depth);
        self.pos = pos;
        self.depth = depth;
        self.bump();
        let inner = self
            .parse_expression()
            .and_then(|inner| self.expect(&Token::RParen).map(|_| inner));
        match (inner, pattern) {
            // `(n {k: v})` parses both as a lone node pattern and as a map
            // projection; keep the node pattern it always meant before map
            // projections existed (3.6).
            (Ok(inner), Ok(element))
                if element.chain.is_empty() && is_map_projection_call(&inner) =>
            {
                self.pos = after_pattern;
                self.depth = depth_after;
                let span = element.span;
                Ok(Expression {
                    kind: ExpressionKind::Exists(Box::new(element)),
                    span,
                })
            }
            (Ok(inner), _) => Ok(inner),
            (Err(_), Ok(element)) => {
                self.pos = after_pattern;
                self.depth = depth_after;
                let span = element.span;
                Ok(Expression {
                    kind: ExpressionKind::Exists(Box::new(element)),
                    span,
                })
            }
            (Err(_), Err(pattern_error)) => Err(pattern_error),
        }
    }

    fn parse_pattern_element(&mut self) -> Result<PatternElement, ParseError> {
        let head = self.parse_node_pattern()?;
        let start = head.span.start;
        let mut end = head.span.end;
        let mut chain = Vec::new();
        loop {
            if !matches!(self.peek(), Some(Token::Minus) | Some(Token::ArrowLeft)) {
                break;
            }
            self.spend_pattern_step(chain.is_empty())?;
            let rel = self.parse_relationship_pattern()?;
            let node = self.parse_node_pattern()?;
            end = node.span.end;
            chain.push((rel, node));
        }
        Ok(PatternElement {
            head,
            chain,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_node_pattern(&mut self) -> Result<NodePattern, ParseError> {
        let lparen = self.expect(&Token::LParen)?;
        let start = lparen.span.start;
        // Anything that *could* be the binding identifier slot is forwarded
        // to `expect_identifier`. Reserved keywords are routed there too so
        // they trip E003 with a quoting hint, instead of producing a generic
        // "expected `)`" further down the line.
        let binding = if self.peek_is_identifier_slot() {
            Some(self.expect_identifier()?)
        } else {
            None
        };
        let (labels, label_disjunction) = self.parse_label_list(true)?;
        // Each label past the first is one more filter (or alternative).
        self.spend_pattern_depth(labels.len().saturating_sub(1))?;
        let properties = self.parse_pattern_properties()?;
        let rparen = self.expect_in(&Token::RParen, "node pattern")?;
        let end = rparen.span.end;
        Ok(NodePattern {
            binding,
            labels,
            label_disjunction,
            properties,
            span: SourceSpan::new(start, end),
        })
    }

    /// Parses the properties slot of a node or relationship pattern.
    /// Returns `None` when the slot is empty, [`PatternProperties::Literal`]
    /// for an inline `{key: value}` map, and [`PatternProperties::Parameter`]
    /// for a bare `$name` reference (the bulk-insert idiom).
    fn parse_pattern_properties(&mut self) -> Result<Option<PatternProperties>, ParseError> {
        if self.check(&Token::LBrace) {
            let map = self.parse_map_literal()?;
            // A matched pattern checks each entry as one more conjunct of
            // its filter (3.7.0 overflowed its 16 MiB stack at 1,384 of
            // them, 3.8 its 64 MiB one at about 18,000). A written
            // pattern's map is flat.
            self.spend_pattern_depth(map.entries.len().saturating_sub(1))?;
            return Ok(Some(PatternProperties::Literal(map)));
        }
        if matches!(self.peek(), Some(Token::Parameter(_))) {
            let spanned = self.bump().expect("peeked a parameter");
            let name = match spanned.value {
                Token::Parameter(n) => n,
                _ => unreachable!("checked by peek above"),
            };
            return Ok(Some(PatternProperties::Parameter {
                name,
                span: spanned.span,
            }));
        }
        Ok(None)
    }

    /// Parse a `:A`, `:A:B` (conjunction) or `:A|B` (disjunction) label list.
    /// Returns the labels and whether they were `|`-separated. The two
    /// separators may not be mixed (`:A:B|C` is rejected).
    ///
    /// `allow_pipe` gates the `|` disjunction form: it is on inside a node
    /// pattern `(n:A|B)`, but off in expression position (`WHERE n:A …`) where a
    /// following `|` belongs to an enclosing list comprehension, not the labels.
    fn parse_label_list(
        &mut self,
        allow_pipe: bool,
    ) -> Result<(Vec<Identifier>, bool), ParseError> {
        let mut labels = Vec::new();
        if self.eat(&Token::Colon).is_none() {
            return Ok((labels, false));
        }
        labels.push(self.expect_identifier()?);
        let mut disjunction = false;
        let mut conjunction = false;
        loop {
            if allow_pipe && self.check(&Token::Pipe) {
                if conjunction {
                    return Err(ParseError::new(
                        ErrorCode::UnexpectedToken,
                        "cannot mix ':' (all-of) and '|' (any-of) label separators",
                        self.peek_span(),
                    ));
                }
                self.bump();
                disjunction = true;
                labels.push(self.expect_identifier()?);
            } else if self.check(&Token::Colon) {
                if disjunction {
                    return Err(ParseError::new(
                        ErrorCode::UnexpectedToken,
                        "cannot mix '|' (any-of) and ':' (all-of) label separators",
                        self.peek_span(),
                    ));
                }
                self.bump();
                conjunction = true;
                labels.push(self.expect_identifier()?);
            } else {
                break;
            }
        }
        Ok((labels, disjunction))
    }

    fn parse_relationship_pattern(&mut self) -> Result<RelationshipPattern, ParseError> {
        // Forms accepted:
        // -[r:T*1..3 {p:v}]-> (full)
        // -- (anonymous undirected)
        // <-- (anonymous left)
        // --> (anonymous right)
        // -[r]- (no direction, with binding/types)
        let start = self.peek_span().start;
        let lead_left = self.eat(&Token::ArrowLeft);
        let lead_minus = if lead_left.is_none() {
            Some(self.expect(&Token::Minus)?)
        } else {
            None
        };

        let mut binding = None;
        let mut types = Vec::new();
        let mut length = None;
        let mut properties = None;

        if self.eat(&Token::LBracket).is_some() {
            if self.peek_is_identifier_slot() {
                binding = Some(self.expect_identifier()?);
            }
            if self.eat(&Token::Colon).is_some() {
                types.push(self.expect_identifier()?);
                while self.eat(&Token::Pipe).is_some() {
                    // Optional `:` after `|`.
                    self.eat(&Token::Colon);
                    types.push(self.expect_identifier()?);
                }
            }
            if let Some(star) = self.eat(&Token::Star) {
                length = Some(self.parse_relationship_length(star.span)?);
            }
            properties = self.parse_pattern_properties()?;
            self.expect_in(&Token::RBracket, "relationship pattern")?;
        }

        let trail_arrow = self.eat(&Token::Arrow);
        let trail_minus = if trail_arrow.is_none() {
            Some(self.expect(&Token::Minus)?)
        } else {
            None
        };

        let direction = match (lead_left.is_some(), trail_arrow.is_some()) {
            (true, true) => {
                return Err(ParseError::new(
                    ErrorCode::UnexpectedToken,
                    "relationship cannot be both `<-` and `->`",
                    SourceSpan::new(start, trail_arrow.unwrap().span.end),
                ));
            }
            (true, false) => RelationshipDirection::Left,
            (false, true) => RelationshipDirection::Right,
            (false, false) => RelationshipDirection::Both,
        };

        let end = trail_arrow
            .as_ref()
            .map(|t| t.span.end)
            .or_else(|| trail_minus.as_ref().map(|t| t.span.end))
            .unwrap_or_else(|| {
                lead_minus
                    .as_ref()
                    .map(|t| t.span.end)
                    .unwrap_or_else(|| lead_left.as_ref().map(|t| t.span.end).unwrap_or(start))
            });

        Ok(RelationshipPattern {
            direction,
            binding,
            types,
            length,
            properties,
            span: SourceSpan::new(start, end),
        })
    }

    fn parse_relationship_length(
        &mut self,
        star_span: SourceSpan,
    ) -> Result<RelationshipLength, ParseError> {
        // Forms (`u32::MAX` for max encodes an open upper bound; the executor
        // caps it at `UNBOUNDED_VAR_LENGTH_CAP`). A bound may be an integer or a
        // `$param` resolved at execution:
        //   *  *N  *N..M  *..M  *N..  *$n  *1..$n  *$a..$b
        let min_bound = self.eat_hop_bound();
        let (min, min_param) = min_bound.clone().unwrap_or((1, None));
        let (max, max_param) = if self.eat(&Token::Range).is_some() {
            // `..` present: a bound after it caps the upper end; else open.
            self.eat_hop_bound().unwrap_or((u32::MAX, None))
        } else if min_bound.is_some() {
            // `*N` / `*$n` exact: max equals min.
            (min, min_param.clone())
        } else {
            // Bare `*` — open upper bound.
            (u32::MAX, None)
        };
        // Validate only when both ends are literal (params checked at execution).
        if min_param.is_none() && max_param.is_none() && max < min {
            return Err(ParseError::new(
                ErrorCode::InvalidNumber,
                format!("invalid variable-length range *{}..{}", min, max),
                star_span,
            ));
        }
        Ok(RelationshipLength {
            min,
            max,
            min_param,
            max_param,
        })
    }

    /// One bound of a variable-length range: an integer or a `$param`. Returns
    /// `(value, param)` — for a parameter the value is a placeholder.
    fn eat_hop_bound(&mut self) -> Option<(u32, Option<String>)> {
        match self.peek() {
            Some(Token::Integer(_)) => {
                let t = self.bump().unwrap();
                match t.value {
                    Token::Integer(n) if n >= 0 => Some((n as u32, None)),
                    _ => Some((0, None)),
                }
            }
            Some(Token::Parameter(_)) => {
                let t = self.bump().unwrap();
                match t.value {
                    Token::Parameter(name) => Some((u32::MAX, Some(name))),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn parse_map_literal(&mut self) -> Result<MapLiteral, ParseError> {
        let lbrace = self.expect(&Token::LBrace)?;
        let start = lbrace.span.start;
        let mut entries = Vec::new();
        if !self.check(&Token::RBrace) {
            entries.push(self.parse_map_entry()?);
            while self.eat(&Token::Comma).is_some() {
                entries.push(self.parse_map_entry()?);
            }
        }
        let rbrace = self.expect_in(&Token::RBrace, "map literal")?;
        Ok(MapLiteral {
            entries,
            span: SourceSpan::new(start, rbrace.span.end),
        })
    }

    fn parse_map_entry(&mut self) -> Result<(Identifier, Expression), ParseError> {
        let key = self.expect_name()?;
        self.expect(&Token::Colon)?;
        let value = self.parse_expression()?;
        Ok((key, value))
    }

    // ───────────────────── expressions (Pratt) ───────────────────────

    fn parse_expression(&mut self) -> Result<Expression, ParseError> {
        self.parse_expr_bp(0)
    }

    fn parse_expr_bp(&mut self, min_bp: u8) -> Result<Expression, ParseError> {
        // Recursion guard. Every nested expression construct (parens, lists,
        // maps, CASE, comprehensions, function args, pattern predicates)
        // reaches its sub-expressions through here, so bounding the depth
        // here bounds the whole recursive descent — and, since no evaluated
        // expression is deeper than the parsed AST, the eval recursion too.
        self.depth += 1;
        if self.depth > MAX_EXPRESSION_DEPTH {
            self.depth -= 1;
            return Err(ParseError::new(
                ErrorCode::RecursionLimit,
                format!("expression nesting exceeds the limit of {MAX_EXPRESSION_DEPTH}"),
                self.peek_span(),
            ));
        }
        self.frame_depths.push(0);
        let in_write = std::mem::take(&mut self.in_write_patterns);
        let result = self.parse_expr_bp_inner(min_bp);
        self.in_write_patterns = in_write;
        let nested = self.frame_depths.pop().unwrap_or(0);
        self.depth -= 1;
        let (expr, operators) = result?;
        let tree_depth = nested.saturating_add(operators).saturating_add(1);
        if tree_depth > MAX_EXPRESSION_TREE_DEPTH {
            return Err(self.tree_depth_error(expr.span));
        }
        self.note_tree_depth(tree_depth);
        Ok(expr)
    }

    /// Record a finished sub-expression's tree depth in the enclosing frame.
    fn note_tree_depth(&mut self, depth: usize) {
        if let Some(top) = self.frame_depths.last_mut() {
            *top = (*top).max(depth);
        }
    }

    fn tree_depth_error(&self, span: SourceSpan) -> ParseError {
        ParseError::new(
            ErrorCode::RecursionLimit,
            format!(
                "expression is too deep: more than {MAX_EXPRESSION_TREE_DEPTH} levels of \
                 operators; pass a long list of alternatives as a list parameter \
                 (`x IN $values`) instead of chaining them"
            ),
            span,
        )
    }

    /// Parse one Pratt level; also returns how many binary operators this
    /// level chained, each of which deepens the tree by one.
    ///
    /// Binding powers follow the openCypher grammar, loosest first: `OR`,
    /// `XOR`, `AND`, (`NOT`), the comparisons `= <> < > <= >=`, the
    /// string / list / null predicates (`IN`, `IS [NOT] NULL`, `STARTS WITH`,
    /// `ENDS WITH`, `CONTAINS`, `=~`), `+ -`, `* / %`, `^` (left
    /// associative), then unary `+ -`. Consecutive comparisons form a chain:
    /// `a < b <= c` means `a < b AND b <= c` (see [`build_comparison_chain`]).
    fn parse_expr_bp_inner(&mut self, min_bp: u8) -> Result<(Expression, usize), ParseError> {
        let mut lhs = self.parse_unary()?;
        let mut operators = 0usize;
        // Operands and operators of a comparison chain being read at this
        // level; folded into `lhs` before any other operator applies.
        let mut chain: Option<(Vec<Expression>, Vec<BinaryOp>)> = None;

        loop {
            let op_info = match self.peek() {
                Some(Token::Or) => Some((1, 2, BinOpKind::Bin(BinaryOp::Or))),
                Some(Token::Xor) => Some((3, 4, BinOpKind::Bin(BinaryOp::Xor))),
                Some(Token::And) => Some((5, 6, BinOpKind::Bin(BinaryOp::And))),
                Some(Token::Eq) => Some((7, 8, BinOpKind::Cmp(BinaryOp::Eq))),
                Some(Token::Ne) => Some((7, 8, BinOpKind::Cmp(BinaryOp::Ne))),
                Some(Token::Lt) => Some((7, 8, BinOpKind::Cmp(BinaryOp::Lt))),
                Some(Token::Gt) => Some((7, 8, BinOpKind::Cmp(BinaryOp::Gt))),
                Some(Token::Le) => Some((7, 8, BinOpKind::Cmp(BinaryOp::Le))),
                Some(Token::Ge) => Some((7, 8, BinOpKind::Cmp(BinaryOp::Ge))),
                Some(Token::RegexMatch) => Some((9, 10, BinOpKind::Bin(BinaryOp::RegexMatch))),
                Some(Token::In) => Some((9, 10, BinOpKind::In)),
                Some(Token::Is) => Some((9, 10, BinOpKind::IsNull)),
                Some(Token::StartsKw) => Some((9, 10, BinOpKind::StringOp(StringOp::StartsWith))),
                Some(Token::EndsKw) => Some((9, 10, BinOpKind::StringOp(StringOp::EndsWith))),
                Some(Token::Contains) => Some((9, 10, BinOpKind::StringOp(StringOp::Contains))),
                Some(Token::Plus) => Some((11, 12, BinOpKind::Bin(BinaryOp::Add))),
                Some(Token::Minus) => Some((11, 12, BinOpKind::Bin(BinaryOp::Sub))),
                Some(Token::Star) => Some((13, 14, BinOpKind::Bin(BinaryOp::Mul))),
                Some(Token::Slash) => Some((13, 14, BinOpKind::Bin(BinaryOp::Div))),
                Some(Token::Percent) => Some((13, 14, BinOpKind::Bin(BinaryOp::Mod))),
                Some(Token::Caret) => Some((15, 16, BinOpKind::Bin(BinaryOp::Pow))),
                _ => None,
            };

            let (lbp, rbp, kind) = match op_info {
                Some(triple) => triple,
                None => break,
            };
            if lbp < min_bp {
                break;
            }
            operators += 1;
            let nested = self.frame_depths.last().copied().unwrap_or(0);
            if nested.saturating_add(operators) >= MAX_EXPRESSION_TREE_DEPTH {
                // Stop before building the rest of an over-long chain.
                return Err(self.tree_depth_error(self.peek_span()));
            }

            if let BinOpKind::Cmp(op) = kind {
                self.bump();
                // The right operand stops before the next comparison, which
                // extends this chain instead of comparing its boolean.
                let rhs = self.parse_expr_bp(rbp)?;
                match chain.as_mut() {
                    Some((operands, ops)) => {
                        operands.push(rhs);
                        ops.push(op);
                    }
                    None => {
                        let first = std::mem::replace(&mut lhs, placeholder_expr());
                        chain = Some((vec![first, rhs], vec![op]));
                    }
                }
                continue;
            }
            if let Some((operands, ops)) = chain.take() {
                lhs = build_comparison_chain(operands, ops, &mut self.chain_counter);
            }

            // Consume the operator token (special cases handle their own tokens).
            match kind {
                BinOpKind::Cmp(_) => unreachable!("comparisons are handled above"),
                BinOpKind::Bin(op) => {
                    self.bump();
                    let rhs = self.parse_expr_bp(rbp)?;
                    let span = lhs.span.merge(rhs.span);
                    lhs = Expression {
                        kind: ExpressionKind::Binary {
                            op,
                            left: Box::new(lhs),
                            right: Box::new(rhs),
                        },
                        span,
                    };
                }
                BinOpKind::In => {
                    self.bump(); // IN
                    let rhs = self.parse_expr_bp(rbp)?;
                    let span = lhs.span.merge(rhs.span);
                    lhs = Expression {
                        kind: ExpressionKind::In {
                            item: Box::new(lhs),
                            list: Box::new(rhs),
                        },
                        span,
                    };
                }
                BinOpKind::IsNull => {
                    self.bump(); // IS
                    let negated = self.eat(&Token::Not).is_some();
                    self.expect(&Token::Null)?;
                    let end = self.tokens[self.pos - 1].span.end;
                    let span = SourceSpan::new(lhs.span.start, end);
                    lhs = Expression {
                        kind: ExpressionKind::IsNull {
                            expr: Box::new(lhs),
                            negated,
                        },
                        span,
                    };
                }
                BinOpKind::StringOp(op) => {
                    self.bump(); // STARTS/ENDS/CONTAINS
                    if matches!(op, StringOp::StartsWith | StringOp::EndsWith) {
                        self.expect(&Token::With)?;
                    }
                    let rhs = self.parse_expr_bp(rbp)?;
                    let span = lhs.span.merge(rhs.span);
                    lhs = Expression {
                        kind: ExpressionKind::StringTest {
                            op,
                            target: Box::new(lhs),
                            pattern: Box::new(rhs),
                        },
                        span,
                    };
                }
            }
        }
        if let Some((operands, ops)) = chain.take() {
            lhs = build_comparison_chain(operands, ops, &mut self.chain_counter);
        }
        Ok((lhs, operators))
    }

    fn parse_unary(&mut self) -> Result<Expression, ParseError> {
        match self.peek() {
            Some(Token::Not) => {
                let start = self.peek_span().start;
                self.bump();
                // NOT binds tighter than AND/XOR/OR but looser than the
                // comparison operators (openCypher precedence). Parsing the
                // operand at the comparison binding power (7) makes `NOT a = b`
                // parse as `NOT (a = b)` while `NOT a AND b` parses as
                // `(NOT a) AND b`. Using AND's bp (5) here was a bug: it let
                // NOT swallow a trailing `AND`, so `NOT EXISTS(p) AND q` became
                // `NOT (EXISTS(p) AND q)` — which hid the EXISTS from the
                // SemiApply hoisting in lowering and blew up at evaluate().
                let inner = self.parse_expr_bp(7)?;
                let end = inner.span.end;
                Ok(Expression {
                    kind: ExpressionKind::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(inner),
                    },
                    span: SourceSpan::new(start, end),
                })
            }
            Some(Token::Minus) => {
                let start = self.peek_span().start;
                self.bump();
                if let Some(Token::Integer(i64::MIN)) = self.peek() {
                    // `-9223372036854775808`: the smallest integer literal.
                    let t = self.bump().expect("peeked");
                    return Ok(Expression {
                        kind: ExpressionKind::Literal(Literal::Integer(i64::MIN)),
                        span: SourceSpan::new(start, t.span.end),
                    });
                }
                // Unary minus binds tighter than every binary operator,
                // `^` included: `-2^2` is `(-2)^2` (openCypher). The binding
                // power above all of them parses just the operand.
                let inner = self.parse_expr_bp(UNARY_OPERAND_BP)?;
                let end = inner.span.end;
                Ok(Expression {
                    kind: ExpressionKind::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(inner),
                    },
                    span: SourceSpan::new(start, end),
                })
            }
            Some(Token::Plus) => {
                // Unary plus: the operand itself.
                let start = self.peek_span().start;
                self.bump();
                let mut inner = self.parse_expr_bp(UNARY_OPERAND_BP)?;
                inner.span = SourceSpan::new(start, inner.span.end);
                Ok(inner)
            }
            _ => self.parse_postfix(),
        }
    }

    /// A primary and its chain of property accesses, indexes, slices and
    /// label tests. Each link wraps the expression so far, one tree level
    /// deeper (a label test `n:A:B:…` one per label); the chain counts
    /// toward the enclosing expression's tree depth like an operand nested
    /// that deep, an access, index or slice as a quarter of a level (3.7.0
    /// answered 6,400 chained accesses, a long chain of them had no bound).
    fn parse_postfix(&mut self) -> Result<Expression, ParseError> {
        // Measure this operand's own depth, then fold it into the frame's.
        let outer = self.frame_depths.last_mut().map(std::mem::take);
        let mut quarters = 0usize;
        let result = self.parse_postfix_chain(&mut quarters);
        if let (Some(top), Some(outer)) = (self.frame_depths.last_mut(), outer) {
            *top = outer.max(top.saturating_add(quarters.div_ceil(4)));
        }
        result
    }

    /// Count `quarters` more quarter levels of postfix depth; an error once
    /// the operand would be deeper than [`MAX_EXPRESSION_TREE_DEPTH`].
    fn spend_postfix_depth(
        &mut self,
        quarters: &mut usize,
        more: usize,
        span: SourceSpan,
    ) -> Result<(), ParseError> {
        *quarters = quarters.saturating_add(more);
        let inner = self.frame_depths.last().copied().unwrap_or(0);
        if inner.saturating_add(quarters.div_ceil(4)) > MAX_EXPRESSION_TREE_DEPTH {
            return Err(self.tree_depth_error(span));
        }
        Ok(())
    }

    fn parse_postfix_chain(&mut self, quarters: &mut usize) -> Result<Expression, ParseError> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                Some(Token::Dot) => {
                    self.spend_postfix_depth(quarters, 1, self.peek_span())?;
                    self.bump();
                    let key = self.expect_name()?;
                    let span = SourceSpan::new(expr.span.start, key.span.end);
                    expr = Expression {
                        kind: ExpressionKind::Property(Box::new(PropertyAccess {
                            target: expr,
                            key,
                            span,
                        })),
                        span,
                    };
                }
                Some(Token::LBracket) => {
                    self.spend_postfix_depth(quarters, 1, self.peek_span())?;
                    self.bump();
                    // index or range
                    let from = if self.check(&Token::Range) {
                        None
                    } else {
                        Some(Box::new(self.parse_expression()?))
                    };
                    if self.eat(&Token::Range).is_some() {
                        let to = if self.check(&Token::RBracket) {
                            None
                        } else {
                            Some(Box::new(self.parse_expression()?))
                        };
                        let rbracket = self.expect(&Token::RBracket)?;
                        let span = SourceSpan::new(expr.span.start, rbracket.span.end);
                        expr = Expression {
                            kind: ExpressionKind::Range {
                                target: Box::new(expr),
                                from,
                                to,
                            },
                            span,
                        };
                    } else {
                        let index = from.ok_or_else(|| {
                            ParseError::new(
                                ErrorCode::UnexpectedToken,
                                "expected index expression",
                                self.peek_span(),
                            )
                        })?;
                        let rbracket = self.expect(&Token::RBracket)?;
                        let span = SourceSpan::new(expr.span.start, rbracket.span.end);
                        expr = Expression {
                            kind: ExpressionKind::Index {
                                target: Box::new(expr),
                                index,
                            },
                            span,
                        };
                    }
                }
                Some(Token::Colon) => {
                    // Label predicate in expression position: `n:Label`,
                    // `n:A:B`. Encodes to `__label_eq(target, "Label")` — the
                    // same pseudo-call in-pattern lowering emits — ANDed for
                    // multiple labels, so the executor's membership builtin and
                    // the optimizer's `is_synthetic_label_eq` both recognise it.
                    // `NOT n:Person` comes for free: parse_unary wraps this.
                    let labels_span = self.peek_span();
                    let (labels, disjunction) = self.parse_label_list(false)?;
                    // Checked before the chain is built: one level per label.
                    self.spend_postfix_depth(
                        quarters,
                        labels.len().saturating_mul(4),
                        labels_span,
                    )?;
                    let join_op = if disjunction {
                        BinaryOp::Or
                    } else {
                        BinaryOp::And
                    };
                    let mut acc: Option<Expression> = None;
                    for label in labels {
                        let span = SourceSpan::new(expr.span.start, label.span.end);
                        let call = Expression {
                            kind: ExpressionKind::FunctionCall {
                                name: QualifiedName::single(Identifier::new(
                                    "__label_eq",
                                    label.span,
                                )),
                                args: vec![
                                    expr.clone(),
                                    Expression {
                                        kind: ExpressionKind::Literal(Literal::String(
                                            label.name.clone(),
                                        )),
                                        span: label.span,
                                    },
                                ],
                                distinct: false,
                            },
                            span,
                        };
                        acc = Some(match acc {
                            None => call,
                            Some(prev) => {
                                let span = SourceSpan::new(prev.span.start, call.span.end);
                                Expression {
                                    kind: ExpressionKind::Binary {
                                        op: join_op,
                                        left: Box::new(prev),
                                        right: Box::new(call),
                                    },
                                    span,
                                }
                            }
                        });
                    }
                    // parse_label_list yields at least one label after a `:`.
                    expr = acc.expect("label list after `:` is non-empty");
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expression, ParseError> {
        let start_span = self.peek_span();
        let next = self.peek().cloned();
        match next {
            // `ALL` is a keyword token (UNION ALL), so the quantifier form
            // `all(x IN list WHERE pred)` is recognised here rather than in
            // parse_after_identifier (which only sees `Ident`s).
            Some(Token::All) if matches!(self.peek_at(1), Some(Token::LParen)) => {
                let t = self.bump().unwrap();
                if self.looks_like_quantifier() {
                    self.parse_quantifier_body(QuantifierKind::All, t.span.start)
                } else {
                    Err(ParseError::new(
                        ErrorCode::UnexpectedToken,
                        "ALL is only valid here as a list quantifier, e.g. \
                         `all(x IN list WHERE ...)`",
                        t.span,
                    ))
                }
            }
            Some(Token::Integer(i64::MIN)) => Err(ParseError::new(
                ErrorCode::InvalidNumber,
                "`9223372036854775808` overflows i64 or is not an integer",
                self.peek_span(),
            )),
            Some(Token::Integer(n)) => {
                let t = self.bump().unwrap();
                Ok(Expression {
                    kind: ExpressionKind::Literal(Literal::Integer(n)),
                    span: t.span,
                })
            }
            Some(Token::Float(f)) => {
                let t = self.bump().unwrap();
                Ok(Expression {
                    kind: ExpressionKind::Literal(Literal::Float(f)),
                    span: t.span,
                })
            }
            Some(Token::String(s)) => {
                let t = self.bump().unwrap();
                Ok(Expression {
                    kind: ExpressionKind::Literal(Literal::String(s)),
                    span: t.span,
                })
            }
            Some(Token::True) => {
                let t = self.bump().unwrap();
                Ok(Expression {
                    kind: ExpressionKind::Literal(Literal::Boolean(true)),
                    span: t.span,
                })
            }
            Some(Token::False) => {
                let t = self.bump().unwrap();
                Ok(Expression {
                    kind: ExpressionKind::Literal(Literal::Boolean(false)),
                    span: t.span,
                })
            }
            Some(Token::Null) => {
                let t = self.bump().unwrap();
                Ok(Expression {
                    kind: ExpressionKind::Literal(Literal::Null),
                    span: t.span,
                })
            }
            Some(Token::Parameter(name)) => {
                let t = self.bump().unwrap();
                Ok(Expression {
                    kind: ExpressionKind::Parameter(name),
                    span: t.span,
                })
            }
            Some(Token::Star) => {
                let t = self.bump().unwrap();
                Ok(Expression {
                    kind: ExpressionKind::Star,
                    span: t.span,
                })
            }
            Some(Token::LParen) => {
                if self.starts_pattern_node() {
                    self.parse_node_like_paren()
                } else {
                    self.bump();
                    let inner = self.parse_expression()?;
                    self.expect(&Token::RParen)?;
                    Ok(inner)
                }
            }
            Some(Token::LBracket) => self.parse_list_or_list_comprehension(start_span),
            Some(Token::LBrace) => {
                let map = self.parse_map_literal()?;
                Ok(Expression {
                    span: map.span,
                    kind: ExpressionKind::Map(map),
                })
            }
            Some(Token::Case) => self.parse_case_expression(start_span),
            Some(Token::Ident(_)) | Some(Token::QuotedIdent(_)) => {
                // Could be: function call, variable, qualified name, EXISTS, NULL/TRUE/FALSE handled earlier.
                let id = self.expect_identifier()?;
                if id.name.eq_ignore_ascii_case("exists") && self.check(&Token::LParen) {
                    return self.parse_exists_call(id);
                }
                if id.name.eq_ignore_ascii_case("exists") && self.check(&Token::LBrace) {
                    return self.parse_exists_subquery(id);
                }
                // `COUNT { … }` / `COLLECT { … }` subquery expressions (3.6).
                if self.check(&Token::LBrace) {
                    if id.name.eq_ignore_ascii_case("count") {
                        return self.parse_subquery_expression(id, SubqueryKind::Count);
                    }
                    if id.name.eq_ignore_ascii_case("collect") {
                        return self.parse_subquery_expression(id, SubqueryKind::Collect);
                    }
                }
                self.parse_after_identifier(id)
            }
            // A keyword here was most likely meant as a variable (`RETURN
            // order` after `AS order`); give the backtick hint.
            Some(other) if other.is_reserved_keyword() => {
                Err(self.expect_identifier().unwrap_err())
            }
            Some(other) => Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                format!("expected expression, found `{}`", other.label()),
                start_span,
            )),
            None => Err(ParseError::new(
                ErrorCode::UnexpectedEof,
                "expected expression",
                SourceSpan::point(self.src.len()),
            )),
        }
    }

    /// `(` immediately followed by `<ident> IN` — the opening of a list
    /// quantifier `(x IN list WHERE pred)`. Lets a quantifier word be told apart
    /// from an ordinary function call without committing.
    fn looks_like_quantifier(&self) -> bool {
        self.check(&Token::LParen)
            && matches!(
                self.peek_at(1),
                Some(Token::Ident(_)) | Some(Token::QuotedIdent(_))
            )
            && matches!(self.peek_at(2), Some(Token::In))
    }

    /// `reduce` is a soft keyword: only `reduce(<ident> = ...` is the fold
    /// form, so `reduce` stays usable as a variable and `reduce(a, b)` as a
    /// plain (unsupported) function call.
    fn looks_like_reduce(&self) -> bool {
        self.check(&Token::LParen)
            && matches!(
                self.peek_at(1),
                Some(Token::Ident(_)) | Some(Token::QuotedIdent(_))
            )
            && matches!(self.peek_at(2), Some(Token::Eq))
    }

    /// Parse the body of `reduce(acc = init, x IN list | expr)` starting at
    /// the `(`. `start` is the byte offset of the `reduce` keyword.
    fn parse_reduce_body(&mut self, start: usize) -> Result<Expression, ParseError> {
        self.expect(&Token::LParen)?;
        let accumulator = self.expect_identifier()?;
        self.expect(&Token::Eq)?;
        let init = self.parse_expression()?;
        self.expect_in(&Token::Comma, "reduce(acc = init, x IN list | expr)")?;
        let variable = self.expect_identifier()?;
        self.expect(&Token::In)?;
        let list = self.parse_expression()?;
        self.expect_in(&Token::Pipe, "reduce(acc = init, x IN list | expr)")?;
        let expression = self.parse_expression()?;
        let rparen = self.expect_in(&Token::RParen, "reduce(acc = init, x IN list | expr)")?;
        let span = SourceSpan::new(start, rparen.span.end);
        Ok(Expression {
            kind: ExpressionKind::Reduce(Box::new(Reduce {
                accumulator,
                init,
                variable,
                list,
                expression,
                span,
            })),
            span,
        })
    }

    /// Parse the body of a list quantifier starting at the `(`: `(x IN list
    /// WHERE pred)`. `start` is the byte offset of the quantifier keyword.
    fn parse_quantifier_body(
        &mut self,
        kind: QuantifierKind,
        start: usize,
    ) -> Result<Expression, ParseError> {
        self.expect(&Token::LParen)?;
        let var = self.expect_identifier()?;
        self.expect(&Token::In)?;
        let list = self.parse_expression()?;
        self.expect_in(&Token::Where, "list quantifier requires a WHERE predicate")?;
        let predicate = self.parse_expression()?;
        let rparen = self.expect_in(&Token::RParen, "list quantifier")?;
        let span = SourceSpan::new(start, rparen.span.end);
        Ok(Expression {
            kind: ExpressionKind::Quantifier(Box::new(Quantifier {
                kind,
                variable: var,
                list,
                predicate,
                span,
            })),
            span,
        })
    }

    fn parse_after_identifier(&mut self, head: Identifier) -> Result<Expression, ParseError> {
        // Function call: head ( ... )
        // Qualified function: head.head2 ( ... )
        // Variable: head
        let mut segments = vec![head];
        while self.eat(&Token::Dot).is_some() {
            // Could be property access on a variable expression. Distinguish:
            // - if followed by `(`, treat the whole thing as qualified function call.
            // - else it's a property access; we backtrack-by-construction.
            // We just gobble the segments and let the caller decide.
            // To avoid ambiguity, we only take the dot-form when peek_at(1) is `(`.
            let next_id = self.expect_name()?;
            segments.push(next_id);
            // Unless a call follows, each segment past the first becomes a
            // property access, one more tree level for every four (the
            // budget `parse_postfix` applies to an access chain).
            if segments.len() > 4 * MAX_EXPRESSION_TREE_DEPTH {
                return Err(self.tree_depth_error(self.peek_span()));
            }
            if !self.check(&Token::LParen) && !self.check(&Token::Dot) {
                break;
            }
        }

        // List quantifier: `any|none|single (x IN list WHERE pred)`. (`all` is a
        // keyword token handled in parse_primary.) A single segment whose name is
        // a quantifier word, opening an `(x IN ...` form, is a quantifier, not a
        // function call.
        if segments.len() == 1 {
            if let Some(kind) = quantifier_kind(&segments[0].name) {
                if self.looks_like_quantifier() {
                    return self.parse_quantifier_body(kind, segments[0].span.start);
                }
            }
            if segments[0].name.eq_ignore_ascii_case("reduce") && self.looks_like_reduce() {
                return self.parse_reduce_body(segments[0].span.start);
            }
        }

        if self.eat(&Token::LParen).is_some() {
            let span_start = segments[0].span.start;
            let qname = QualifiedName {
                span: SourceSpan::new(segments[0].span.start, segments.last().unwrap().span.end),
                segments,
            };
            // The optimizer's tolerant filter copy (`optimize::pushdown`) is
            // a call the evaluator recognises by name; written by a user it
            // would turn any error into `true` (rQ46-2). Refused as the
            // unknown function it is, quoted or not.
            if qname
                .joined()
                .eq_ignore_ascii_case(crate::exec::expr::KEEP_ON_ERROR)
            {
                return Err(ParseError::new(
                    ErrorCode::UnsupportedFeature,
                    format!(
                        "unknown function `{}`: the name is reserved for the engine",
                        qname.joined()
                    ),
                    qname.span,
                ));
            }
            let distinct = self.eat(&Token::Distinct).is_some();
            let mut args = Vec::new();
            if !self.check(&Token::RParen) {
                // Special case: `count(*)`
                if matches!(self.peek(), Some(Token::Star))
                    && matches!(self.peek_at(1), Some(Token::RParen))
                {
                    let star = self.bump().unwrap();
                    args.push(Expression {
                        kind: ExpressionKind::Star,
                        span: star.span,
                    });
                } else {
                    args.push(self.parse_expression()?);
                    while self.eat(&Token::Comma).is_some() {
                        args.push(self.parse_expression()?);
                    }
                }
            }
            let rparen = self.expect_in(&Token::RParen, "function call arguments")?;
            let span = SourceSpan::new(span_start, rparen.span.end);
            // `normalize(s, NFD)`: the normal form is a keyword, not a
            // variable.
            if qname.segments.len() == 1
                && qname.segments[0].name.eq_ignore_ascii_case("normalize")
                && args.len() == 2
            {
                if let ExpressionKind::Variable(form) = &args[1].kind {
                    if ["NFC", "NFD", "NFKC", "NFKD"]
                        .iter()
                        .any(|f| form.name.eq_ignore_ascii_case(f))
                    {
                        args[1].kind = ExpressionKind::Literal(Literal::String(
                            form.name.to_ascii_uppercase(),
                        ));
                    }
                }
            }
            return Ok(Expression {
                kind: ExpressionKind::FunctionCall {
                    name: qname,
                    args,
                    distinct,
                },
                span,
            });
        }

        // Map projection (3.6): `n { .a, .b, key: expr, x, .* }` on a plain
        // variable.
        if segments.len() == 1 && self.check(&Token::LBrace) {
            let first = segments.remove(0);
            let target = Expression {
                span: first.span,
                kind: ExpressionKind::Variable(first),
            };
            return self.parse_map_projection(target);
        }

        // Multiple segments and no `(` → first segment is variable, remaining
        // become property accesses chained. We reverse the build.
        self.note_tree_depth((segments.len() - 1).div_ceil(4));
        let first = segments.remove(0);
        let mut expr = Expression {
            kind: ExpressionKind::Variable(first.clone()),
            span: first.span,
        };
        for seg in segments {
            let span = SourceSpan::new(expr.span.start, seg.span.end);
            expr = Expression {
                kind: ExpressionKind::Property(Box::new(PropertyAccess {
                    target: expr,
                    key: seg,
                    span,
                })),
                span,
            };
        }
        Ok(expr)
    }

    fn parse_list_or_list_comprehension(
        &mut self,
        lbracket: SourceSpan,
    ) -> Result<Expression, ParseError> {
        self.bump(); // [
                     // Distinguish list-comprehension `[x IN list ... | proj]` from
                     // pattern-comprehension `[(a)-[]-(b) | proj]` from list literal.
        if self.check(&Token::LParen) {
            // Pattern comprehension.
            let element = self.parse_pattern_element()?;
            let predicate = if self.eat(&Token::Where).is_some() {
                Some(self.parse_expression()?)
            } else {
                None
            };
            self.expect(&Token::Pipe)?;
            let projection = self.parse_expression()?;
            let rbracket = self.expect(&Token::RBracket)?;
            let span = SourceSpan::new(lbracket.start, rbracket.span.end);
            return Ok(Expression {
                kind: ExpressionKind::PatternComprehension(Box::new(PatternComprehension {
                    binding: None,
                    pattern: element,
                    predicate,
                    projection,
                    span,
                })),
                span,
            });
        }
        if matches!(
            self.peek(),
            Some(Token::Ident(_)) | Some(Token::QuotedIdent(_))
        ) && matches!(self.peek_at(1), Some(Token::In))
        {
            // List comprehension.
            let var = self.expect_identifier()?;
            self.expect(&Token::In)?;
            let list = self.parse_expression()?;
            let predicate = if self.eat(&Token::Where).is_some() {
                Some(self.parse_expression()?)
            } else {
                None
            };
            let projection = if self.eat(&Token::Pipe).is_some() {
                Some(self.parse_expression()?)
            } else {
                None
            };
            let rbracket = self.expect(&Token::RBracket)?;
            let span = SourceSpan::new(lbracket.start, rbracket.span.end);
            return Ok(Expression {
                kind: ExpressionKind::ListComprehension(Box::new(ListComprehension {
                    variable: var,
                    list,
                    predicate,
                    projection,
                    span,
                })),
                span,
            });
        }
        // List literal.
        let mut items = Vec::new();
        if !self.check(&Token::RBracket) {
            items.push(self.parse_expression()?);
            while self.eat(&Token::Comma).is_some() {
                items.push(self.parse_expression()?);
            }
        }
        let rbracket = self.expect_in(&Token::RBracket, "list literal")?;
        let span = SourceSpan::new(lbracket.start, rbracket.span.end);
        Ok(Expression {
            kind: ExpressionKind::List(items),
            span,
        })
    }

    fn parse_case_expression(&mut self, case_span: SourceSpan) -> Result<Expression, ParseError> {
        self.bump(); // CASE
        let scrutinee = if !self.check(&Token::When) {
            Some(Box::new(self.parse_expression()?))
        } else {
            None
        };
        let mut branches = Vec::new();
        while self.eat(&Token::When).is_some() {
            let when = self.parse_expression()?;
            self.expect(&Token::Then)?;
            let then = self.parse_expression()?;
            let span = SourceSpan::new(when.span.start, then.span.end);
            branches.push(CaseBranch { when, then, span });
        }
        if branches.is_empty() {
            return Err(ParseError::new(
                ErrorCode::UnexpectedToken,
                "CASE must have at least one WHEN branch",
                case_span,
            ));
        }
        let otherwise = if self.eat(&Token::Else).is_some() {
            Some(Box::new(self.parse_expression()?))
        } else {
            None
        };
        let end_tok = self.expect_in(&Token::End, "CASE expression")?;
        let span = SourceSpan::new(case_span.start, end_tok.span.end);
        Ok(Expression {
            kind: ExpressionKind::Case {
                scrutinee,
                branches,
                otherwise,
            },
            span,
        })
    }

    fn parse_exists_call(&mut self, exists_id: Identifier) -> Result<Expression, ParseError> {
        self.expect(&Token::LParen)?;
        let element = self.parse_pattern_element()?;
        let rparen = self.expect(&Token::RParen)?;
        let span = SourceSpan::new(exists_id.span.start, rparen.span.end);
        Ok(Expression {
            kind: ExpressionKind::Exists(Box::new(element)),
            span,
        })
    }

    /// Parse the `{ … }` of a map projection on `target` and desugar it to
    /// `__map_project(target, <include all>, {<entries>})`: `.key` selects
    /// `target.key`, `key: expr` adds a computed entry, a bare `x` adds the
    /// variable `x`, and `.*` includes every property of `target`. Explicit
    /// entries override `.*` ones; a null `target` projects to null.
    fn parse_map_projection(&mut self, target: Expression) -> Result<Expression, ParseError> {
        let lbrace = self.expect(&Token::LBrace)?;
        let mut include_all = false;
        let mut entries = Vec::new();
        if !self.check(&Token::RBrace) {
            loop {
                if self.eat(&Token::Dot).is_some() {
                    if self.eat(&Token::Star).is_some() {
                        include_all = true;
                    } else {
                        let key = self.expect_name()?;
                        let span = SourceSpan::new(target.span.start, key.span.end);
                        let value = Expression {
                            span,
                            kind: ExpressionKind::Property(Box::new(PropertyAccess {
                                target: target.clone(),
                                key: key.clone(),
                                span,
                            })),
                        };
                        entries.push((key, value));
                    }
                } else {
                    let key = self.expect_name()?;
                    let value = if self.eat(&Token::Colon).is_some() {
                        self.parse_expression()?
                    } else {
                        Expression {
                            span: key.span,
                            kind: ExpressionKind::Variable(key.clone()),
                        }
                    };
                    entries.push((key, value));
                }
                if self.eat(&Token::Comma).is_none() {
                    break;
                }
            }
        }
        let rbrace = self.expect_in(&Token::RBrace, "map projection")?;
        let span = SourceSpan::new(target.span.start, rbrace.span.end);
        let map_span = SourceSpan::new(lbrace.span.start, rbrace.span.end);
        Ok(Expression {
            span,
            kind: ExpressionKind::FunctionCall {
                name: QualifiedName::single(Identifier::new(MAP_PROJECT_FN, span)),
                args: vec![
                    target,
                    Expression {
                        span: map_span,
                        kind: ExpressionKind::Literal(Literal::Boolean(include_all)),
                    },
                    Expression {
                        span: map_span,
                        kind: ExpressionKind::Map(MapLiteral {
                            entries,
                            span: map_span,
                        }),
                    },
                ],
                distinct: false,
            },
        })
    }

    /// `COUNT { … }` / `COLLECT { … }`: either the bare-pattern form
    /// `COUNT { (a)-->(b) [WHERE …] }` (held as one MATCH clause) or a full
    /// query body `COUNT { MATCH … [WITH …] [RETURN …] [UNION …] }`.
    fn parse_subquery_expression(
        &mut self,
        word: Identifier,
        kind: SubqueryKind,
    ) -> Result<Expression, ParseError> {
        self.spend_depth(1)?;
        let chain = self.statement_depth;
        self.expect(&Token::LBrace)?;
        let qstart = self.peek_span().start;
        let (head, tail) = if self.check(&Token::LParen) {
            let mstart = self.peek_span().start;
            let mut patterns = vec![self.parse_pattern_part()?];
            while self.eat(&Token::Comma).is_some() {
                patterns.push(self.parse_pattern_part()?);
            }
            let where_ = if self.eat(&Token::Where).is_some() {
                Some(self.parse_expression()?)
            } else {
                None
            };
            let mend = where_
                .as_ref()
                .map(|e| e.span.end)
                .unwrap_or_else(|| patterns.last().map(|p| p.span.end).unwrap_or(mstart));
            let span = SourceSpan::new(mstart, mend);
            let head = SingleQuery {
                clauses: vec![Clause::Match(MatchClause {
                    optional: false,
                    patterns,
                    where_,
                    span,
                })],
                span,
            };
            (head, Vec::new())
        } else {
            let head = self.parse_brace_terminated_single_query()?;
            let mut tail = Vec::new();
            while matches!(self.peek(), Some(Token::Union)) {
                let union_start = self.peek_span().start;
                self.spend_depth(1)?;
                self.bump();
                let all = self.eat(&Token::All).is_some();
                let part = self.parse_brace_terminated_single_query()?;
                let end = part.span.end;
                tail.push(UnionPart {
                    all,
                    query: part,
                    span: SourceSpan::new(union_start, end),
                });
            }
            (head, tail)
        };
        let rbrace = self.expect_in(&Token::RBrace, "subquery expression")?;
        // The body is a branch of the plan beside the statement's chain:
        // sibling subqueries (`size(COLLECT { … }) + size(COLLECT { … })`)
        // each add a level to the chain, not their whole body. The body
        // keeps one unit on the chain and the rest counts once, as the
        // deepest body (3.7.0 answered 1,350 sibling `COLLECT` bodies of
        // four units each; summing them refused it from 1,024). One
        // subquery is charged as before; never more than the sum.
        let body = self.statement_depth.saturating_sub(chain);
        if body > 1 {
            self.statement_depth = chain + 1;
            self.branch_reserve = self.branch_reserve.max(body - 1);
        }
        let span = SourceSpan::new(word.span.start, rbrace.span.end);
        Ok(Expression {
            kind: ExpressionKind::Subquery(Box::new(SubqueryExpression {
                kind,
                query: Query {
                    head,
                    tail,
                    explain: false,
                    explain_verbose: false,
                    explain_raw: false,
                    span: SourceSpan::new(qstart, rbrace.span.start),
                },
                span,
            })),
            span,
        })
    }

    /// `EXISTS { MATCH <patterns> [WHERE <pred>] }` or the bare-pattern form
    /// `EXISTS { (a)-[:R]->(b) [WHERE <pred>] }`. Captured as a single
    /// [`MatchClause`] (multiple comma-separated patterns + an inner WHERE).
    fn parse_exists_subquery(&mut self, exists_id: Identifier) -> Result<Expression, ParseError> {
        self.spend_depth(1)?;
        self.expect(&Token::LBrace)?;
        let mc = if self.check(&Token::Match) {
            self.parse_match_clause(false)?
        } else {
            let mstart = self.peek_span().start;
            let mut patterns = vec![self.parse_pattern_part()?];
            while self.eat(&Token::Comma).is_some() {
                patterns.push(self.parse_pattern_part()?);
            }
            let where_ = if self.eat(&Token::Where).is_some() {
                Some(self.parse_expression()?)
            } else {
                None
            };
            let mend = where_
                .as_ref()
                .map(|e| e.span.end)
                .unwrap_or_else(|| patterns.last().map(|p| p.span.end).unwrap_or(mstart));
            MatchClause {
                optional: false,
                patterns,
                where_,
                span: SourceSpan::new(mstart, mend),
            }
        };
        let rbrace = self.expect(&Token::RBrace)?;
        Ok(Expression {
            kind: ExpressionKind::ExistsSubquery(Box::new(mc)),
            span: SourceSpan::new(exists_id.span.start, rbrace.span.end),
        })
    }
}

/// Internal function a map projection desugars to (see
/// `Parser::parse_map_projection`); evaluated by `exec::expr`.
pub const MAP_PROJECT_FN: &str = "__map_project";

fn is_map_projection_call(expr: &Expression) -> bool {
    matches!(&expr.kind, ExpressionKind::FunctionCall { name, .. }
        if name.segments.len() == 1 && name.segments[0].name == MAP_PROJECT_FN)
}

enum BinOpKind {
    Bin(BinaryOp),
    /// A comparison (`= <> < > <= >=`): consecutive ones chain.
    Cmp(BinaryOp),
    In,
    IsNull,
    StringOp(StringOp),
}

/// Stand-in moved into `lhs` while its value sits in a comparison chain.
fn placeholder_expr() -> Expression {
    Expression {
        kind: ExpressionKind::Literal(Literal::Null),
        span: SourceSpan::point(0),
    }
}

fn binary_expr(op: BinaryOp, left: Expression, right: Expression) -> Expression {
    let span = left.span.merge(right.span);
    Expression {
        kind: ExpressionKind::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        },
        span,
    }
}

/// Prefix of the hidden variable a comparison chain binds its volatile or
/// costly middle operand to. The leading space keeps it out of reach of user
/// identifiers.
pub(crate) const CHAIN_VARIABLE_PREFIX: &str = " cmp";

/// Fold a comparison chain `o0 op0 o1 op1 o2 …` into openCypher semantics:
/// `o0 op0 o1 AND o1 op1 o2 AND …`, every operand evaluated once.
///
/// A middle operand appears in two comparisons. When it is a plain value
/// (literal, parameter, variable, property, arithmetic or a deterministic
/// function of those, or an aggregate) it is simply repeated: evaluating it
/// twice gives the same value, and the planner keeps seeing ordinary range
/// conjuncts such as `$lo <= n.v AND n.v < $hi`, which index seeks use.
/// A middle operand whose value may differ between evaluations (`rand()`)
/// or that is costly (a subquery or pattern expression) is bound once
/// instead: `any(v IN [o1] WHERE o0 op0 v AND v op1 o2)`, which over a
/// one-element list is exactly the predicate's three-valued result.
fn build_comparison_chain(
    mut operands: Vec<Expression>,
    ops: Vec<BinaryOp>,
    counter: &mut usize,
) -> Expression {
    debug_assert_eq!(operands.len(), ops.len() + 1);
    if ops.len() == 1 {
        let right = operands.pop().expect("two operands");
        let left = operands.pop().expect("two operands");
        return binary_expr(ops[0], left, right);
    }
    let span = operands[0].span.merge(operands[operands.len() - 1].span);
    let bind_at = (1..operands.len() - 1).find(|&i| chain_operand_needs_binding(&operands[i]));
    let Some(k) = bind_at else {
        let mut acc: Option<Expression> = None;
        for (i, op) in ops.iter().enumerate() {
            let term = binary_expr(*op, operands[i].clone(), operands[i + 1].clone());
            acc = Some(match acc {
                None => term,
                Some(prev) => binary_expr(BinaryOp::And, prev, term),
            });
        }
        let mut out = acc.expect("at least one comparison");
        out.span = span;
        return out;
    };
    let name = format!("{CHAIN_VARIABLE_PREFIX}{}", *counter);
    *counter += 1;
    let bound = operands[k].clone();
    let var = Expression {
        kind: ExpressionKind::Variable(Identifier::new(name.clone(), bound.span)),
        span: bound.span,
    };
    // Left part `o0 … o(k-1) op v`, right part `v op … on`.
    let mut left_operands: Vec<Expression> = operands[..k].to_vec();
    left_operands.push(var.clone());
    let left = build_comparison_chain(left_operands, ops[..k].to_vec(), counter);
    let mut right_operands = vec![var];
    right_operands.extend(operands[k + 1..].iter().cloned());
    let right = build_comparison_chain(right_operands, ops[k..].to_vec(), counter);
    Expression {
        kind: ExpressionKind::Quantifier(Box::new(Quantifier {
            kind: QuantifierKind::Any,
            variable: Identifier::new(name, bound.span),
            list: Expression {
                kind: ExpressionKind::List(vec![bound.clone()]),
                span: bound.span,
            },
            predicate: binary_expr(BinaryOp::And, left, right),
            span,
        })),
        span,
    }
}

/// `true` when a chain's middle operand must be evaluated once and bound
/// rather than repeated (see [`build_comparison_chain`]): it calls a
/// function whose result varies between calls, or holds a subquery or
/// pattern expression, and holds no aggregate (an aggregate is computed
/// once per group however often it is named, and cannot move inside a
/// quantifier).
fn chain_operand_needs_binding(expr: &Expression) -> bool {
    let mut volatile = false;
    let mut aggregate = false;
    visit_expression_tree(expr, &mut |e| match &e.kind {
        ExpressionKind::FunctionCall { name, args, .. } => {
            let n = name.joined().to_ascii_lowercase();
            match n.as_str() {
                "rand" | "randomuuid" => volatile = true,
                "date" | "datetime" | "localdatetime" | "time" | "localtime" if args.is_empty() => {
                    volatile = true
                }
                "count" | "sum" | "avg" | "min" | "max" | "collect" | "stdev" | "stdevp"
                | "percentilecont" | "percentiledisc" => aggregate = true,
                _ if n.ends_with(".realtime") => volatile = true,
                _ => {}
            }
        }
        ExpressionKind::Exists(_)
        | ExpressionKind::ExistsSubquery(_)
        | ExpressionKind::Subquery(_)
        | ExpressionKind::PatternComprehension(_) => volatile = true,
        _ => {}
    });
    volatile && !aggregate
}

/// Whether `expr` calls an aggregate function (outside nested subqueries).
fn expression_aggregates(expr: &Expression) -> bool {
    let mut aggregate = false;
    visit_expression_tree(expr, &mut |e| {
        if let ExpressionKind::FunctionCall { name, .. } = &e.kind {
            let n = name.joined().to_ascii_lowercase();
            if matches!(
                n.as_str(),
                "count"
                    | "sum"
                    | "avg"
                    | "min"
                    | "max"
                    | "collect"
                    | "stdev"
                    | "stdevp"
                    | "percentilecont"
                    | "percentiledisc"
            ) {
                aggregate = true;
            }
        }
    });
    aggregate
}

/// Variant-only equality (ignores embedded data like `Token::Ident("a") == Token::Ident("b")`).
fn discriminant_eq(a: &Token, b: &Token) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
}

#[cfg(test)]
mod tests {
    use super::super::parse;
    use super::*;

    fn ok(src: &str) -> Query {
        match parse(src) {
            Ok(q) => q,
            Err(errs) => panic!("expected ok, got errors: {:?}\nsrc: {}", errs, src),
        }
    }

    fn err_code(src: &str) -> ErrorCode {
        let errs = parse(src).expect_err("expected error");
        errs[0].code
    }

    #[test]
    fn simplest_match_return() {
        let q = ok("MATCH (a:Person) RETURN a");
        assert_eq!(q.head.clauses.len(), 2);
        match &q.head.clauses[0] {
            Clause::Match(m) => {
                assert!(!m.optional);
                assert_eq!(m.patterns.len(), 1);
                let head = &m.patterns[0].element.head;
                assert_eq!(head.labels.len(), 1);
                assert_eq!(head.labels[0].name, "Person");
                assert_eq!(head.binding.as_ref().unwrap().name, "a");
            }
            _ => panic!("expected MATCH"),
        }
    }

    #[test]
    fn match_chain_two_hops() {
        let q = ok("MATCH (a)-[:KNOWS]->(b)-[:LIKES]->(c) RETURN c");
        match &q.head.clauses[0] {
            Clause::Match(m) => {
                let elem = &m.patterns[0].element;
                assert_eq!(elem.chain.len(), 2);
                assert!(matches!(
                    elem.chain[0].0.direction,
                    RelationshipDirection::Right
                ));
                assert_eq!(elem.chain[0].0.types[0].name, "KNOWS");
            }
            _ => panic!(),
        }
    }

    #[test]
    fn variable_length_pattern() {
        let q = ok("MATCH (a)-[:KNOWS*1..3]->(b) RETURN b");
        match &q.head.clauses[0] {
            Clause::Match(m) => {
                let rel = &m.patterns[0].element.chain[0].0;
                assert_eq!(rel.length.as_ref().unwrap().min, 1);
                assert_eq!(rel.length.as_ref().unwrap().max, 3);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn variable_length_unbounded_parses_with_open_upper_bound() {
        // `*` now parses as 1..∞ (encoded as max == u32::MAX; the executor caps
        // it). Same for the open-upper `*2..` form.
        let q = ok("MATCH (a)-[:KNOWS*]->(b) RETURN b");
        match &q.head.clauses[0] {
            Clause::Match(m) => {
                let len = m.patterns[0].element.chain[0].0.length.as_ref().unwrap();
                assert_eq!(len.min, 1);
                assert_eq!(len.max, u32::MAX);
            }
            _ => panic!(),
        }
        let q2 = ok("MATCH (a)-[:KNOWS*2..]->(b) RETURN b");
        match &q2.head.clauses[0] {
            Clause::Match(m) => {
                let len = m.patterns[0].element.chain[0].0.length.as_ref().unwrap();
                assert_eq!(len.min, 2);
                assert_eq!(len.max, u32::MAX);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn where_and_order_and_limit() {
        let q = ok("MATCH (a:Person) WHERE a.age > 18 AND a.name <> 'Bob' \
 RETURN a.name AS n ORDER BY a.age DESC LIMIT 10");
        match &q.head.clauses[1] {
            Clause::Return(r) => {
                assert_eq!(r.items.len(), 1);
                assert_eq!(r.items[0].alias.as_ref().unwrap().name, "n");
                assert_eq!(r.order_by.len(), 1);
                assert!(matches!(r.order_by[0].direction, OrderDirection::Desc));
                match &r.limit.as_ref().unwrap().kind {
                    ExpressionKind::Literal(Literal::Integer(10)) => {}
                    other => panic!("expected LIMIT 10, got {:?}", other),
                }
            }
            _ => panic!(),
        }
    }

    #[test]
    fn with_pipes_and_filters() {
        let q = ok("MATCH (a:Person)-[:KNOWS]->(b) \
 WITH a, count(b) AS friends \
 WHERE friends > 5 \
 RETURN a.name, friends ORDER BY friends DESC");
        assert_eq!(q.head.clauses.len(), 3);
        assert!(matches!(q.head.clauses[1], Clause::With(_)));
    }

    #[test]
    fn unwind_clause() {
        let q = ok("UNWIND [1, 2, 3] AS x RETURN x");
        match &q.head.clauses[0] {
            Clause::Unwind(u) => assert_eq!(u.alias.name, "x"),
            _ => panic!(),
        }
    }

    #[test]
    fn aggregations_count_distinct() {
        let q = ok("MATCH (a) RETURN count(DISTINCT a.id), count(*)");
        match &q.head.clauses[1] {
            Clause::Return(r) => {
                assert_eq!(r.items.len(), 2);
                match &r.items[0].expression.kind {
                    ExpressionKind::FunctionCall { name, distinct, .. } => {
                        assert_eq!(name.joined(), "count");
                        assert!(*distinct);
                    }
                    _ => panic!("expected count(DISTINCT ...)"),
                }
                match &r.items[1].expression.kind {
                    ExpressionKind::FunctionCall { name, args, .. } => {
                        assert_eq!(name.joined(), "count");
                        assert!(matches!(args[0].kind, ExpressionKind::Star));
                    }
                    _ => panic!("expected count(*)"),
                }
            }
            _ => panic!(),
        }
    }

    #[test]
    fn list_comprehension() {
        let q = ok("RETURN [x IN [1,2,3] WHERE x > 1 | x * 2] AS doubled");
        match &q.head.clauses[0] {
            Clause::Return(r) => match &r.items[0].expression.kind {
                ExpressionKind::ListComprehension(lc) => {
                    assert_eq!(lc.variable.name, "x");
                    assert!(lc.predicate.is_some());
                    assert!(lc.projection.is_some());
                }
                other => panic!("expected list comprehension, got {:?}", other),
            },
            _ => panic!(),
        }
    }

    /// Composite `CREATE INDEX ... ON (n.a, n.b)` parses in both forms and
    /// round-trips through Display; the single-property form is unchanged.
    #[test]
    fn create_index_accepts_property_lists() {
        let q = ok("CREATE INDEX pair IF NOT EXISTS FOR (p:Person) ON (p.city, p.age)");
        let ix = q.as_create_index().expect("create index");
        assert_eq!(ix.name.as_ref().unwrap().name, "pair");
        assert_eq!(
            ix.properties
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>(),
            ["city", "age"],
            "declaration order must be preserved"
        );
        let rendered = format!("{}", q.head.clauses[0]);
        assert!(
            rendered.contains("ON (n.city, n.age)"),
            "display: {rendered}"
        );
        ok(&rendered);

        // Legacy form with a list.
        let q = ok("CREATE INDEX ON :Person(city, age)");
        let ix = q.as_create_index().unwrap();
        assert_eq!(ix.properties.len(), 2);

        // Single property: exactly as before.
        let q = ok("CREATE INDEX FOR (p:Person) ON (p.city)");
        assert_eq!(q.as_create_index().unwrap().properties.len(), 1);
    }

    /// NDB-05: `reduce(acc = init, x IN list | expr)` parses; `reduce` stays
    /// a soft keyword (a plain call or a variable named `reduce` is intact).
    #[test]
    fn reduce_folds_parse_and_display_round_trip() {
        let q = ok("RETURN reduce(acc = 1.0, x IN [0.5, 0.8] | acc * x) AS peso");
        match &q.head.clauses[0] {
            Clause::Return(r) => match &r.items[0].expression.kind {
                ExpressionKind::Reduce(rd) => {
                    assert_eq!(rd.accumulator.name, "acc");
                    assert_eq!(rd.variable.name, "x");
                    // Display round-trips back through the parser.
                    let rendered = format!("{}", r.items[0].expression);
                    assert_eq!(rendered, "reduce(acc = 1.0, x IN [0.5, 0.8] | (acc * x))");
                    ok(&format!("RETURN {rendered} AS peso"));
                }
                other => panic!("expected reduce, got {:?}", other),
            },
            _ => panic!(),
        }

        // Soft keyword: `reduce(a, b)` is still a plain function call and a
        // variable named `reduce` still resolves as a variable.
        let q = ok("RETURN reduce(1, 2) AS r");
        match &q.head.clauses[0] {
            Clause::Return(r) => assert!(matches!(
                r.items[0].expression.kind,
                ExpressionKind::FunctionCall { .. }
            )),
            _ => panic!(),
        }
        let q = ok("WITH 1 AS reduce RETURN reduce + 1 AS r");
        match &q.head.clauses[1] {
            Clause::Return(r) => assert!(matches!(
                r.items[0].expression.kind,
                ExpressionKind::Binary { .. }
            )),
            _ => panic!(),
        }
    }

    #[test]
    fn pattern_comprehension() {
        let q = ok("MATCH (a) RETURN [(a)-[:KNOWS]->(b) | b.name] AS friends");
        match &q.head.clauses[1] {
            Clause::Return(r) => match &r.items[0].expression.kind {
                ExpressionKind::PatternComprehension(_) => {}
                other => panic!("expected pattern comprehension, got {:?}", other),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn in_list_predicate() {
        let q = ok("MATCH (a) WHERE a.country IN ['AR', 'EC', 'MX'] RETURN a");
        match &q.head.clauses[0] {
            Clause::Match(m) => {
                let pred = m.where_.as_ref().expect("where present");
                assert!(matches!(pred.kind, ExpressionKind::In { .. }));
            }
            _ => panic!(),
        }
    }

    #[test]
    fn is_null_predicate() {
        let q = ok("MATCH (a) WHERE a.name IS NOT NULL RETURN a");
        match &q.head.clauses[0] {
            Clause::Match(m) => {
                let pred = m.where_.as_ref().unwrap();
                match &pred.kind {
                    ExpressionKind::IsNull { negated, .. } => assert!(*negated),
                    _ => panic!(),
                }
            }
            _ => panic!(),
        }
    }

    #[test]
    fn string_predicates() {
        let q = ok("MATCH (a) WHERE a.name STARTS WITH 'A' AND a.bio CONTAINS 'rust' RETURN a");
        match &q.head.clauses[0] {
            Clause::Match(m) => {
                assert!(m.where_.is_some());
            }
            _ => panic!(),
        }
    }

    #[test]
    fn case_expression() {
        let q = ok("MATCH (a) RETURN CASE WHEN a.age >= 18 THEN 'adult' ELSE 'minor' END AS kind");
        match &q.head.clauses[1] {
            Clause::Return(r) => match &r.items[0].expression.kind {
                ExpressionKind::Case {
                    branches,
                    otherwise,
                    ..
                } => {
                    assert_eq!(branches.len(), 1);
                    assert!(otherwise.is_some());
                }
                other => panic!("expected CASE, got {:?}", other),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn optional_match_allows_variable_length() {
        // RFC-004 drawback 5 lifted: lowering (lower_rel_node) and the walker
        // (execute_expand) already thread `optional` and the length range
        // independently, so the parser no longer rejects the combination.
        let q = ok("OPTIONAL MATCH (a)-[:KNOWS*1..3]->(b) RETURN b");
        assert_eq!(q.head.clauses.len(), 2);
        assert!(matches!(&q.head.clauses[0], Clause::Match(m) if m.optional));
    }

    #[test]
    fn optional_match_unbounded_variable_length_parses() {
        // Unbounded `*` is accepted under OPTIONAL MATCH too (capped at exec).
        let q = ok("OPTIONAL MATCH (a)-[*]->(b) RETURN b");
        match &q.head.clauses[0] {
            Clause::Match(m) => {
                assert!(m.optional);
                let len = m.patterns[0].element.chain[0].0.length.as_ref().unwrap();
                assert_eq!(len.max, u32::MAX);
            }
            _ => panic!(),
        }
    }

    fn match_where(src: &str) -> Expression {
        let q = ok(src);
        match &q.head.clauses[0] {
            Clause::Match(m) => m.where_.clone().expect("WHERE present"),
            other => panic!("expected MATCH, got {:?}", other),
        }
    }

    #[test]
    fn where_label_predicate_lowers_to_label_eq() {
        match match_where("MATCH (n) WHERE n:Person RETURN n").kind {
            ExpressionKind::FunctionCall { args, .. } => {
                assert_eq!(args.len(), 2);
                assert!(matches!(
                    &args[1].kind,
                    ExpressionKind::Literal(Literal::String(s)) if s == "Person"
                ));
            }
            other => panic!("expected __label_eq call, got {:?}", other),
        }
    }

    #[test]
    fn where_not_label_predicate_wraps_in_unary_not() {
        assert!(matches!(
            match_where("MATCH (n) WHERE NOT n:Person RETURN n").kind,
            ExpressionKind::Unary {
                op: UnaryOp::Not,
                ..
            }
        ));
    }

    #[test]
    fn where_multi_label_predicate_ands() {
        assert!(matches!(
            match_where("MATCH (n) WHERE n:A:B RETURN n").kind,
            ExpressionKind::Binary {
                op: BinaryOp::And,
                ..
            }
        ));
    }

    #[test]
    fn create_and_set() {
        let q = ok("CREATE (a:Person {name: 'Ada'}) SET a.age = 36 RETURN a");
        assert_eq!(q.head.clauses.len(), 3);
        assert!(matches!(q.head.clauses[0], Clause::Create(_)));
        assert!(matches!(q.head.clauses[1], Clause::Set(_)));
    }

    #[test]
    fn create_vector_index_parses() {
        let q = ok("CREATE VECTOR INDEX doc_emb ON :Doc(emb) METRIC cosine DIMENSION 16");
        assert_eq!(q.head.clauses.len(), 1);
        let c = match &q.head.clauses[0] {
            Clause::CreateVectorIndex(c) => c,
            other => panic!("expected CreateVectorIndex, got {other:?}"),
        };
        assert_eq!(c.name.name, "doc_emb");
        assert_eq!(c.label.name, "Doc");
        assert_eq!(c.property.name, "emb");
        assert_eq!(c.dim, 16);
        assert_eq!(c.metric, VectorMetric::Cosine);
        assert!(c.r.is_none() && c.l_build.is_none() && c.alpha.is_none());
        assert!(!c.if_not_exists, "no IF NOT EXISTS by default");
        // The server-side DDL hook recognises a standalone statement.
        assert!(q.as_create_vector_index().is_some());
    }

    #[test]
    fn create_vector_index_if_not_exists() {
        let q = ok("CREATE VECTOR INDEX doc_emb IF NOT EXISTS ON :Doc(emb) \
             METRIC cosine DIMENSION 16 WITH { quantization: int8 }");
        let c = match &q.head.clauses[0] {
            Clause::CreateVectorIndex(c) => c,
            other => panic!("expected CreateVectorIndex, got {other:?}"),
        };
        assert!(c.if_not_exists);
        assert_eq!(c.name.name, "doc_emb");
        assert_eq!(c.property.name, "emb");
        assert_eq!(c.quantization, crate::parser::ast::VectorQuantization::Int8);
        // Round-trips through Display, including the IF NOT EXISTS marker.
        assert_eq!(
            c.to_string(),
            "CREATE VECTOR INDEX doc_emb IF NOT EXISTS ON :Doc(emb) \
             METRIC cosine DIMENSION 16 WITH {quantization: int8}"
        );
    }

    #[test]
    fn create_fulltext_index_if_not_exists() {
        let q = ok("CREATE FULLTEXT INDEX body_ix IF NOT EXISTS ON :Doc(title, body)");
        let c = match &q.head.clauses[0] {
            Clause::CreateFulltextIndex(c) => c,
            other => panic!("expected CreateFulltextIndex, got {other:?}"),
        };
        assert!(c.if_not_exists);
        assert_eq!(c.name.name, "body_ix");
        assert_eq!(c.properties.len(), 2);
        assert_eq!(
            c.to_string(),
            "CREATE FULLTEXT INDEX body_ix IF NOT EXISTS ON :Doc(title, body)"
        );
        // Without IF NOT EXISTS the flag is false.
        let q2 = ok("CREATE FULLTEXT INDEX body_ix ON :Doc(title, body)");
        match &q2.head.clauses[0] {
            Clause::CreateFulltextIndex(c) => assert!(!c.if_not_exists),
            _ => panic!(),
        }
    }

    #[test]
    fn create_vector_index_with_options_and_other_metrics() {
        let q = ok(
            "CREATE VECTOR INDEX ix ON :Doc(emb) METRIC dot DIMENSION 8 \
             WITH { r: 32, l_build: 64, alpha: 1.2 }",
        );
        let c = match &q.head.clauses[0] {
            Clause::CreateVectorIndex(c) => c,
            _ => panic!(),
        };
        assert_eq!(c.metric, VectorMetric::Dot);
        assert_eq!(c.dim, 8);
        assert_eq!(c.r, Some(32));
        assert_eq!(c.l_build, Some(64));
        assert_eq!(c.alpha, Some(1.2));
    }

    #[test]
    fn create_vector_index_parses_int8_quantization() {
        let q = ok(
            "CREATE VECTOR INDEX ix ON :Doc(emb) METRIC cosine DIMENSION 8 \
             WITH { quantization: int8 }",
        );
        let c = match &q.head.clauses[0] {
            Clause::CreateVectorIndex(c) => c,
            _ => panic!(),
        };
        assert_eq!(c.quantization, crate::parser::ast::VectorQuantization::Int8);
    }

    #[test]
    fn create_vector_index_int8_requires_cosine() {
        // int8 + a non-cosine metric is rejected at parse time.
        assert_eq!(
            err_code(
                "CREATE VECTOR INDEX ix ON :Doc(emb) METRIC dot DIMENSION 8 \
                 WITH { quantization: int8 }"
            ),
            ErrorCode::UnexpectedToken
        );
    }

    #[test]
    fn create_vector_index_roundtrips() {
        // parse → format → parse must yield the same AST modulo spans.
        let cases = [
            "CREATE VECTOR INDEX doc_emb ON :Doc(emb) METRIC cosine DIMENSION 16",
            "CREATE VECTOR INDEX ix ON :Doc(emb) METRIC dot DIMENSION 8 \
             WITH { r: 32, l_build: 64, alpha: 1.2 }",
            "CREATE VECTOR INDEX iq ON :Doc(emb) METRIC cosine DIMENSION 8 \
             WITH { quantization: int8 }",
        ];
        for src in cases {
            let q1 = ok(src);
            let rendered = format!("{}", q1);
            let q2 = ok(&rendered);
            // Compare clause-by-clause (spans differ, so compare the struct
            // fields the AST carries by re-displaying both).
            assert_eq!(
                format!("{}", q1),
                format!("{}", q2),
                "round-trip diverged for {src:?}"
            );
        }
    }

    #[test]
    fn create_graph_still_parses_after_vector_route() {
        // The VECTOR peek must not steal the plain graph `CREATE (n)`.
        let q = ok("CREATE (a:Person {name: 'Ada'}) RETURN a");
        assert!(matches!(q.head.clauses[0], Clause::Create(_)));
    }

    #[test]
    fn create_vector_index_rejects_bad_metric() {
        assert_eq!(
            err_code("CREATE VECTOR INDEX ix ON :Doc(emb) METRIC hamming DIMENSION 8"),
            ErrorCode::UnexpectedToken
        );
    }

    #[test]
    fn create_vector_index_combined_with_return_is_not_standalone() {
        // DDL is standalone-only; a following RETURN means the server hook
        // does not fire and the lowerer rejects it.
        let q = ok("CREATE VECTOR INDEX ix ON :Doc(emb) METRIC cosine DIMENSION 16 RETURN ix");
        assert!(
            q.as_create_vector_index().is_none(),
            "a non-standalone DDL must not be intercepted"
        );
    }

    #[test]
    fn create_vector_index_neo4j_form_matches_native() {
        // The Neo4j 5 spelling maps onto the identical clause its native
        // twin produces — field by field (spans aside).
        let native = ok("CREATE VECTOR INDEX doc_emb ON :Doc(emb) METRIC cosine DIMENSION 16");
        let neo = ok("CREATE VECTOR INDEX doc_emb FOR (d:Doc) ON d.emb \
             OPTIONS {indexConfig: {`vector.dimensions`: 16, \
             `vector.similarity_function`: 'cosine'}}");
        let (n, m) = match (&native.head.clauses[0], &neo.head.clauses[0]) {
            (Clause::CreateVectorIndex(n), Clause::CreateVectorIndex(m)) => (n, m),
            other => panic!("expected two CreateVectorIndex clauses, got {other:?}"),
        };
        assert_eq!(n.name.name, m.name.name);
        assert_eq!(n.label.name, m.label.name);
        assert_eq!(n.property.name, m.property.name);
        assert_eq!(n.dim, m.dim);
        assert_eq!(n.metric, m.metric);
        assert_eq!((n.r, n.l_build, n.alpha), (m.r, m.l_build, m.alpha));
        assert_eq!(n.quantization, m.quantization);
        assert_eq!(n.if_not_exists, m.if_not_exists);
        // The server-side DDL hook recognises the Neo4j spelling too.
        assert!(neo.as_create_vector_index().is_some());
    }

    #[test]
    fn create_vector_index_neo4j_form_variants() {
        // IF NOT EXISTS sits in the same slot as natively, the option keys
        // may be bare (unquoted) and given without the indexConfig wrapper,
        // and the property reference may be parenthesized.
        let q = ok(
            "CREATE VECTOR INDEX doc_emb IF NOT EXISTS FOR (d:Doc) ON (d.emb) \
             OPTIONS {vector.dimensions: 8, vector.similarity_function: 'euclidean'}",
        );
        let c = match &q.head.clauses[0] {
            Clause::CreateVectorIndex(c) => c,
            other => panic!("expected CreateVectorIndex, got {other:?}"),
        };
        assert!(c.if_not_exists);
        assert_eq!(c.label.name, "Doc");
        assert_eq!(c.property.name, "emb");
        assert_eq!(c.dim, 8);
        assert_eq!(c.metric, VectorMetric::Euclidean);
    }

    #[test]
    fn create_vector_index_neo4j_unknown_option_errors_helpfully() {
        let errs = parse(
            "CREATE VECTOR INDEX ix FOR (d:Doc) ON d.emb \
             OPTIONS {indexConfig: {`vector.wrong`: 1}}",
        )
        .expect_err("unknown option key must not parse");
        assert_eq!(errs[0].code, ErrorCode::UnexpectedToken);
        assert!(
            errs[0].message.contains("vector.dimensions")
                && errs[0].message.contains("vector.similarity_function"),
            "error must name the supported keys, got: {}",
            errs[0].message
        );
    }

    #[test]
    fn create_vector_index_neo4j_requires_dimension_and_metric() {
        // The clause has no defaults for METRIC/DIMENSION, so an omitted (or
        // incomplete) OPTIONS map errors with the required keys spelled out.
        for src in [
            "CREATE VECTOR INDEX ix FOR (d:Doc) ON d.emb",
            "CREATE VECTOR INDEX ix FOR (d:Doc) ON d.emb \
             OPTIONS {indexConfig: {`vector.dimensions`: 16}}",
        ] {
            let errs = parse(src).expect_err("incomplete vector DDL must not parse");
            assert_eq!(errs[0].code, ErrorCode::UnexpectedToken, "{src}");
            assert!(
                errs[0]
                    .help
                    .as_deref()
                    .unwrap_or("")
                    .contains("vector.dimensions"),
                "help must list the required options, got: {:?}",
                errs[0].help
            );
        }
    }

    #[test]
    fn create_fulltext_index_neo4j_form_matches_native() {
        // `FOR (d:Doc) ON EACH [d.title, d.body]` maps onto the identical
        // clause the native `ON :Doc(title, body)` produces.
        let native = ok("CREATE FULLTEXT INDEX body_ix ON :Doc(title, body)");
        let neo = ok("CREATE FULLTEXT INDEX body_ix FOR (d:Doc) ON EACH [d.title, d.body]");
        let (n, m) = match (&native.head.clauses[0], &neo.head.clauses[0]) {
            (Clause::CreateFulltextIndex(n), Clause::CreateFulltextIndex(m)) => (n, m),
            other => panic!("expected two CreateFulltextIndex clauses, got {other:?}"),
        };
        assert_eq!(n.name.name, m.name.name);
        assert_eq!(n.label.name, m.label.name);
        assert_eq!(
            n.properties.iter().map(|p| &p.name).collect::<Vec<_>>(),
            m.properties.iter().map(|p| &p.name).collect::<Vec<_>>()
        );
        assert_eq!(n.if_not_exists, m.if_not_exists);
        assert!(neo.as_create_fulltext_index().is_some());
    }

    #[test]
    fn create_fulltext_index_analyzer_option() {
        let analyzer = |src: &str| match &ok(src).head.clauses[0] {
            Clause::CreateFulltextIndex(c) => c.analyzer,
            other => panic!("expected CreateFulltextIndex, got {other:?}"),
        };
        assert_eq!(analyzer("CREATE FULLTEXT INDEX ix ON :Doc(body)"), None);
        assert_eq!(
            analyzer("CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {analyzer: 'exact'}"),
            Some(TextAnalyzer::Exact)
        );
        assert_eq!(
            analyzer(
                "CREATE FULLTEXT INDEX ix FOR (d:Doc) ON EACH [d.body] \
                 OPTIONS {indexConfig: {`fulltext.analyzer`: 'FOLDED', \
                 `fulltext.eventually_consistent`: false}}"
            ),
            Some(TextAnalyzer::Folded)
        );
        assert_eq!(
            analyzer("CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {}"),
            None
        );
        // Display carries an explicit analyzer through a re-parse.
        let clause = match &ok("CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {analyzer: 'exact'}")
            .head
            .clauses[0]
        {
            Clause::CreateFulltextIndex(c) => c.clone(),
            _ => unreachable!(),
        };
        assert_eq!(analyzer(&clause.to_string()), Some(TextAnalyzer::Exact));
    }

    #[test]
    fn alter_fulltext_index_set_options_parses() {
        let alter = |src: &str| {
            let q = ok(src);
            assert!(q.as_alter_fulltext_index().is_some(), "{src}");
            match &q.head.clauses[0] {
                Clause::AlterFulltextIndex(c) => c.clone(),
                other => panic!("expected AlterFulltextIndex, got {other:?}"),
            }
        };
        let c = alter("ALTER FULLTEXT INDEX doc_ft SET OPTIONS {analyzer: 'folded'}");
        assert_eq!(c.name.name, "doc_ft");
        assert_eq!(c.analyzer, Some(TextAnalyzer::Folded));
        assert_eq!(c.stopwords, None);
        let c =
            alter("alter fulltext index doc_ft set options {analyzer: 'Spanish', stopwords: true}");
        assert_eq!(c.analyzer, Some(TextAnalyzer::Spanish));
        assert_eq!(c.stopwords, Some(true));
        // The Neo4j nesting and option spellings of CREATE.
        let c = alter(
            "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {indexConfig: \
             {`fulltext.analyzer`: 'english', `fulltext.stopwords`: false}}",
        );
        assert_eq!(c.analyzer, Some(TextAnalyzer::English));
        assert_eq!(c.stopwords, Some(false));
        let c = alter("ALTER FULLTEXT INDEX doc_ft SET OPTIONS {stopwords: true}");
        assert_eq!(c.analyzer, None);
        assert_eq!(c.stopwords, Some(true));
        // Display round-trips.
        for src in [
            "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {analyzer: 'exact'}",
            "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {analyzer: 'spanish', stopwords: true}",
            "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {stopwords: false}",
        ] {
            let c = alter(src);
            assert_eq!(c.to_string(), src);
            assert_eq!(alter(&c.to_string()), c);
        }
    }

    #[test]
    fn alter_fulltext_index_rejects_bad_options() {
        for (src, needle) in [
            (
                "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {}",
                "needs `analyzer` or `stopwords`",
            ),
            (
                "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {analyzer: 'klingon'}",
                "unknown full-text analyzer",
            ),
            (
                "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {analyser: 'folded'}",
                "unknown full-text index option",
            ),
            (
                "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {analyzer: 'folded', stopwords: true}",
                "needs a language analyzer",
            ),
            (
                "ALTER INDEX doc_ft SET OPTIONS {analyzer: 'folded'}",
                "FULLTEXT INDEX",
            ),
            (
                "ALTER FULLTEXT INDEX doc_ft SET {analyzer: 'folded'}",
                "OPTIONS",
            ),
        ] {
            let errors = crate::parser::parse(src).expect_err(src);
            let text = format!("{errors:?}");
            assert!(text.contains(needle), "{src}: {text}");
        }
    }

    #[test]
    fn alter_fulltext_index_resolves_against_the_current_analyzer() {
        use crate::parser::ast::AlterFulltextIndexClause;
        let clause =
            |analyzer: Option<TextAnalyzer>, stopwords: Option<bool>| AlterFulltextIndexClause {
                name: Identifier::new("doc_ft", SourceSpan::point(0)),
                analyzer,
                stopwords,
                span: SourceSpan::point(0),
            };
        use TextAnalyzer::*;
        let gaps = |a: TextAnalyzer| a.with_stopwords(true).unwrap();
        // The named analyzer, no stop words unless the current one drops them.
        assert_eq!(clause(Some(Folded), None).resolve(Exact), Ok(Folded));
        assert_eq!(clause(Some(Spanish), None).resolve(Folded), Ok(Spanish));
        assert_eq!(
            clause(Some(English), None).resolve(SpanishStopwords),
            Ok(gaps(English))
        );
        assert_eq!(
            clause(Some(Folded), None).resolve(SpanishStopwordGaps),
            Ok(Folded)
        );
        // Stop words alone change the current language analyzer.
        assert_eq!(clause(None, Some(true)).resolve(Spanish), Ok(gaps(Spanish)));
        assert_eq!(
            clause(None, Some(false)).resolve(EnglishStopwordGaps),
            Ok(English)
        );
        assert!(clause(None, Some(true))
            .resolve(Folded)
            .unwrap_err()
            .contains("needs a language analyzer"));
        // The same language and stop-word choice is the current analyzer,
        // even the 3.6-rc variant without position gaps.
        assert_eq!(
            clause(Some(Spanish), Some(true)).resolve(SpanishStopwords),
            Ok(SpanishStopwords)
        );
        assert_eq!(
            clause(None, Some(true)).resolve(SpanishStopwords),
            Ok(SpanishStopwords)
        );
        assert_eq!(clause(Some(Exact), None).resolve(Exact), Ok(Exact));
    }

    #[test]
    fn create_fulltext_index_language_analyzer_options() {
        let analyzer = |src: &str| match &ok(src).head.clauses[0] {
            Clause::CreateFulltextIndex(c) => c.analyzer,
            other => panic!("expected CreateFulltextIndex, got {other:?}"),
        };
        assert_eq!(
            analyzer("CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {analyzer: 'spanish'}"),
            Some(TextAnalyzer::Spanish)
        );
        assert_eq!(
            analyzer("CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {analyzer: 'standard'}"),
            Some(TextAnalyzer::Folded)
        );
        assert_eq!(
            analyzer(
                "CREATE FULLTEXT INDEX ix ON :Doc(body) \
                 OPTIONS {analyzer: 'spanish', stopwords: true}"
            ),
            Some(TextAnalyzer::SpanishStopwordGaps)
        );
        assert_eq!(
            analyzer(
                "CREATE FULLTEXT INDEX ix FOR (d:Doc) ON EACH [d.body] \
                 OPTIONS {indexConfig: {`fulltext.analyzer`: 'english', \
                 `fulltext.stopwords`: true}}"
            ),
            Some(TextAnalyzer::EnglishStopwordGaps)
        );
        assert_eq!(
            analyzer(
                "CREATE FULLTEXT INDEX ix ON :Doc(body) \
                 OPTIONS {analyzer: 'english', stopwords: false}"
            ),
            Some(TextAnalyzer::English)
        );
        // Stop words without a language, or a non-boolean, are errors.
        for src in [
            "CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {stopwords: true}",
            "CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {analyzer: 'exact', stopwords: true}",
            "CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {analyzer: 'spanish', stopwords: 1}",
            "CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {analyzer: 'french'}",
        ] {
            assert!(parse(src).is_err(), "{src}");
        }
        // Display round-trips the stop-word variant.
        let clause = match &ok(
            "CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {analyzer: 'spanish', stopwords: true}",
        )
        .head
        .clauses[0]
        {
            Clause::CreateFulltextIndex(c) => c.clone(),
            _ => unreachable!(),
        };
        assert_eq!(
            analyzer(&clause.to_string()),
            Some(TextAnalyzer::SpanishStopwordGaps)
        );
    }

    #[test]
    fn create_fulltext_index_rejects_unknown_analyzer_options() {
        for (src, needle) in [
            (
                "CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {analyzer: 'klingon'}",
                "unknown full-text analyzer `klingon` (expected one of: folded, standard, exact, \
                 spanish, english)",
            ),
            (
                "CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {analyser: 'exact'}",
                "unknown full-text index option `analyser`",
            ),
            (
                "CREATE FULLTEXT INDEX ix ON :Doc(body) OPTIONS {analyzer: 1}",
                "unknown full-text analyzer",
            ),
            (
                "CREATE FULLTEXT INDEX ix FOR (d:Doc) ON EACH [d.body] \
                 OPTIONS {indexConfig: {`fulltext.eventually_consistent`: 'yes'}}",
                "must be true or false",
            ),
        ] {
            let error = parse(src).expect_err(src)[0].to_string();
            assert!(error.contains(needle), "{src}: {error}");
        }
    }

    #[test]
    fn create_fulltext_index_neo4j_form_roundtrips_via_display() {
        // Display renders the canonical native spelling; re-parsing it must
        // yield the same two-property clause the ON EACH list produced.
        let neo = ok("CREATE FULLTEXT INDEX body_ix IF NOT EXISTS \
             FOR (d:Doc) ON EACH [d.title, d.body]");
        let c = match &neo.head.clauses[0] {
            Clause::CreateFulltextIndex(c) => c,
            other => panic!("expected CreateFulltextIndex, got {other:?}"),
        };
        assert_eq!(
            c.to_string(),
            "CREATE FULLTEXT INDEX body_ix IF NOT EXISTS ON :Doc(title, body)"
        );
        let re = ok(&c.to_string());
        match &re.head.clauses[0] {
            Clause::CreateFulltextIndex(r) => {
                assert_eq!(r.properties.len(), 2);
                assert_eq!(r.properties[0].name, c.properties[0].name);
                assert_eq!(r.properties[1].name, c.properties[1].name);
                assert!(r.if_not_exists);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn drop_vector_index_parses() {
        let q = ok("DROP VECTOR INDEX doc_emb");
        assert_eq!(q.head.clauses.len(), 1);
        let c = match &q.head.clauses[0] {
            Clause::DropVectorIndex(c) => c,
            other => panic!("expected DropVectorIndex, got {other:?}"),
        };
        assert_eq!(c.name.name, "doc_emb");
        assert!(!c.if_exists, "no IF EXISTS by default");
        assert_eq!(c.to_string(), "DROP VECTOR INDEX doc_emb");
        // The server-side DDL hook recognises a standalone statement.
        assert!(q.as_drop_vector_index().is_some());
    }

    #[test]
    fn drop_vector_index_if_exists() {
        let q = ok("DROP VECTOR INDEX doc_emb IF EXISTS");
        let c = match &q.head.clauses[0] {
            Clause::DropVectorIndex(c) => c,
            other => panic!("expected DropVectorIndex, got {other:?}"),
        };
        assert!(c.if_exists);
        assert_eq!(c.to_string(), "DROP VECTOR INDEX doc_emb IF EXISTS");
    }

    #[test]
    fn drop_index_parses_both_spellings_as_fulltext_drop() {
        // `DROP INDEX` and the `DROP FULLTEXT INDEX` alias both drop a
        // fulltext index; the canonical display is the bare `DROP INDEX`.
        for src in ["DROP INDEX note_ft", "DROP FULLTEXT INDEX note_ft"] {
            let q = ok(src);
            let c = match &q.head.clauses[0] {
                Clause::DropFulltextIndex(c) => c,
                other => panic!("expected DropFulltextIndex for {src:?}, got {other:?}"),
            };
            assert_eq!(c.name.name, "note_ft");
            assert!(!c.if_exists);
            assert_eq!(c.to_string(), "DROP INDEX note_ft");
            assert!(q.as_drop_fulltext_index().is_some());
        }
    }

    #[test]
    fn drop_index_if_exists() {
        let q = ok("DROP INDEX note_ft IF EXISTS");
        let c = match &q.head.clauses[0] {
            Clause::DropFulltextIndex(c) => c,
            other => panic!("expected DropFulltextIndex, got {other:?}"),
        };
        assert!(c.if_exists);
        assert_eq!(c.to_string(), "DROP INDEX note_ft IF EXISTS");
        // A dangling `IF` (no `EXISTS`) is a parse error, not a silent flag.
        assert_eq!(err_code("DROP INDEX note_ft IF"), ErrorCode::UnexpectedEof);
    }

    #[test]
    fn drop_index_requires_a_name() {
        assert_eq!(err_code("DROP INDEX"), ErrorCode::UnexpectedEof);
        assert_eq!(err_code("DROP VECTOR INDEX"), ErrorCode::UnexpectedEof);
    }

    #[test]
    fn drop_index_roundtrips() {
        // parse → format → parse must yield the same AST modulo spans.
        let cases = [
            "DROP VECTOR INDEX doc_emb",
            "DROP VECTOR INDEX doc_emb IF EXISTS",
            "DROP INDEX note_ft",
            "DROP INDEX note_ft IF EXISTS",
            "DROP FULLTEXT INDEX note_ft IF EXISTS",
        ];
        for src in cases {
            let q1 = ok(src);
            let rendered = format!("{}", q1);
            let q2 = ok(&rendered);
            assert_eq!(
                format!("{}", q1),
                format!("{}", q2),
                "round-trip diverged for {src:?}"
            );
        }
    }

    #[test]
    fn drop_constraint_by_name_and_by_definition() {
        let q = ok("DROP CONSTRAINT uq_a_key");
        let c = q.as_drop_constraint().expect("standalone DROP CONSTRAINT");
        assert_eq!(c.name.as_ref().unwrap().name, "uq_a_key");
        assert!(c.label.is_none() && !c.if_exists);
        assert_eq!(c.to_string(), "DROP CONSTRAINT uq_a_key");

        let q = ok("DROP CONSTRAINT uq_a_key IF EXISTS");
        assert!(q.as_drop_constraint().unwrap().if_exists);
        let q = ok("DROP CONSTRAINT IF EXISTS uq_a_key");
        assert!(q.as_drop_constraint().unwrap().if_exists);

        let q = ok("DROP CONSTRAINT ON (n:A) ASSERT n.key IS UNIQUE");
        let c = q.as_drop_constraint().unwrap();
        assert!(c.name.is_none());
        assert_eq!(c.label.as_ref().unwrap().name, "A");
        assert_eq!(c.properties.len(), 1);
        assert_eq!(
            c.to_string(),
            "DROP CONSTRAINT FOR (n:A) REQUIRE n.key IS UNIQUE"
        );

        let q = ok("DROP CONSTRAINT c IF EXISTS FOR (x:A) REQUIRE (x.a, x.b) IS UNIQUE");
        let c = q.as_drop_constraint().unwrap();
        assert!(c.if_exists);
        assert_eq!(c.name.as_ref().unwrap().name, "c");
        assert_eq!(c.properties.len(), 2);
        let q = ok("DROP CONSTRAINT ON (n:A) REQUIRE n.key IS UNIQUE IF EXISTS");
        assert!(q.as_drop_constraint().unwrap().if_exists);

        assert_eq!(err_code("DROP CONSTRAINT"), ErrorCode::UnexpectedEof);
        assert!(ok("DROP CONSTRAINT c RETURN 1")
            .as_drop_constraint()
            .is_none());
        for src in [
            "DROP CONSTRAINT uq",
            "DROP CONSTRAINT uq IF EXISTS",
            "DROP CONSTRAINT FOR (n:A) REQUIRE n.key IS UNIQUE",
            "DROP CONSTRAINT uq IF EXISTS FOR (n:A) REQUIRE (n.a, n.b) IS UNIQUE",
        ] {
            let printed = ok(src).to_string();
            assert_eq!(ok(&printed).to_string(), printed, "{src}");
        }
    }

    #[test]
    fn drop_index_combined_with_return_is_not_standalone() {
        // DDL is standalone-only; a following RETURN means the server hook
        // does not fire and the lowerer rejects it.
        let q = ok("DROP VECTOR INDEX ix RETURN 1");
        assert!(q.as_drop_vector_index().is_none());
        let q = ok("DROP INDEX ix RETURN 1");
        assert!(q.as_drop_fulltext_index().is_none());
    }

    #[test]
    fn call_clause_parses_qualified_with_yield() {
        let q = ok("CALL algo.wcc() YIELD node_id, component RETURN node_id, component");
        let c = match &q.head.clauses[0] {
            Clause::Call(c) => c,
            other => panic!("expected Call, got {other:?}"),
        };
        assert_eq!(c.namespace.as_deref(), Some("algo"));
        assert_eq!(c.name, "wcc");
        assert!(c.args.is_empty());
        assert_eq!(c.yield_items.len(), 2);
        assert_eq!(c.yield_items[0].name.name, "node_id");
        assert_eq!(c.yield_items[1].name.name, "component");
    }

    #[test]
    fn call_clause_parses_unqualified_no_yield_and_with_alias() {
        // No namespace, no parens, no YIELD, and an aliased YIELD item.
        let q = ok("CALL pagerank YIELD node_id AS n, score");
        let c = match &q.head.clauses[0] {
            Clause::Call(c) => c,
            _ => panic!(),
        };
        assert!(c.namespace.is_none());
        assert_eq!(c.name, "pagerank");
        assert_eq!(c.yield_items[0].binding_name(), "n");
        assert_eq!(c.yield_items[1].binding_name(), "score");
    }

    #[test]
    fn call_clause_roundtrips() {
        let src = "CALL algo.wcc() YIELD node_id, component AS comp";
        let q1 = ok(src);
        assert_eq!(format!("{}", q1), format!("{}", ok(&format!("{}", q1))));
        // Sanity: the rendered form re-parses to the same shape.
        let q2 = ok(&format!("{}", q1));
        match &q2.head.clauses[0] {
            Clause::Call(c) => {
                assert_eq!(c.namespace.as_deref(), Some("algo"));
                assert_eq!(c.name, "wcc");
                assert_eq!(c.yield_items[1].binding_name(), "comp");
            }
            _ => panic!(),
        }
    }

    #[test]
    fn optional_call_procedure_and_subquery_parse() {
        // 3.8: OPTIONAL CALL (Neo4j 5.24).
        let q = ok(
            "UNWIND [1] AS x OPTIONAL CALL search.bm25({query: 'a'}) YIELD node \
                    WHERE node.k > 1 RETURN node",
        );
        match &q.head.clauses[1] {
            Clause::Call(c) => {
                assert!(c.optional);
                assert_eq!(c.yield_items.len(), 1);
                assert!(c.where_.is_some());
            }
            other => panic!("expected CALL, got {other:?}"),
        }
        for src in [
            "MATCH (a) OPTIONAL CALL { WITH a MATCH (a)-->(b) RETURN b } RETURN b",
            "MATCH (a) OPTIONAL CALL (a) { MATCH (a)-->(b) RETURN b } RETURN b",
            "MATCH (a) OPTIONAL CALL (*) { MATCH (a)-->(b) RETURN b } RETURN b",
            "MATCH (a) OPTIONAL CALL () { MATCH (b) RETURN b } RETURN b",
        ] {
            let q = ok(src);
            match &q.head.clauses[1] {
                Clause::CallSubquery(c) => {
                    assert!(c.optional, "{src}");
                    assert_eq!(c.import_all, src.contains("(*)"), "{src}");
                }
                other => panic!("{src}: expected CALL {{}}, got {other:?}"),
            }
        }
        // Not optional unless written so.
        match &ok("MATCH (a) CALL (a) { RETURN 1 AS one } RETURN one")
            .head
            .clauses[1]
        {
            Clause::CallSubquery(c) => assert!(!c.optional && !c.import_all),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn call_scope_forms_parse() {
        // `(*)` is accepted (3.8) and imports the whole scope; `(a, b)` is a
        // leading WITH; `()` imports nothing.
        let q = ok("MATCH (a), (b) CALL (*) { RETURN a.x AS ax } RETURN ax");
        match &q.head.clauses[1] {
            Clause::CallSubquery(c) => {
                assert!(c.import_all);
                assert!(matches!(c.query.head.clauses[0], Clause::Return(_)));
            }
            other => panic!("{other:?}"),
        }
        let q = ok("MATCH (a), (b) CALL (a, b) { RETURN a.x AS ax } RETURN ax");
        match &q.head.clauses[1] {
            Clause::CallSubquery(c) => {
                assert!(!c.import_all);
                assert!(matches!(&c.query.head.clauses[0], Clause::With(w) if w.items.len() == 2));
            }
            other => panic!("{other:?}"),
        }
        let q = ok("CALL () { RETURN 1 AS one } RETURN one");
        match &q.head.clauses[0] {
            Clause::CallSubquery(c) => {
                assert!(!c.import_all);
                assert!(matches!(c.query.head.clauses[0], Clause::Return(_)));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn optional_must_be_followed_by_match_or_call() {
        for src in ["OPTIONAL WITH 1 AS x RETURN x", "OPTIONAL RETURN 1"] {
            let errs = parse(src).expect_err("expected an error");
            assert_eq!(errs[0].code, ErrorCode::UnexpectedToken, "{src}");
            assert!(
                errs[0]
                    .message
                    .contains("expected `MATCH` or `CALL` after `OPTIONAL`"),
                "{src}: {}",
                errs[0].message
            );
        }
    }

    #[test]
    fn call_as_identifier_still_works() {
        // `CALL` is a soft keyword; a variable/label named `call` elsewhere
        // must still parse (it only routes to CALL at clause start).
        let _ = ok("MATCH (n:call) RETURN n");
    }

    #[test]
    fn merge_multi_label_parses() {
        // Multi-label MERGE is now supported: it parses and lowers to a
        // conjunctive match-or-create over the full label set.
        let _ = ok("MERGE (a:A:B) RETURN a");
    }

    #[test]
    fn delete_detach() {
        let q = ok("MATCH (a:Person) DETACH DELETE a");
        match &q.head.clauses[1] {
            Clause::Delete(d) => assert!(d.detach),
            _ => panic!(),
        }
    }

    #[test]
    fn union_all() {
        let q = ok("MATCH (a) RETURN a UNION ALL MATCH (b) RETURN b");
        assert_eq!(q.tail.len(), 1);
        assert!(q.tail[0].all);
    }

    #[test]
    fn parameter_in_where() {
        let q = ok("MATCH (a:Person) WHERE a.id = $personId RETURN a");
        match &q.head.clauses[0] {
            Clause::Match(m) => assert!(m.where_.is_some()),
            _ => panic!(),
        }
    }

    #[test]
    fn precedence_or_and_not() {
        let q = ok("RETURN NOT a OR b AND c");
        // Expected: (NOT a) OR (b AND c)
        match &q.head.clauses[0] {
            Clause::Return(r) => match &r.items[0].expression.kind {
                ExpressionKind::Binary {
                    op: BinaryOp::Or,
                    left,
                    right,
                } => {
                    assert!(matches!(
                        left.kind,
                        ExpressionKind::Unary {
                            op: UnaryOp::Not,
                            ..
                        }
                    ));
                    assert!(matches!(
                        right.kind,
                        ExpressionKind::Binary {
                            op: BinaryOp::And,
                            ..
                        }
                    ));
                }
                other => panic!("expected OR, got {:?}", other),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn property_access_chain() {
        let q = ok("RETURN a.b.c");
        match &q.head.clauses[0] {
            Clause::Return(r) => match &r.items[0].expression.kind {
                ExpressionKind::Property(p) => {
                    assert_eq!(p.key.name, "c");
                    assert!(matches!(p.target.kind, ExpressionKind::Property(_)));
                }
                _ => panic!(),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn empty_query_errors() {
        let code = err_code("");
        assert_eq!(code, ErrorCode::UnexpectedEof);
    }

    #[test]
    fn semicolon_terminator_ok() {
        let q = ok("MATCH (a) RETURN a;");
        assert_eq!(q.head.clauses.len(), 2);
    }

    #[test]
    fn explain_prefix_is_recognised() {
        let q = ok("EXPLAIN MATCH (a:Person) RETURN a");
        assert!(q.explain);
        assert_eq!(q.head.clauses.len(), 2);
    }

    #[test]
    fn explain_prefix_round_trips_through_display() {
        let q = ok("EXPLAIN MATCH (a:Person) RETURN a");
        let rendered = q.to_string();
        assert!(rendered.starts_with("EXPLAIN "));
        let q2 = ok(&rendered);
        assert!(q2.explain);
    }

    #[test]
    fn explain_lowercase_also_recognised() {
        let q = ok("explain MATCH (a:Person) RETURN a");
        assert!(q.explain);
    }

    #[test]
    fn explain_used_as_function_name_is_not_a_prefix() {
        // `explain(x)` would be a function call, not a prefix. We can't
        // really test that scenario at top level because the grammar
        // wouldn't accept it as a query, but ensure that a query whose
        // first identifier is something else doesn't flip explain on.
        let q = ok("MATCH (a:Person) RETURN a");
        assert!(!q.explain);
        assert!(!q.explain_verbose);
    }

    #[test]
    fn explain_verbose_prefix_is_recognised() {
        let q = ok("EXPLAIN VERBOSE MATCH (a:Person) RETURN a");
        assert!(q.explain);
        assert!(q.explain_verbose);
    }

    #[test]
    fn explain_verbose_round_trips_through_display() {
        let q = ok("EXPLAIN VERBOSE MATCH (a:Person) RETURN a");
        let rendered = q.to_string();
        assert!(rendered.starts_with("EXPLAIN VERBOSE "));
        let q2 = ok(&rendered);
        assert!(q2.explain);
        assert!(q2.explain_verbose);
    }

    #[test]
    fn explain_without_verbose_does_not_set_flag() {
        let q = ok("EXPLAIN MATCH (a:Person) RETURN a");
        assert!(q.explain);
        assert!(!q.explain_verbose);
    }

    #[test]
    fn verbose_alone_is_treated_as_identifier() {
        // Without a preceding EXPLAIN, VERBOSE is just an identifier and
        // the parser falls back to its normal clause expectations.
        let _ = err_code("VERBOSE MATCH (a) RETURN a");
    }

    #[test]
    fn explain_raw_prefix_is_recognised() {
        let q = ok("EXPLAIN RAW MATCH (a:Person) RETURN a");
        assert!(q.explain);
        assert!(q.explain_raw);
        assert!(!q.explain_verbose);
    }

    #[test]
    fn explain_raw_verbose_prefix_combines() {
        let q = ok("EXPLAIN RAW VERBOSE MATCH (a:Person) RETURN a");
        assert!(q.explain);
        assert!(q.explain_raw);
        assert!(q.explain_verbose);
    }

    #[test]
    fn explain_raw_round_trips_through_display() {
        let q = ok("EXPLAIN RAW MATCH (a:Person) RETURN a");
        let rendered = q.to_string();
        assert!(rendered.starts_with("EXPLAIN RAW "), "got `{}`", rendered);
        let q2 = ok(&rendered);
        assert!(q2.explain);
        assert!(q2.explain_raw);
    }

    #[test]
    fn raw_alone_is_treated_as_identifier() {
        // RAW without EXPLAIN must NOT flip the flag. The token then
        // ends up as a clause keyword candidate, which fails the grammar.
        let _ = err_code("RAW MATCH (a) RETURN a");
    }

    // ─── reserved-keyword diagnostics (E003) ─────────────────────────────

    fn first_err(src: &str) -> ParseError {
        parse(src).expect_err("expected error").remove(0)
    }

    #[test]
    fn reserved_keyword_as_label_reports_e003() {
        let err = first_err("MATCH (n:MATCH) RETURN n");
        assert_eq!(err.code, ErrorCode::ReservedKeyword);
        assert!(
            err.message.contains("`MATCH`") && err.message.contains("reserved"),
            "message was: {}",
            err.message
        );
        let help = err.help.as_deref().expect("expected help text");
        assert!(help.contains('`'), "help should suggest backtick quoting");
    }

    #[test]
    fn reserved_keyword_as_variable_reports_e003() {
        let err = first_err("MATCH (RETURN) RETURN x");
        assert_eq!(err.code, ErrorCode::ReservedKeyword);
        assert!(err.message.contains("`RETURN`"));
    }

    #[test]
    fn reserved_keyword_as_map_key_is_accepted() {
        ok("CREATE (a:Evt {by: 'ana', order: 1})");
        let q = ok("MATCH (n {WHERE: 1}) RETURN {by: n.x, End: 2} AS m");
        match &q.head.clauses[1] {
            Clause::Return(r) => match &r.items[0].expression.kind {
                ExpressionKind::Map(m) => {
                    let keys: Vec<_> = m.entries.iter().map(|(k, _)| k.name.as_str()).collect();
                    assert_eq!(keys, ["by", "End"]);
                }
                other => panic!("expected map, got {other:?}"),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn reserved_keyword_after_dot_is_property_key() {
        // `e.by` goes through the identifier-head path, `n.x.end` through
        // the postfix loop; the key keeps its source spelling.
        for (src, key) in [
            ("MATCH ()-[e]->() RETURN e.by", "by"),
            ("MATCH (n) RETURN n.x.end", "end"),
            ("MATCH (n) RETURN n.With", "With"),
            ("MATCH (n) RETURN n.ASCENDING", "ASCENDING"),
        ] {
            let q = ok(src);
            match &q.head.clauses[1] {
                Clause::Return(r) => match &r.items[0].expression.kind {
                    ExpressionKind::Property(p) => assert_eq!(p.key.name, key, "{src}"),
                    other => panic!("expected property, got {other:?}"),
                },
                _ => panic!(),
            }
            assert!(parse(&q.to_string()).is_ok(), "re-parse of {q}");
        }
        ok("MATCH (n) WHERE n.order > 1 SET n.by = 1 REMOVE n.end RETURN n");
        ok("CREATE INDEX FOR (n:X) ON (n.by)");
        // The `ON :Label(prop)` lists take the same keys.
        for src in [
            "CREATE INDEX ON :Doc(by, order)",
            "CREATE FULLTEXT INDEX t ON :Doc(order, end)",
            "CREATE VECTOR INDEX v ON :Doc(order) METRIC cosine DIMENSION 3",
        ] {
            let q = ok(src);
            assert!(parse(&q.to_string()).is_ok(), "re-parse of {q}");
        }
    }

    #[test]
    fn reserved_keyword_as_alias_is_accepted() {
        let q = ok("MATCH (n) RETURN n.x AS by, n.y AS order");
        match &q.head.clauses[1] {
            Clause::Return(r) => {
                let aliases: Vec<_> = r
                    .items
                    .iter()
                    .map(|i| i.alias.as_ref().unwrap().name.as_str())
                    .collect();
                assert_eq!(aliases, ["by", "order"]);
            }
            _ => panic!(),
        }
        // The alias binds a variable, so later clauses quote it.
        let q = ok("WITH 1 AS order RETURN `order` + 1 AS x");
        assert!(parse(&q.to_string()).is_ok(), "re-parse of {q}");
    }

    #[test]
    fn reserved_keyword_variable_still_reports_e003() {
        let err = first_err("WITH 1 AS order RETURN order");
        assert_eq!(err.code, ErrorCode::ReservedKeyword);
        assert!(err.help.as_deref().unwrap_or("").contains("`order`"));
        let err = first_err("MATCH (n:X) SET by.x = 1");
        assert_eq!(err.code, ErrorCode::ReservedKeyword);
    }

    #[test]
    fn backtick_quoted_reserved_keyword_is_accepted() {
        // The error path advertises backtick quoting as the escape hatch;
        // make sure that path actually parses.
        let q = ok("MATCH (n:`MATCH`) RETURN n");
        assert_eq!(q.head.clauses.len(), 2);
    }

    #[test]
    fn missing_close_paren_in_node_pattern_names_the_production() {
        let err = first_err("MATCH (n:Person RETURN n");
        assert_eq!(err.code, ErrorCode::UnexpectedToken);
        let help = err.help.as_deref().expect("expected contextual help");
        assert!(
            help.contains("node pattern"),
            "help should name the production, was: {help}"
        );
    }

    #[test]
    fn missing_close_bracket_in_rel_pattern_names_the_production() {
        let err = first_err("MATCH (a)-[r:KNOWS-(b) RETURN b");
        assert_eq!(err.code, ErrorCode::UnexpectedToken);
        let help = err.help.as_deref().expect("expected contextual help");
        assert!(
            help.contains("relationship pattern"),
            "help should name the production, was: {help}"
        );
    }

    #[test]
    fn long_operator_chains_are_bounded_by_tree_depth() {
        let chain = |op: &str, n: usize| {
            format!(
                "MATCH (n) WHERE {} RETURN n",
                (0..n)
                    .map(|i| format!("n.k = {i}"))
                    .collect::<Vec<_>>()
                    .join(op)
            )
        };
        // Up to the cap a chain parses as before.
        assert!(parse(&chain(" OR ", 1_500)).is_ok());
        // Past it: a typed error, not a tree deep enough to overflow later.
        assert_eq!(err_code(&chain(" OR ", 20_000)), ErrorCode::RecursionLimit);
        let plus = format!("RETURN {} AS x", vec!["1"; 50_000].join(" + "));
        assert_eq!(err_code(&plus), ErrorCode::RecursionLimit);
        // Chains nested in parentheses add up: 100 levels of 100 terms.
        let mut nested = "1".to_string();
        for _ in 0..100 {
            nested = format!("({nested}{})", " + 1".repeat(100));
        }
        assert_eq!(
            err_code(&format!("RETURN {nested} AS x")),
            ErrorCode::RecursionLimit
        );
        // Many small expressions side by side are not deep.
        let list = format!(
            "RETURN [{}] AS v",
            (0..20_000)
                .map(|i| format!("-{i}.5 + 1"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        assert!(parse(&list).is_ok());
        let wide = format!(
            "RETURN {} AS x",
            (0..2_000)
                .map(|i| format!("(a{i} OR b{i})"))
                .collect::<Vec<_>>()
                .join(" AND ")
        );
        assert!(parse(&wide).is_ok());
    }

    #[test]
    fn deeply_nested_expression_is_rejected_not_crashed() {
        // Thousands of nested parens must error gracefully rather than
        // overflow the stack and abort the process. The parser bottoms out
        // at MAX_EXPRESSION_DEPTH, so it only ever recurses to the limit
        // regardless of how deep the input goes.
        let n = 5000;
        let src = format!("RETURN {}1{}", "(".repeat(n), ")".repeat(n));
        assert_eq!(err_code(&src), ErrorCode::RecursionLimit);
    }

    #[test]
    fn nesting_within_the_limit_still_parses() {
        // Nesting comfortably under the limit must still parse: proves the
        // guard does not reject reasonable input and that recursing to near
        // the limit is itself stack-safe.
        let n = MAX_EXPRESSION_DEPTH - 8;
        let src = format!("RETURN {}1{}", "(".repeat(n), ")".repeat(n));
        let _ = ok(&src);
    }

    /// 3.8 (f8): the statements behind the depth limit, built `n` deep.
    /// Every shape recursed once per level somewhere between the parser and
    /// the plan's drop; at 4,096 levels and more each one overflowed the
    /// query stack and aborted the whole server (3.7.0 included).
    fn deep_statements(n: usize) -> Vec<(&'static str, String)> {
        let mut call_nested = "RETURN 1 AS x".to_string();
        let mut call_union = "RETURN 1 AS x".to_string();
        for _ in 0..n {
            call_nested = format!("CALL {{ {call_nested} }} RETURN x");
        }
        for _ in 0..n.div_ceil(3) {
            call_union = format!("CALL {{ {call_union} UNION RETURN 2 AS x }} RETURN x");
        }
        let arms = |all: &str| {
            (0..n)
                .map(|i| format!("RETURN {i} AS x"))
                .collect::<Vec<_>>()
                .join(all)
        };
        vec![
            (
                "with",
                format!("WITH 1 AS s{} RETURN s", " WITH s + 1 AS s".repeat(n)),
            ),
            (
                "with_where",
                format!(
                    "WITH 1 AS s{} RETURN s",
                    " WITH s AS s WHERE s > 0".repeat(n)
                ),
            ),
            (
                "with_order_limit",
                format!(
                    "WITH 1 AS s{} RETURN s",
                    " WITH s ORDER BY s LIMIT 5".repeat(n)
                ),
            ),
            (
                "with_agg",
                format!("WITH 1 AS s{} RETURN s", " WITH sum(s) AS s".repeat(n)),
            ),
            (
                "unwind",
                format!(
                    "{}RETURN 1",
                    (0..n)
                        .map(|i| format!("UNWIND [1] AS u{i} "))
                        .collect::<String>()
                ),
            ),
            (
                "match_hops",
                format!("MATCH (a){} RETURN count(*)", "-->()".repeat(n)),
            ),
            (
                "pattern_predicate",
                format!("MATCH (a) WHERE (a){} RETURN count(a)", "-->()".repeat(n)),
            ),
            (
                "exists_parts",
                format!(
                    "MATCH (a) WHERE EXISTS {{ {} }} RETURN count(a)",
                    (0..n)
                        .map(|i| format!("(a)-->(b{i})"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ),
            (
                "collect_siblings",
                format!(
                    "MATCH (a:Deep) RETURN {} AS x",
                    (0..n)
                        .map(|i| format!("size(COLLECT {{ MATCH (a)-->(b_{i}) RETURN b_{i} }})"))
                        .collect::<Vec<_>>()
                        .join(" + ")
                ),
            ),
            (
                "match_clauses",
                format!(
                    "{}RETURN 1",
                    (0..n).map(|i| format!("MATCH (a{i}) ")).collect::<String>()
                ),
            ),
            (
                "create_chain",
                format!(
                    "{}RETURN 1",
                    (0..n)
                        .map(|i| format!("CREATE (a{i}:C) "))
                        .collect::<String>()
                ),
            ),
            (
                "label_alternatives",
                format!(
                    "MATCH (n:{}) RETURN n",
                    (0..n)
                        .map(|i| format!("L{i}"))
                        .collect::<Vec<_>>()
                        .join("|")
                ),
            ),
            ("union", arms(" UNION ")),
            ("union_all", arms(" UNION ALL ")),
            ("call_nested", call_nested),
            ("call_union_nested", call_union),
            (
                "call_chain",
                format!(
                    "{}RETURN x0",
                    (0..n)
                        .map(|i| format!("CALL {{ RETURN {i} AS x{i} }} "))
                        .collect::<String>()
                ),
            ),
            (
                "foreach_nested",
                format!(
                    "CREATE (n:F) {}SET n.v = 1{}",
                    (0..n)
                        .map(|i| format!("FOREACH (x{i} IN [1] | "))
                        .collect::<String>(),
                    ")".repeat(n)
                ),
            ),
            (
                "exists_in_where",
                format!(
                    "MATCH (a) WHERE {} RETURN a",
                    (0..n)
                        .map(|i| format!("EXISTS {{ MATCH (a)-->(b{i}) }}"))
                        .collect::<Vec<_>>()
                        .join(" AND ")
                ),
            ),
            (
                "property_chain",
                format!("WITH {{a: 1}} AS m RETURN m{} AS x", ".a".repeat(4 * n)),
            ),
            (
                "label_test_chain",
                format!(
                    "MATCH (n) WHERE n{} RETURN n",
                    (0..n).map(|i| format!(":L{i}")).collect::<String>()
                ),
            ),
        ]
    }

    /// Run `f` on a thread with a stack large enough for a debug build's
    /// parser frames (the release server runs statements on
    /// [`crate::STATEMENT_THREAD_STACK_BYTES`]).
    fn on_big_stack(f: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .stack_size(1024 * 1024 * 1024)
            .spawn(f)
            .unwrap()
            .join()
            .expect("parser thread panicked");
    }

    #[test]
    fn statements_deeper_than_the_limit_are_refused_not_overflowed() {
        on_big_stack(|| {
            for n in [MAX_STATEMENT_DEPTH + 1, 65_536] {
                for (shape, src) in deep_statements(n) {
                    let errors = parse(&src).expect_err(shape);
                    assert_eq!(errors[0].code, ErrorCode::RecursionLimit, "{shape} at {n}");
                    if shape == "with" {
                        assert!(
                            errors[0].message.contains("statement is too deep"),
                            "{}",
                            errors[0].message
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn statements_as_deep_as_3_7_answered_still_parse() {
        // The deepest of each shape 3.7.0 answered before its stack
        // overflowed (a probe of the 3.7.0 image, bisected per shape; the
        // nested shapes are counted in levels): 3.8 must answer them all.
        on_big_stack(|| {
            let answered = [
                ("with", 1_344),
                ("with_where", 676),
                ("with_order_limit", 676),
                ("with_agg", 676),
                ("unwind", 1_344),
                ("match_hops", 1_344),
                ("match_clauses", 1_344),
                ("create_chain", 1_344),
                ("label_alternatives", 1_344),
                ("union", 1_344),
                ("union_all", 1_344),
                ("call_nested", 1_344),
                ("call_union_nested", 3 * 448),
                ("call_chain", 1_344),
                ("pattern_predicate", 2_048),
                ("exists_parts", 2_048),
                ("collect_siblings", 1_350),
            ];
            for (shape, n) in answered {
                let src = deep_statements(n)
                    .into_iter()
                    .find(|(name, _)| *name == shape)
                    .unwrap()
                    .1;
                if let Err(errors) = parse(&src) {
                    panic!("{shape} at {n}: {:?}", errors[0]);
                }
            }
            // 6,400 chained property accesses and indexes (3.7.0 overflowed
            // at 6,528); the chain budget allows four per tree level.
            let chain = format!("WITH {{a: 1}} AS m RETURN m{} AS x", ".a".repeat(6_400));
            assert!(parse(&chain).is_ok());
            let chain = format!("WITH [1] AS l RETURN l{} AS x", "[0]".repeat(6_400));
            assert!(parse(&chain).is_ok());
            let chain = format!(
                "WITH {{a: 1}} AS m RETURN m{} AS x",
                ".a".repeat(4 * MAX_EXPRESSION_TREE_DEPTH + 1)
            );
            assert_eq!(err_code(&chain), ErrorCode::RecursionLimit);
            // One more relationship step than a statement's patterns may
            // have, even far below the depth limit.
            let steps = format!(
                "MATCH (a){} RETURN count(*)",
                "-->()".repeat(MAX_PATTERN_STEPS + 1)
            );
            let errors = parse(&steps).expect_err("steps");
            assert!(
                errors[0].message.contains("relationship steps"),
                "{:?}",
                errors[0]
            );
            // A matched node's or relationship's property map: one conjunct
            // per entry.
            let entries = (0..=MAX_STATEMENT_DEPTH)
                .map(|i| format!("p{i}: {i}"))
                .collect::<Vec<_>>()
                .join(", ");
            for src in [
                format!("MATCH (n {{{entries}}}) RETURN n"),
                format!("MATCH ()-[r {{{entries}}}]->() RETURN r"),
            ] {
                assert_eq!(err_code(&src), ErrorCode::RecursionLimit);
            }
        });
    }

    #[test]
    fn wide_statements_are_not_deep() {
        // Long lists, maps, property maps, CASE branches and projections are
        // flat: no part of the depth budget, however long.
        let n = 20_000;
        let items = |f: &dyn Fn(usize) -> String| (0..n).map(f).collect::<Vec<_>>().join(", ");
        for src in [
            format!("UNWIND [{}] AS x RETURN x", items(&|i| i.to_string())),
            format!("RETURN {{{}}} AS m", items(&|i| format!("k{i}: {i}"))),
            format!("CREATE (n:P {{{}}})", items(&|i| format!("p{i}: {i}"))),
            format!("WITH 1 AS s RETURN {}", items(&|i| format!("s AS a{i}"))),
            format!(
                "MATCH (n) WHERE n.k IN [{}] RETURN n",
                items(&|i| i.to_string())
            ),
            format!(
                "WITH 1 AS s RETURN CASE {} ELSE 0 END AS x",
                (0..n)
                    .map(|i| format!("WHEN s = {i} THEN {i} "))
                    .collect::<String>()
            ),
            format!("RETURN coalesce({}) AS x", items(&|_| "null".to_string())),
            format!("MATCH (n) SET {}", items(&|i| format!("n.p{i} = {i}"))),
            // One write operator creates every part and step of a CREATE
            // (3.7.0 answered 8,192 parts).
            format!("CREATE {}", items(&|i| format!("(:P {{i: {i}}})"))),
            format!("CREATE (a:P){}", "-[:R]->(:P)".repeat(n)),
            format!(
                "CREATE {}",
                items(&|i| format!("(:P {{i: {i}}})-[:R]->(:P)"))
            ),
            // ... and of a MERGE (3.7.0 merged an 8,192-step path).
            format!("MERGE (a:P {{k: 1}}){}", "-[:R]->(:P)".repeat(n)),
            format!("MERGE (n:P {{{}}})", items(&|i| format!("p{i}: {i}"))),
        ] {
            if let Err(errors) = parse(&src) {
                panic!("{}: {:?}", &src[..40], errors[0]);
            }
        }
    }

    #[test]
    fn missing_close_brace_in_map_literal_names_the_production() {
        let err = first_err("MATCH (n {name: 'a' RETURN n");
        assert_eq!(err.code, ErrorCode::UnexpectedToken);
        let help = err.help.as_deref().expect("expected contextual help");
        assert!(
            help.contains("map literal"),
            "help should name the production, was: {help}"
        );
    }

    #[test]
    fn missing_close_paren_in_function_call_names_the_production() {
        let err = first_err("RETURN count(* AS n");
        assert_eq!(err.code, ErrorCode::UnexpectedToken);
        let help = err.help.as_deref().expect("expected contextual help");
        assert!(
            help.contains("function call"),
            "help should name the production, was: {help}"
        );
    }

    #[test]
    fn missing_close_bracket_in_list_literal_names_the_production() {
        let err = first_err("RETURN [1, 2, 3");
        // `[` enters parse_list_or_list_comprehension; an unterminated
        // list bottoms out in the RBracket expect.
        assert_eq!(err.code, ErrorCode::UnexpectedEof);
        let help = err.help.as_deref().expect("expected contextual help");
        assert!(
            help.contains("list literal"),
            "help should name the production, was: {help}"
        );
    }

    #[test]
    fn node_pattern_accepts_param_as_properties() {
        // `CREATE (n:L $params)` parses the param slot as
        // PatternProperties::Parameter so the executor can apply the
        // bulk-insert idiom in a single CREATE.
        let q = ok("CREATE (n:Person $props) RETURN n");
        let clause = &q.head.clauses[0];
        let crate::parser::Clause::Create(c) = clause else {
            panic!("expected Create clause, got {:?}", clause);
        };
        let head = &c.patterns[0].element.head;
        match &head.properties {
            Some(crate::parser::PatternProperties::Parameter { name, .. }) => {
                assert_eq!(name, "props");
            }
            other => panic!("expected Parameter, got {:?}", other),
        }
    }

    #[test]
    fn rel_pattern_accepts_param_as_properties() {
        let q = ok("CREATE (a:P)-[r:KNOWS $props]->(b:P) RETURN r");
        let crate::parser::Clause::Create(c) = &q.head.clauses[0] else {
            panic!("expected Create");
        };
        let rel = &c.patterns[0].element.chain[0].0;
        match &rel.properties {
            Some(crate::parser::PatternProperties::Parameter { name, .. }) => {
                assert_eq!(name, "props");
            }
            other => panic!("expected Parameter, got {:?}", other),
        }
    }

    #[test]
    fn match_with_params_spread_rejected_at_lower_with_clear_error() {
        // Parser accepts the syntax (the production is shared with
        // CREATE); lower rejects with a pointer to the WHERE escape.
        let q = crate::parser::parse("MATCH (n:Person $params) RETURN n").unwrap();
        let err = crate::plan::lower(&q).expect_err("MATCH spread should fail at lower");
        assert!(
            err.message.contains("$params"),
            "lower error should name the feature, got: {}",
            err.message
        );
    }

    #[test]
    fn create_constraint_single_property() {
        let q = ok("CREATE CONSTRAINT FOR (n:User) REQUIRE n.email IS UNIQUE");
        assert_eq!(q.head.clauses.len(), 1);
        let c = match &q.head.clauses[0] {
            Clause::CreateConstraint(c) => c,
            other => panic!("expected CreateConstraint, got {other:?}"),
        };
        assert_eq!(c.label.name, "User");
        assert_eq!(c.properties.len(), 1);
        assert_eq!(c.properties[0].name, "email");
        assert!(!c.if_not_exists);
        assert!(c.name.is_none());
        assert!(q.as_create_constraint().is_some());
    }

    #[test]
    fn create_constraint_composite_properties() {
        let q = ok("CREATE CONSTRAINT uq FOR (n:Cfg) \
             REQUIRE (n.tenant_id, n.name, n.parameterSet) IS UNIQUE");
        let c = match &q.head.clauses[0] {
            Clause::CreateConstraint(c) => c,
            _ => panic!(),
        };
        assert_eq!(c.name.as_ref().unwrap().name, "uq");
        assert_eq!(c.label.name, "Cfg");
        let props: Vec<_> = c.properties.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(props, ["tenant_id", "name", "parameterSet"]);
    }

    #[test]
    fn create_constraint_if_not_exists_named_and_anonymous() {
        let q = ok("CREATE CONSTRAINT IF NOT EXISTS FOR (n:User) REQUIRE n.email IS UNIQUE");
        let c = match &q.head.clauses[0] {
            Clause::CreateConstraint(c) => c,
            _ => panic!(),
        };
        assert!(c.if_not_exists);
        // `IF` must not be swallowed as the constraint name.
        assert!(c.name.is_none());

        let q2 = ok("CREATE CONSTRAINT my_c IF NOT EXISTS FOR (n:User) REQUIRE n.email IS UNIQUE");
        let c2 = match &q2.head.clauses[0] {
            Clause::CreateConstraint(c) => c,
            _ => panic!(),
        };
        assert_eq!(c2.name.as_ref().unwrap().name, "my_c");
        assert!(c2.if_not_exists);
    }

    #[test]
    fn create_constraint_legacy_assert_still_parses() {
        let q = ok("CREATE CONSTRAINT ON (n:User) ASSERT n.email IS UNIQUE");
        let c = match &q.head.clauses[0] {
            Clause::CreateConstraint(c) => c,
            _ => panic!(),
        };
        assert_eq!(c.properties[0].name, "email");
    }

    #[test]
    fn create_index_if_not_exists() {
        let q = ok("CREATE INDEX IF NOT EXISTS FOR (n:User) ON (n.email)");
        let c = match &q.head.clauses[0] {
            Clause::CreateIndex(c) => c,
            _ => panic!(),
        };
        assert!(c.if_not_exists);
        assert_eq!(c.properties[0].name, "email");
    }

    #[test]
    fn show_constraints_and_indexes_parse() {
        for (src, want) in [
            ("SHOW CONSTRAINTS", ShowKind::Constraints),
            ("SHOW CONSTRAINT", ShowKind::Constraints),
            ("SHOW INDEXES", ShowKind::Indexes),
            ("SHOW INDEX", ShowKind::Indexes),
        ] {
            let q = ok(src);
            let c = match &q.head.clauses[0] {
                Clause::ShowSchema(c) => c,
                other => panic!("expected ShowSchema for {src}, got {other:?}"),
            };
            assert_eq!(c.kind, want, "for {src}");
            assert!(q.as_show_schema().is_some());
        }
        assert_eq!(err_code("SHOW TABLES"), ErrorCode::UnexpectedToken);
    }

    #[test]
    fn ddl_constraint_index_show_roundtrip() {
        let cases = [
            "CREATE CONSTRAINT FOR (n:User) REQUIRE n.email IS UNIQUE",
            "CREATE CONSTRAINT uq IF NOT EXISTS FOR (n:Cfg) REQUIRE (n.a, n.b, n.c) IS UNIQUE",
            "CREATE INDEX IF NOT EXISTS FOR (n:User) ON (n.email)",
            "SHOW CONSTRAINTS",
            "SHOW INDEXES",
        ];
        for src in cases {
            let q1 = ok(src);
            let rendered = format!("{q1}");
            let q2 = ok(&rendered);
            assert_eq!(
                format!("{q1}"),
                format!("{q2}"),
                "round-trip diverged for {src:?}"
            );
        }
    }
}
