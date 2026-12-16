//! 3.8: what planning a parsed statement will cost, read from its parse.
//!
//! Planning memory is linear in the relationship steps of a statement's
//! read patterns: the planner charges [`namidb_query::PLAN_BYTES_PER_STEP`]
//! per step (each `MATCH` step, `shortestPath` hops, the steps of an
//! `EXISTS`, a pattern predicate or a pattern comprehension; none for the
//! patterns a `CREATE` or `MERGE` writes), well above what a step measures,
//! and the estimate here charges the same. A long pattern still keeps its
//! relationships pairwise distinct, and each step of it is still visited by
//! every optimizer pass, so the time to plan it grows with its steps and
//! its pairs (one 1,500-step `MATCH` plans in a fraction of a second, a
//! 16 KB statement of literals in microseconds). The statement's text size
//! says nothing about it, so the server decides from this cost, read from
//! the parse, where a statement is planned (off the request workers,
//! [`PlanCost::plans_off_worker`]) and how much memory its planning is
//! charged ([`PlanCost::planning_bytes`]).
//!
//! The pairs are counted as the planner keeps them distinct (each step
//! against the earlier steps of its clause with overlapping types; none in
//! the patterns a `CREATE` or `MERGE` writes, none in a `shortestPath`).

use std::collections::HashMap;

use namidb_query::parser::ast::{
    visit_expression_tree, Clause, Expression, ExpressionKind, MatchClause, PatternElement,
    PatternPart, Query, SetItem, SingleQuery,
};

/// A statement whose relationship pairs reach this is planned off the
/// request workers. About 128 steps in one clause; such a plan takes a few
/// milliseconds on one core, ten times that is already a stall of every
/// connection that worker serves.
const OFF_WORKER_PAIRS: u64 = 8_192;

/// A statement with this many relationship steps or clauses is planned off
/// the request workers whatever its pairs (lowering and every optimizer
/// pass recurse once per level).
const OFF_WORKER_STEPS: usize = 512;
const OFF_WORKER_CLAUSES: usize = 256;

/// A step is at least two characters of relationship and two of node
/// (`--()`), a clause at least a keyword and a space: a statement shorter
/// than this can reach none of the thresholds above, and is not walked.
const MIN_COSTLY_TEXT_BYTES: usize = 512;

/// What planning a statement will cost, from its parse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanCost {
    /// Relationship steps of its read patterns.
    pub steps: usize,
    /// Clauses, nested ones included.
    pub clauses: usize,
    /// Relationship pairs its planning keeps distinct (how long it plans,
    /// not how much memory: see [`PlanCost::planning_bytes`]).
    pub pairs: u64,
}

impl PlanCost {
    /// The cost of planning `query`, whose text is `text_len` bytes. A short
    /// statement (under [`MIN_COSTLY_TEXT_BYTES`]) is cheap without a look.
    pub fn of(query: &Query, text_len: usize) -> Self {
        if text_len < MIN_COSTLY_TEXT_BYTES {
            return Self::default();
        }
        let mut cost = Self::default();
        cost.query(query);
        cost
    }

    /// Whether to plan it off the request workers: planning it can take long
    /// enough to stall the health probes and every other connection served
    /// by the same worker.
    pub fn plans_off_worker(&self) -> bool {
        self.pairs >= OFF_WORKER_PAIRS
            || self.steps >= OFF_WORKER_STEPS
            || self.clauses >= OFF_WORKER_CLAUSES
    }

    /// The memory its planning takes at its peak, as the planner bounds it:
    /// [`namidb_query::PLAN_BYTES_PER_STEP`] per relationship step.
    pub fn planning_bytes(&self) -> usize {
        usize::try_from((self.steps as u64).saturating_mul(namidb_query::PLAN_BYTES_PER_STEP))
            .unwrap_or(usize::MAX)
    }

    fn query(&mut self, query: &Query) {
        self.single(&query.head);
        for part in &query.tail {
            self.single(&part.query);
        }
    }

    fn single(&mut self, query: &SingleQuery) {
        self.clauses_of(&query.clauses);
    }

    fn clauses_of(&mut self, clauses: &[Clause]) {
        for clause in clauses {
            self.clause(clause);
        }
    }

    fn clause(&mut self, clause: &Clause) {
        self.clauses = self.clauses.saturating_add(1);
        match clause {
            Clause::Match(m) => self.match_clause(m),
            Clause::Return(r) => {
                for item in &r.items {
                    self.expression(&item.expression);
                }
                for item in &r.order_by {
                    self.expression(&item.expression);
                }
            }
            Clause::With(w) => {
                for item in &w.items {
                    self.expression(&item.expression);
                }
                for item in &w.order_by {
                    self.expression(&item.expression);
                }
                if let Some(e) = &w.where_ {
                    self.expression(e);
                }
            }
            Clause::Where(w) => self.expression(&w.predicate),
            Clause::Unwind(u) => self.expression(&u.list),
            // Written patterns keep no relationships distinct.
            Clause::Create(_) => {}
            Clause::Merge(m) => {
                for action in &m.actions {
                    self.set_items(&action.sets);
                }
            }
            Clause::Set(s) => self.set_items(&s.items),
            Clause::Delete(d) => {
                for e in &d.targets {
                    self.expression(e);
                }
            }
            Clause::Foreach(f) => {
                self.expression(&f.list);
                self.clauses_of(&f.body);
            }
            Clause::CallSubquery(c) => self.query(&c.query),
            Clause::Call(c) => {
                for e in &c.args {
                    self.expression(e);
                }
                if let Some(e) = &c.where_ {
                    self.expression(e);
                }
            }
            _ => {}
        }
    }

    fn set_items(&mut self, items: &[SetItem]) {
        for item in items {
            match item {
                SetItem::Property { value, .. }
                | SetItem::Replace { value, .. }
                | SetItem::Merge { value, .. } => self.expression(value),
                SetItem::Labels { .. } => {}
            }
        }
    }

    fn match_clause(&mut self, m: &MatchClause) {
        let mut scope = Scope::default();
        for part in &m.patterns {
            self.part(part, &mut scope);
        }
        if let Some(e) = &m.where_ {
            self.expression(e);
        }
    }

    fn part<'a>(&mut self, part: &'a PatternPart, scope: &mut Scope<'a>) {
        if part.shortest_path.is_some() {
            // Planned as one search, its hops are not paired.
            self.steps = self.steps.saturating_add(part.element.chain.len());
            self.element_properties(&part.element);
            return;
        }
        self.element(&part.element, scope);
    }

    fn element<'a>(&mut self, element: &'a PatternElement, scope: &mut Scope<'a>) {
        for (rel, _) in &element.chain {
            self.steps = self.steps.saturating_add(1);
            let types: Vec<&str> = rel.types.iter().map(|t| t.name.as_str()).collect();
            self.pairs = self.pairs.saturating_add(scope.add(&types));
        }
        self.element_properties(element);
    }

    /// Expressions in a pattern's inline property maps.
    fn element_properties(&mut self, element: &PatternElement) {
        use namidb_query::parser::ast::PatternProperties;
        let mut map = |props: &Option<PatternProperties>| {
            if let Some(PatternProperties::Literal(m)) = props {
                for (_, v) in &m.entries {
                    self.expression(v);
                }
            }
        };
        map(&element.head.properties);
        for (rel, node) in &element.chain {
            map(&rel.properties);
            map(&node.properties);
        }
    }

    fn expression(&mut self, expr: &Expression) {
        visit_expression_tree(expr, &mut |e| match &e.kind {
            ExpressionKind::Exists(element) => {
                let mut scope = Scope::default();
                self.element(element, &mut scope);
            }
            ExpressionKind::ExistsSubquery(m) => {
                self.clauses = self.clauses.saturating_add(1);
                self.match_clause(m);
            }
            ExpressionKind::Subquery(s) => self.query(&s.query),
            ExpressionKind::PatternComprehension(pc) => {
                let mut scope = Scope::default();
                self.element(&pc.pattern, &mut scope);
                if let Some(p) = &pc.predicate {
                    self.expression(p);
                }
                self.expression(&pc.projection);
            }
            _ => {}
        });
    }
}

/// The relationships of one clause so far, by type, to count how many
/// earlier ones each new one is paired with.
#[derive(Default)]
struct Scope<'a> {
    /// Relationships without a type (they pair with every other one).
    untyped: u64,
    /// All relationships so far.
    total: u64,
    /// Relationships by each type they name (one with several types counts
    /// under each).
    by_type: HashMap<&'a str, u64>,
    /// The type lists of relationships naming several types, to count
    /// overlaps exactly.
    multi: Vec<Vec<&'a str>>,
}

impl<'a> Scope<'a> {
    /// Add one relationship of `types` (empty: any type); answers how many
    /// earlier relationships of the clause it is paired with.
    fn add(&mut self, types: &[&'a str]) -> u64 {
        let pairs = if types.is_empty() {
            self.total
        } else if types.len() == 1 {
            // Earlier untyped ones, earlier ones of this type (a multi-type
            // one naming it is counted once, under it).
            self.untyped + self.by_type.get(types[0]).copied().unwrap_or(0)
        } else {
            // Rare: count earlier typed relationships overlapping any of
            // these types exactly, once each.
            let single: u64 = types
                .iter()
                .map(|t| self.by_type.get(t).copied().unwrap_or(0))
                .sum::<u64>();
            let multi_overlaps = self
                .multi
                .iter()
                .filter(|other| other.iter().any(|t| types.contains(t)))
                .map(|other| other.iter().filter(|t| types.contains(t)).count() as u64 - 1)
                .sum::<u64>();
            self.untyped + single.saturating_sub(multi_overlaps)
        };
        self.total += 1;
        if types.is_empty() {
            self.untyped += 1;
        } else {
            for t in types {
                *self.by_type.entry(t).or_insert(0) += 1;
            }
            if types.len() > 1 {
                self.multi.push(types.to_vec());
            }
        }
        pairs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cost(text: &str) -> PlanCost {
        let parsed = namidb_query::parse(text).unwrap();
        let mut cost = PlanCost::default();
        cost.query(&parsed);
        cost
    }

    fn chain(n: usize) -> String {
        format!("MATCH (a:Deep){} RETURN count(*) AS c", "-->()".repeat(n))
    }

    #[test]
    fn a_long_match_costs_its_pairs_whatever_its_text_size() {
        let c = cost(&chain(1_500));
        assert_eq!(c.steps, 1_500);
        assert_eq!(c.pairs, 1_500 * 1_499 / 2);
        assert!(c.plans_off_worker());
        // Planning memory is linear in the steps, as the planner charges
        // it: 1,500 steps are 24 MiB, not the 270 MB of one name per pair.
        assert_eq!(
            c.planning_bytes() as u64,
            c.steps as u64 * namidb_query::PLAN_BYTES_PER_STEP
        );
        assert_eq!(c.planning_bytes(), 1_500 * 16 * 1024);
        // Far below the 8 KiB that decided it before.
        let text = chain(200);
        assert!(text.len() < 8 * 1024);
        let parsed = namidb_query::parse(&text).unwrap();
        assert!(PlanCost::of(&parsed, text.len()).plans_off_worker());
    }

    #[test]
    fn a_large_statement_of_literals_is_cheap() {
        let mut text = String::from("RETURN [");
        while text.len() < 16 * 1024 {
            text.push_str("12345, ");
        }
        text.push_str("0] AS ids");
        let parsed = namidb_query::parse(&text).unwrap();
        let c = PlanCost::of(&parsed, text.len());
        assert_eq!(c.pairs, 0);
        assert!(!c.plans_off_worker());
        // A short read is not even walked.
        let short = "MATCH (p:Person {id: $id})-[:KNOWS]->(f) RETURN f.name AS name";
        let parsed = namidb_query::parse(short).unwrap();
        assert_eq!(PlanCost::of(&parsed, short.len()), PlanCost::default());
    }

    #[test]
    fn pairs_follow_the_planner_clause_by_clause_and_type_by_type() {
        // Two clauses: no pairs across them.
        let two = format!(
            "MATCH (a){} MATCH (b){} RETURN count(*) AS c",
            "-->()".repeat(10),
            "-->()".repeat(10)
        );
        assert_eq!(cost(&two).pairs, 2 * 45);
        // Disjoint types do not pair; untyped pairs with everything.
        assert_eq!(
            cost("MATCH (a)-[:A]->()-[:B]->()-[:A]->()-->() RETURN 1 AS x").pairs,
            // A-B 0, A-A 1, the untyped one with the three before it 3.
            4
        );
        // A relationship naming several types pairs with each earlier one
        // it can overlap, once.
        assert_eq!(
            cost("MATCH (a)-[:A]->()-[:B]->()-[:A|B]->()-[:C|A]->() RETURN 1 AS x").pairs,
            // A and B: no pair.
            // A|B pairs with A and B; C|A with A and A|B.
            4
        );
        // Written patterns pair nothing; pattern predicates and
        // comprehensions are their own scopes.
        assert_eq!(
            cost(&format!("CREATE (a){}", "-[:R]->()".repeat(50))).pairs,
            0
        );
        let exists = format!(
            "MATCH (a) WHERE exists((a){}) RETURN [(a){} | 1] AS l",
            "-->()".repeat(20),
            "-->()".repeat(30)
        );
        assert_eq!(cost(&exists).pairs, 190 + 435);
        // Nested subqueries count too.
        let nested = format!(
            "MATCH (a) CALL {{ MATCH (b){} RETURN count(*) AS n }} RETURN n",
            "-->()".repeat(40)
        );
        assert_eq!(cost(&nested).pairs, 780);
    }

    #[test]
    fn many_clauses_plan_off_worker() {
        let text = format!("WITH 1 AS x {}RETURN x", "WITH x AS x ".repeat(300));
        let parsed = namidb_query::parse(&text).unwrap();
        let c = PlanCost::of(&parsed, text.len());
        assert!(c.clauses > 300);
        assert!(c.plans_off_worker());
    }
}
