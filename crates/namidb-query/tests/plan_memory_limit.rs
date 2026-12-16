//! Planning memory counts against the query memory budget. Relationship
//! uniqueness used to hold one check per pair of relationships, so a plan
//! grew with the square of its steps (a 2,048-step MATCH planned in about
//! 600 MiB and could get a 1 GiB engine OOM-killed), and 3.8.0's first
//! bound refused one MATCH of more than about 1,830 steps on a 1 GiB
//! engine. Uniqueness is now linear in the steps (one shared chain per
//! clause), and so is the bound: a statement is refused while it is lowered
//! only when its steps times `PLAN_BYTES_PER_STEP` pass the budget (never
//! below `PLAN_MEMORY_FLOOR_BYTES`). Every statement the parser accepts
//! (at most `MAX_PATTERN_STEPS` steps) is below that, on any budget.
//!
//! One test: the budget is process-wide.

use namidb_query::parser::{Clause, Query};
use namidb_query::{
    lower, parse, set_plan_memory_limit, LowerErrorKind, MAX_PATTERN_STEPS, PLAN_BYTES_PER_STEP,
    PLAN_MEMORY_FLOOR_BYTES,
};

fn match_hops(steps: usize) -> String {
    let mut q = String::from("MATCH (a0:Deep)");
    for i in 1..=steps {
        q.push_str(&format!("-->(a{i})"));
    }
    q.push_str(" RETURN count(*) AS c");
    q
}

fn exists_parts(parts: usize) -> String {
    let items: Vec<String> = (0..parts).map(|i| format!("(a)-->(b{i})")).collect();
    format!(
        "MATCH (a:Deep) WHERE EXISTS {{ {} }} RETURN count(a) AS c",
        items.join(", ")
    )
}

/// A MATCH of `steps` anonymous steps, built past the parser's step cap by
/// repeating the parsed steps (only lowering can be asked to plan it).
fn beyond_the_parser(steps: usize) -> Query {
    let mut query = parse("MATCH (a:Deep)-->() RETURN count(*) AS c").unwrap();
    let Clause::Match(m) = &mut query.head.clauses[0] else {
        panic!("first clause is the MATCH");
    };
    let step = m.patterns[0].element.chain[0].clone();
    m.patterns[0].element.chain = vec![step; steps];
    query
}

/// Lowering runs on a thread with a large stack: the plan of a long
/// pattern is as deep as the pattern is long, and the patterns built past
/// the parser here are ten times deeper than any statement it accepts.
fn on_statement_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(1024 * 1024 * 1024)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap()
}

#[test]
fn the_planning_bound_is_linear_in_the_steps() {
    // A 1 GiB engine's per-query budget (512 MiB): every statement the
    // parser accepts plans, including the 2,048-step MATCH and 2,048-part
    // EXISTS the pairwise form refused, typed hops and many clauses.
    let budget = 512 * 1024 * 1024;
    set_plan_memory_limit(budget);
    let mut typed = String::from("MATCH (a0)");
    for i in 1..=2048 {
        typed.push_str(&format!("-[:T{i}]->(a{i})"));
    }
    typed.push_str(" RETURN count(*) AS c");
    let clauses: String = (1..=1000)
        .map(|i| format!("MATCH (a{})-->(a{i}) ", i - 1))
        .collect::<String>()
        + "RETURN count(*) AS c";
    for query in [
        match_hops(MAX_PATTERN_STEPS),
        match_hops(1833),
        exists_parts(MAX_PATTERN_STEPS),
        typed,
        clauses,
    ] {
        let parsed = parse(&query).expect("parses");
        if let Err(e) = on_statement_stack(move || lower(&parsed)) {
            panic!("{e}");
        }
    }
    // The bound in steps: budget / bytes per step, never below the floor.
    let limit = |budget: u64| budget.max(PLAN_MEMORY_FLOOR_BYTES) / PLAN_BYTES_PER_STEP;
    let floor_steps = (PLAN_MEMORY_FLOOR_BYTES / PLAN_BYTES_PER_STEP) as usize;
    assert!(floor_steps >= 4 * MAX_PATTERN_STEPS, "{floor_steps}");
    // Past it, lowering refuses with PlanMemoryLimit (a statement the
    // parser could not produce; the bound guards the planner itself). The
    // 512 MiB engine's budget (256 MiB) is raised to the floor.
    for engine_budget in [256u64 << 20, 512 << 20] {
        set_plan_memory_limit(engine_budget as usize);
        let steps = limit(engine_budget) as usize;
        let at = beyond_the_parser(steps);
        let past = beyond_the_parser(steps + 1);
        let (ok, refused) = on_statement_stack(move || (lower(&at).map(|_| ()), lower(&past)));
        if let Err(e) = ok {
            panic!("{steps} steps: {e}");
        }
        let err = refused.expect_err("one step past the bound is refused");
        assert_eq!(err.kind, LowerErrorKind::PlanMemoryLimit, "{err}");
        assert!(
            err.message.contains("NAMIDB_QUERY_MEMORY_MAX_BYTES"),
            "{err}"
        );
    }
    // Any budget below the floor plans every parseable statement.
    set_plan_memory_limit(1);
    let parsed = parse(&match_hops(MAX_PATTERN_STEPS)).unwrap();
    assert!(on_statement_stack(move || lower(&parsed).is_ok()));
    // No budget: no bound.
    set_plan_memory_limit(0);
    let past = beyond_the_parser(limit(0) as usize + 1);
    assert!(on_statement_stack(move || lower(&past).is_ok()));
}
