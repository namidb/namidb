//! Planning memory counts against the query memory budget: a pattern keeps
//! its relationships pairwise distinct, so its plan grows with the square of
//! its relationships (a 2,048-step MATCH planned in about 600 MiB and could
//! get a 1 GiB engine OOM-killed). With a budget set, lowering refuses a
//! statement whose uniqueness pairs would need more than the budget, before
//! the plan is built; below it, and with no budget, the plan is unchanged.
//!
//! One test: the budget is process-wide.

use namidb_query::{lower, parse, set_plan_memory_limit, LowerErrorKind};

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

#[test]
fn a_plan_past_the_query_memory_budget_is_refused_while_lowering() {
    let budget = 512 * 1024 * 1024; // a 1 GiB engine's per-query budget
    set_plan_memory_limit(budget);
    for query in [match_hops(2048), exists_parts(2048)] {
        let parsed = parse(&query).expect("parses");
        let Err(err) = lower(&parsed) else {
            panic!("not refused: {}", &query[..60]);
        };
        assert_eq!(err.kind, LowerErrorKind::PlanMemoryLimit, "{err}");
        assert!(
            err.message.contains("NAMIDB_QUERY_MEMORY_MAX_BYTES"),
            "{err}"
        );
    }
    // 3.7.0's largest answered chain (1,376 steps), separate MATCH clauses
    // (never constrained against each other), and typed hops whose types
    // cannot coincide all plan as before; the count starts again per
    // statement.
    let mut typed = String::from("MATCH (a0)");
    for i in 1..=2048 {
        typed.push_str(&format!("-[:T{i}]->(a{i})"));
    }
    typed.push_str(" RETURN count(*) AS c");
    let clauses: String = (1..=1000)
        .map(|i| format!("MATCH (a{})-->(a{i}) ", i - 1))
        .collect::<String>()
        + "RETURN count(*) AS c";
    for query in [match_hops(1376), match_hops(1376), typed, clauses] {
        let parsed = parse(&query).expect("parses");
        if let Err(e) = lower(&parsed) {
            panic!("{e}");
        }
    }
    // A small budget (no memory ceiling on a 1 GiB host: 256 MiB) still
    // plans every chain 3.7.0 could (the floor), and refuses 2,048 steps.
    set_plan_memory_limit(256 * 1024 * 1024);
    assert!(lower(&parse(&match_hops(1376)).unwrap()).is_ok());
    assert!(lower(&parse(&match_hops(2048)).unwrap()).is_err());
    set_plan_memory_limit(1);
    assert!(lower(&parse(&match_hops(1376)).unwrap()).is_ok());
    // No budget: as before.
    set_plan_memory_limit(0);
    assert!(lower(&parse(&match_hops(2048)).unwrap()).is_ok());
}
