//! Comparison chains and operator precedence, as openCypher defines them and
//! a reference engine answers: `a < b <= c` is `a < b AND b <= c` for every
//! operator mix, with nulls, wherever an expression may appear, each operand
//! evaluated once; `IN`, `IS NULL`, `STARTS WITH` and `=~` bind tighter than
//! the comparisons, unary minus tighter than `^`, and `^` is left
//! associative.

mod cypher_support;

#[allow(unused_imports)]
use cypher_support::*;

/// Every pair of comparison operators over a few operand triples, against
/// the conjunction written out.
#[tokio::test]
async fn comparison_chains_mean_the_conjunction() {
    let writer = empty("chain-matrix").await;
    let ops = ["<", "<=", ">", ">=", "=", "<>"];
    let triples = [
        ("1", "2", "3"),
        ("3", "2", "1"),
        ("2", "2", "2"),
        ("1", "3", "2"),
        ("1", "null", "3"),
        ("null", "2", "3"),
        ("1", "2", "null"),
        ("1", "2.0", "3"),
        ("'a'", "'b'", "'c'"),
        ("1", "'b'", "3"),
    ];
    let mut wrong = Vec::new();
    for (a, m, c) in triples {
        for o1 in ops {
            for o2 in ops {
                let chained = value(&writer, &format!("RETURN {a} {o1} {m} {o2} {c} AS v")).await;
                let spelled = value(
                    &writer,
                    &format!("RETURN ({a} {o1} {m}) AND ({m} {o2} {c}) AS v"),
                )
                .await;
                if chained != spelled {
                    wrong.push(format!("{a} {o1} {m} {o2} {c}: {chained:?} vs {spelled:?}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "chains disagree:\n{}", wrong.join("\n"));
}

#[tokio::test]
async fn comparison_chains_in_every_position() {
    let writer = empty("chain-positions").await;
    check_all(
        &writer,
        &[
            ("1 <= 2 < 3", b(true)),
            ("1 < 2 > 3", b(false)),
            ("1 < 2 < 3 < 4", b(true)),
            ("1 < 2 > 3 < 4", b(false)),
            ("1 = 1 = 1", b(true)),
            ("1 <> 2 <> 1", b(true)),
            ("1 < null < 3", NULL),
            ("3 < null < 1", NULL),
            ("3 < 2 < null", b(false)),
            ("null < 2 < 1", b(false)),
            ("NOT 1 < 2 < 3", b(false)),
            ("NOT 3 < 2 < 1", b(true)),
            ("1 + 1 < 3 < 2 + 2", b(true)),
            ("1 < 2 < 3 = true", b(false)),
            ("(1 < 2) < 3", NULL),
            ("true = (1 < 2) = true", b(true)),
            ("CASE WHEN 1 <= 5 < 10 THEN 'in' ELSE 'out' END", s("in")),
            ("CASE true WHEN 1 < 2 < 3 THEN 'y' ELSE 'n' END", s("y")),
            ("[x IN [1, 2, 3] WHERE 1 < x <= 3]", list(vec![i(2), i(3)])),
            (
                "[x IN [1, 2, 3] | 0 < x < 3]",
                list(vec![b(true), b(true), b(false)]),
            ),
            ("all(x IN [2, 3] WHERE 1 < x < 4)", b(true)),
            ("size([x IN range(1, 10) WHERE 2 <= x < 5])", i(3)),
            ("'a' < 'b' < 'c' < 'd'", b(true)),
        ],
    )
    .await;
    let out = rows(
        &writer,
        "UNWIND [1, 2, null, 3] AS x WITH x WHERE 1 <= x < 3 RETURN collect(x) AS v",
    )
    .await;
    assert_eq!(out[0].bindings["v"], list(vec![i(1), i(2)]));
}

/// A middle operand that differs between evaluations is evaluated once:
/// `0.5 <= rand() < 0.5` can never hold, while two separate `rand()` calls
/// would make it hold about a quarter of the time.
#[tokio::test]
async fn a_chain_evaluates_its_middle_operand_once() {
    let writer = empty("chain-once").await;
    let v = value(
        &writer,
        "UNWIND range(1, 400) AS i WITH i WHERE 0.5 <= rand() < 0.5 RETURN count(*) AS v",
    )
    .await;
    assert_eq!(v, i(0));
    let v = value(
        &writer,
        "UNWIND range(1, 50) AS i WITH i WHERE 0 <= rand() < 1 RETURN count(*) AS v",
    )
    .await;
    assert_eq!(v, i(50));
}

#[tokio::test]
async fn operator_precedence_follows_opencypher() {
    let writer = empty("precedence").await;
    check_all(
        &writer,
        &[
            ("1 = 1 IN [true]", b(false)),
            ("1 = null IS NULL", b(false)),
            ("null = null IS NULL", NULL),
            ("true = 'abc' STARTS WITH 'a'", b(true)),
            ("'abc' = 'abc' STARTS WITH 'a'", b(false)),
            ("true = 'abc' =~ 'a.*'", b(true)),
            ("1 < 2 IN [true]", NULL),
            ("-2^2", f(4.0)),
            ("- 2 ^ 2", f(4.0)),
            ("-(2^2)", f(-4.0)),
            ("2^3^2", f(64.0)),
            ("-2^-2", f(0.25)),
            ("2 * 3 ^ 2", f(18.0)),
            ("+1", i(1)),
            ("- -1", i(1)),
            ("-9223372036854775808", i(i64::MIN)),
            ("NOT 1 IN [2]", b(true)),
            ("10 - 2 - 3", i(5)),
        ],
    )
    .await;
}
