//! Value semantics a differential pass against a reference openCypher engine
//! found wrong: truncated `%`, integer overflow and division by zero as
//! errors (no wrap, no crash), null-aware list and map equality, `null IN
//! []`, exact integer/float comparison, NaN, list ordering, `single()` with
//! nulls, `round()` of a half, `toString()` of a float, and the global sort
//! order across types.

mod cypher_support;

#[allow(unused_imports)]
use cypher_support::*;

#[tokio::test]
async fn value_semantics_match_the_reference() {
    let writer = empty("values").await;
    check_all(
        &writer,
        &[
            ("-7 % 3", i(-1)),
            ("7 % -3", i(1)),
            ("-3 % 2", i(-1)),
            ("-7.5 % 2", f(-1.5)),
            ("-9223372036854775808 % -1", i(0)),
            ("null IN []", b(false)),
            ("null IN [1]", NULL),
            ("[1, null] IN [[1, null]]", NULL),
            ("[1, null] = [1, null]", NULL),
            ("[1, 2] = [1, null]", NULL),
            ("[1, 2] = [2, null]", b(false)),
            ("{a: null} = {a: null}", NULL),
            ("[1, 2] = [1.0, 2.0]", b(true)),
            ("9007199254740993 = 9007199254740992.0", b(false)),
            ("9007199254740992 = 9007199254740992.0", b(true)),
            ("1 < 1.5", b(true)),
            ("[1, 2] < [1, 3]", b(true)),
            ("[1, 2] < [1, 2, 3]", b(true)),
            ("[] < [1]", b(true)),
            ("0.0 / 0.0 < 1", b(false)),
            ("0.0 / 0.0 >= 1", b(false)),
            ("0.0 / 0.0 = 0.0 / 0.0", b(false)),
            ("single(x IN [1, null] WHERE x > 0)", NULL),
            ("single(x IN [1, 2] WHERE x > 1)", b(true)),
            ("[1, 2, 3][null..]", NULL),
            ("[1, 2, 3][..null]", NULL),
            ("round(-2.5)", f(-2.0)),
            ("round(2.5)", f(3.0)),
            ("round(-0.5)", f(-0.0)),
            ("round(-1.4)", f(-1.0)),
            ("toInteger('4.7')", i(4)),
            ("toInteger('-4.7')", i(-4)),
            ("toString(1.0)", s("1.0")),
            ("toString(1.5)", s("1.5")),
            ("toString(100000000000000000000.0)", s("1.0E20")),
            ("toString(0.0000001)", s("1.0E-7")),
            ("toString(-0.0)", s("-0.0")),
            ("'a' + 1.0", s("a1.0")),
            ("lower('AB')", s("ab")),
            ("upper('ab')", s("AB")),
            ("isEmpty([])", b(true)),
            ("isEmpty('x')", b(false)),
            (
                "toIntegerList(['1', 'x', null])",
                list(vec![i(1), NULL, NULL]),
            ),
            ("char_length('héllo')", i(5)),
            ("btrim('xxaxx', 'x')", s("a")),
        ],
    )
    .await;
}

/// Overflow and division by zero answer an error, never a wrapped value or
/// a crash (`1 % 0` aborted the server process).
#[tokio::test]
async fn arithmetic_errors_are_errors() {
    let writer = empty("arith-errors").await;
    for expr in [
        "1 % 0",
        "1 / 0",
        "9223372036854775807 + 1",
        "-9223372036854775808 - 1",
        "9223372036854775807 * 2",
        "-9223372036854775808 / -1",
        "-(-9223372036854775807 - 1)",
        "abs(-9223372036854775808)",
    ] {
        let got = try_rows(&writer, &format!("RETURN {expr} AS v")).await;
        assert!(got.is_err(), "`{expr}` should fail, got {got:?}");
    }
    // A float operand divides as floats.
    let v = value(&writer, "RETURN 1.0 / 0 AS v").await;
    assert_eq!(v, f(f64::INFINITY));
}

#[tokio::test]
async fn order_by_uses_the_global_order() {
    let writer = empty("orderability").await;
    let out = rows(
        &writer,
        "UNWIND [3, null, 1, 'a', 2.5, true, [1], [0, 9], []] AS x RETURN x ORDER BY x",
    )
    .await;
    let got: Vec<RuntimeValue> = out.iter().map(|r| r.bindings["x"].clone()).collect();
    assert_eq!(
        got,
        vec![
            list(vec![]),
            list(vec![i(0), i(9)]),
            list(vec![i(1)]),
            s("a"),
            b(true),
            i(1),
            f(2.5),
            i(3),
            NULL,
        ]
    );
    let v = value(
        &writer,
        "UNWIND [[1], [5, 3, 0], [5], []] AS l RETURN max(l) AS v",
    )
    .await;
    assert_eq!(v, list(vec![i(5), i(3), i(0)]));
}
