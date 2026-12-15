//! A CREATE with many anonymous parts lowers in time linear in the parts:
//! each anonymous node used to search for its internal name from the first
//! one again (quadratic: 65,536 parts took minutes, past the write timeout).
//! The names themselves are unchanged.

use namidb_query::{explain, lower, parse};

#[test]
fn many_anonymous_create_parts_lower_quickly_with_the_same_names() {
    let parts = 16_384;
    let query = "CREATE ".to_string()
        + &(0..parts)
            .map(|i| format!("(:P {{i: {i}}})"))
            .collect::<Vec<_>>()
            .join(", ")
        + " RETURN 1 AS x";
    let parsed = parse(&query).expect("parses");
    let started = std::time::Instant::now();
    let plan = lower(&parsed).expect("lowers");
    let took = started.elapsed();
    assert!(
        took < std::time::Duration::from_secs(10),
        "{parts} parts lowered in {took:?}"
    );
    let text = explain(&plan);
    assert!(text.contains("__anon0") && text.contains(&format!("__anon{}", parts - 1)));
    assert!(!text.contains(&format!("__anon{parts}")));

    // A name freed by an earlier clause is used again, as before.
    let small = lower(&parse("CREATE (:A), (:A) WITH 1 AS one CREATE (:A) RETURN one").unwrap())
        .expect("lowers");
    let text = explain(&small);
    assert!(
        text.contains("__anon0") && text.contains("__anon1"),
        "{text}"
    );
    assert!(!text.contains("__anon2"), "{text}");
}
