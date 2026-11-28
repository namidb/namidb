//! The standard Cypher numeric functions the base evaluator lacks: `exp`,
//! `log`, `log10`, `log2`, `cbrt`, `e`, `pi`, the trigonometric set
//! (`sin` … `atan2`, `cot`, `haversin`, `degrees`, `radians`), `isNaN`,
//! `rand`, and `round(x, precision[, mode])`. Neo4j 5 semantics: every
//! result is a FLOAT (`isNaN` a BOOLEAN), NULL propagates, an out-of-domain
//! input yields NaN / ±Infinity rather than an error.

use super::expr::EvalError;
use super::temporal::value_functions_enabled;
use super::value::RuntimeValue;
use crate::parser::SourceSpan;

fn number(v: &RuntimeValue, name: &str, span: SourceSpan) -> Result<Option<f64>, EvalError> {
    match v {
        RuntimeValue::Null => Ok(None),
        RuntimeValue::Integer(n) => Ok(Some(*n as f64)),
        RuntimeValue::Float(f) => Ok(Some(*f)),
        other => Err(EvalError::new(
            format!("{name}() expects a number, got {}", other.type_name()),
            span,
        )),
    }
}

fn unary(
    name: &str,
    args: &[RuntimeValue],
    span: SourceSpan,
    f: impl Fn(f64) -> f64,
) -> Result<RuntimeValue, EvalError> {
    match args {
        [v] => Ok(number(v, name, span)?.map_or(RuntimeValue::Null, |x| RuntimeValue::Float(f(x)))),
        _ => Err(EvalError::new(format!("{name}() takes one argument"), span)),
    }
}

/// A random float in `[0, 1)`. `RandomState` is seeded from the OS once per
/// thread and its keys advance per instance, so each call differs.
fn random_unit() -> f64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(0x9e37_79b9_7f4a_7c15);
    (h.finish() >> 11) as f64 / (1u64 << 53) as f64
}

#[derive(Clone, Copy)]
enum RoundMode {
    Up,
    Down,
    Ceiling,
    Floor,
    HalfUp,
    HalfDown,
    HalfEven,
}

fn round_mode(text: &str) -> Option<RoundMode> {
    Some(match text.to_ascii_uppercase().as_str() {
        "UP" => RoundMode::Up,
        "DOWN" => RoundMode::Down,
        "CEILING" => RoundMode::Ceiling,
        "FLOOR" => RoundMode::Floor,
        "HALF_UP" => RoundMode::HalfUp,
        "HALF_DOWN" => RoundMode::HalfDown,
        "HALF_EVEN" => RoundMode::HalfEven,
        _ => return None,
    })
}

/// Decimal rounding of `x`'s shortest round-trip representation (what Java's
/// `BigDecimal.valueOf(double)` sees), so `round(1.005, 2)` is `1.01`.
fn round_decimal(x: f64, precision: i64, mode: RoundMode) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let precision = precision.clamp(-400, 400);
    let negative = x < 0.0;
    let sci = format!("{:e}", x.abs());
    let (mantissa, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let exp: i64 = exp.parse().unwrap_or(0);
    let digits: Vec<u8> = mantissa
        .bytes()
        .filter(u8::is_ascii_digit)
        .map(|b| b - b'0')
        .collect();
    // value = 0.d1 d2 d3 … × 10^(exp + 1); keep the leading `keep` digits.
    let keep = exp + 1 + precision;
    let (kept, dropped): (Vec<u8>, Vec<u8>) = if keep <= 0 {
        let mut dropped = vec![0u8; (-keep) as usize];
        dropped.extend_from_slice(&digits);
        (Vec::new(), dropped)
    } else if keep as usize >= digits.len() {
        (digits.clone(), Vec::new())
    } else {
        (
            digits[..keep as usize].to_vec(),
            digits[keep as usize..].to_vec(),
        )
    };
    let first = dropped.first().copied().unwrap_or(0);
    let rest_nonzero = dropped.iter().skip(1).any(|d| *d != 0);
    let any_nonzero = first != 0 || rest_nonzero;
    let last_odd = kept.last().is_some_and(|d| d % 2 == 1);
    let bump = match mode {
        RoundMode::Up => any_nonzero,
        RoundMode::Down => false,
        RoundMode::Ceiling => !negative && any_nonzero,
        RoundMode::Floor => negative && any_nonzero,
        RoundMode::HalfUp => first >= 5,
        RoundMode::HalfDown => first > 5 || (first == 5 && rest_nonzero),
        RoundMode::HalfEven => first > 5 || (first == 5 && (rest_nonzero || last_odd)),
    };
    let mut int_digits = if kept.is_empty() { vec![0u8] } else { kept };
    if bump {
        let mut i = int_digits.len();
        loop {
            if i == 0 {
                int_digits.insert(0, 1);
                break;
            }
            i -= 1;
            if int_digits[i] == 9 {
                int_digits[i] = 0;
            } else {
                int_digits[i] += 1;
                break;
            }
        }
    }
    // The kept integer counts units of 10^-precision, unless every digit was
    // kept (the value is already exact at a coarser scale).
    let scale = if keep > 0 && keep as usize >= digits.len() {
        exp + 1 - digits.len() as i64
    } else {
        -precision
    };
    let text: String = int_digits.iter().map(|d| (b'0' + d) as char).collect();
    let magnitude: f64 = format!("{text}e{scale}").parse().unwrap_or(0.0);
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

/// Numeric functions added in 3.6. `None` means "not a function of this
/// module" so the caller keeps its unknown-function error.
pub fn call_function(
    name: &str,
    args: &[RuntimeValue],
    span: SourceSpan,
) -> Option<Result<RuntimeValue, EvalError>> {
    if !value_functions_enabled() {
        return None;
    }
    let result = match name {
        "exp" => unary(name, args, span, f64::exp),
        "log" => unary(name, args, span, f64::ln),
        "log10" => unary(name, args, span, f64::log10),
        "log2" => unary(name, args, span, f64::log2),
        "cbrt" => unary(name, args, span, f64::cbrt),
        "sin" => unary(name, args, span, f64::sin),
        "cos" => unary(name, args, span, f64::cos),
        "tan" => unary(name, args, span, f64::tan),
        "asin" => unary(name, args, span, f64::asin),
        "acos" => unary(name, args, span, f64::acos),
        "atan" => unary(name, args, span, f64::atan),
        "cot" => unary(name, args, span, |x| 1.0 / x.tan()),
        "haversin" => unary(name, args, span, |x| (1.0 - x.cos()) / 2.0),
        "degrees" => unary(name, args, span, f64::to_degrees),
        "radians" => unary(name, args, span, f64::to_radians),
        "atan2" => match args {
            [y, x] => match (number(y, name, span), number(x, name, span)) {
                (Ok(Some(y)), Ok(Some(x))) => Ok(RuntimeValue::Float(y.atan2(x))),
                (Err(e), _) | (_, Err(e)) => Err(e),
                _ => Ok(RuntimeValue::Null),
            },
            _ => Err(EvalError::new("atan2() takes two arguments", span)),
        },
        "e" | "pi" | "rand" => {
            if !args.is_empty() {
                Err(EvalError::new(format!("{name}() takes no arguments"), span))
            } else {
                Ok(RuntimeValue::Float(match name {
                    "e" => std::f64::consts::E,
                    "pi" => std::f64::consts::PI,
                    _ => random_unit(),
                }))
            }
        }
        "isnan" => match args {
            [RuntimeValue::Null] => Ok(RuntimeValue::Null),
            [RuntimeValue::Float(f)] => Ok(RuntimeValue::Bool(f.is_nan())),
            [RuntimeValue::Integer(_)] => Ok(RuntimeValue::Bool(false)),
            [other] => Err(EvalError::new(
                format!("isNaN() expects a number, got {}", other.type_name()),
                span,
            )),
            _ => Err(EvalError::new("isNaN() takes one argument", span)),
        },
        // One-argument `round` stays in the base evaluator.
        "round" => match args {
            [value, precision] | [value, precision, _] => (|| {
                let mode = match args.get(2) {
                    None => RoundMode::HalfUp,
                    Some(RuntimeValue::Null) => return Ok(RuntimeValue::Null),
                    Some(RuntimeValue::String(m)) => round_mode(m).ok_or_else(|| {
                        EvalError::new(format!("round(): unknown rounding mode `{m}`"), span)
                    })?,
                    Some(other) => {
                        return Err(EvalError::new(
                            format!("round(): mode must be a string, got {}", other.type_name()),
                            span,
                        ))
                    }
                };
                let precision = match precision {
                    RuntimeValue::Null => return Ok(RuntimeValue::Null),
                    RuntimeValue::Integer(p) => *p,
                    other => {
                        return Err(EvalError::new(
                            format!(
                                "round(): precision must be an integer, got {}",
                                other.type_name()
                            ),
                            span,
                        ))
                    }
                };
                Ok(number(value, name, span)?.map_or(RuntimeValue::Null, |x| {
                    RuntimeValue::Float(round_decimal(x, precision, mode))
                }))
            })(),
            _ => return None,
        },
        _ => return None,
    };
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_rounding_modes() {
        assert_eq!(round_decimal(1.005, 2, RoundMode::HalfUp), 1.01);
        assert_eq!(round_decimal(1.23456, 3, RoundMode::HalfUp), 1.235);
        assert_eq!(round_decimal(-1.5, 0, RoundMode::HalfUp), -2.0);
        assert_eq!(round_decimal(2.5, 0, RoundMode::HalfEven), 2.0);
        assert_eq!(round_decimal(3.5, 0, RoundMode::HalfEven), 4.0);
        assert_eq!(round_decimal(2.5, 0, RoundMode::HalfDown), 2.0);
        assert_eq!(round_decimal(1.21, 1, RoundMode::Up), 1.3);
        assert_eq!(round_decimal(-1.21, 1, RoundMode::Ceiling), -1.2);
        assert_eq!(round_decimal(-1.21, 1, RoundMode::Floor), -1.3);
        assert_eq!(round_decimal(1234.5, -2, RoundMode::HalfUp), 1200.0);
        assert_eq!(round_decimal(0.004, 2, RoundMode::HalfUp), 0.0);
        assert_eq!(round_decimal(0.006, 2, RoundMode::HalfUp), 0.01);
        assert_eq!(round_decimal(9.99, 1, RoundMode::HalfUp), 10.0);
        assert_eq!(round_decimal(0.0004, 2, RoundMode::Up), 0.01);
        assert_eq!(round_decimal(12.0, 3, RoundMode::HalfUp), 12.0);
    }
}
