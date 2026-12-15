//! 3.8 W5 (ingest-stall fix 9): an external V5 vector base built on several
//! threads is byte-identical to the serial build, and to the 3.7.0 build.
//!
//! The golden digests were recorded by running this file against the
//! v3.7.0 sources (where the thread count does not exist and every build is
//! serial). Each case covers a different path of the builder: k-means
//! splits (cosine, Euclidean), axis/direction splits (dot product), filter
//! bitmaps in the navigation and RaBitQ pages, all-zero cosine rows (which
//! the root partition drops), a small memory budget (narrow pages, deep
//! tree), and a collector resumed from a checkpoint of its spool.

#![cfg(feature = "vector-index")]

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};

use namidb_core::Value;
use namidb_storage::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};
use namidb_storage::sst::vector::v5::external::{
    VectorV5ExternalBuildConfig, VectorV5ExternalCollector,
};
use namidb_storage::sst::vector::v5::VectorV5BuildOptions;

struct Case {
    name: &'static str,
    metric: VectorMetric,
    rows: u32,
    dim: usize,
    filters: bool,
    zero_every: Option<u32>,
    budget: usize,
    target: usize,
    resume_at: Option<u32>,
    golden: u128,
}

/// Deterministic clustered rows (splitmix64), no RNG crate needed.
fn row(case: &Case, ordinal: u32) -> Vec<f32> {
    if case
        .zero_every
        .is_some_and(|every| ordinal % every == every - 1)
    {
        return vec![0.0; case.dim];
    }
    let mut state = 0x5DEE_CE66_D1CE_4E5Bu64 ^ u64::from(ordinal).wrapping_mul(0x9E37_79B9);
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 / (1u64 << 53) as f64) as f32 - 0.5
    };
    let cluster = (ordinal % 13) as usize;
    let mut vector: Vec<f32> = (0..case.dim).map(|_| next() * 0.2).collect();
    vector[cluster % case.dim] += 1.0;
    vector[(cluster * 7 + 3) % case.dim] += 0.5;
    vector
}

fn filters(case: &Case, ordinal: u32) -> BTreeMap<String, Value> {
    let mut map = BTreeMap::new();
    if case.filters {
        map.insert("grp".to_string(), Value::Str(format!("g{}", ordinal % 5)));
        if ordinal.is_multiple_of(3) {
            map.insert("hot".to_string(), Value::Bool(ordinal.is_multiple_of(2)));
        }
    }
    map
}

fn node_id(ordinal: u32) -> [u8; 16] {
    let mut id = [0u8; 16];
    id[..4].copy_from_slice(&ordinal.to_be_bytes());
    id[15] = 0x5A;
    id
}

fn descriptor(case: &Case) -> VectorIndexDescriptor {
    VectorIndexDescriptor {
        name: format!("w5-{}", case.name),
        label: "Doc".into(),
        property: "emb".into(),
        dim: case.dim as u32,
        metric: case.metric,
        r: 32,
        l_build: 64,
        alpha: 1.2,
        quantization: VectorQuantization::None,
    }
}

fn config(scratch: &std::path::Path, case: &Case) -> VectorV5ExternalBuildConfig {
    VectorV5ExternalBuildConfig {
        scratch_dir: scratch.to_path_buf(),
        memory_budget_bytes: case.budget,
        quantile_sample_rows: 64,
    }
}

/// xxh3-128 of the artifact built with `threads` (None: the default).
fn build(case: &Case, threads: Option<usize>) -> (u128, usize) {
    let scratch = tempfile::tempdir().expect("scratch");
    let mut collector =
        VectorV5ExternalCollector::new_base(config(scratch.path(), case)).expect("collector");
    let mut start = 0u32;
    if let Some(cut) = case.resume_at {
        for ordinal in 0..cut {
            collector
                .push(
                    node_id(ordinal),
                    &row(case, ordinal),
                    &filters(case, ordinal),
                )
                .expect("push");
        }
        // Checkpoint: the spool bytes and the state, then a fresh collector.
        let state = collector.spool_state();
        let (mut tail, _, _) = collector.copy_spool_tail(0).expect("copy spool");
        drop(collector);
        let mut spool = VectorV5ExternalCollector::resume_spool(&config(scratch.path(), case))
            .expect("resume spool");
        tail.seek(SeekFrom::Start(0)).expect("seek");
        let mut bytes = Vec::new();
        tail.read_to_end(&mut bytes).expect("read tail");
        spool
            .as_file_mut()
            .write_all(&bytes)
            .expect("restore spool");
        collector = VectorV5ExternalCollector::resume(config(scratch.path(), case), spool, &state)
            .expect("resume");
        start = cut;
    }
    if let Some(threads) = threads {
        collector.set_build_threads(threads);
    }
    for ordinal in start..case.rows {
        collector
            .push(
                node_id(ordinal),
                &row(case, ordinal),
                &filters(case, ordinal),
            )
            .expect("push");
    }
    let options = VectorV5BuildOptions {
        target_rows_per_page: case.target,
        branch_factor: 8,
        compression_level: 3,
    };
    let mut artifact = collector
        .finish(&descriptor(case), options)
        .expect("finish")
        .expect("artifact");
    artifact.rewind().expect("rewind");
    let mut bytes = Vec::with_capacity(artifact.len as usize);
    artifact
        .file
        .read_to_end(&mut bytes)
        .expect("read artifact");
    assert_eq!(bytes.len() as u64, artifact.len);
    (
        xxhash_rust::xxh3::xxh3_128(&bytes),
        artifact.metrics.build_threads,
    )
}

fn cases() -> Vec<Case> {
    let base = |name, metric| Case {
        name,
        metric,
        rows: 6_000,
        dim: 48,
        filters: false,
        zero_every: None,
        budget: 64 * 1024 * 1024,
        target: 64,
        resume_at: None,
        golden: 0,
    };
    vec![
        Case {
            golden: GOLDEN_COSINE,
            ..base("cosine", VectorMetric::Cosine)
        },
        Case {
            golden: GOLDEN_EUCLIDEAN_FILTERS,
            filters: true,
            ..base("euclidean-filters", VectorMetric::Euclidean)
        },
        Case {
            golden: GOLDEN_DOT,
            ..base("dot", VectorMetric::Dot)
        },
        Case {
            golden: GOLDEN_COSINE_ZEROS,
            zero_every: Some(17),
            filters: true,
            ..base("cosine-zeros", VectorMetric::Cosine)
        },
        Case {
            golden: GOLDEN_SMALL_BUDGET,
            budget: 512 * 1024,
            target: 512,
            ..base("small-budget", VectorMetric::Cosine)
        },
        Case {
            golden: GOLDEN_RESUMED,
            resume_at: Some(2_345),
            filters: true,
            ..base("resumed", VectorMetric::Cosine)
        },
    ]
}

const GOLDEN_COSINE: u128 = 0x34d8cd14_2be02a5c_f57de100_1087e883;
const GOLDEN_EUCLIDEAN_FILTERS: u128 = 0x18145223_fcb1053f_8d6e0cac_dc5fbdcd;
const GOLDEN_DOT: u128 = 0x0a0d8ef6_19758111_93a62407_13c775f7;
const GOLDEN_COSINE_ZEROS: u128 = 0xc692100e_0849941c_183149d5_449a63c3;
const GOLDEN_SMALL_BUDGET: u128 = 0x479db1d8_646c2ec9_d85c80d7_258a8201;
const GOLDEN_RESUMED: u128 = 0x5b370f8a_8f67b0a8_e17f51e3_13ed00a2;

#[test]
fn parallel_external_v5_builds_are_byte_identical_to_the_serial_and_3_7_builds() {
    let mut report = Vec::new();
    for case in cases() {
        let (serial, serial_threads) = build(&case, Some(1));
        assert_eq!(serial_threads, 1, "{}", case.name);
        report.push(format!("{} {serial:#034x}", case.name));
        for threads in [2, 3, 4, 8] {
            let (digest, used) = build(&case, Some(threads));
            assert_eq!(
                digest, serial,
                "{}: {threads} threads (used {used}) differ from the serial build",
                case.name
            );
        }
        // The production default (environment, free build slots).
        let (digest, _) = build(&case, None);
        assert_eq!(digest, serial, "{}: default threads differ", case.name);
        if case.golden != 0 {
            assert_eq!(
                serial, case.golden,
                "{}: differs from the 3.7.0 build",
                case.name
            );
        }
    }
    println!("{}", report.join("\n"));
    assert!(
        cases().iter().all(|case| case.golden != 0),
        "golden digests not recorded:\n{}",
        report.join("\n")
    );
}

#[test]
fn a_build_with_threads_uses_them_when_the_budget_funds_them() {
    let case = Case {
        name: "threads-used",
        metric: VectorMetric::Cosine,
        rows: 4_000,
        dim: 32,
        filters: false,
        zero_every: None,
        budget: 256 * 1024 * 1024,
        target: 64,
        resume_at: None,
        golden: 0,
    };
    let (_, used) = build(&case, Some(4));
    assert_eq!(used, 4);
    // A budget that funds one thread builds serially.
    let small = Case {
        budget: 512 * 1024,
        ..case
    };
    let (_, used) = build(&small, Some(4));
    assert_eq!(used, 1);
}
