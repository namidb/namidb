//! 3.8 W5: wall time of one external V5 base build over real embeddings,
//! serial and parallel, with a digest of the artifact bytes (they must be
//! equal for every thread count).
//!
//! Ignored by default. Run it with a raw little-endian f32 file:
//!
//! ```text
//! W5_VECTORS=/path/vectors.f32 W5_DIM=768 W5_ROWS=200000 W5_THREADS=1,4 \
//!   cargo test --release -p namidb-storage --test w5_vector_build_bench -- --ignored --nocapture
//! ```

#![cfg(feature = "vector-index")]

use std::collections::BTreeMap;
use std::io::Read;
use std::time::Instant;

use namidb_storage::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};
use namidb_storage::sst::vector::v5::external::{
    VectorV5ExternalBuildConfig, VectorV5ExternalCollector,
};
use namidb_storage::sst::vector::v5::VectorV5BuildOptions;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

#[test]
#[ignore = "benchmark: needs W5_VECTORS"]
fn external_v5_build_wall_time_by_threads() {
    let Ok(path) = std::env::var("W5_VECTORS") else {
        eprintln!("W5_VECTORS not set; skipping");
        return;
    };
    let dim = env_usize("W5_DIM", 768);
    let mut raw = Vec::new();
    std::fs::File::open(&path)
        .expect("open vectors")
        .read_to_end(&mut raw)
        .expect("read vectors");
    let available = raw.len() / (dim * 4);
    let rows = env_usize("W5_ROWS", available);
    let budget = env_usize("W5_MEMORY_BYTES", 256 * 1024 * 1024);
    let threads: Vec<usize> = std::env::var("W5_THREADS")
        .unwrap_or_else(|_| "1".into())
        .split(',')
        .map(|value| value.trim().parse().expect("thread count"))
        .collect();
    let scratch = std::env::var("W5_SCRATCH")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let desc = VectorIndexDescriptor {
        name: "doc_emb".into(),
        label: "Doc".into(),
        property: "emb".into(),
        dim: dim as u32,
        metric: VectorMetric::Cosine,
        r: 32,
        l_build: 64,
        alpha: 1.2,
        quantization: VectorQuantization::None,
    };
    let filters = BTreeMap::new();
    let mut digests = Vec::new();
    for &count in &threads {
        let config = VectorV5ExternalBuildConfig {
            scratch_dir: scratch.clone(),
            memory_budget_bytes: budget,
            ..VectorV5ExternalBuildConfig::default()
        };
        let mut collector = VectorV5ExternalCollector::new_base(config).expect("collector");
        collector.set_build_threads(count);
        let mut vector = vec![0f32; dim];
        let push_started = Instant::now();
        for row in 0..rows {
            // Rows past the file repeat it (distinct ids).
            let source = row % available;
            let bytes = &raw[source * dim * 4..(source + 1) * dim * 4];
            for (slot, chunk) in vector.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *slot = f32::from_le_bytes(*chunk);
            }
            let mut id = [0u8; 16];
            id[..8].copy_from_slice(&(row as u64).to_be_bytes());
            collector.push(id, &vector, &filters).expect("push");
        }
        let push_ms = push_started.elapsed().as_millis();
        let started = Instant::now();
        let mut artifact = collector
            .finish(&desc, VectorV5BuildOptions::default())
            .expect("finish")
            .expect("artifact");
        let finish_ms = started.elapsed().as_millis();
        artifact.rewind().expect("rewind");
        let mut bytes = Vec::with_capacity(artifact.len as usize);
        artifact.file.read_to_end(&mut bytes).expect("read");
        let digest = xxhash_rust::xxh3::xxh3_128(&bytes);
        println!(
            "W5BENCH rows={rows} dim={dim} threads={count} push_ms={push_ms} finish_ms={finish_ms} \
             bytes={} pages={} partitions={} peak_working={} digest={digest:032x}",
            artifact.len,
            artifact.metrics.page_count,
            artifact.metrics.partition_count,
            artifact.metrics.peak_working_memory_bytes,
        );
        digests.push(digest);
    }
    assert!(
        digests.windows(2).all(|pair| pair[0] == pair[1]),
        "artifact bytes differ between thread counts: {digests:x?}"
    );
}
