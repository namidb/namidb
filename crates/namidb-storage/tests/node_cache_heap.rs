//! 3.8 (Q10): the node-view cache's weight against the heap it really holds.
//!
//! The cache charges every entry a weight against its byte budget. Before
//! 3.8 that weight was a deliberate overestimate (a 96-byte allowance per
//! property and per label, labels charged per view although they are
//! interned), so the `node_views` tier reported more than it held and a
//! budget held fewer nodes than it could. This binary counts allocator bytes
//! (its own global allocator, so only this test pays for it) while views of
//! LDBC-like shapes enter a cache, and checks that the weight neither
//! undercounts the heap (the budget would then be exceeded) nor overstates
//! it by more than a modest margin.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use namidb_core::id::NodeId;
use namidb_core::value::Value;
use namidb_storage::read::NodeView;
use namidb_storage::{NodeCacheKey, NodeKeyScopes, NodeViewCache};

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call forwards to `System` with the caller's layout; the
// counter is a plain atomic.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            CURRENT.fetch_add(layout.size(), Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(layout);
        if !p.is_null() {
            CURRENT.fetch_add(layout.size(), Ordering::Relaxed);
        }
        p
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = System.realloc(ptr, layout, new_size);
        if !p.is_null() {
            if new_size >= layout.size() {
                CURRENT.fetch_add(new_size - layout.size(), Ordering::Relaxed);
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Requested bytes understate what an allocator really reserves: each block
/// is rounded up to a size class and small blocks carry per-block slack.
/// Rounding every request up to 16 bytes plus an eighth is a fair model of
/// mimalloc's small size classes (the server's allocator).
fn reserved(requested: usize) -> usize {
    let rounded = requested.div_ceil(16) * 16;
    rounded + rounded / 8
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

const WORDS: &[&str] = &[
    "about", "the", "photo", "maybe", "right", "great", "thanks", "yes", "no", "Gandhi", "Mozart",
    "Bach", "Thailand", "football", "music", "is", "of", "and", "or", "duh",
];

fn text(rng: &mut Lcg, words: usize) -> String {
    let mut out = String::new();
    for i in 0..words {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(WORDS[(rng.next() % WORDS.len() as u64) as usize]);
    }
    // Decoded strings carry exactly their length (built from a column slice).
    out.as_str().to_owned()
}

fn ip(rng: &mut Lcg) -> String {
    format!(
        "{}.{}.{}.{}",
        rng.next() % 256,
        rng.next() % 256,
        rng.next() % 256,
        rng.next() % 256
    )
    .as_str()
    .to_owned()
}

/// The property shapes of LDBC SNB's commonest nodes (comments, posts,
/// persons), as `cmp.py` loads them.
fn properties(rng: &mut Lcg, i: u64) -> (&'static str, BTreeMap<String, Value>) {
    let mut p = BTreeMap::new();
    let browser = ["Firefox", "Chrome", "Internet Explorer", "Safari"][(i % 4) as usize];
    p.insert("id".to_string(), Value::I64(i as i64));
    p.insert(
        "creationDate".to_string(),
        Value::I64(1_300_000_000_000 + i as i64),
    );
    p.insert("locationIP".to_string(), Value::Str(ip(rng)));
    p.insert("browserUsed".to_string(), Value::Str(browser.to_owned()));
    match i % 10 {
        0..=5 => {
            let words = 2 + (rng.next() % 30) as usize;
            let content = text(rng, words);
            p.insert("length".to_string(), Value::I64(content.len() as i64));
            p.insert("content".to_string(), Value::Str(content));
            ("Comment", p)
        }
        6..=8 => {
            if i.is_multiple_of(3) {
                p.insert(
                    "imageFile".to_string(),
                    Value::Str(format!("photo{i}.jpg").as_str().to_owned()),
                );
                p.insert("length".to_string(), Value::I64(0));
            } else {
                let words = 10 + (rng.next() % 40) as usize;
                let content = text(rng, words);
                p.insert("length".to_string(), Value::I64(content.len() as i64));
                p.insert("content".to_string(), Value::Str(content));
                p.insert("language".to_string(), Value::Str("uz".to_owned()));
            }
            ("Post", p)
        }
        _ => {
            p.insert("firstName".to_string(), Value::Str("Mahinda".to_owned()));
            p.insert("lastName".to_string(), Value::Str("Perera".to_owned()));
            p.insert("gender".to_string(), Value::Str("male".to_owned()));
            p.insert("birthday".to_string(), Value::I64(628_646_400_000));
            ("Person", p)
        }
    }
}

fn node_id(i: u64) -> NodeId {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&i.to_le_bytes());
    b[15] = 0x5a;
    NodeId::from_uuid(uuid::Uuid::from_bytes(b))
}

const ENTRIES: u64 = 60_000;

/// Fill a cache the way the read path does (one key scope per snapshot and
/// label, label sets interned) and compare its weight with the heap.
#[test]
fn node_view_weight_tracks_the_measured_heap() {
    // Warm the interners (labels, property names) so their one-off tables
    // are not counted against the views.
    {
        let mut rng = Lcg(7);
        for i in 0..20 {
            let (label, props) = properties(&mut rng, i);
            let _ = NodeView {
                id: node_id(i),
                labels: BTreeSet::from([label.to_string()]).into(),
                properties: props.into(),
                lsn: 1,
                schema_version: 1,
            };
        }
    }
    let scopes = NodeKeyScopes::new(Arc::from("tenants/heap"));
    for label in ["Comment", "Post", "Person"] {
        let _ = scopes.scope(label);
    }

    let before = CURRENT.load(Ordering::SeqCst);
    let cache = NodeViewCache::new(4 << 30);
    let mut rng = Lcg(42);
    let mut payload = 0usize;
    for i in 0..ENTRIES {
        let (label, props) = properties(&mut rng, i);
        for value in props.values() {
            if let Value::Str(s) = value {
                payload += s.len();
            }
        }
        let view = NodeView {
            id: node_id(i),
            labels: BTreeSet::from([label.to_string()]).into(),
            properties: props.into(),
            lsn: 1,
            schema_version: 1,
        };
        cache.insert(
            NodeCacheKey::with_scope(scopes.scope(label), 3, view.id),
            Some(view),
        );
    }
    let heap = CURRENT.load(Ordering::SeqCst) - before;
    let weight = cache.used_bytes();
    assert_eq!(cache.entries() as u64, ENTRIES);
    let per = |bytes: usize| bytes as f64 / ENTRIES as f64;
    // A model of what the allocator reserves for that heap (size classes).
    let heap_reserved = reserved(heap / ENTRIES as usize) * ENTRIES as usize;
    eprintln!(
        "node_cache_heap: entries {ENTRIES} heap {heap} ({:.0} B/entry, ~{:.0} reserved) \
         weight {weight} ({:.0} B/entry) weight/heap {:.2} string payload {:.0} B/entry",
        per(heap),
        per(heap_reserved),
        per(weight),
        weight as f64 / heap as f64,
        per(payload),
    );
    // Never below the requested heap: the budget must bound real memory.
    assert!(
        weight >= heap,
        "weight {weight} undercounts the heap {heap}"
    );
    // And no more than a quarter above what the allocator plausibly
    // reserves for it (3.7 weighed these entries at 1.57x the heap).
    assert!(
        weight as f64 <= heap_reserved as f64 * 1.25,
        "weight {weight} overstates the heap {heap} (reserved ~{heap_reserved})"
    );
    drop(cache);
}
