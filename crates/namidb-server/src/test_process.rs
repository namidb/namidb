//! Run one test in a process of its own.
//!
//! A few tests assert exact values of process-global state: an allocator
//! mode and its hook, a memory ledger, shared decoded caches and their
//! counters, test overrides of global switches. Under `cargo test` every test
//! of a binary runs in one process, and other tests change that state while
//! they run. Such a test starts with
//! `if !run_in_own_process(module_path!(), "<its fn name>") { return; }`: the
//! first call runs this test binary again with only that test selected, in a
//! child process where nothing else touches the state, and fails if the child
//! fails or did not run exactly that test; inside the child the call returns
//! `true` and the body runs.

use std::process::Command;

/// Names the one test a child process runs (set only in that child).
const CHILD_ENV: &str = "NAMIDB_TEST_OWN_PROCESS";

/// See the module documentation. `module_path` is the caller's
/// `module_path!()`, `test` the name of its test function.
pub(crate) fn run_in_own_process(module_path: &str, test: &str) -> bool {
    // libtest names a test by its path inside the crate.
    let name = match module_path.split_once("::") {
        Some((_, inner)) => format!("{inner}::{test}"),
        None => test.to_string(),
    };
    if std::env::var(CHILD_ENV).is_ok_and(|child| child == name) {
        return true;
    }
    let binary = std::env::current_exe().expect("the test binary's path");
    let output = Command::new(binary)
        .args([name.as_str(), "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, &name)
        .output()
        .expect("start the test in its own process");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "{name} failed in its own process ({})\n--- stdout\n{stdout}\n--- stderr\n{stderr}",
        output.status
    );
    assert!(
        stdout.contains("test result: ok. 1 passed;"),
        "{name}: the child process did not run exactly this test\n--- stdout\n{stdout}"
    );
    false
}
