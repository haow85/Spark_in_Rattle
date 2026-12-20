//! Thin compatibility layer between rustc's std and Rattle's std.
//!
//! Rattle follows Rust closely, but `JoinHandle::join` returns `T` directly
//! instead of `Result<T, _>`. Both sides are selected at compile time: cargo
//! builds use Rust's signature, while `crate_features = ["rattle"]` in
//! BUILD.bazel selects Rattle's signature.

use std::sync::Arc;
use std::thread;

#[cfg(not(feature = "rattle"))]
fn join_worker<T>(handle: thread::JoinHandle<T>) -> T {
    match handle.join() {
        Ok(value) => value,
        Err(_) => panic!("spark-rt: a worker thread panicked"),
    }
}

#[cfg(feature = "rattle")]
fn join_worker<T>(handle: thread::JoinHandle<T>) -> T {
    handle.join()
}

/// Applies `f` to every item, spreading contiguous chunks over up to
/// `workers` OS threads. Results keep the input order.
pub(crate) fn parallel_map<I, O, F>(items: Vec<I>, workers: usize, f: F) -> Vec<O>
where
    I: Send + 'static,
    O: Send + 'static,
    F: Fn(I) -> O + Send + Sync + 'static,
{
    let workers = if workers == 0 { 1 } else { workers };
    let len = items.len();
    if workers == 1 || len <= 1 {
        return items.into_iter().map(f).collect();
    }

    let chunk_size = (len + workers - 1) / workers;
    let mut buckets: Vec<Vec<I>> = Vec::new();
    let mut iter = items.into_iter();
    loop {
        let mut chunk: Vec<I> = Vec::new();
        for _ in 0..chunk_size {
            match iter.next() {
                Some(item) => chunk.push(item),
                None => break,
            }
        }
        if chunk.is_empty() {
            break;
        }
        buckets.push(chunk);
    }

    let shared = Arc::new(f);
    let mut handles = Vec::new();
    for bucket in buckets {
        let apply = Arc::clone(&shared);
        handles.push(thread::spawn(move || -> Vec<O> {
            let f_ref: &F = apply.as_ref();
            bucket.into_iter().map(|item| f_ref(item)).collect()
        }));
    }

    let mut out: Vec<O> = Vec::new();
    for handle in handles {
        out.extend(join_worker(handle));
    }
    out
}
