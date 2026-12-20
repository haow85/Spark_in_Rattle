//! SparkRT demo driver.
//!
//! This crate is written in Rattle's Rust dialect: every `.rs` file here is
//! valid Rattle source (memory-safety verdicts, no contracts) as well as plain
//! Rust for local testing with cargo.

mod engine;

use engine::{Rdd, SparkContext};

fn word_count_demo() {
    let sc = SparkContext::new("SparkRT WordCount");
    println!(
        "[{}] default parallelism = {}",
        sc.app_name(),
        sc.default_parallelism()
    );
    let lines = sc.parallelize(
        vec![
            "hello spark rattle".to_string(),
            "hello verified world".to_string(),
            "spark on rattle is fun".to_string(),
            "hello world".to_string(),
        ],
        4,
    );

    let counts = lines
        .flat_map(|line| {
            line.split_whitespace()
                .map(|word| word.to_lowercase())
                .collect::<Vec<String>>()
        })
        .map(|word| (word, 1usize))
        .reduce_by_key(|a, b| a + b);

    println!("[word count] lineage: {}", counts.explain());
    let mut rows = counts.collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (word, count) in rows {
        println!("[word count] {:<8} {}", word, count);
    }
}

fn join_demo() {
    let sc = SparkContext::with_parallelism("SparkRT Join", 3);
    let users = sc.parallelize(
        vec![
            (1u32, "alice".to_string()),
            (2u32, "bob".to_string()),
            (3u32, "carol".to_string()),
        ],
        2,
    );
    let orders = sc.parallelize(
        vec![
            (1u32, 120.0f64),
            (2u32, 80.5f64),
            (1u32, 40.5f64),
            (3u32, 10.0f64),
            (4u32, 999.0f64),
        ],
        3,
    );

    let totals: Rdd<(u32, f64)> = orders.reduce_by_key(|a, b| a + b);
    let report = totals
        .join(&users)
        .map(|(user_id, (total, name))| (user_id, name, total));

    println!("[join] lineage: {}", report.explain());
    let mut rows = report.collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    for (user_id, name, total) in rows {
        println!("[join] user={} name={:<6} total={:.2}", user_id, name, total);
    }
}

fn main() {
    println!("SparkRT: Spark Core RDD subset in Rattle's Rust dialect");
    word_count_demo();
    join_demo();
}
