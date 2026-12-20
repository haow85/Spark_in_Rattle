//! Behavioural tests for the SparkRT engine.

use super::*;
use crate::engine::hash::partition_for;

fn sc(workers: usize) -> SparkContext {
    SparkContext::with_parallelism("test", workers)
}

#[test]
fn parallelize_slices_like_spark() {
    let sc = sc(4);
    let rdd = sc.parallelize((0..10).collect::<Vec<i32>>(), 4);
    assert_eq!(rdd.num_partitions(), 4);
    let sizes: Vec<usize> = rdd
        .collect_partitions()
        .iter()
        .map(|part| part.len())
        .collect();
    assert_eq!(sizes, vec![2, 3, 2, 3]);
    assert_eq!(rdd.collect(), (0..10).collect::<Vec<i32>>());
}

#[test]
fn parallelize_edge_cases() {
    let sc = sc(2);
    let more_slices = sc.parallelize(vec![10, 20], 4);
    let sizes: Vec<usize> = more_slices
        .collect_partitions()
        .iter()
        .map(|part| part.len())
        .collect();
    assert_eq!(sizes, vec![0, 1, 0, 1]);

    let zero_slices = sc.parallelize(vec![1, 2, 3], 0);
    assert_eq!(zero_slices.num_partitions(), 1);
    assert_eq!(zero_slices.collect(), vec![1, 2, 3]);

    let empty = sc.parallelize(Vec::<i32>::new(), 3);
    assert_eq!(empty.num_partitions(), 3);
    assert_eq!(empty.count(), 0);
    assert_eq!(empty.collect().len(), 0);
}

#[test]
fn narrow_pipeline() {
    let sc = sc(4);
    let base = sc.parallelize((1..=10).collect::<Vec<i32>>(), 3);
    let out = base
        .map(|x| x * 2)
        .filter(|x| x % 4 == 0)
        .flat_map(|x| vec![x, x + 1])
        .collect();
    assert_eq!(out, vec![4, 5, 8, 9, 12, 13, 16, 17, 20, 21]);
}

#[test]
fn narrow_ops_keep_partition_count() {
    let sc = sc(3);
    let base = sc.parallelize((0..12).collect::<Vec<i32>>(), 4);
    assert_eq!(base.map(|x| x + 1).num_partitions(), 4);
    assert_eq!(base.filter(|x| *x % 2 == 0).num_partitions(), 4);
    assert_eq!(base.flat_map(|x| vec![x]).num_partitions(), 4);
    assert_eq!(base.map_partitions(|part| part).num_partitions(), 4);

    let other = sc.parallelize(vec![100, 101], 2);
    assert_eq!(base.union(&other).num_partitions(), 6);
    assert_eq!(base.union(&other).collect().len(), 14);
}

#[test]
fn map_partitions_sees_whole_partitions() {
    let sc = sc(2);
    let base = sc.parallelize(vec![1, 2, 3, 4, 5], 2);
    let sizes = base
        .map_partitions(|part| vec![part.len()])
        .collect();
    assert_eq!(sizes, vec![2, 3]);
}

#[test]
fn key_by_attaches_keys() {
    let sc = sc(2);
    let rdd = sc.parallelize(
        vec![
            "aa".to_string(),
            "b".to_string(),
            "ccc".to_string(),
        ],
        2,
    );
    let mut rows = rdd.key_by(|text| text.len()).collect();
    rows.sort();
    assert_eq!(
        rows,
        vec![
            (1usize, "b".to_string()),
            (2usize, "aa".to_string()),
            (3usize, "ccc".to_string()),
        ]
    );
}

#[test]
fn group_by_key_groups_across_partitions() {
    let sc = sc(4);
    let pairs = vec![
        ("a", 1),
        ("b", 2),
        ("a", 3),
        ("c", 4),
        ("b", 5),
        ("a", 6),
        ("d", 7),
    ];
    let grouped = sc.parallelize(pairs, 3).group_by_key();
    assert_eq!(grouped.num_partitions(), 4);
    let mut rows = grouped.collect();
    rows.sort_by(|a, b| a.0.cmp(b.0));
    assert_eq!(
        rows,
        vec![
            ("a", vec![1, 3, 6]),
            ("b", vec![2, 5]),
            ("c", vec![4]),
            ("d", vec![7]),
        ]
    );
}

#[test]
fn reduce_by_key_combines_map_and_reduce_side() {
    let sc = sc(4);
    let pairs = vec![
        ("a", 1i64),
        ("b", 10),
        ("a", 2),
        ("c", 100),
        ("b", 20),
        ("a", 3),
        ("c", 200),
    ];
    let reduced = sc.parallelize(pairs, 3).reduce_by_key(|x, y| x + y);
    let mut rows = reduced.collect();
    rows.sort_by(|a, b| a.0.cmp(b.0));
    assert_eq!(rows, vec![("a", 6), ("b", 30), ("c", 300)]);
}

#[test]
fn reduce_by_key_on_empty_rdd() {
    let sc = sc(2);
    let empty = sc.parallelize(Vec::<(String, i32)>::new(), 2);
    let reduced = empty.reduce_by_key(|a, b| a + b);
    assert_eq!(reduced.count(), 0);
    assert_eq!(reduced.collect().len(), 0);
}

#[test]
fn partition_by_places_keys_in_hash_buckets() {
    let sc = sc(2);
    let keys = vec![
        "apple", "banana", "cherry", "date", "elder", "fig", "grape", "kiwi",
    ];
    let pairs: Vec<(String, usize)> = keys
        .iter()
        .enumerate()
        .map(|(index, key)| (key.to_string(), index))
        .collect();
    let parts = sc
        .parallelize(pairs, 3)
        .partition_by(4)
        .collect_partitions();
    assert_eq!(parts.len(), 4);
    let mut seen = 0usize;
    for (p, part) in parts.iter().enumerate() {
        for (key, _) in part {
            assert_eq!(partition_for(key, 4), p);
            seen += 1;
        }
    }
    assert_eq!(seen, 8);
}

#[test]
fn join_matches_keys_across_partitions() {
    let sc = sc(4);
    let users = sc.parallelize(
        vec![
            (1u32, "alice".to_string()),
            (2u32, "bob".to_string()),
            (3u32, "carol".to_string()),
            (2u32, "bobby".to_string()),
        ],
        2,
    );
    let orders = sc.parallelize(
        vec![(1u32, 10), (2u32, 20), (1u32, 30), (9u32, 90)],
        3,
    );
    let joined = orders.join(&users);
    assert_eq!(joined.num_partitions(), 4);
    let mut rows = joined
        .map(|(id, (amount, name))| (id, name, amount))
        .collect();
    rows.sort();
    assert_eq!(
        rows,
        vec![
            (1u32, "alice".to_string(), 10),
            (1u32, "alice".to_string(), 30),
            (2u32, "bob".to_string(), 20),
            (2u32, "bobby".to_string(), 20),
        ]
    );
}

#[test]
fn join_with_empty_input() {
    let sc = sc(2);
    let left = sc.parallelize(vec![(1u32, 1)], 1);
    let right: Rdd<(u32, i32)> = sc.parallelize(Vec::new(), 2);
    assert_eq!(left.join(&right).count(), 0);
    assert_eq!(right.join(&left).count(), 0);
}

#[test]
fn distinct_removes_duplicates() {
    let sc = sc(3);
    let rdd = sc.parallelize(vec![3, 1, 2, 3, 2, 1, 5], 4);
    let mut values = rdd.distinct().collect();
    values.sort();
    assert_eq!(values, vec![1, 2, 3, 5]);
}

#[test]
fn actions_compute_expected_results() {
    let sc = sc(3);
    let rdd = sc.parallelize((0..20).collect::<Vec<i32>>(), 4);
    assert_eq!(rdd.count(), 20);
    assert_eq!(rdd.take(0), Vec::<i32>::new());
    assert_eq!(rdd.take(5), vec![0, 1, 2, 3, 4]);
    assert_eq!(rdd.first(), Some(0));
    assert_eq!(rdd.reduce(|a, b| a + b), Some(190));
    assert_eq!(rdd.fold(100, |a, b| a + b), 290);

    let empty = sc.parallelize(Vec::<i32>::new(), 2);
    assert_eq!(empty.first(), None);
    assert_eq!(empty.reduce(|a, b| a + b), None);
    assert_eq!(empty.fold(7, |a, b| a + b), 7);

    rdd.foreach(|_| {});
}

#[test]
fn pair_actions_collect_maps() {
    let sc = sc(2);
    let pairs = sc.parallelize(vec![("a", 1i32), ("b", 2), ("a", 3)], 2);
    let map = pairs.collect_as_map();
    assert_eq!(map.get("a"), Some(&3));
    assert_eq!(map.get("b"), Some(&2));
    assert_eq!(map.len(), 2);

    let counts = pairs.count_by_key();
    assert_eq!(counts.get("a"), Some(&2));
    assert_eq!(counts.get("b"), Some(&1));
    assert_eq!(counts.len(), 2);
}

#[test]
fn repeated_actions_are_deterministic() {
    let sc = sc(4);
    let lines = sc.parallelize(
        vec![
            "a b a".to_string(),
            "b c".to_string(),
            "a c b".to_string(),
        ],
        3,
    );
    let counts = lines
        .flat_map(|line| {
            line.split_whitespace()
                .map(|word| word.to_string())
                .collect::<Vec<String>>()
        })
        .map(|word| (word, 1usize))
        .reduce_by_key(|a, b| a + b);

    let mut first = counts.collect();
    first.sort();
    let mut second = counts.collect();
    second.sort();
    assert_eq!(first, second);
    assert_eq!(
        first,
        vec![
            ("a".to_string(), 3),
            ("b".to_string(), 3),
            ("c".to_string(), 2),
        ]
    );
}

#[test]
fn single_worker_path_is_correct() {
    let sc = sc(1);
    let rdd = sc.parallelize(vec![("x", 1), ("y", 2), ("x", 3)], 2);
    let mut rows = rdd.reduce_by_key(|a, b| a + b).collect();
    rows.sort();
    assert_eq!(rows, vec![("x", 4), ("y", 2)]);
}

#[test]
fn explain_describes_lineage() {
    let sc = sc(2);
    let base = sc.parallelize(vec![1, 2, 3], 2);
    let lineage = base.map(|x| x + 1).filter(|x| *x > 2).explain();
    assert!(lineage.contains("Filter"));
    assert!(lineage.contains("Map"));
    assert!(lineage.contains("ParallelCollection"));
}
