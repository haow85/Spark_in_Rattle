//! Wide dependencies: shuffle boundaries.
//!
//! A shuffle runs in two phases, both local to this process:
//!
//! 1. Map side: every parent partition emits `(K, V)` pairs that are split
//!    into `num_partitions` hash buckets (one per reduce partition).
//! 2. Reduce side: reduce partition `p` reads bucket `p` from every map
//!    partition and performs the operation (`groupByKey`, `reduceByKey`,
//!    `join`, or a plain repartition).

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

use crate::engine::compat::parallel_map;
use crate::engine::context::ExecContext;
use crate::engine::hash::partition_for;
use crate::engine::node::Node;
use crate::engine::rdd::Rdd;

/// Map side of a shuffle: splits every map partition into `num_partitions`
/// buckets using the hash partitioner. Returns `[map_part][reduce_part]`.
fn bucketize<K, V>(
    parts: Vec<Vec<(K, V)>>,
    num_partitions: usize,
    workers: usize,
) -> Vec<Vec<Vec<(K, V)>>>
where
    K: Hash + Send + 'static,
    V: Send + 'static,
{
    parallel_map(parts, workers, move |part| {
        let mut buckets: Vec<Vec<(K, V)>> = Vec::new();
        for _ in 0..num_partitions {
            buckets.push(Vec::new());
        }
        for (key, value) in part {
            let bucket = partition_for(&key, num_partitions);
            buckets[bucket].push((key, value));
        }
        buckets
    })
}

/// Transposes `[map_part][reduce_part]` buckets into one pair list per
/// reduce partition, preserving map-partition order.
fn transpose_buckets<K, V>(
    buckets: Vec<Vec<Vec<(K, V)>>>,
    num_partitions: usize,
) -> Vec<Vec<(K, V)>> {
    let mut reduce_parts: Vec<Vec<(K, V)>> = Vec::new();
    for _ in 0..num_partitions {
        reduce_parts.push(Vec::new());
    }
    for map_buckets in buckets {
        for (p, bucket) in map_buckets.into_iter().enumerate() {
            reduce_parts[p].extend(bucket);
        }
    }
    reduce_parts
}

/// Combines pairs with equal keys using `f`, keeping first-seen key order.
/// This is Spark's map-side combine for `reduceByKey`.
fn combine_pairs<K, V, F>(pairs: Vec<(K, V)>, f: &F) -> Vec<(K, V)>
where
    K: Hash + Eq + Clone,
    V: Clone,
    F: Fn(V, V) -> V,
{
    let mut positions: HashMap<K, usize> = HashMap::new();
    let mut combined: Vec<(K, V)> = Vec::new();
    for (key, value) in pairs {
        let existing = match positions.get(&key) {
            Some(&index) => Some(index),
            None => None,
        };
        match existing {
            Some(index) => {
                let previous = combined[index].1.clone();
                combined[index].1 = f(previous, value);
            }
            None => {
                let index = combined.len();
                positions.insert(key.clone(), index);
                combined.push((key, value));
            }
        }
    }
    combined
}

/// `partitionBy(n)`: repartitions an RDD of pairs by key hash.
pub(crate) struct PartitionByNode<K, V> {
    parent: Arc<Rdd<(K, V)>>,
    num_partitions: usize,
}

impl<K, V> PartitionByNode<K, V> {
    pub(crate) fn new(
        parent: Arc<Rdd<(K, V)>>,
        num_partitions: usize,
    ) -> PartitionByNode<K, V> {
        PartitionByNode {
            parent,
            num_partitions,
        }
    }
}

impl<K, V> Node<(K, V)> for PartitionByNode<K, V>
where
    K: Clone + Hash + Send + Sync + 'static,
    V: Clone + Send + Sync + 'static,
{
    fn compute(&self, ctx: &ExecContext) -> Vec<Vec<(K, V)>> {
        let parent_parts = self.parent.collect_partitions();
        let buckets = bucketize(parent_parts, self.num_partitions, ctx.workers);
        transpose_buckets(buckets, self.num_partitions)
    }

    fn explain(&self) -> String {
        format!(
            "PartitionBy[{}]({})",
            self.num_partitions,
            self.parent.explain()
        )
    }
}

/// `groupByKey()`: shuffle pairs and group values per key in each partition.
pub(crate) struct GroupByKeyNode<K, V> {
    parent: Arc<Rdd<(K, V)>>,
    num_partitions: usize,
}

impl<K, V> GroupByKeyNode<K, V> {
    pub(crate) fn new(
        parent: Arc<Rdd<(K, V)>>,
        num_partitions: usize,
    ) -> GroupByKeyNode<K, V> {
        GroupByKeyNode {
            parent,
            num_partitions,
        }
    }
}

impl<K, V> Node<(K, Vec<V>)> for GroupByKeyNode<K, V>
where
    K: Clone + Hash + Eq + Send + Sync + 'static,
    V: Clone + Send + Sync + 'static,
{
    fn compute(&self, ctx: &ExecContext) -> Vec<Vec<(K, Vec<V>)>> {
        let parent_parts = self.parent.collect_partitions();
        let buckets = bucketize(parent_parts, self.num_partitions, ctx.workers);
        let reduce_parts = transpose_buckets(buckets, self.num_partitions);
        parallel_map(reduce_parts, ctx.workers, |pairs| {
            let mut positions: HashMap<K, usize> = HashMap::new();
            let mut grouped: Vec<(K, Vec<V>)> = Vec::new();
            for (key, value) in pairs {
                let existing = match positions.get(&key) {
                    Some(&index) => Some(index),
                    None => None,
                };
                match existing {
                    Some(index) => {
                        grouped[index].1.push(value);
                    }
                    None => {
                        let index = grouped.len();
                        positions.insert(key.clone(), index);
                        grouped.push((key, vec![value]));
                    }
                }
            }
            grouped
        })
    }

    fn explain(&self) -> String {
        format!(
            "GroupByKey[{}]({})",
            self.num_partitions,
            self.parent.explain()
        )
    }
}

/// `reduceByKey(f)`: combines values per key with `f`, combining locally on
/// the map side before shuffling the partial results.
pub(crate) struct ReduceByKeyNode<K, V, F> {
    parent: Arc<Rdd<(K, V)>>,
    num_partitions: usize,
    f: Arc<F>,
}

impl<K, V, F> ReduceByKeyNode<K, V, F> {
    pub(crate) fn new(
        parent: Arc<Rdd<(K, V)>>,
        num_partitions: usize,
        f: Arc<F>,
    ) -> ReduceByKeyNode<K, V, F> {
        ReduceByKeyNode {
            parent,
            num_partitions,
            f,
        }
    }
}

impl<K, V, F> Node<(K, V)> for ReduceByKeyNode<K, V, F>
where
    K: Clone + Hash + Eq + Send + Sync + 'static,
    V: Clone + Send + Sync + 'static,
    F: Fn(V, V) -> V + Send + Sync + 'static,
{
    fn compute(&self, ctx: &ExecContext) -> Vec<Vec<(K, V)>> {
        let parent_parts = self.parent.collect_partitions();

        // Map side: combine equal keys within each parent partition first so
        // that at most one partial value per key is sent to a reducer.
        let map_combiner = Arc::clone(&self.f);
        let combined_parts = parallel_map(parent_parts, ctx.workers, move |pairs| {
            let f_ref: &F = map_combiner.as_ref();
            combine_pairs(pairs, f_ref)
        });

        let buckets = bucketize(combined_parts, self.num_partitions, ctx.workers);
        let reduce_parts = transpose_buckets(buckets, self.num_partitions);

        // Reduce side: merge the partial values received from every mapper.
        let reduce_combiner = Arc::clone(&self.f);
        parallel_map(reduce_parts, ctx.workers, move |pairs| {
            let f_ref: &F = reduce_combiner.as_ref();
            combine_pairs(pairs, f_ref)
        })
    }

    fn explain(&self) -> String {
        format!(
            "ReduceByKey[{}]({})",
            self.num_partitions,
            self.parent.explain()
        )
    }
}

/// `join(other)`: inner join of two pair RDDs on key, shuffling both sides
/// with the same partitioner.
pub(crate) struct JoinNode<K, V, W> {
    left: Arc<Rdd<(K, V)>>,
    right: Arc<Rdd<(K, W)>>,
    num_partitions: usize,
}

impl<K, V, W> JoinNode<K, V, W> {
    pub(crate) fn new(
        left: Arc<Rdd<(K, V)>>,
        right: Arc<Rdd<(K, W)>>,
        num_partitions: usize,
    ) -> JoinNode<K, V, W> {
        JoinNode {
            left,
            right,
            num_partitions,
        }
    }
}

impl<K, V, W> Node<(K, (V, W))> for JoinNode<K, V, W>
where
    K: Clone + Hash + Eq + Send + Sync + 'static,
    V: Clone + Send + Sync + 'static,
    W: Clone + Send + Sync + 'static,
{
    fn compute(&self, ctx: &ExecContext) -> Vec<Vec<(K, (V, W))>> {
        let left_parts = self.left.collect_partitions();
        let right_parts = self.right.collect_partitions();

        let left_buckets = bucketize(left_parts, self.num_partitions, ctx.workers);
        let right_buckets = bucketize(right_parts, self.num_partitions, ctx.workers);
        let left_reduce = transpose_buckets(left_buckets, self.num_partitions);
        let right_reduce = transpose_buckets(right_buckets, self.num_partitions);

        let tasks = left_reduce
            .into_iter()
            .zip(right_reduce.into_iter())
            .collect::<Vec<(Vec<(K, V)>, Vec<(K, W)>)>>();

        parallel_map(tasks, ctx.workers, |(left_pairs, right_pairs)| {
            let mut by_key: HashMap<K, Vec<V>> = HashMap::new();
            for (key, value) in left_pairs {
                let mut pending: Option<Vec<V>> = None;
                match by_key.get_mut(&key) {
                    Some(values) => values.push(value),
                    None => pending = Some(vec![value]),
                }
                if let Some(values) = pending {
                    by_key.insert(key, values);
                }
            }

            let mut out: Vec<(K, (V, W))> = Vec::new();
            for (key, right_value) in right_pairs {
                if let Some(left_values) = by_key.get(&key) {
                    for left_value in left_values {
                        out.push((
                            key.clone(),
                            (left_value.clone(), right_value.clone()),
                        ));
                    }
                }
            }
            out
        })
    }

    fn explain(&self) -> String {
        format!(
            "Join[{}]({}, {})",
            self.num_partitions,
            self.left.explain(),
            self.right.explain()
        )
    }
}
