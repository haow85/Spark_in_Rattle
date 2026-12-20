//! The user-facing RDD API: lazy transformations plus actions that run the
//! lineage on the local threaded scheduler.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

use crate::engine::compat::parallel_map;
use crate::engine::context::ExecContext;
use crate::engine::narrow::{
    FilterNode, FlatMapNode, MapNode, MapPartitionsNode, UnionNode,
};
use crate::engine::node::Node;
use crate::engine::shuffle::{GroupByKeyNode, JoinNode, PartitionByNode, ReduceByKeyNode};

/// A Resilient Distributed Dataset.
///
/// An `Rdd` is an immutable, lazily evaluated, partitioned collection. Each
/// transformation builds a new node in the lineage; nothing executes until an
/// action (`collect`, `count`, ...) is called. Calling an action twice
/// recomputes the lineage, mirroring an uncached Spark RDD.
pub struct Rdd<T> {
    num_partitions: usize,
    ctx: Arc<ExecContext>,
    node: Arc<dyn Node<T>>,
}

impl<T> Clone for Rdd<T> {
    fn clone(&self) -> Rdd<T> {
        Rdd {
            num_partitions: self.num_partitions,
            ctx: Arc::clone(&self.ctx),
            node: Arc::clone(&self.node),
        }
    }
}

impl<T> Rdd<T> {
    pub(crate) fn from_node(
        num_partitions: usize,
        ctx: Arc<ExecContext>,
        node: Arc<dyn Node<T>>,
    ) -> Rdd<T> {
        Rdd {
            num_partitions,
            ctx,
            node,
        }
    }

    /// Number of partitions in this RDD.
    pub fn num_partitions(&self) -> usize {
        self.num_partitions
    }

    /// One-line description of the lineage, for debugging and demos.
    pub fn explain(&self) -> String {
        self.node.explain()
    }
}

impl<T: Clone + Send + Sync + 'static> Rdd<T> {
    // ------------------------------------------------------------------
    // Transformations (lazy)
    // ------------------------------------------------------------------

    /// Applies `f` to each element.
    pub fn map<U, F>(&self, f: F) -> Rdd<U>
    where
        U: Send + Sync + 'static,
        F: Fn(T) -> U + Send + Sync + 'static,
    {
        let node = Arc::new(MapNode::new(Arc::new(self.clone()), Arc::new(f)));
        Rdd::from_node(self.num_partitions, Arc::clone(&self.ctx), node)
    }

    /// Keeps elements for which `f` returns true.
    pub fn filter<F>(&self, f: F) -> Rdd<T>
    where
        F: Fn(&T) -> bool + Send + Sync + 'static,
    {
        let node = Arc::new(FilterNode::new(Arc::new(self.clone()), Arc::new(f)));
        Rdd::from_node(self.num_partitions, Arc::clone(&self.ctx), node)
    }

    /// Applies `f` to each element and concatenates the returned sequences.
    pub fn flat_map<U, F>(&self, f: F) -> Rdd<U>
    where
        U: Send + Sync + 'static,
        F: Fn(T) -> Vec<U> + Send + Sync + 'static,
    {
        let node = Arc::new(FlatMapNode::new(Arc::new(self.clone()), Arc::new(f)));
        Rdd::from_node(self.num_partitions, Arc::clone(&self.ctx), node)
    }

    /// Applies `f` to each whole partition (`Vec<T>`), like Spark's
    /// `mapPartitions`.
    pub fn map_partitions<U, F>(&self, f: F) -> Rdd<U>
    where
        U: Send + Sync + 'static,
        F: Fn(Vec<T>) -> Vec<U> + Send + Sync + 'static,
    {
        let node = Arc::new(MapPartitionsNode::new(
            Arc::new(self.clone()),
            Arc::new(f),
        ));
        Rdd::from_node(self.num_partitions, Arc::clone(&self.ctx), node)
    }

    /// Concatenates the partitions of this RDD and `other`.
    pub fn union(&self, other: &Rdd<T>) -> Rdd<T> {
        let node = Arc::new(UnionNode::new(
            Arc::new(self.clone()),
            Arc::new(other.clone()),
        ));
        let num_partitions = self.num_partitions + other.num_partitions;
        Rdd::from_node(num_partitions, Arc::clone(&self.ctx), node)
    }

    /// Turns each element into `(key, element)`, like Spark's `keyBy`.
    pub fn key_by<K, F>(&self, f: F) -> Rdd<(K, T)>
    where
        K: Send + Sync + 'static,
        F: Fn(&T) -> K + Send + Sync + 'static,
    {
        self.map(move |value| {
            let key = f(&value);
            (key, value)
        })
    }

    /// Returns the distinct elements of this RDD.
    pub fn distinct(&self) -> Rdd<T>
    where
        T: Hash + Eq + 'static,
    {
        self.map(|value| (value.clone(), ()))
            .reduce_by_key(|_, _| ())
            .map(|(key, _)| key)
    }

    // ------------------------------------------------------------------
    // Actions (eager)
    // ------------------------------------------------------------------

    /// Materializes every partition of this RDD.
    pub fn collect_partitions(&self) -> Vec<Vec<T>> {
        self.node.compute(&self.ctx)
    }

    /// Returns all elements, in partition order. The driver-side equivalent
    /// of Spark's `collect`.
    pub fn collect(&self) -> Vec<T> {
        let mut out: Vec<T> = Vec::new();
        for part in self.collect_partitions() {
            out.extend(part);
        }
        out
    }

    /// Number of elements in this RDD.
    pub fn count(&self) -> usize {
        let mut total = 0usize;
        for part in self.collect_partitions() {
            total += part.len();
        }
        total
    }

    /// First `n` elements, in partition order.
    ///
    /// Unlike Spark, partitions are computed up front by the local scheduler,
    /// so this does not skip later partitions.
    pub fn take(&self, n: usize) -> Vec<T> {
        self.collect().into_iter().take(n).collect()
    }

    /// The first element, if any.
    pub fn first(&self) -> Option<T> {
        self.take(1).into_iter().next()
    }

    /// Aggregates all elements with an associative `f`, without a zero value.
    /// Returns `None` for an empty RDD (Spark's `reduce` throws instead).
    pub fn reduce<F>(&self, f: F) -> Option<T>
    where
        F: Fn(T, T) -> T,
    {
        let mut acc: Option<T> = None;
        for value in self.collect() {
            acc = match acc {
                Some(current) => Some(f(current, value)),
                None => Some(value),
            };
        }
        acc
    }

    /// Like `reduce`, but with an explicit zero value (Spark's `fold`).
    pub fn fold<F>(&self, zero: T, f: F) -> T
    where
        F: Fn(T, T) -> T,
    {
        let mut acc = zero;
        for value in self.collect() {
            acc = f(acc, value);
        }
        acc
    }

    /// Applies `f` to every element, partition by partition, in parallel.
    /// Spark's `foreach`; side effects need their own synchronization.
    pub fn foreach<F>(&self, f: F)
    where
        F: Fn(T) + Send + Sync + 'static,
    {
        let parts = self.collect_partitions();
        parallel_map(parts, self.ctx.workers, move |part| {
            let apply: &F = &f;
            for value in part {
                apply(value);
            }
        });
    }
}

/// Pair RDD operations, analogous to Spark's `PairRDDFunctions`.
impl<K, V> Rdd<(K, V)>
where
    K: Clone + Hash + Eq + Send + Sync + 'static,
    V: Clone + Send + Sync + 'static,
{
    /// Repartitions a pair RDD into `num_partitions` hash partitions.
    pub fn partition_by(&self, num_partitions: usize) -> Rdd<(K, V)> {
        let num_partitions = if num_partitions == 0 { 1 } else { num_partitions };
        let node = Arc::new(PartitionByNode::new(
            Arc::new(self.clone()),
            num_partitions,
        ));
        Rdd::from_node(num_partitions, Arc::clone(&self.ctx), node)
    }

    /// Groups values by key across the whole RDD.
    pub fn group_by_key(&self) -> Rdd<(K, Vec<V>)> {
        let num_partitions = self.ctx.workers;
        let node = Arc::new(GroupByKeyNode::new(
            Arc::new(self.clone()),
            num_partitions,
        ));
        Rdd::from_node(num_partitions, Arc::clone(&self.ctx), node)
    }

    /// Combines values per key with `f`. Uses `default_parallelism` partitions
    /// and performs map-side combining before the shuffle.
    pub fn reduce_by_key<F>(&self, f: F) -> Rdd<(K, V)>
    where
        F: Fn(V, V) -> V + Send + Sync + 'static,
    {
        let num_partitions = self.ctx.workers;
        let node = Arc::new(ReduceByKeyNode::new(
            Arc::new(self.clone()),
            num_partitions,
            Arc::new(f),
        ));
        Rdd::from_node(num_partitions, Arc::clone(&self.ctx), node)
    }

    /// Inner join with another pair RDD on key. Both sides are shuffled with
    /// the same hash partitioner.
    pub fn join<W>(&self, other: &Rdd<(K, W)>) -> Rdd<(K, (V, W))>
    where
        W: Clone + Send + Sync + 'static,
    {
        let num_partitions = self.ctx.workers;
        let node = Arc::new(JoinNode::new(
            Arc::new(self.clone()),
            Arc::new(other.clone()),
            num_partitions,
        ));
        Rdd::from_node(num_partitions, Arc::clone(&self.ctx), node)
    }

    /// Collects the pairs into a map. If a key is duplicated the last value
    /// in partition order wins.
    pub fn collect_as_map(&self) -> HashMap<K, V> {
        let mut map: HashMap<K, V> = HashMap::new();
        for (key, value) in self.collect() {
            map.insert(key, value);
        }
        map
    }

    /// Counts the occurrences of each key.
    pub fn count_by_key(&self) -> HashMap<K, usize> {
        let mut counts: HashMap<K, usize> = HashMap::new();
        for (key, _) in self.collect() {
            let next = match counts.get(&key) {
                Some(current) => *current + 1,
                None => 1,
            };
            counts.insert(key, next);
        }
        counts
    }
}
