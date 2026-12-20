//! Narrow dependencies: every output partition depends on at most one parent
//! partition, so they pipeline inside a stage without a shuffle.

use std::marker::PhantomData;
use std::sync::Arc;

use crate::engine::compat::parallel_map;
use crate::engine::context::ExecContext;
use crate::engine::node::Node;
use crate::engine::rdd::Rdd;

/// Splits `data` into `num_slices` contiguous, nearly even partitions.
pub(crate) fn split_evenly<T>(data: Vec<T>, num_slices: usize) -> Vec<Vec<T>> {
    let n = data.len();
    let slices = if num_slices == 0 { 1 } else { num_slices };
    let mut partitions: Vec<Vec<T>> = Vec::with_capacity(slices);
    let mut iter = data.into_iter();
    for i in 0..slices {
        let start = i * n / slices;
        let end = (i + 1) * n / slices;
        let mut part: Vec<T> = Vec::with_capacity(end - start);
        for _ in 0..(end - start) {
            match iter.next() {
                Some(value) => part.push(value),
                None => break,
            }
        }
        partitions.push(part);
    }
    partitions
}

/// Source node: an in-memory dataset already divided into slices.
pub(crate) struct ParallelCollectionNode<T> {
    partitions: Vec<Vec<T>>,
}

impl<T> ParallelCollectionNode<T> {
    pub(crate) fn new(partitions: Vec<Vec<T>>) -> ParallelCollectionNode<T> {
        ParallelCollectionNode { partitions }
    }
}

impl<T: Clone + Send + Sync + 'static> Node<T> for ParallelCollectionNode<T> {
    fn compute(&self, _ctx: &ExecContext) -> Vec<Vec<T>> {
        self.partitions.clone()
    }

    fn explain(&self) -> String {
        format!("ParallelCollection[{}]", self.partitions.len())
    }
}

/// `map(f)`: applies `f` to every element, partition by partition.
pub(crate) struct MapNode<T, U, F> {
    parent: Arc<Rdd<T>>,
    f: Arc<F>,
    marker: PhantomData<fn(T) -> U>,
}

impl<T, U, F> MapNode<T, U, F> {
    pub(crate) fn new(parent: Arc<Rdd<T>>, f: Arc<F>) -> MapNode<T, U, F> {
        MapNode {
            parent,
            f,
            marker: PhantomData,
        }
    }
}

impl<T, U, F> Node<U> for MapNode<T, U, F>
where
    T: Clone + Send + Sync + 'static,
    U: Send + Sync + 'static,
    F: Fn(T) -> U + Send + Sync + 'static,
{
    fn compute(&self, ctx: &ExecContext) -> Vec<Vec<U>> {
        let parent_parts = self.parent.collect_partitions();
        let f = Arc::clone(&self.f);
        parallel_map(parent_parts, ctx.workers, move |part| {
            let f_ref: &F = f.as_ref();
            part.into_iter().map(|value| f_ref(value)).collect::<Vec<U>>()
        })
    }

    fn explain(&self) -> String {
        format!("Map({})", self.parent.explain())
    }
}

/// `filter(f)`: keeps elements for which `f` returns true.
pub(crate) struct FilterNode<T, F> {
    parent: Arc<Rdd<T>>,
    f: Arc<F>,
}

impl<T, F> FilterNode<T, F> {
    pub(crate) fn new(parent: Arc<Rdd<T>>, f: Arc<F>) -> FilterNode<T, F> {
        FilterNode { parent, f }
    }
}

impl<T, F> Node<T> for FilterNode<T, F>
where
    T: Clone + Send + Sync + 'static,
    F: Fn(&T) -> bool + Send + Sync + 'static,
{
    fn compute(&self, ctx: &ExecContext) -> Vec<Vec<T>> {
        let parent_parts = self.parent.collect_partitions();
        let f = Arc::clone(&self.f);
        parallel_map(parent_parts, ctx.workers, move |part| {
            let f_ref: &F = f.as_ref();
            let mut kept: Vec<T> = Vec::new();
            for value in part {
                if f_ref(&value) {
                    kept.push(value);
                }
            }
            kept
        })
    }

    fn explain(&self) -> String {
        format!("Filter({})", self.parent.explain())
    }
}

/// `flat_map(f)`: maps each element to a sequence and concatenates the results.
pub(crate) struct FlatMapNode<T, U, F> {
    parent: Arc<Rdd<T>>,
    f: Arc<F>,
    marker: PhantomData<fn(T) -> U>,
}

impl<T, U, F> FlatMapNode<T, U, F> {
    pub(crate) fn new(parent: Arc<Rdd<T>>, f: Arc<F>) -> FlatMapNode<T, U, F> {
        FlatMapNode {
            parent,
            f,
            marker: PhantomData,
        }
    }
}

impl<T, U, F> Node<U> for FlatMapNode<T, U, F>
where
    T: Clone + Send + Sync + 'static,
    U: Send + Sync + 'static,
    F: Fn(T) -> Vec<U> + Send + Sync + 'static,
{
    fn compute(&self, ctx: &ExecContext) -> Vec<Vec<U>> {
        let parent_parts = self.parent.collect_partitions();
        let f = Arc::clone(&self.f);
        parallel_map(parent_parts, ctx.workers, move |part| {
            let f_ref: &F = f.as_ref();
            let mut out: Vec<U> = Vec::new();
            for value in part {
                out.extend(f_ref(value));
            }
            out
        })
    }

    fn explain(&self) -> String {
        format!("FlatMap({})", self.parent.explain())
    }
}

/// `map_partitions(f)`: runs `f` once per whole partition, like Spark's
/// `mapPartitions`, e.g. to open one connection per partition.
pub(crate) struct MapPartitionsNode<T, U, F> {
    parent: Arc<Rdd<T>>,
    f: Arc<F>,
    marker: PhantomData<fn(T) -> U>,
}

impl<T, U, F> MapPartitionsNode<T, U, F> {
    pub(crate) fn new(parent: Arc<Rdd<T>>, f: Arc<F>) -> MapPartitionsNode<T, U, F> {
        MapPartitionsNode {
            parent,
            f,
            marker: PhantomData,
        }
    }
}

impl<T, U, F> Node<U> for MapPartitionsNode<T, U, F>
where
    T: Clone + Send + Sync + 'static,
    U: Send + Sync + 'static,
    F: Fn(Vec<T>) -> Vec<U> + Send + Sync + 'static,
{
    fn compute(&self, ctx: &ExecContext) -> Vec<Vec<U>> {
        let parent_parts = self.parent.collect_partitions();
        let f = Arc::clone(&self.f);
        parallel_map(parent_parts, ctx.workers, move |part| {
            let f_ref: &F = f.as_ref();
            f_ref(part)
        })
    }

    fn explain(&self) -> String {
        format!("MapPartitions({})", self.parent.explain())
    }
}

/// `union(other)`: partitions of both parents, concatenated.
pub(crate) struct UnionNode<T> {
    left: Arc<Rdd<T>>,
    right: Arc<Rdd<T>>,
}

impl<T> UnionNode<T> {
    pub(crate) fn new(left: Arc<Rdd<T>>, right: Arc<Rdd<T>>) -> UnionNode<T> {
        UnionNode { left, right }
    }
}

impl<T: Clone + Send + Sync + 'static> Node<T> for UnionNode<T> {
    fn compute(&self, _ctx: &ExecContext) -> Vec<Vec<T>> {
        let mut parts = self.left.collect_partitions();
        parts.extend(self.right.collect_partitions());
        parts
    }

    fn explain(&self) -> String {
        format!(
            "Union({}, {})",
            self.left.explain(),
            self.right.explain()
        )
    }
}
