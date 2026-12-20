//! SparkContext / execution context: where every RDD lineage starts.

use std::sync::Arc;

use crate::engine::narrow::{split_evenly, ParallelCollectionNode};
use crate::engine::node::Node;
use crate::engine::rdd::Rdd;

/// Runtime settings shared by every RDD created from a `SparkContext`.
#[derive(Debug)]
pub struct ExecContext {
    pub(crate) workers: usize,
}

/// Entry point into SparkRT, analogous to `org.apache.spark.SparkContext`.
///
/// A single context plays the role of both the driver (building the RDD
/// lineage) and the local scheduler (executing tasks on `workers` threads).
#[derive(Debug)]
pub struct SparkContext {
    app_name: String,
    ctx: Arc<ExecContext>,
}

impl SparkContext {
    /// Creates a context with four worker threads.
    pub fn new(app_name: &str) -> SparkContext {
        SparkContext::with_parallelism(app_name, 4)
    }

    /// Creates a context with the requested number of worker threads.
    pub fn with_parallelism(app_name: &str, workers: usize) -> SparkContext {
        let workers = if workers == 0 { 1 } else { workers };
        SparkContext {
            app_name: app_name.to_string(),
            ctx: Arc::new(ExecContext { workers }),
        }
    }

    pub fn app_name(&self) -> &str {
        &self.app_name
    }

    /// The default parallelism: number of worker threads and, unless stated
    /// otherwise, the number of partitions produced by a shuffle.
    pub fn default_parallelism(&self) -> usize {
        self.ctx.workers
    }

    /// Distributes `data` over `num_slices` contiguous partitions.
    ///
    /// Entries are sliced the same way Spark's `ParallelCollectionRDD` does:
    /// partition `i` gets `[i * n / slices, (i + 1) * n / slices)`.
    /// A zero slice count is treated as one.
    pub fn parallelize<T>(&self, data: Vec<T>, num_slices: usize) -> Rdd<T>
    where
        T: Clone + Send + Sync + 'static,
    {
        let partitions = split_evenly(data, num_slices);
        let num_partitions = partitions.len();
        let node: Arc<dyn Node<T>> = Arc::new(ParallelCollectionNode::new(partitions));
        Rdd::from_node(num_partitions, Arc::clone(&self.ctx), node)
    }
}
