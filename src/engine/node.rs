//! The contract every node in an RDD lineage implements.

use crate::engine::context::ExecContext;

/// A node in the RDD DAG.
///
/// Every node materializes all of its partitions in one call. Narrow nodes
/// map over the partitions of their parent; wide nodes (shuffle boundaries)
/// exchange data between partitions inside `compute`.
pub(crate) trait Node<T>: Send + Sync {
    fn compute(&self, ctx: &ExecContext) -> Vec<Vec<T>>;

    /// Human-readable description of the lineage, used by `Rdd::explain`.
    fn explain(&self) -> String;
}
