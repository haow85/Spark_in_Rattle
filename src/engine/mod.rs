//! SparkRT execution engine: a small, faithful subset of Spark Core's RDD model.
//!
//! The engine is written in Rattle's Rust dialect (`.rs` files). The same files
//! are also valid input for rustc, which is how they are exercised locally.

// The engine is a library-shaped module hosted in a demo binary crate, so
// part of its public API is only referenced by tests or by downstream demos.
// Rattle erases lint attributes in `.rs` files.
#![allow(dead_code)]

mod compat;
mod context;
mod hash;
mod narrow;
mod node;
mod rdd;
mod shuffle;

#[cfg(test)]
mod tests;

pub use context::SparkContext;
pub use rdd::Rdd;
