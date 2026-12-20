# SparkRT — Apache Spark Core rewritten in Rattle

> **Scope first:** this is **not** a full rewrite of Apache Spark, and no single workspace session could produce one. Apache Spark is a multi-million-line Scala/JVM distributed computing platform spanning Spark Core, Spark SQL (Catalyst optimizer + Tungsten execution engine), Structured Streaming, MLlib, GraphX, cluster managers, and the RPC layer.
>
> SparkRT is a from-scratch implementation of **Spark Core's RDD execution kernel subset**, written in [Rattle](https://github.com/anthropics/rattle) — Anthropic's Rust-like, dependently-typed systems language open-sourced on 2026-12-17 — together with a runnable demo and behavioural tests.

## Project status and honest caveats

- Rattle is a research preview: x86-64 Linux only (with AVX2), bootstrapping the compiler needs roughly 32 GiB of RAM, 4–6 hours, and ~10 GB of disk, and it is explicitly not recommended for production.
- The development machine for this project is Windows (16 GiB RAM, no WSL/Docker), so the **Rattle toolchain cannot be built locally**.
- SparkRT therefore uses Rattle's **Rust dialect** (`.rs` files, which implicitly carry `#![dialect(Rust)]`). The same sources are a valid Rattle crate and are also plain Rust, so every test and demo below was actually executed with `cargo`/rustc 1.99.1.
- **Rattle-side compilation and memory-safety verdicts have not been run against a real Rattle toolchain yet.** The Rust-dialect sources, [BUILD.bazel](BUILD.bazel), and `crate_features = ["rattle"]` are prepared according to the official docs and are ready for a Linux + Rattle environment.

## What is implemented

### Transformations (lazy; they only extend the RDD lineage)

| API | Dependency | Description |
|---|---|---|
| `SparkContext::parallelize(data, num_slices)` | source | Splits data into contiguous slices using Spark's `ParallelCollectionRDD` formula |
| `Rdd::map(f)` | narrow | Element-wise mapping; partition count unchanged |
| `Rdd::filter(f)` | narrow | Predicate filtering; partition count unchanged |
| `Rdd::flat_map(f)` | narrow | Expands each element into a sequence and concatenates |
| `Rdd::map_partitions(f)` | narrow | Runs `f` once per whole partition (like Spark's per-partition setup) |
| `Rdd::union(&other)` | narrow | Concatenates the partitions of two RDDs |
| `Rdd::key_by(f)` | narrow | Attaches a key to each element, producing a pair RDD `(K, T)` |
| `Rdd::partition_by(n)` | wide (shuffle) | Repartitions pairs by key hash (HashPartitioner) |
| `Rdd::group_by_key()` | wide (shuffle) | Groups all values per key into `(K, Vec<V>)` |
| `Rdd::reduce_by_key(f)` | wide (shuffle) | Combines values per key **with map-side combining** before the shuffle |
| `Rdd::join(&other)` | wide (shuffle) | Inner join of two pair RDDs on key, shuffling both sides with the same partitioner |
| `Rdd::distinct()` | wide (shuffle) | Deduplicates via `reduce_by_key` |

### Actions (trigger lineage evaluation)

| API | Description |
|---|---|
| `collect()` / `collect_partitions()` | Collect all elements / keep partition structure |
| `count()` | Total number of elements |
| `take(n)` / `first()` | First `n` elements / first element |
| `reduce(f)` / `fold(zero, f)` | Aggregation (`reduce` returns `None` on an empty RDD; `fold` returns the zero value) |
| `foreach(f)` | Runs a side effect per partition in parallel |
| `collect_as_map()` / `count_by_key()` | Driver-side actions on pair RDDs |

### Runtime

- **Lazy lineage DAG**: `Rdd<T>` holds `Arc<dyn Node<T>>`. Transformations only append nodes; actions evaluate the lineage recursively. Repeated actions recompute upstream nodes, matching an uncached Spark RDD.
- **Narrow-dependency pipelining**: `map`/`filter`/`flat_map`/`map_partitions` pipeline inside each partition without a shuffle.
- **Two-phase local shuffle**: wide nodes first bucket every map partition (`[map_part][reduce_part]`), then transpose the buckets into reduce-side inputs. The semantics mirror Spark's ShuffleMapStage → ResultStage; only the data exchange stays in-process memory.
- **Partition-level parallel scheduling**: within a stage, partitions run on `std::thread::spawn` workers and are joined back in partition order, so output stays deterministic.
- **Stable hash partitioning**: a small FNV-1a `Hasher` implementation avoids depending on `DefaultHasher`, which is not guaranteed stable across Rust releases.
- **Inspectable lineage**: `Rdd::explain()` prints strings such as `ReduceByKey[4](Map(FlatMap(ParallelCollection[4])))`.

## Quick start

### Local verification (cargo; all green on the current machine)

```sh
cargo test     # 18 tests, all passing
cargo run      # runs the WordCount and reduceByKey + join demos
```

Sample `cargo run` output:

```
SparkRT: Spark Core RDD subset in Rattle's Rust dialect
[SparkRT WordCount] default parallelism = 4
[word count] lineage: ReduceByKey[4](Map(FlatMap(ParallelCollection[4])))
[word count] hello    3
[word count] rattle   2
...
[join] lineage: Map(Join[3](ReduceByKey[3](ParallelCollection[3]), ParallelCollection[2]))
[join] user=1 name=alice  total=160.50
[join] user=2 name=bob    total=80.50
[join] user=3 name=carol  total=10.00
```

### Building with the Rattle compiler (x86-64 Linux + a built Rattle toolchain)

All sources are `.rs` files (Rust dialect) with crate root `src/main.rs`. [BUILD.bazel](BUILD.bazel) is already provided:

```python
load("@rattle//bazel:rules.bzl", "rattle_binary")

rattle_binary(
    name = "spark_rt",
    deps = ["@rattle//library/std"],
    crate_features = ["rattle"],
)
```

1. Build the Rattle compiler as described in the official `rattle/README.md` (bootstrapping needs 32 GiB RAM and takes 4–6 hours).
2. Following the official `rattle/tests/outside/MODULE.bazel`, add `@rattle` to a Bazel module via `local_path_override`.
3. Run `bazel build --output_groups=code //:spark_rt` to produce the executable, or build directly with the compiled `rattle` binary (`rattle build --unproved ...`; see the official "Building without proofs" section for the arguments).
4. Run the resulting binary to execute the two demos in `main.rs`.

`crate_features = ["rattle"]` only affects the thread `join` adapter in [src/engine/compat.rs](src/engine/compat.rs): rustc's `JoinHandle::join` returns `Result<T, _>`, while Rattle's returns `T`. Everything else is shared between the two toolchains.

## Architecture and source map

| File | Spark concept it corresponds to |
|---|---|
| [src/engine/context.rs](src/engine/context.rs) | `SparkContext` (driver entry point, default parallelism, `parallelize`) |
| [src/engine/rdd.rs](src/engine/rdd.rs) | `RDD` / `PairRDDFunctions` transformations and actions |
| [src/engine/node.rs](src/engine/node.rs) | Lineage node contract (`compute` + `explain`) |
| [src/engine/narrow.rs](src/engine/narrow.rs) | Narrow dependencies: `ParallelCollectionRDD`, `MapPartitionsRDD`, `UnionRDD` |
| [src/engine/shuffle.rs](src/engine/shuffle.rs) | Wide dependencies: `ShuffledRDD`, `reduceByKey` (with map-side combine), `groupByKey`, `join` |
| [src/engine/hash.rs](src/engine/hash.rs) | `HashPartitioner` and stable hashing |
| [src/engine/compat.rs](src/engine/compat.rs) | Partition-level parallel task execution + rustc/Rattle thread API adapter |
| [src/engine/tests.rs](src/engine/tests.rs) | 18 behavioural tests |
| [src/main.rs](src/main.rs) | WordCount and aggregation + join demo driver |

## Major gaps compared to Apache Spark

- **Local mode only**: no standalone/YARN/Kubernetes cluster manager, no separate Driver/Executor processes, no RPC, serialization, or cross-machine shuffle service. Shuffle data is relayed only in the current process's memory.
- **No full scheduler or fault tolerance**: no DAGScheduler stage splitting or TaskSet management, no retries, speculative execution, checkpoints, `cache`/`persist`, broadcast variables, or accumulators. Lineage is a recursive evaluation expression, so repeated actions recompute upstream RDDs.
- **No Tungsten**: no off-heap memory management, whole-stage code generation, or spill mechanism. All partition data lives in in-memory `Vec`s.
- **No upper-layer ecosystem**: no Spark SQL / DataFrame / Dataset / Catalyst, Structured Streaming, MLlib, or GraphX.
- **API simplifications**:
  - `Rdd<T>` is a typed generic (rather than JVM type erasure); elements must be `Clone + Send + Sync + 'static`, and data is cloned when actions materialize it.
  - `take(n)` materializes all partitions locally before truncating, rather than Spark's distributed incremental sampling.
  - `group_by_key`/`reduce_by_key`/`join` default to `default_parallelism` output partitions; `join` shuffles both sides every time and does not reuse an identical partitioner.
  - Missing common operators include `sortByKey`, `repartition`, `coalesce`, `sample`, `cartesian`, `cogroup`, `leftOuterJoin`, `aggregateByKey`, `saveAsTextFile`, `textFile`, and more.
- **Formal verification**: the project uses Rattle's Rust dialect, which gives only the memory-safety layer. There are no `requires`/`ensures` contracts, AnTT specifications, or proofs; distributed correctness properties (e.g. exactly-once shuffle, associativity requirements of combiners) are not formalized.

## Verification status

- `cargo test`: **18 passed, 0 failed** (rustc 1.99.1, Windows x86-64). Coverage includes the slicing formula, edge cases (empty data, more slices than elements, zero slices), the narrow-dependency pipeline, `map_partitions` semantics, `key_by`, cross-partition `group_by_key`, two-phase map/reduce aggregation in `reduce_by_key`, hash-bucket assertions for `partition_by`, `join` with duplicate keys on both sides, `join` with an empty input, `distinct`, all actions, deterministic repeated actions (4 threads), the single-worker path, and `explain()` output.
- `cargo run`: both demos succeed; see the output above.
- **Rattle compiler verification/proofs: not executed** (the x86-64 Linux-only Rattle toolchain cannot be built on this machine). The `.rs` dialect sources, `BUILD.bazel`, and `crate_features = ["rattle"]` are prepared per the official documentation and await a Linux + Rattle environment.
