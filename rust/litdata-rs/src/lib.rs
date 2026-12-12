//! `litdata._litdata_rs`: GIL-free Rust storage and acceleration engine bundled in `Lightning-AI/litdata`.
//!
//! Exports:
//! - Component #1 (`chunk_reader`): `ChunkReader`, `read_tokens_batch_into`, `read_tokens_batch`,
//!   `read_pytree_batch_into`, `read_pytree_items`, `evict_chunk`, `clear_chunk_cache`
//! - Component #2 (`packer`, `lanes`): `RustSequencePacker`, `feistel_permute`,
//!   `feistel_permute_inverse`, `feistel_permute_batch`, `feistel_permute_range`
//! - Component #3 (`ingest`): `write_chunks_from_tar`, `write_chunks_from_files`,
//!   `read_tar_entries_parallel`

pub mod chunk_reader;
pub mod ingest;
pub mod lanes;
pub mod ldv2;
pub mod packer;
#[cfg(feature = "python")]
mod pybuf;
pub mod serializers;

#[cfg(feature = "python")]
mod py_module {
    use super::*;
    use pyo3::prelude::*;

    #[pyfunction]
    fn version() -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    #[pyfunction]
    fn rayon_num_threads() -> usize {
        crate::ldv2::ldv2_rayon_pool().current_num_threads()
    }

    #[pymodule(name = "_litdata_rs", gil_used = false)]
    fn _litdata_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(version, m)?)?;
        m.add_function(wrap_pyfunction!(rayon_num_threads, m)?)?;

        // Component #1: Chunk reader + batch packer
        m.add_class::<chunk_reader::py_bindings::PyChunkReader>()?;
        m.add_function(wrap_pyfunction!(
            chunk_reader::py_bindings::read_tokens_batch_into,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(
            chunk_reader::py_bindings::read_tokens_batch,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(
            chunk_reader::py_bindings::read_pytree_batch_into,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(
            chunk_reader::py_bindings::read_pytree_items,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(chunk_reader::py_bindings::evict_chunk, m)?)?;
        m.add_function(wrap_pyfunction!(
            chunk_reader::py_bindings::clear_chunk_cache,
            m
        )?)?;

        // Component #2A: Online sequence packer
        m.add_class::<packer::py_bindings::RustSequencePacker>()?;

        // Component #2B: Feistel lane permutation
        m.add_function(wrap_pyfunction!(lanes::py_bindings::feistel_permute, m)?)?;
        m.add_function(wrap_pyfunction!(
            lanes::py_bindings::feistel_permute_inverse,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(
            lanes::py_bindings::feistel_permute_batch,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(
            lanes::py_bindings::feistel_permute_range,
            m
        )?)?;

        // Component #3: Parallel tar & small-file ingestion
        m.add_function(wrap_pyfunction!(
            ingest::py_bindings::write_chunks_from_tar,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(
            ingest::py_bindings::write_chunks_from_files,
            m
        )?)?;
        m.add_function(wrap_pyfunction!(
            ingest::py_bindings::read_tar_entries_parallel,
            m
        )?)?;

        // LDV2 Storage Engine (Contracts 1, 2, 3)
        ldv2::py_bindings::register_ldv2_module(m)?;

        // High-ROI Rust Serializer Accelerations
        serializers::py_bindings::register_serializers_module(m)?;

        Ok(())
    }
}
