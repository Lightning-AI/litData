//! LDV2: Unified Multimodal Storage, Snapshot, and Data-Delivery Engine.
//!
//! Implements RFC 0001 (Rev 9) normative contracts:
//! - Contract 1 (`format`, `crypto`, `codecs`, `writer`, `reader`): `.ld2` / `.col.ld2` binary file format
//! - Contract 2 (`manifest`): `LDSM`, `LDPG`, and `LDSV` binary schemas & content addressing
//! - Contract 3 (`planner`): Cloud Range Planner with post-coalescing collapse ratio `R`

pub mod cache;
pub mod codecs;
pub mod crypto;
pub mod format;
pub mod manifest;
pub mod planner;
pub mod reader;
pub mod store;
pub mod writer;

#[cfg(feature = "python")]
pub mod py_bindings;

#[cfg(test)]
mod tests;
