//! Declarative model-family registry.
//!
//! Describes each architecture once — config metadata namespace, GGUF tensor
//! name templates, and capability flags — so a single generic engine can
//! resolve the weights and config of many model families.

pub mod spec;
pub mod tensors;

#[cfg(test)]
mod tests;

pub use spec::{
    config_keys, is_supported, lookup, supported_families, ArchSpec, AttentionStyle, TensorNames,
    CONFIG_FIELDS, FAMILIES,
};
pub use tensors::{resolve, CORE_ROLES, EXPERT_ROLES};
