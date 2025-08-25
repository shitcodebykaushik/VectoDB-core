//! VectoDB Core Library
//!
//! This crate contains the fundamental data structures and algorithms
//! for the VectoDB vector database engine.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;

pub mod distance;
pub mod search;
pub mod storage;
pub mod vector;

pub use distance::*;
pub use search::*;
pub use storage::*;
pub use vector::*;

pub type VectorId = u64;
pub type Timestamp = u64;

#[derive(Error, Debug)]
pub enum VectoDBError {
    #[error("Vector not found with ID: {id}")]
    VectorNotFound { id: VectorId },

    #[error("Invalid vector dimension: expected {expected}, got {actual}")]
    InvalidDimension { expected: usize, actual: usize },

    #[error("Invalid vector data: {reason}")]
    InvalidVectorData { reason: String },

    #[error("Storage error: {message}")]
    StorageError { message: String },

    #[error("Search error: {message}")]
    SearchError { message: String },
}

pub type Result<T> = std::result::Result<T, VectoDBError>;
// ...existing code...

// ...existing code...

#[cfg(test)]
mod tests {
    mod test_01;
}