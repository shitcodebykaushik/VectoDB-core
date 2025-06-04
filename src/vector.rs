//! Vector data structures and operations

use crate::{Result, VectoDBError, VectorId, Timestamp};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A metadata value that can be stored with a vector
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum MetadataValue {
    String(String),
    Integer(i64),
    Float(f64),
    Boolean(bool),
    Array(Vec<MetadataValue>)
}

pub type Metadata = HashMap<String, MetadataValue>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorRecord {
    pub id: VectorId,
    pub data: Vec<f32>,
    pub metadata: Option<Metadata>,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
}

fn current_timestamp() -> Timestamp {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

impl VectorRecord {
    pub fn new(id: VectorId, data: Vec<f32>) -> Self {
        let now = current_timestamp();
        Self {
            id,
            data,
            metadata: None,
            created_at: now,
            updated_at: now,
        }
    }

    pub fn new_with_metadata(id: VectorId, data: Vec<f32>, metadata: Metadata) -> Self {
        let now = current_timestamp();
        Self {
            id,
            data,
            metadata: Some(metadata),
            created_at: now,
            updated_at: now,
        }
    }

    pub fn dimensions(&self) -> usize {
        self.data.len()
    }

    pub fn validate(&self) -> Result<()> {
        if self.data.is_empty() {
            return Err(VectoDBError::InvalidVectorData {
                reason: "Vector cannot be empty".to_string()
            })
        }

        for (i, &value) in self.data.iter().enumerate() {
            if !value.is_finite() {
                return Err(VectoDBError::InvalidVectorData {
                    reason: format!("Invalid Value at index {}: {}", i, value)
                })  
            }
        }
        
        Ok(())
    }
}
