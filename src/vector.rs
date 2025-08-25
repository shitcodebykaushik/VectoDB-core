//! Vector data structures and operations

use crate::{Result, Timestamp, VectoDBError, VectorId};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A metadata value that can be stored with a vector
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum MetadataValue {
    String(String),
    Integer(i64),
    Float(f64),
    Boolean(bool),
    Array(Vec<MetadataValue>),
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
                reason: "Vector cannot be empty".to_string(),
            });
        }

        for (i, &value) in self.data.iter().enumerate() {
            if !value.is_finite() {
                return Err(VectoDBError::InvalidVectorData {
                    reason: format!("Invalid Value at index {}: {}", i, value),
                });
            }
        }

        Ok(())
    }

    pub fn update_data(&mut self, new_data: Vec<f32>) -> Result<()> {
        if new_data.len() != self.data.len() {
            return Err(VectoDBError::InvalidDimension {
                expected: self.data.len(),
                actual: new_data.len(),
            });
        }

        self.data = new_data;
        self.updated_at = current_timestamp();
        self.validate()
    }

    pub fn update_metadata(&mut self, new_metadata: Metadata) {
        self.metadata = Some(new_metadata);
        self.updated_at = current_timestamp();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_creation() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let vector = VectorRecord::new(1, data.clone());

        assert_eq!(vector.id, 1);
        assert_eq!(vector.data, data);
        assert_eq!(vector.dimensions(), 5);
        assert!(vector.metadata.is_none());
    }

    #[test]
    fn test_vector_validation() {
        let mut vector = VectorRecord::new(1, vec![1.0, 2.0, 3.0]);
        assert!(vector.validate().is_ok());

        // Test invalid data
        vector.data = vec![1.0, f32::NAN, 3.0];
        assert!(vector.validate().is_err());

        vector.data = vec![1.0, f32::INFINITY, 3.0];
        assert!(vector.validate().is_err());
    }

    #[test]
    fn test_vector_update() {
        let mut vector = VectorRecord::new(1, vec![1.0, 2.0, 3.0]);

        // Valid update
        assert!(vector.update_data(vec![4.0, 5.0, 6.0]).is_ok());
        assert_eq!(vector.data, vec![4.0, 5.0, 6.0]);

        // Invalid dimension update
        assert!(vector.update_data(vec![1.0, 2.0]).is_err());
    }
}
