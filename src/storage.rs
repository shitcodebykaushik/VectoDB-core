
use crate::{
    vector::VectorRecord,
    Result, VectoDBError,
    VectorId,
};
use std::{
    collections::HashMap,
    sync::RwLock,
};

/// In-memory storage for vectors
pub struct VectorStore {
    vectors: RwLock<HashMap<VectorId, VectorRecord>>,
    dimension: usize,
}

impl VectorStore {
    /// Create a new vector store with specified dimension
    pub fn new(dimension: usize) -> Self {
        Self {
            vectors: RwLock::new(HashMap::new()),
            dimension,
        }
    }

    /// Insert a vector into storage
    pub fn insert(&self, vector: VectorRecord) -> Result<()> {
        if vector.data.len() != self.dimension {
            return Err(VectoDBError::InvalidDimension {
                expected: self.dimension,
                actual: vector.data.len(),
            });
        }

        let mut vectors = self.vectors.write().unwrap();
        vectors.insert(vector.id, vector);
        Ok(())
    }

    /// Retrieve a vector by ID
    pub fn get(&self, id: VectorId) -> Result<VectorRecord> {
        let vectors = self.vectors.read().unwrap();
        vectors
            .get(&id)
            .cloned()
            .ok_or(VectoDBError::VectorNotFound { id })
    }

    /// Remove a vector by ID
    pub fn delete(&self, id: VectorId) -> Result<()> {
        let mut vectors = self.vectors.write().unwrap();
        vectors
            .remove(&id)
            .ok_or(VectoDBError::VectorNotFound { id })
            .map(|_| ())
    }

    /// Get all stored vectors
    pub fn list(&self) -> Vec<VectorRecord> {
        let vectors = self.vectors.read().unwrap();
        vectors.values().cloned().collect()
    }

    /// Get the number of stored vectors
    pub fn len(&self) -> usize {
        let vectors = self.vectors.read().unwrap();
        vectors.len()
    }

    /// Check if the store is empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_storage() -> Result<()> {
        let store = VectorStore::new(3);
        
        // Test insertion
        let vector = VectorRecord::new(1, vec![1.0, 2.0, 3.0]);
        store.insert(vector.clone())?;
        assert_eq!(store.len(), 1);

        // Test retrieval
        let retrieved = store.get(1)?;
        assert_eq!(retrieved.data, vec![1.0, 2.0, 3.0]);

        // Test deletion
        store.delete(1)?;
        assert!(store.is_empty());

        Ok(())
    }

    #[test]
    fn test_dimension_validation() {
        let store = VectorStore::new(2);
        let vector = VectorRecord::new(1, vec![1.0, 2.0, 3.0]);
        
        assert!(store.insert(vector).is_err());
    }
}