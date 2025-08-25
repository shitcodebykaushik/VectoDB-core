
//! Search implementations for vector similarity queries

use crate::{
    distance::DistanceMetric,
    vector::VectorRecord,
    Result, VectoDBError,
};
use std::cmp::Ordering;

/// Search options for configuring vector queries
#[derive(Debug, Clone)]
pub struct SearchOptions {
    /// Maximum number of results to return
    pub limit: usize,
    /// Distance metric to use for similarity
    pub metric: DistanceMetric,
    /// Optional minimum similarity threshold
    pub min_score: Option<f32>,
    /// Whether to sort results by distance (ascending)
    pub sort: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            limit: 10,
            metric: DistanceMetric::Cosine,
            min_score: None,
            sort: true,
        }
    }
}

/// A search result with its distance score
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub vector_id: u64,
    pub distance: f32,
    pub metadata: Option<crate::vector::Metadata>,
}

impl PartialOrd for SearchResult {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.distance.partial_cmp(&other.distance)
    }
}

impl PartialEq for SearchResult {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

/// Perform k-nearest neighbor search
pub fn knn_search(
    query: &[f32],
    vectors: &[VectorRecord],
    options: &SearchOptions,
) -> Result<Vec<SearchResult>> {
    if query.is_empty() {
        return Err(VectoDBError::InvalidVectorData {
            reason: "Query vector cannot be empty".to_string(),
        });
    }

    let mut results: Vec<SearchResult> = vectors
        .iter()
        .filter_map(|v| {
            let distance = crate::distance::calculate_distance(
                query,
                &v.data,
                options.metric,
            ).ok()?;

            // Apply minimum score filter if specified
            if let Some(min_score) = options.min_score {
                if distance > min_score {
                    return None;
                }
            }

            Some(SearchResult {
                vector_id: v.id,
                distance,
                metadata: v.metadata.clone(),
            })
        })
        .collect();

    // Sort results by distance if requested
    if options.sort {
        results.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    }

    // Apply result limit
    Ok(results.into_iter().take(options.limit).collect())
}

/// Perform radius search (find all vectors within a distance threshold)
pub fn radius_search(
    query: &[f32],
    vectors: &[VectorRecord],
    radius: f32,
    metric: DistanceMetric,
) -> Result<Vec<SearchResult>> {
    let mut results: Vec<SearchResult> = Vec::new();

    for vector in vectors {
        let distance = crate::distance::calculate_distance(
            query,
            &vector.data,
            metric,
        )?;

        if distance <= radius {
            results.push(SearchResult {
                vector_id: vector.id,
                distance,
                metadata: vector.metadata.clone(),
            });
        }
    }

    results.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::VectorRecord;

    #[test]
    fn test_knn_search() {
        let vectors = vec![
            VectorRecord::new(1, vec![1.0, 0.0]),
            VectorRecord::new(2, vec![0.0, 1.0]),
            VectorRecord::new(3, vec![0.5, 0.5]),
        ];

        let query = vec![1.0, 0.0];
        let options = SearchOptions {
            limit: 2,
            metric: DistanceMetric::Cosine,
            ..Default::default()
        };

        let results = knn_search(&query, &vectors, &options).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].vector_id, 1);
    }

    #[test]
    fn test_radius_search() {
        let vectors = vec![
            VectorRecord::new(1, vec![1.0, 0.0]),
            VectorRecord::new(2, vec![0.0, 1.0]),
            VectorRecord::new(3, vec![0.5, 0.5]),
        ];

        let query = vec![1.0, 0.0];
        let results = radius_search(
            &query,
            &vectors,
            0.5,
            DistanceMetric::Cosine
        ).unwrap();

        assert!(!results.is_empty());
        assert!(results[0].distance <= 0.5);
    }
}