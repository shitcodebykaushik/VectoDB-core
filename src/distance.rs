//! Distance metrics for vector similarity calculations

use crate::Result;

/// Different ways to measure distance/similarity between vectors
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMetric {
    /// Cosine similarity (good for semantic embeddings)
    Cosine,
    /// Dot product (fast, good for normalized vectors)
    DotProduct,
    /// Euclidean distance (L2 norm, geometric distance)
    Euclidean,
    /// Manhattan distance (L1 norm, city block distance)
    Manhattan,
}

/// Calculate distance between two vectors using the specified metric
pub fn calculate_distance(
    vector_a: &[f32],
    vector_b: &[f32],
    metric: DistanceMetric,
) -> Result<f32> {
    // Vectors must have the same dimensions
    if vector_a.len() != vector_b.len() {
        return Err(crate::VectoDBError::InvalidDimension {
            expected: vector_a.len(),
            actual: vector_b.len(),
        });
    }

    let distance = match metric {
        DistanceMetric::Cosine => cosine_distance(vector_a, vector_b),
        DistanceMetric::DotProduct => dot_product(vector_a, vector_b),
        DistanceMetric::Euclidean => euclidean_distance(vector_a, vector_b),
        DistanceMetric::Manhattan => manhattan_distance(vector_a, vector_b),
    };

    Ok(distance)
}

/// Calculate cosine distance (1 - cosine similarity)
/// Lower values mean more similar vectors
fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let dot_product = dot_product(a, b);
    let norm_a = vector_norm(a);
    let norm_b = vector_norm(b);

    // Handle zero vectors
    if norm_a == 0.0 || norm_b == 0.0 {
        return 1.0; // Maximum distance
    }

    let cosine_similarity = dot_product / (norm_a * norm_b);
    1.0 - cosine_similarity
}

/// Calculate dot product between two vectors
/// Higher values mean more similar vectors (for normalized vectors)
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| x * y)
        .sum()
}

/// Calculate Euclidean distance (L2 norm)
/// Lower values mean more similar vectors
fn euclidean_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        .sqrt()
}

/// Calculate Manhattan distance (L1 norm)
/// Lower values mean more similar vectors
fn manhattan_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .sum()
}

/// Calculate the L2 norm (magnitude) of a vector
fn vector_norm(vector: &[f32]) -> f32 {
    vector.iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dot_product() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];

        let result = dot_product(&a, &b);
        assert_eq!(result, 32.0); // 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
    }

    #[test]
    fn test_euclidean_distance() {
        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];

        let result = euclidean_distance(&a, &b);
        assert_eq!(result, 5.0); // sqrt(3^2 + 4^2) = sqrt(9 + 16) = sqrt(25) = 5
    }

    #[test]
    fn test_cosine_distance() {
        let a = vec![1.0, 0.0];
        let b = vec![1.0, 0.0];

        let result = cosine_distance(&a, &b);
        assert!((result - 0.0).abs() < 0.001); // Same vectors should have 0 distance
    }

    #[test]
    fn test_manhattan_distance() {
        let a = vec![1.0, 2.0];
        let b = vec![4.0, 6.0];

        let result = manhattan_distance(&a, &b);
        assert_eq!(result, 7.0); // |1-4| + |2-6| = 3 + 4 = 7
    }
}