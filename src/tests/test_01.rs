use crate::{
    distance::{self, DistanceMetric},
    vector::VectorRecord,
    Result,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn create_mock_embedding(text: &str) -> Vec<f32> {
        let mut embedding = vec![0.0; 26];
        for c in text.to_lowercase().chars() {
            if c.is_ascii_lowercase() {
                let index = (c as u8 - b'a') as usize;
                embedding[index] += 1.0;
            }
        }
        let sum: f32 = embedding.iter().sum();
        if sum > 0.0 {
            embedding.iter_mut().for_each(|x| *x /= sum);
        }
        embedding
    }

    #[test]
    fn test_document_similarity_cosine() -> Result<()> {
        let documents = vec![
            (1, "Machine learning and AI"),
            (2, "Deep learning neural networks"),
            (3, "Database management systems"),
        ];

        let vectors: Vec<VectorRecord> = documents
            .iter()
            .map(|(id, text)| {
                let embedding = create_mock_embedding(text);
                VectorRecord::new(*id, embedding)
            })
            .collect();

        let query = "Deep learning";
        let query_vec = create_mock_embedding(query);

        let mut results: Vec<(u64, f32)> = vectors
            .iter()
            .map(|v| {
                let dist = distance::calculate_distance(
                    &query_vec,
                    &v.data,
                    DistanceMetric::Cosine,
                )
                .unwrap();
                (v.id, dist)
            })
            .collect();

        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        println!("\nCosine Distance Test");
        println!("Query: {}", query);
        println!("Results (sorted by distance):");
        for (id, dist) in &results {
            println!(
                "Doc {}: '{}' (distance: {:.4})", 
                id,
                documents.iter().find(|(doc_id, _)| doc_id == id).unwrap().1,
                dist
            );
        }

        assert!(
            results[0].0 == 2,
            "Expected doc 2 to be closest for 'Deep learning', but got doc {}", 
            results[0].0
        );
        
        Ok(())
    }

    #[test]
    fn test_document_similarity_euclidean() -> Result<()> {
        let documents = vec![
            (1, "Machine learning and AI"),
            (2, "Deep learning neural networks"),
            (3, "Database management systems"),
        ];

        let vectors: Vec<VectorRecord> = documents
            .iter()
            .map(|(id, text)| {
                let embedding = create_mock_embedding(text);
                VectorRecord::new(*id, embedding)
            })
            .collect();

        let query = "Deep learning";
        let query_vec = create_mock_embedding(query);

        let mut results: Vec<(u64, f32)> = vectors
            .iter()
            .map(|v| {
                let dist = distance::calculate_distance(
                    &query_vec,
                    &v.data,
                    DistanceMetric::Euclidean,
                )
                .unwrap();
                (v.id, dist)
            })
            .collect();

        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        println!("\nEuclidean Distance Test");
        println!("Query: {}", query);
        println!("Results (sorted by distance):");
        for (id, dist) in &results {
            println!(
                "Doc {}: '{}' (distance: {:.4})", 
                id,
                documents.iter().find(|(doc_id, _)| doc_id == id).unwrap().1,
                dist
            );
        }

        assert!(
            results[0].0 == 2,
            "Expected doc 2 to be closest for 'Deep learning', but got doc {}", 
            results[0].0
        );
        
        Ok(())
    }

    #[test]
    fn test_empty_document() -> Result<()> {
        let empty_vec = create_mock_embedding("");
        let normal_vec = create_mock_embedding("test");
        
        let dist = distance::calculate_distance(
            &empty_vec,
            &normal_vec,
            DistanceMetric::Cosine,
        )?;

        assert!(dist.is_finite(), "Distance for empty document should be finite");
        Ok(())
    }

    #[test]
    fn test_identical_documents() -> Result<()> {
        let text = "Machine learning";
        let vec1 = create_mock_embedding(text);
        let vec2 = create_mock_embedding(text);
        
        let dist = distance::calculate_distance(
            &vec1,
            &vec2,
            DistanceMetric::Cosine,
        )?;

        assert!(
            dist < 1e-6,
            "Distance between identical documents should be close to 0"
        );
        Ok(())
    }
}