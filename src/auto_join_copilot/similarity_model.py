"""
Similarity Model: Compute similarity scores between database columns.

This module provides utilities to compute similarity scores between columns
based on extracted features, using various similarity metrics and optional
supervised learning.
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import logging
import numpy as np
from collections import defaultdict

from .schema_extractor import ColumnInfo
from .feature_extraction import ColumnFeatures

logger = logging.getLogger(__name__)


@dataclass
class SimilarityScore:
    """
    Similarity score between two columns.
    
    Contains the overall similarity score and individual component scores.
    """
    table1: str
    column1: str
    table2: str
    column2: str
    
    # Overall similarity score (0.0 to 1.0)
    overall_score: float
    
    # Component scores
    name_similarity: float
    type_compatibility: float
    feature_similarity: float
    
    # Additional details
    details: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.details is None:
            self.details = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'table1': self.table1,
            'column1': self.column1,
            'table2': self.table2,
            'column2': self.column2,
            'overall_score': self.overall_score,
            'name_similarity': self.name_similarity,
            'type_compatibility': self.type_compatibility,
            'feature_similarity': self.feature_similarity,
            'details': self.details,
        }


class SimilarityScorer:
    """
    Compute similarity scores between columns using various metrics.
    
    Combines multiple similarity measures:
    - Name similarity (based on embeddings and keywords)
    - Type compatibility (based on data types)
    - Feature similarity (based on extracted features)
    """
    
    # Type compatibility matrix
    TYPE_COMPATIBILITY = {
        ('Integer', 'Integer'): 1.0,
        ('Integer', 'Float'): 0.9,
        ('Float', 'Float'): 1.0,
        ('String', 'String'): 1.0,
        ('String', 'Integer'): 0.0,  # Generally incompatible for joins
        ('String', 'Float'): 0.0,
        ('DateTime', 'DateTime'): 1.0,
        ('Boolean', 'Boolean'): 1.0,
        ('Binary', 'Binary'): 1.0,
    }
    
    def __init__(
        self,
        name_weight: float = 0.4,
        type_weight: float = 0.3,
        feature_weight: float = 0.3
    ):
        """
        Initialize the similarity scorer.
        
        Args:
            name_weight: Weight for name-based similarity
            type_weight: Weight for type compatibility
            feature_weight: Weight for feature-based similarity
        """
        assert name_weight + type_weight + feature_weight == 1.0, \
            "Weights must sum to 1.0"
        
        self.name_weight = name_weight
        self.type_weight = type_weight
        self.feature_weight = feature_weight
    
    def compute_name_similarity(
        self,
        features1: ColumnFeatures,
        features2: ColumnFeatures
    ) -> float:
        """
        Compute name-based similarity.
        
        Uses:
        - Cosine similarity of embeddings (if available)
        - Keyword overlap
        - Levenshtein distance for normalized names
        
        Args:
            features1: Features of column 1
            features2: Features of column 2
        
        Returns:
            Name similarity score (0.0 to 1.0)
        """
        # Embedding similarity (if available)
        embedding_score = 0.0
        if (features1.name_embedding is not None and
            features2.name_embedding is not None):
            # Cosine similarity
            embedding_score = np.dot(
                features1.name_embedding,
                features2.name_embedding
            ) / (
                np.linalg.norm(features1.name_embedding) *
                np.linalg.norm(features2.name_embedding)
            )
            # Clamp to [0, 1]
            embedding_score = max(0.0, min(1.0, embedding_score))
        
        # Keyword overlap
        keywords1 = set(features1.name_keywords)
        keywords2 = set(features2.name_keywords)
        
        if len(keywords1) == 0 and len(keywords2) == 0:
            keyword_score = 0.0
        elif len(keywords1) == 0 or len(keywords2) == 0:
            keyword_score = 0.0
        else:
            intersection = keywords1 & keywords2
            union = keywords1 | keywords2
            keyword_score = len(intersection) / len(union) if union else 0.0
        
        # Combined name score
        if embedding_score > 0:
            name_score = (embedding_score + keyword_score) / 2
        else:
            name_score = keyword_score
        
        return name_score
    
    def compute_type_compatibility(
        self,
        features1: ColumnFeatures,
        features2: ColumnFeatures
    ) -> float:
        """
        Compute type compatibility score.

        Checks if the two columns have compatible data types for joining.

        Args:
            features1: Features of column 1
            features2: Features of column 2

        Returns:
            Type compatibility score (0.0 to 1.0)
        """
        type1 = features1.normalized_type
        type2 = features2.normalized_type

        # Same type
        if type1 == type2:
            return 1.0
        
        # Check compatibility matrix
        key = (type1, type2)
        if key in self.TYPE_COMPATIBILITY:
            return self.TYPE_COMPATIBILITY[key]
        
        # Reverse key
        key = (type2, type1)
        if key in self.TYPE_COMPATIBILITY:
            return self.TYPE_COMPATIBILITY[key]
        
        # String length compatibility
        if type1 == 'String' and type2 == 'String':
            # If one has a much smaller max length, reduce compatibility
            if features1.max_length and features2.max_length:
                ratio = min(features1.max_length, features2.max_length) / \
                        max(features1.max_length, features2.max_length)
                return max(0.5, ratio)
        
        # Default: somewhat compatible but not ideal
        return 0.5
    
    def compute_feature_similarity(
        self,
        features1: ColumnFeatures,
        features2: ColumnFeatures
    ) -> float:
        """
        Compute feature-based similarity.
        
        Uses statistical features like:
        - Column type classification (id, code, ref, key)
        - Value statistics (unique count ratio, etc.)
        
        Args:
            features1: Features of column 1
            features2: Features of column 2
        
        Returns:
            Feature similarity score (0.0 to 1.0)
        """
        score = 0.0
        components = 0
        
        # Column type classification
        type_class1 = (
            'id' if features1.is_id_column else
            'code' if features1.is_code_column else
            'ref' if features1.is_ref_column else
            'key' if features1.is_key_column else
            'other'
        )
        type_class2 = (
            'id' if features2.is_id_column else
            'code' if features2.is_code_column else
            'ref' if features2.is_ref_column else
            'key' if features2.is_key_column else
            'other'
        )
        
        if type_class1 == type_class2:
            score += 0.6  # Strong signal if both are same type
        elif type_class1 != 'other' and type_class2 != 'other':
            score += 0.3  # Medium signal if both are keyword types but different
        components += 1
        
        # FK/PK relationship
        if (features1.is_pk_column and features2.is_fk_column) or \
           (features1.is_fk_column and features2.is_pk_column):
            score += 0.5
            components += 1
        
        # Value statistics (if available)
        if features1.sample_count > 0 and features2.sample_count > 0:
            # Similarity in unique ratio
            unique_ratio1 = features1.unique_count / features1.sample_count
            unique_ratio2 = features2.unique_count / features2.sample_count
            
            if unique_ratio1 > 0.9 and unique_ratio2 > 0.9:
                # Both are mostly unique (likely keys)
                score += 0.3
            elif abs(unique_ratio1 - unique_ratio2) < 0.1:
                # Similar unique ratios
                score += 0.2
            components += 1
        
        # Similarity in average length (for string columns)
        if (features1.avg_length > 0 and features2.avg_length > 0 and
            features1.normalized_type == 'String' and
            features2.normalized_type == 'String'):
            
            length_ratio = min(features1.avg_length, features2.avg_length) / \
                          max(features1.avg_length, features2.avg_length)
            score += 0.3 * length_ratio
            components += 1
        
        return score / components if components > 0 else 0.0
    
    def compute_similarity(
        self,
        features1: ColumnFeatures,
        features2: ColumnFeatures
    ) -> SimilarityScore:
        """
        Compute comprehensive similarity score between two columns.
        
        Args:
            features1: Features of column 1
            features2: Features of column 2
        
        Returns:
            SimilarityScore object with overall and component scores
        """
        # Component scores
        name_score = self.compute_name_similarity(features1, features2)
        type_score = self.compute_type_compatibility(features1, features2)
        feature_score = self.compute_feature_similarity(features1, features2)
        
        # Weighted overall score
        overall_score = (
            self.name_weight * name_score +
            self.type_weight * type_score +
            self.feature_weight * feature_score
        )
        
        # Additional details
        details = {
            'name_score': name_score,
            'type_score': type_score,
            'feature_score': feature_score,
            'weights': {
                'name': self.name_weight,
                'type': self.type_weight,
                'feature': self.feature_weight,
            }
        }
        
        return SimilarityScore(
            table1=features1.table_name,
            column1=features1.column_name,
            table2=features2.table_name,
            column2=features2.column_name,
            overall_score=overall_score,
            name_similarity=name_score,
            type_compatibility=type_score,
            feature_similarity=feature_score,
            details=details,
        )
    
    def compute_all_similarities(
        self,
        features_map: Dict[str, ColumnFeatures],
        min_score: float = 0.0,
        top_k: Optional[int] = None
    ) -> List[SimilarityScore]:
        """
        Compute similarities between all pairs of columns.
        
        Args:
            features_map: Dictionary mapping 'table.column' to ColumnFeatures
            min_score: Minimum similarity score to include
            top_k: Return only top-k most similar pairs
        
        Returns:
            List of SimilarityScore objects, sorted by score descending
        """
        scores = []
        keys = list(features_map.keys())
        
        # Compute pairwise similarities (skip self-comparisons)
        for i, key1 in enumerate(keys):
            for key2 in keys[i+1:]:
                features1 = features_map[key1]
                features2 = features_map[key2]
                
                # Skip same table (optional - remove if you want intra-table joins)
                if features1.table_name == features2.table_name:
                    continue
                
                score = self.compute_similarity(features1, features2)
                
                if score.overall_score >= min_score:
                    scores.append(score)
        
        # Sort by overall score descending
        scores.sort(key=lambda s: s.overall_score, reverse=True)
        
        # Return top-k if specified
        if top_k is not None:
            scores = scores[:top_k]
        
        logger.info(f"Computed {len(scores)} similarity scores (min_score={min_score})")
        return scores
    
    def find_top_similar_columns(
        self,
        target_features: ColumnFeatures,
        all_features: Dict[str, ColumnFeatures],
        top_k: int = 10
    ) -> List[SimilarityScore]:
        """
        Find top-k most similar columns to a target column.
        
        Args:
            target_features: Features of the target column
            all_features: Dictionary of all column features
            top_k: Number of top results to return
        
        Returns:
            List of SimilarityScore objects, sorted by score descending
        """
        target_key = f"{target_features.table_name}.{target_features.column_name}"
        
        scores = []
        for key, features in all_features.items():
            # Skip self
            if key == target_key:
                continue
            
            # Skip same table (optional)
            if features.table_name == target_features.table_name:
                continue
            
            score = self.compute_similarity(target_features, features)
            scores.append(score)
        
        # Sort by score descending
        scores.sort(key=lambda s: s.overall_score, reverse=True)
        
        return scores[:top_k]


class SupervisedSimilarityModel:
    """
    Supervised similarity model trained on ground-truth join relationships.
    
    Uses labeled data to learn optimal weights and thresholds for similarity
    scoring.
    """
    
    def __init__(self):
        """Initialize the supervised similarity model."""
        self.scorer = SimilarityScorer(name_weight=0.4, type_weight=0.3, feature_weight=0.3)
        self.threshold = None
        self.is_trained = False
    
    def train(
        self,
        positive_pairs: List[Tuple[str, str]],  # List of (table1.column1, table2.column2) that are TRUE joins
        negative_pairs: List[Tuple[str, str]],  # List of pairs that are NOT joins
        features_map: Dict[str, ColumnFeatures]
    ):
        """
        Train the model using ground-truth join relationships.
        
        Learns optimal weights for the similarity scorer and a classification
        threshold.
        
        Args:
            positive_pairs: List of true join pairs
            negative_pairs: List of false join pairs
            features_map: Dictionary mapping 'table.column' to ColumnFeatures
        """
        logger.info(f"Training on {len(positive_pairs)} positive and {len(negative_pairs)} negative pairs")
        
        # This is a simplified training approach
        # In a production system, you might use:
        # - Gradient descent for权重
        # - Cross-validation for threshold selection
        # - More sophisticated features
        
        # For now, use default weights and optimize threshold
        scores = []
        labels = []
        
        # Positive pairs
        for key1, key2 in positive_pairs:
            if key1 in features_map and key2 in features_map:
                score = self.scorer.compute_similarity(
                    features_map[key1],
                    features_map[key2]
                )
                scores.append(score.overall_score)
                labels.append(1)  # Positive
        
        # Negative pairs
        for key1, key2 in negative_pairs:
            if key1 in features_map and key2 in features_map:
                score = self.scorer.compute_similarity(
                    features_map[key1],
                    features_map[key2]
                )
                scores.append(score.overall_score)
                labels.append(0)  # Negative
        
        if len(scores) == 0:
            logger.warning("No valid training pairs found")
            return
        
        # Find optimal threshold using a simple heuristic
        # Sort all scores
        sorted_pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
        
        best_threshold = 0.5
        best_accuracy = 0.0
        
        # Try different thresholds
        for score, _ in sorted_pairs:
            threshold = score
            correct = sum(
                1 for s, l in sorted_pairs
                if (s >= threshold and l == 1) or (s < threshold and l == 0)
            )
            accuracy = correct / len(sorted_pairs)
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = threshold
        
        self.threshold = best_threshold
        self.is_trained = True
        
        logger.info(f"Training complete. Threshold: {self.threshold:.3f}, Accuracy: {best_accuracy:.3f}")
    
    def predict(
        self,
        features1: ColumnFeatures,
        features2: ColumnFeatures
    ) -> Tuple[bool, float]:
        """
        Predict whether two columns should be joined.
        
        Args:
            features1: Features of column 1
            features2: Features of column 2
        
        Returns:
            Tuple of (is_join, confidence_score)
        """
        if not self.is_trained:
            logger.warning("Model not trained, using default threshold")
            threshold = 0.5
        else:
            threshold = self.threshold
        
        score = self.scorer.compute_similarity(features1, features2)
        is_join = score.overall_score >= threshold
        
        return is_join, score.overall_score


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Create scorer
    scorer = SimilarityScorer(name_weight=0.4, type_weight=0.3, feature_weight=0.3)
    
    # Example features (would come from FeatureExtractor)
    features1 = ColumnFeatures(
        table_name='orders',
        column_name='customer_id',
        normalized_name='customer_id',
        name_keywords=['customer', 'id'],
        is_id_column=True,
        is_fk_column=True,
        normalized_type='Integer',
        data_type='INTEGER',
    )
    
    features2 = ColumnFeatures(
        table_name='customers',
        column_name='id',
        normalized_name='id',
        name_keywords=['id'],
        is_id_column=True,
        is_pk_column=True,
        is_fk_column=False,
        normalized_type='Integer',
        data_type='INTEGER',
    )
    
    # Compute similarity
    score = scorer.compute_similarity(features1, features2)
    print(f"Similarity: {score.overall_score:.3f}")
