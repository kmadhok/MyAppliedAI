"""
Unit tests for Similarity Model module.

Tests similarity scoring functionality including:
- Name similarity computation
- Type compatibility checking
- Feature-based similarity
- Overall similarity scoring
- Supervised model training and prediction
"""

import pytest
import numpy as np

# Add src to path for imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from auto_join_copilot.similarity_model import (
    SimilarityScore,
    SimilarityScorer,
    SupervisedSimilarityModel,
)
from auto_join_copilot.feature_extraction import ColumnFeatures


@pytest.fixture
def scorer():
    """Create SimilarityScorer instance."""
    return SimilarityScorer(name_weight=0.4, type_weight=0.3, feature_weight=0.3)


@pytest.fixture
def customer_id_features():
    """Create features for orders.customer_id."""
    return ColumnFeatures(
        table_name='orders',
        column_name='customer_id',
        normalized_name='customer_id',
        name_keywords=['customer', 'id'],
        data_type='INTEGER',
        normalized_type='Integer',
        is_nullable=False,
        is_id_column=True,
        is_fk_column=True,
        is_pk_column=False,
        sample_count=100,
        unique_count=10,
        null_count=0,
        avg_length=0
    )


@pytest.fixture
def pk_id_features():
    """Create features for customers.id."""
    return ColumnFeatures(
        table_name='customers',
        column_name='id',
        normalized_name='id',
        name_keywords=['id'],
        data_type='INTEGER',
        normalized_type='Integer',
        is_nullable=False,
        is_id_column=True,
        is_fk_column=False,
        is_pk_column=True,
        sample_count=20,
        unique_count=20,
        null_count=0,
        avg_length=0
    )


@pytest.fixture
def product_name_features():
    """Create features for products.name."""
    return ColumnFeatures(
        table_name='products',
        column_name='name',
        normalized_name='name',
        name_keywords=[],
        data_type='VARCHAR(200)',
        normalized_type='String',
        is_nullable=False,
        max_length=200,
        is_id_column=False,
        is_fk_column=False,
        is_pk_column=False,
        sample_count=50,
        unique_count=48,
        null_count=0,
        avg_length=25.5
    )


@pytest.fixture
def order_name_features():
    """Create features for order_items.name (unrelated column)."""
    return ColumnFeatures(
        table_name='order_items',
        column_name='description',
        normalized_name='description',
        name_keywords=[],
        data_type='TEXT',
        normalized_type='String',
        is_nullable=True,
        is_id_column=False,
        is_fk_column=False,
        is_pk_column=False,
        sample_count=100,
        unique_count=80,
        null_count=5,
        avg_length=50.0
    )


class TestSimilarityScorerBasics:
    """Test basic scorer functionality."""
    
    def test_initialization_default(self):
        """Test scorer initialization with default weights."""
        scorer = SimilarityScorer()
        assert scorer.name_weight == 0.4
        assert scorer.type_weight == 0.3
        assert scorer.feature_weight == 0.3
    
    def test_initialization_custom(self):
        """Test scorer initialization with custom weights."""
        scorer = SimilarityScorer(name_weight=0.5, type_weight=0.3, feature_weight=0.2)
        assert scorer.name_weight == 0.5
        assert scorer.type_weight == 0.3
        assert scorer.feature_weight == 0.2
    
    def test_initialization_invalid_weights(self):
        """Test that invalid weights raise an error."""
        with pytest.raises(AssertionError):
            SimilarityScorer(name_weight=0.5, type_weight=0.3, feature_weight=0.4)  # Sum = 1.2


class TestNameSimilarity:
    """Test name similarity computation."""
    
    def test_keyword_match(self, scorer, customer_id_features, pk_id_features):
        """Test name similarity based on keyword matching."""
        score = scorer.compute_name_similarity(customer_id_features, pk_id_features)
        
        # Both have 'id' keyword
        # customer_id has 'customer', 'id'; id has 'id'
        # Intersection = {'id'}, Union = {'customer', 'id'}
        # Keyword overlap = 1/2 = 0.5
        assert score > 0.3  # Should have some similarity
    
    def test_no_keywords(self, scorer, product_name_features, order_name_features):
        """Test name similarity with no keywords."""
        score = scorer.compute_name_similarity(product_name_features, order_name_features)
        
        # No keywords in either column
        assert score == 0.0
    
    def test_identical_names(self, scorer):
        """Test similarity of identical column names."""
        features1 = ColumnFeatures(
            table_name='table1',
            column_name='customer_id',
            normalized_name='customer_id',
            name_keywords=['customer', 'id'],
        )
        features2 = ColumnFeatures(
            table_name='table2',
            column_name='customer_id',
            normalized_name='customer_id',
            name_keywords=['customer', 'id'],
        )
        
        score = scorer.compute_name_similarity(features1, features2)
        assert score >= 0.8  # Should be very similar
    
    def test_embedding_similarity_no_embeddings(self, scorer):
        """Test that scorer handles missing embeddings gracefully."""
        features1 = ColumnFeatures(
            table_name='t1',
            column_name='customer_id',
            normalized_name='customer_id',
            name_keywords=['customer', 'id'],
        )
        features2 = ColumnFeatures(
            table_name='t2',
            column_name='buyer_id',
            normalized_name='buyer_id',
            name_keywords=['buyer', 'id'],
        )
        
        # Should not crash even without embeddings
        score = scorer.compute_name_similarity(features1, features2)
        assert score >= 0.0


class TestTypeCompatibility:
    """Test type compatibility computation."""
    
    def test_same_type_compatible(self, scorer, customer_id_features, pk_id_features):
        """Test that same types are fully compatible."""
        score = scorer.compute_type_compatibility(customer_id_features, pk_id_features)
        assert score == 1.0
    
    def test_integer_different_types(self, scorer):
        """Test Integer vs String compatibility."""
        f1 = ColumnFeatures(
            table_name='t1',
            column_name='id',
            normalized_name='id',
            normalized_type='Integer',
        )
        f2 = ColumnFeatures(
            table_name='t2',
            column_name='code',
            normalized_name='code',
            normalized_type='String',
        )

        score = scorer.compute_type_compatibility(f1, f2)
        assert score == 0.0  # Incompatible for joins
    
    def test_integer_float_compatible(self, scorer):
        """Test Integer vs Float compatibility."""
        f1 = ColumnFeatures(
            table_name='t1',
            column_name='col1',
            normalized_name='col1',
            normalized_type='Integer',
        )
        f2 = ColumnFeatures(
            table_name='t2',
            column_name='col2',
            normalized_name='col2',
            normalized_type='Float',
        )

        score = scorer.compute_type_compatibility(f1, f2)
        assert score == 0.9  # Mostly compatible
    
    def test_string_length_compatibility(self, scorer):
        """Test String length compatibility."""
        f1 = ColumnFeatures(
            table_name='t1',
            column_name='col1',
            normalized_name='col1',
            normalized_type='String',
            max_length=100,
        )
        f2 = ColumnFeatures(
            table_name='t2',
            column_name='col2',
            normalized_name='col2',
            normalized_type='String',
            max_length=255,
        )

        score = scorer.compute_type_compatibility(f1, f2)
        assert score > 0.5  # Should be compatible with length ratio


class TestFeatureSimilarity:
    """Test feature-based similarity computation."""
    
    def test_pk_fk_relationship(self, scorer, customer_id_features, pk_id_features):
        """Test PK-FK relationship scoring."""
        score = scorer.compute_feature_similarity(customer_id_features, pk_id_features)

        # Has PK-FK relationship (0.5) + maybe other features
        assert score >= 0.4

    def test_both_id_columns(self, scorer):
        """Test similarity of two ID columns."""
        f1 = ColumnFeatures(
            table_name='t1',
            column_name='customer_id',
            normalized_name='customer_id',
            name_keywords=['id'],
            is_id_column=True,
            sample_count=100,
            unique_count=100,
            avg_length=0,
        )
        f2 = ColumnFeatures(
            table_name='t2',
            column_name='order_id',
            normalized_name='order_id',
            name_keywords=['id'],
            is_id_column=True,
            sample_count=100,
            unique_count=100,
            avg_length=0,
        )
        
        score = scorer.compute_feature_similarity(f1, f2)
        assert score > 0.5  # Both are IDs, highly unique
    
    def test_different_types_low_similarity(self, scorer, product_name_features, order_name_features):
        """Test that different column types have low similarity."""
        score = scorer.compute_feature_similarity(product_name_features, order_name_features)
        assert score < 0.5  # Should not be very similar


class TestOverallSimilarity:
    """Test overall similarity computation."""
    
    def test_join_candidate_high_score(self, scorer, customer_id_features, pk_id_features):
        """Test that a likely join pair has high similarity."""
        score = scorer.compute_similarity(customer_id_features, pk_id_features)
        
        assert isinstance(score, SimilarityScore)
        assert score.overall_score > 0.4  # Should be relatively high
        assert score.table1 == 'orders'
        assert score.column1 == 'customer_id'
        assert score.table2 == 'customers'
        assert score.column2 == 'id'
    
    def test_unlikely_join_low_score(self, scorer, product_name_features, order_name_features):
        """Test that an unlikely join pair has low similarity."""
        score = scorer.compute_similarity(product_name_features, order_name_features)
        
        assert isinstance(score, SimilarityScore)
        assert score.overall_score < 0.5  # Should be relatively low
    
    def test_score_components_sum_to_weighted_total(self, scorer, customer_id_features, pk_id_features):
        """Test that overall score is weighted sum of components."""
        score = scorer.compute_similarity(customer_id_features, pk_id_features)
        
        expected = (
            scorer.name_weight * score.name_similarity +
            scorer.type_weight * score.type_compatibility +
            scorer.feature_weight * score.feature_similarity
        )
        
        assert abs(score.overall_score - expected) < 0.001


class TestBatchSimilarityComputation:
    """Test batch similarity computation."""
    
    def test_compute_all_similarities(self, scorer, customer_id_features, pk_id_features, product_name_features):
        """Test computing similarities between all pairs."""
        features_map = {
            'orders.customer_id': customer_id_features,
            'customers.id': pk_id_features,
            'products.name': product_name_features,
        }
        
        scores = scorer.compute_all_similarities(features_map)
        
        assert isinstance(scores, list)
        assert len(scores) > 0
        assert all(isinstance(s, SimilarityScore) for s in scores)
        
        # Should be sorted by score descending
        if len(scores) > 1:
            for i in range(len(scores) - 1):
                assert scores[i].overall_score >= scores[i+1].overall_score
    
    def test_min_score_filter(self, scorer, customer_id_features, pk_id_features, product_name_features):
        """Test filtering by minimum score."""
        features_map = {
            'orders.customer_id': customer_id_features,
            'customers.id': pk_id_features,
            'products.name': product_name_features,
        }
        
        all_scores = scorer.compute_all_similarities(features_map, min_score=0.0)
        filtered_scores = scorer.compute_all_similarities(features_map, min_score=0.5)
        
        assert len(filtered_scores) <= len(all_scores)
        assert all(s.overall_score >= 0.5 for s in filtered_scores)
    
    def test_top_k_filter(self, scorer, customer_id_features, pk_id_features, product_name_features):
        """Test returning only top-k results."""
        features_map = {
            'orders.customer_id': customer_id_features,
            'customers.id': pk_id_features,
            'products.name': product_name_features,
        }
        
        top_1 = scorer.compute_all_similarities(features_map, top_k=1)
        top_3 = scorer.compute_all_similarities(features_map, top_k=3)
        
        assert len(top_1) <= 1
        assert len(top_3) <= 3
    
    def test_find_top_similar_columns(self, scorer, customer_id_features, pk_id_features, product_name_features):
        """Test finding top-k similar columns to a target."""
        features_map = {
            'orders.customer_id': customer_id_features,
            'customers.id': pk_id_features,
            'products.name': product_name_features,
        }
        
        top_similar = scorer.find_top_similar_columns(
            customer_id_features,
            features_map,
            top_k=2
        )
        
        assert isinstance(top_similar, list)
        assert len(top_similar) <= 2
        assert all(isinstance(s, SimilarityScore) for s in top_similar)
        
        # First result should be customers.id (high similarity)
        assert len(top_similar) > 0
        assert top_similar[0].column2 == 'id'


class TestSupervisedModel:
    """Test supervised similarity model."""
    
    def test_model_initialization(self):
        """Test supervised model initialization."""
        model = SupervisedSimilarityModel()
        assert model.is_trained is False
        assert model.threshold is None
    
    def test_model_with_empty_training_data(self, product_name_features):
        """Test model training with empty data."""
        model = SupervisedSimilarityModel()

        features_map = {
            'products.name': product_name_features,
        }

        # Should not crash with empty training data
        model.train([], [], features_map)
        # Should remain untrained (no valid pairs to train on)
        assert model.is_trained is False
    
    def test_model_with_simple_training_data(self, customer_id_features, pk_id_features):
        """Test model training with simple data."""
        model = SupervisedSimilarityModel()
        
        features_map = {
            'orders.customer_id': customer_id_features,
            'customers.id': pk_id_features,
        }
        
        # Positive pair: should be a join
        positive_pairs = [('orders.customer_id', 'customers.id')]
        # Negative pair: unrelated columns (simulated)
        negative_pairs = [('orders.customer_id', 'orders.customer_id')]  # Self, not a join
        
        model.train(positive_pairs, negative_pairs, features_map)
        
        # Model should be trained now
        assert model.is_trained or model.model.scorer is not None
    
    def test_model_prediction(self, customer_id_features, pk_id_features):
        """Test model prediction."""
        model = SupervisedSimilarityModel()
        
        features_map = {
            'orders.customer_id': customer_id_features,
            'customers.id': pk_id_features,
        }
        
        # Train with one positive pair
        model.train(
            [('orders.customer_id', 'customers.id')],
            [],
            features_map
        )
        
        # Predict
        is_join, confidence = model.predict(customer_id_features, pk_id_features)
        
        # Should predict as join or not, but always return a confidence score
        assert isinstance(is_join, bool)
        assert isinstance(confidence, float)
        assert 0.0 <= confidence <= 1.0


class TestSimilarityScore:
    """Test SimilarityScore dataclass."""
    
    def test_similarity_score_creation(self):
        """Test creating SimilarityScore objects."""
        score = SimilarityScore(
            table1='orders',
            column1='customer_id',
            table2='customers',
            column2='id',
            overall_score=0.85,
            name_similarity=0.8,
            type_compatibility=1.0,
            feature_similarity=0.9,
        )
        
        assert score.table1 == 'orders'
        assert score.column1 == 'customer_id'
        assert score.overall_score == 0.85
        assert score.details is not None
    
    def test_similarity_score_to_dict(self):
        """Test converting SimilarityScore to dictionary."""
        score = SimilarityScore(
            table1='orders',
            column1='customer_id',
            table2='customers',
            column2='id',
            overall_score=0.85,
            name_similarity=0.8,
            type_compatibility=1.0,
            feature_similarity=0.9,
        )
        
        result = score.to_dict()
        
        assert isinstance(result, dict)
        assert result['table1'] == 'orders'
        assert result['overall_score'] == 0.85
        assert 'details' in result


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_exact_same_columns(self, scorer, customer_id_features):
        """Test comparing a column with itself (should happen in loops)."""
        score = scorer.compute_similarity(customer_id_features, customer_id_features)
        
        # Type compatibility should be 1.0, name similarity might be high
        assert score.type_compatibility == 1.0
    
    def test_columns_with_no_data(self, scorer):
        """Test columns with no sample data."""
        f1 = ColumnFeatures(
            table_name='t1',
            column_name='col1',
            normalized_name='col1',
            normalized_type='Integer',
            sample_count=0,
        )
        f2 = ColumnFeatures(
            table_name='t2',
            column_name='col2',
            normalized_name='col2',
            normalized_type='Integer',
            sample_count=0,
        )
        
        # Should still work, just won't use value statistics
        score = scorer.compute_similarity(f1, f2)
        assert isinstance(score, SimilarityScore)


# Run tests if executed directly
if __name__ == "__main__":
    pytest.main([__file__, '-v'])
