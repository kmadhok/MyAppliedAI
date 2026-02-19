"""
Unit tests for Feature Extraction module.

Tests feature extraction functionality including:
- Name normalization and embedding
- Keyword extraction
- Column type classification
- Value statistics computation
- Comprehensive feature extraction
"""

import pytest
import numpy as np
import sqlite3
import tempfile
import os
from pathlib import Path

# Add src to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from auto_join_copilot.feature_extraction import (
    ColumnFeatures,
    NameEmbedder,
    FeatureExtractor,
)

# Check if sentence-transformers is available
try:
    import sentence_transformers
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


@pytest.fixture
def sample_database():
    """
    Create a sample SQLite database with test data.
    
    Returns:
        Path to the temporary database file
    """
    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create tables
    cursor.execute("""
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT,
            status VARCHAR(20)
        )
    """)
    
    cursor.execute("""
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            order_date DATE,
            total DECIMAL(10, 2),
            FOREIGN KEY (customer_id) REFERENCES customers(id)
        )
    """)
    
    cursor.execute("""
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            code VARCHAR(20),
            name VARCHAR(200),
            price DECIMAL(10, 2)
        )
    """)
    
    # Insert sample data
    cursor.executemany(
        "INSERT INTO customers (id, name, email, status) VALUES (?, ?, ?, ?)",
        [
            (1, 'John Doe', 'john@example.com', 'active'),
            (2, 'Jane Smith', 'jane@example.com', 'active'),
            (3, 'Bob Johnson', 'bob@example.com', 'inactive'),
        ]
    )
    
    cursor.executemany(
        "INSERT INTO orders (id, customer_id, order_date, total) VALUES (?, ?, ?, ?)",
        [
            (1, 1, '2024-01-01', 100.50),
            (2, 1, '2024-01-15', 250.75),
            (3, 2, '2024-01-10', 89.99),
        ]
    )
    
    cursor.executemany(
        "INSERT INTO products (product_id, code, name, price) VALUES (?, ?, ?, ?)",
        [
            (1, 'PROD001', 'Widget A', 29.99),
            (2, 'PROD002', 'Widget B', 49.99),
            (3, 'PROD003', 'Widget C', 19.99),
        ]
    )
    
    conn.commit()
    conn.close()
    
    yield db_path
    
    try:
        os.unlink(db_path)
    except OSError:
        pass


@pytest.fixture
def embedder():
    """Create NameEmbedder instance."""
    return NameEmbedder()


@pytest.fixture
def feature_extractor(sample_database):
    """Create FeatureExtractor instance for sample database."""
    from auto_join_copilot.schema_extractor import SchemaExtractor
    
    connection_string = f'sqlite:///{sample_database}'
    schema_extractor = SchemaExtractor.from_connection_string(connection_string)
    
    extractor = FeatureExtractor(
        schema_extractor=schema_extractor,
        embedder=NameEmbedder(),
        sample_size=100
    )
    
    yield extractor
    
    schema_extractor.close()


class TestNameEmbedder:
    """Test NameEmbedder functionality."""
    
    def test_normalize_name_simple(self, embedder):
        """Test normalizing simple column names."""
        assert embedder.normalize_name('customer_id') == 'customer_id'
        assert embedder.normalize_name('CustomerID') == 'customer_id'
        assert embedder.normalize_name('firstName') == 'first_name'
        assert embedder.normalize_name('FIRST_NAME') == 'first_name'
    
    def test_normalize_name_complex(self, embedder):
        """Test normalizing complex column names."""
        assert embedder.normalize_name('OrderStatus') == 'order_status'
        assert embedder.normalize_name('customer-address') == 'customer_address'
        assert embedder.normalize_name('Product Category') == 'product_category'
    
    def test_extract_keywords(self, embedder):
        """Test extracting keywords from column names."""
        # customer_id -> both 'customer' and 'id' are in JOIN_KEYWORDS
        assert embedder.extract_keywords('customer_id') == ['customer', 'id']
        # order_code -> both 'order' and 'code' are in JOIN_KEYWORDS
        assert 'order' in embedder.extract_keywords('order_code')
        assert 'code' in embedder.extract_keywords('order_code')
        assert 'ref' in embedder.extract_keywords('product_ref_code')
        assert 'code' in embedder.extract_keywords('product_ref_code')
        assert embedder.extract_keywords('name') == []
    
    def test_classify_column_type(self, embedder):
        """Test classifying column types."""
        result = embedder.classify_column_type('customer_id')
        assert result['is_id_column'] is True
        assert result['is_fk_column'] is True
        
        result = embedder.classify_column_type('id')
        assert result['is_id_column'] is True
        assert result['is_pk_column'] is True
        assert result['is_fk_column'] is False
    
    def test_classify_code_column(self, embedder):
        """Test code column classification."""
        result = embedder.classify_column_type('product_code')
        assert result['is_code_column'] is True
    
    def test_classify_ref_column(self, embedder):
        """Test reference column classification."""
        result = embedder.classify_column_type('customer_ref')
        assert result['is_ref_column'] is True
    
    @pytest.mark.skipif(
        not SENTENCE_TRANSFORMERS_AVAILABLE,
        reason="sentence-transformers not installed"
    )
    def test_embed_name(self, embedder):
        """Test generating embeddings for column names."""
        if embedder.is_available():
            embedding1 = embedder.embed('customer_id')
            embedding2 = embedder.embed('customer_id')

            assert embedding1 is not None
            assert embedding2 is not None
            assert np.array_equal(embedding1, embedding2)
            assert len(embedding1) > 0

            # Similar names should have similar embeddings
            embedding3 = embedder.embed('Customer_ID')
            similarity = np.dot(embedding1, embedding3) / (
                np.linalg.norm(embedding1) * np.linalg.norm(embedding3)
            )
            assert similarity > 0.95  # Nearly identical names


class TestColumnFeatures:
    """Test ColumnFeatures dataclass."""
    
    def test_column_features_creation(self):
        """Test creating ColumnFeatures objects."""
        features = ColumnFeatures(
            table_name='orders',
            column_name='customer_id',
            normalized_name='customer_id',
            name_length=12,
            name_keywords=['id'],
            data_type='INTEGER',
            normalized_type='Integer',
            sample_count=100,
            unique_count=95,
            null_count=5,
            is_id_column=True,
            is_fk_column=True,
        )
        
        assert features.table_name == 'orders'
        assert features.column_name == 'customer_id'
        assert features.normalized_name == 'customer_id'
        assert features.name_keywords == ['id']
        assert features.is_id_column is True
        assert features.is_fk_column is True
    
    def test_column_features_to_dict(self):
        """Test converting ColumnFeatures to dictionary."""
        features = ColumnFeatures(
            table_name='orders',
            column_name='total',
            normalized_name='total',
            data_type='DECIMAL(10,2)',
            normalized_type='Float',
            min_value=0.0,
            max_value=999.99,
        )
        
        result = features.to_dict()
        
        assert isinstance(result, dict)
        assert result['table_name'] == 'orders'
        assert result['column_name'] == 'total'
        assert result['normalized_name'] == 'total'
        assert result['min_value'] == 0.0
        assert result['max_value'] == 999.99


class TestFeatureExtractor:
    """Test FeatureExtractor functionality."""
    
    def test_extract_column_features(self, feature_extractor):
        """Test extracting features for a single column."""
        features = feature_extractor.extract_column_features('orders', 'customer_id')
        
        assert isinstance(features, ColumnFeatures)
        assert features.table_name == 'orders'
        assert features.column_name == 'customer_id'
        assert features.normalized_name == 'customer_id'
        assert features.data_type is not None
        assert features.normalized_type == 'Integer'
        assert features.is_id_column is True
        assert features.sample_count > 0
    
    def test_extract_features_for_text_column(self, feature_extractor):
        """Test extracting features for text columns."""
        features = feature_extractor.extract_column_features('customers', 'name')

        assert features.normalized_type == 'String'
        assert features.sample_count > 0
        assert features.unique_count > 0
        assert features.avg_length > 0
    
    def test_extract_features_for_numeric_column(self, feature_extractor):
        """Test extracting features for numeric columns."""
        features = feature_extractor.extract_column_features('orders', 'total')
        
        assert features.normalized_type == 'Float'
        assert features.sample_count > 0
        assert features.min_value is not None
        assert features.max_value is not None
    
    def test_extract_all_features(self, feature_extractor):
        """Test extracting features for all columns."""
        all_features = feature_extractor.extract_all_features()
        
        assert isinstance(all_features, dict)
        assert len(all_features) > 0
        
        # Check expected columns exist
        assert 'customers.id' in all_features
        assert 'orders.customer_id' in all_features
        assert 'orders.total' in all_features
        assert 'products.code' in all_features
    
    def test_feature_consistency(self, feature_extractor):
        """Test that features are consistent across extractions."""
        features1 = feature_extractor.extract_column_features('orders', 'customer_id')
        features2 = feature_extractor.extract_column_features('orders', 'customer_id')
        
        assert features1.table_name == features2.table_name
        assert features1.column_name == features2.column_name
        assert features1.normalized_name == features2.normalized_name
        assert features1.name_keywords == features2.name_keywords


class TestFeatureExtractionIntegration:
    """Integration tests for feature extraction workflow."""
    
    def test_full_workflow(self, sample_database):
        """Test the complete feature extraction workflow."""
        from auto_join_copilot.schema_extractor import SchemaExtractor
        
        # 1. Extract schema
        connection_string = f'sqlite:///{sample_database}'
        schema_extractor = SchemaExtractor.from_connection_string(connection_string)
        tables = schema_extractor.extract_all_tables()
        
        # 2. Extract features
        feature_extractor = FeatureExtractor(schema_extractor=schema_extractor)
        features = feature_extractor.extract_all_features()
        
        # 3. Verify results
        assert len(tables) == 3  # customers, orders, products
        assert len(features) > 0
        
        # Check specific column features
        assert 'orders.customer_id' in features
        cust_id_features = features['orders.customer_id']
        # Both 'customer' and 'id' are in JOIN_KEYWORDS
        assert 'id' in cust_id_features.name_keywords
        assert cust_id_features.is_id_column is True
        assert cust_id_features.is_fk_column is True
        
        schema_extractor.close()
    
    def test_join_candidate_features(self, feature_extractor):
        """Test features that identify potential join candidates."""
        all_features = feature_extractor.extract_all_features()
        
        # Get columns that could be join keys
        join_candidates = [
            key for key, features in all_features.items()
            if features.name_keywords  # Has join-related keywords
        ]
        
        # Should find several join candidates
        assert len(join_candidates) > 0
        
        # Customers.id and Orders.customer_id should be candidates
        assert 'customers.id' in all_features
        assert 'orders.customer_id' in all_features

        # Both should have ID keyword
        assert 'id' in all_features['customers.id'].name_keywords
        assert 'id' in all_features['orders.customer_id'].name_keywords


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_table_name(self, feature_extractor):
        """Test handling of empty table name."""
        with pytest.raises(Exception):
            feature_extractor.extract_column_features('', 'column_name')
    
    def test_empty_column_name(self, feature_extractor):
        """Test handling of empty column name."""
        with pytest.raises(Exception):
            feature_extractor.extract_column_features('orders', '')
    
    def test_nonexistent_table(self, feature_extractor):
        """Test querying non-existent table."""
        with pytest.raises(Exception):
            feature_extractor.extract_column_features('nonexistent_table', 'column_name')
    
    def test_nonexistent_column(self, feature_extractor):
        """Test querying non-existent column."""
        with pytest.raises(Exception):
            feature_extractor.extract_column_features('customers', 'nonexistent_column')
    
    def test_table_with_no_data(self, sample_database):
        """Test extracting features from empty table."""
        fd, db_path = tempfile.mkstemp(suffix='.db')
        os.close(fd)
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE empty_table (id INTEGER, name TEXT)")
        conn.commit()
        conn.close()
        
        try:
            from auto_join_copilot.schema_extractor import SchemaExtractor
            
            connection_string = f'sqlite:///{db_path}'
            schema_extractor = SchemaExtractor.from_connection_string(connection_string)
            feature_extractor = FeatureExtractor(schema_extractor=schema_extractor)
            
            features = feature_extractor.extract_column_features('empty_table', 'id')
            
            # Should still extract schema-based features even without data
            assert features.table_name == 'empty_table'
            assert features.column_name == 'id'
            assert features.sample_count == 0  # No data
            
            schema_extractor.close()
        finally:
            os.unlink(db_path)


# Run tests if executed directly
if __name__ == "__main__":
    pytest.main([__file__, '-v'])
