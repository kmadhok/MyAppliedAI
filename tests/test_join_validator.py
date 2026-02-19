"""
Unit tests for Join Validator module.

Tests join validation functionality including:
- SQL query execution
- Join query generation
- Validation score computation (row count sanity, FK patterns, integrity)
- Join candidate generation
"""

import pytest
import time
from pathlib import Path
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from auto_join_copilot.join_validator import (
    JoinCandidate,
    JoinResult,
    SQLQueryRunner,
    JoinValidator,
    JoinCandidateGenerator,
)
from auto_join_copilot.feature_extraction import ColumnFeatures
from sqlalchemy import create_engine, text


@pytest.fixture
def in_memory_db():
    """Create an in-memory SQLite database with test data."""
    engine = create_engine('sqlite:///:memory:')
    
    with engine.connect() as conn:
        # Create customers table
        conn.execute(text("""
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT UNIQUE
            )
        """))
        
        # Create orders table
        conn.execute(text("""
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                order_date TEXT NOT NULL,
                total REAL,
                FOREIGN KEY (customer_id) REFERENCES customers(id)
            )
        """))
        
        # Create products table
        conn.execute(text("""
            CREATE TABLE products (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                price REAL NOT NULL
            )
        """))
        
        # Create order_items table
        conn.execute(text("""
            CREATE TABLE order_items (
                id INTEGER PRIMARY KEY,
                order_id INTEGER NOT NULL,
                product_id INTEGER NOT NULL,
                quantity INTEGER NOT NULL,
                FOREIGN KEY (order_id) REFERENCES orders(id),
                FOREIGN KEY (product_id) REFERENCES products(id)
            )
        """))
        
        # Insert test data
        # Customers
        conn.execute(text("""
            INSERT INTO customers (id, name, email) VALUES
            (1, 'Alice', 'alice@example.com'),
            (2, 'Bob', 'bob@example.com'),
            (3, 'Charlie', 'charlie@example.com')
        """))
        
        # Orders
        conn.execute(text("""
            INSERT INTO orders (id, customer_id, order_date, total) VALUES
            (1, 1, '2025-01-01', 100.0),
            (2, 1, '2025-01-15', 150.0),
            (3, 2, '2025-01-10', 200.0),
            (4, 1, '2025-02-01', 75.0)
        """))
        
        # Products
        conn.execute(text("""
            INSERT INTO products (id, name, price) VALUES
            (1, 'Widget', 25.0),
            (2, 'Gadget', 50.0),
            (3, 'Doohickey', 75.0)
        """))
        
        # Order items
        conn.execute(text("""
            INSERT INTO order_items (id, order_id, product_id, quantity) VALUES
            (1, 1, 1, 2),
            (2, 1, 2, 1),
            (3, 2, 2, 3),
            (4, 3, 1, 1)
        """))
        
        conn.commit()
    
    return engine


@pytest.fixture
def query_runner(in_memory_db):
    """Create SQLQueryRunner instance."""
    return SQLQueryRunner(in_memory_db)


@pytest.fixture
def join_validator(in_memory_db):
    """Create JoinValidator instance."""
    return JoinValidator(in_memory_db, similarity_threshold=0.5)


@pytest.fixture
def candidate_generator():
    """Create JoinCandidateGenerator instance."""
    return JoinCandidateGenerator(min_similarity=0.5, max_candidates=100)


@pytest.fixture
def valid_join_candidate():
    """Create a valid join candidate (orders.customer_id -> customers.id)."""
    return JoinCandidate(
        table1='orders',
        column1='customer_id',
        table2='customers',
        column2='id',
        similarity_score=0.9,
        join_type='inner'
    )


@pytest.fixture
def invalid_join_candidate():
    """Create an invalid join candidate."""
    return JoinCandidate(
        table1='orders',
        column1='total',
        table2='customers',
        column2='email',
        similarity_score=0.2,
        join_type='inner'
    )


# Tests for JoinCandidate
def test_join_candidate_creation(valid_join_candidate):
    """Test JoinCandidate creation."""
    assert valid_join_candidate.table1 == 'orders'
    assert valid_join_candidate.column1 == 'customer_id'
    assert valid_join_candidate.table2 == 'customers'
    assert valid_join_candidate.column2 == 'id'
    assert valid_join_candidate.similarity_score == 0.9
    assert valid_join_candidate.join_type == 'inner'
    assert valid_join_candidate.additional_conditions == []


def test_join_candidate_to_dict(valid_join_candidate):
    """Test JoinCandidate serialization."""
    d = valid_join_candidate.to_dict()
    assert d['table1'] == 'orders'
    assert d['column1'] == 'customer_id'
    assert d['table2'] == 'customers'
    assert d['column2'] == 'id'
    assert d['similarity_score'] == 0.9
    assert d['join_type'] == 'inner'


def test_join_candidate_with_additional_conditions():
    """Test JoinCandidate with composite key conditions."""
    candidate = JoinCandidate(
        table1='order_items',
        column1='order_id',
        table2='orders',
        column2='id',
        similarity_score=0.85,
        join_type='inner',
        additional_conditions=[
            ('product_id', 'product_id'),  # This doesn't make sense but tests the feature
        ]
    )
    
    assert len(candidate.additional_conditions) == 1
    assert candidate.additional_conditions[0] == ('product_id', 'product_id')


# Tests for SQLQueryRunner
def test_query_runner_simple_select(query_runner):
    """Test simple SELECT query execution."""
    query = "SELECT * FROM customers"
    row_count, execution_time, sample_rows = query_runner.execute_query(query)
    
    assert row_count == 3
    assert execution_time >= 0
    assert len(sample_rows) == 3


def test_query_runner_with_limit(query_runner):
    """Test query execution with limit."""
    query = "SELECT * FROM orders"
    row_count, execution_time, sample_rows = query_runner.execute_query(query, capture_sample=2)
    
    assert row_count >= 2  # Total row count
    assert len(sample_rows) == 2  # Limited sample


def test_query_runner_get_table_stats(query_runner):
    """Test getting table statistics."""
    stats = query_runner.get_table_stats('customers')
    
    assert stats['row_count'] == 3
    assert stats['column_count'] == 3
    assert 'id' in stats['columns']
    assert 'name' in stats['columns']
    assert 'email' in stats['columns']


def test_query_runner_invalid_query(query_runner):
    """Test that invalid query raises error."""
    with pytest.raises(Exception):
        query_runner.execute_query("SELECT * FROM nonexistent_table")


# Tests for JoinValidator
def test_validator_generate_join_query(join_validator, valid_join_candidate):
    """Test join query generation."""
    query = join_validator.generate_join_query(valid_join_candidate)
    
    assert 'INNER JOIN' in query or 'inner join' in query.lower()
    assert 'orders' in query
    assert 'customers' in query
    assert 'orders.customer_id' in query
    assert 'customers.id' in query
    assert '=' in query


def test_validator_generate_join_query_left_join(join_validator):
    """Test LEFT JOIN query generation."""
    candidate = JoinCandidate(
        table1='orders',
        column1='customer_id',
        table2='customers',
        column2='id',
        similarity_score=0.9,
        join_type='left'
    )
    
    query = join_validator.generate_join_query(candidate)
    assert 'LEFT JOIN' in query or 'left join' in query.lower()


def test_validator_generate_join_query_composite_key(join_validator):
    """Test join query with composite key."""
    candidate = JoinCandidate(
        table1='table1',
        column1='col1',
        table2='table2',
        column2='col2',
        similarity_score=0.8,
        join_type='inner',
        additional_conditions=[('col3', 'col4')]
    )
    
    query = join_validator.generate_join_query(candidate)
    assert 'AND' in query
    assert 'col1' in query and 'col2' in query
    assert 'col3' in query and 'col4' in query


def test_compute_row_count_sanity_inner_join(join_validator):
    """Test row count sanity for inner join."""
    # Inner join with reasonable row count
    score = join_validator.compute_row_count_sanity(
        row_count=4,
        table1_row_count=4,
        table2_row_count=3,
        join_type='inner'
    )
    assert score == 1.0  # Perfect: one-to-many
    
    # Many-to-many join (row_count > min)
    score = join_validator.compute_row_count_sanity(
        row_count=10,
        table1_row_count=4,
        table2_row_count=3,
        join_type='inner'
    )
    assert score < 1.0  # Reduced score
    
    # Zero rows
    score = join_validator.compute_row_count_sanity(
        row_count=0,
        table1_row_count=4,
        table2_row_count=0,
        join_type='inner'
    )
    assert score == 0.0


def test_compute_row_count_sanity_left_join(join_validator):
    """Test row count sanity for left join."""
    # Perfect left join
    score = join_validator.compute_row_count_sanity(
        row_count=4,
        table1_row_count=4,
        table2_row_count=3,
        join_type='left'
    )
    assert score == 1.0
    
    # More rows than table1 (some rows have multiple matches)
    score = join_validator.compute_row_count_sanity(
        row_count=6,
        table1_row_count=4,
        table2_row_count=3,
        join_type='left'
    )
    assert 0.3 <= score < 1.0


def test_compute_foreign_key_pattern(join_validator):
    """Test foreign key pattern detection."""
    # Perfect pattern: customer_id <-> customers.id
    score = join_validator.compute_foreign_key_pattern(
        table1_name='orders',
        column1_name='customer_id',
        table2_name='customers',
        column2_name='id'
    )
    assert score > 0.5  # Should detect the pattern
    
    # Less obvious pattern
    score = join_validator.compute_foreign_key_pattern(
        table1_name='orders',
        column1_name='customer_uuid',
        table2_name='customers',
        column2_name='uuid'
    )
    assert score > 0.0


def test_compute_foreign_key_pattern_with_features(join_validator):
    """Test foreign key pattern with column features."""
    features1 = ColumnFeatures(
        table_name='orders',
        column_name='customer_id',
        normalized_name='customer_id',
        data_type='INTEGER',
        normalized_type='Integer',
        sample_count=4,
        unique_count=2,  # Has duplicates (FK column)
        null_count=0,
        is_id_column=True,
        is_fk_column=True,
    )
    
    features2 = ColumnFeatures(
        table_name='customers',
        column_name='id',
        normalized_name='id',
        data_type='INTEGER',
        normalized_type='Integer',
        sample_count=3,
        unique_count=3,  # All unique (PK column)
        null_count=0,
        is_id_column=True,
        is_pk_column=True,
    )
    
    score = join_validator.compute_foreign_key_pattern(
        table1_name='orders',
        column1_name='customer_id',
        table2_name='customers',
        column2_name='id',
        features1=features1,
        features2=features2
    )
    assert score > 0.5  # Should detect PK/FK pattern


def test_compute_integrity_score(join_validator):
    """Test integrity score computation."""
    # Valid rows
    sample_rows = [
        (1, 'Alice', 100, '2025-01-01'),
        (2, 'Bob', 200, '2025-01-10'),
    ]
    score = join_validator.compute_integrity_score(sample_rows, num_columns=4)
    assert score > 0.8
    
    # Rows with nulls
    sample_rows_with_nulls = [
        (None, 'Alice', 100, '2025-01-01'),
        (2, 'Bob', 200, '2025-01-10'),
    ]
    score = join_validator.compute_integrity_score(sample_rows_with_nulls, num_columns=4)
    assert score < 1.0  # Reduced score due to nulls
    
    # Empty sample
    score = join_validator.compute_integrity_score([], num_columns=4)
    assert score == 0.0


def test_validate_join(join_validator, valid_join_candidate):
    """Test full join validation."""
    result = join_validator.validate_join(valid_join_candidate)
    
    assert isinstance(result, JoinResult)
    assert result.candidate == valid_join_candidate
    assert result.row_count > 0  # Join should produce rows
    assert result.execution_time_seconds >= 0
    assert 0.0 <= result.row_count_sanity_score <= 1.0
    assert 0.0 <= result.foreign_key_pattern_score <= 1.0
    assert 0.0 <= result.integrity_score <= 1.0
    assert 0.0 <= result.overall_validity_score <= 1.0
    assert 'table1_row_count' in result.details
    assert 'table2_row_count' in result.details
    assert 'join_query' in result.details


def test_validate_invalid_join(join_validator):
    """Test validation of an invalid (but executable) join."""
    candidate = JoinCandidate(
        table1='orders',
        column1='id',
        table2='products',
        column2='id',
        similarity_score=0.1,
        join_type='inner'
    )
    
    result = join_validator.validate_join(candidate)
    
    # The join will execute but should have low validity scores
    assert result.candidate == candidate
    # FK pattern score should be low since it's not a real join
    assert result.foreign_key_pattern_score < 0.5


def test_validate_join_with_features(join_validator, in_memory_db):
    """Test join validation with column features."""
    # Get features manually (simplified)
    features1 = ColumnFeatures(
        table_name='orders',
        column_name='customer_id',
        normalized_name='customer_id',
        data_type='INTEGER',
        normalized_type='Integer',
        sample_count=4,
        unique_count=2,
        null_count=0,
        is_id_column=True,
        is_fk_column=True,
    )
    
    features2 = ColumnFeatures(
        table_name='customers',
        column_name='id',
        normalized_name='id',
        data_type='INTEGER',
        normalized_type='Integer',
        sample_count=3,
        unique_count=3,
        null_count=0,
        is_id_column=True,
        is_pk_column=True,
    )
    
    candidate = JoinCandidate(
        table1='orders',
        column1='customer_id',
        table2='customers',
        column2='id',
        similarity_score=0.9,
        join_type='inner'
    )
    
    result = join_validator.validate_join(candidate, features1, features2)
    
    # Should get high FK pattern score with features
    assert result.foreign_key_pattern_score > 0.5


# Tests for JoinCandidateGenerator
def test_candidate_generator_from_similarity_scores(candidate_generator):
    """Test generating candidates from similarity scores."""
    from auto_join_copilot.similarity_model import SimilarityScore
    
    scores = [
        SimilarityScore(
            table1='orders', column1='customer_id',
            table2='customers', column2='id',
            overall_score=0.9,
            name_similarity=0.8,
            type_compatibility=1.0,
            feature_similarity=0.9
        ),
        SimilarityScore(
            table1='orders', column1='id',
            table2='products', column2='id',
            overall_score=0.3,  # Below threshold
            name_similarity=0.5,
            type_compatibility=1.0,
            feature_similarity=0.6
        ),
    ]
    
    candidates = candidate_generator.generate_candidates(scores)
    
    # Only the high-scoring candidate should be included
    assert len(candidates) == 1
    assert candidates[0].table1 == 'orders'
    assert candidates[0].column1 == 'customer_id'
    assert candidates[0].table2 == 'customers'
    assert candidates[0].column2 == 'id'
    assert candidates[0].similarity_score == 0.9


def test_candidate_generator_max_limit(candidate_generator):
    """Test that candidate generator respects max_candidates limit."""
    from auto_join_copilot.similarity_model import SimilarityScore
    
    generator = JoinCandidateGenerator(min_similarity=0.0, max_candidates=2)
    
    scores = []
    for i in range(5):
        scores.append(SimilarityScore(
            table1=f'table{i}', column1='col1',
            table2=f'table{i}', column2='col2',
            overall_score=0.9 - i * 0.1,  # Descending scores
            name_similarity=0.8,
            type_compatibility=1.0,
            feature_similarity=0.9
        ))
    
    candidates = generator.generate_candidates(scores)
    
    # Should only include top 2
    assert len(candidates) == 2
    # Should be sorted by similarity descending
    assert candidates[0].similarity_score > candidates[1].similarity_score


def test_join_result_to_dict(join_validator, valid_join_candidate):
    """Test JoinResult serialization."""
    result = join_validator.validate_join(valid_join_candidate)
    d = result.to_dict()
    
    assert 'candidate' in d
    assert isinstance(d['candidate'], dict)
    assert 'execution_time_seconds' in d
    assert 'row_count' in d
    assert 'row_count_sanity_score' in d
    assert 'foreign_key_pattern_score' in d
    assert 'integrity_score' in d
    assert 'overall_validity_score' in d
    assert 'details' in d


# Integration test
def test_end_to_end_join_discovery(join_validator):
    """Test end-to-end join discovery workflow."""
    # Create candidate manually (in production, would come from similarity_model)
    candidate = JoinCandidate(
        table1='orders',
        column1='customer_id',
        table2='customers',
        column2='id',
        similarity_score=0.9,
        join_type='inner'
    )
    
    # Validate
    result = join_validator.validate_join(candidate)
    
    # Expect high validity score for this known join
    assert result.overall_validity_score > 0.5
    
    # Check details
    assert result.row_count > 0
    assert result.details['table1_row_count'] == 4  # From test data
    assert result.details['table2_row_count'] == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
