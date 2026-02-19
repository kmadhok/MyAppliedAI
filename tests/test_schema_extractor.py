"""
Unit tests for Schema Extractor module.

Tests schema extraction functionality including:
- Connection handling
- Table and column extraction
- Type normalization
- Primary/foreign key detection
"""

import pytest
import sqlite3
import tempfile
import os
from pathlib import Path
from typing import Dict

# Add src to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from auto_join_copilot.schema_extractor import (
    SchemaExtractor,
    ColumnInfo,
    TableInfo,
    extract_schema_sqlite,
)


@pytest.fixture
def sample_database():
    """
    Create a sample SQLite database with known schema for testing.
    
    Returns:
        Path to the temporary database file
    """
    # Create temporary database
    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create tables with various constraints
    cursor.execute("""
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name VARCHAR(100) NOT NULL,
            email VARCHAR(255),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    cursor.execute("""
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            order_date DATE,
            total DECIMAL(10, 2),
            status VARCHAR(20) DEFAULT 'pending',
            FOREIGN KEY (customer_id) REFERENCES customers(id)
        )
    """)
    
    cursor.execute("""
        CREATE TABLE products (
            id INTEGER PRIMARY KEY,
            name VARCHAR(200) NOT NULL,
            price DECIMAL(10, 2),
            quantity_available INTEGER
        )
    """)
    
    cursor.execute("""
        CREATE TABLE order_items (
            id INTEGER PRIMARY KEY,
            order_id INTEGER,
            product_id INTEGER,
            quantity INTEGER NOT NULL,
            unit_price DECIMAL(10, 2),
            FOREIGN KEY (order_id) REFERENCES orders(id),
            FOREIGN KEY (product_id) REFERENCES products(id)
        )
    """)
    
    conn.commit()
    conn.close()
    
    yield db_path
    
    # Cleanup
    try:
        os.unlink(db_path)
    except OSError:
        pass


@pytest.fixture
def schema_extractor(sample_database):
    """
    Create a SchemaExtractor instance for the sample database.
    
    Args:
        sample_database: Path to sample SQLite database
    
    Returns:
        SchemaExtractor instance
    """
    connection_string = f'sqlite:///{sample_database}'
    extractor = SchemaExtractor.from_connection_string(connection_string)
    yield extractor
    extractor.close()


class TestSchemaExtractorBasics:
    """Test basic SchemaExtractor functionality."""
    
    def test_connection_string_creation(self, sample_database):
        """Test creating SchemaExtractor from connection string."""
        connection_string = f'sqlite:///{sample_database}'
        extractor = SchemaExtractor.from_connection_string(connection_string)
        
        assert extractor is not None
        assert extractor.engine is not None
        assert extractor.inspector is not None
        
        extractor.close()
    
    def test_extract_table_names(self, schema_extractor):
        """Test extracting table names."""
        table_names = schema_extractor.extract_table_names()
        
        assert isinstance(table_names, list)
        assert len(table_names) == 4
        assert 'customers' in table_names
        assert 'orders' in table_names
        assert 'products' in table_names
        assert 'order_items' in table_names
    
    def test_extract_column_info(self, schema_extractor):
        """Test extracting column information."""
        columns = schema_extractor.extract_column_info('customers')
        
        assert isinstance(columns, list)
        assert len(columns) == 4
        
        # Check specific columns
        col_dict = {col.name: col for col in columns}
        
        # id column
        assert 'id' in col_dict
        id_col = col_dict['id']
        assert id_col.is_primary_key is True
        assert id_col.is_nullable is True  # SQLite doesn't enforce NOT NULL on INTEGER PRIMARY KEY
        
        # name column
        assert 'name' in col_dict
        name_col = col_dict['name']
        assert name_col.data_type == 'VARCHAR(100)'
        assert name_col.normalized_type == 'String'
        assert name_col.max_length == 100
        
        # email column
        assert 'email' in col_dict
        email_col = col_dict['email']
        assert email_col.max_length == 255
    
    def test_extract_table_info(self, schema_extractor):
        """Test extracting complete table information."""
        table_info = schema_extractor.extract_table_info('customers')
        
        assert isinstance(table_info, TableInfo)
        assert table_info.name == 'customers'
        assert len(table_info.columns) == 4
        assert table_info.primary_keys == ['id']
        
    def test_extract_all_tables(self, schema_extractor):
        """Test extracting all tables."""
        all_tables = schema_extractor.extract_all_tables()
        
        assert isinstance(all_tables, dict)
        assert len(all_tables) == 4
        
        table_names = list(all_tables.keys())
        assert 'customers' in table_names
        assert 'orders' in table_names
        assert 'products' in table_names
        assert 'order_items' in table_names
    
    def test_get_schema_summary(self, schema_extractor):
        """Test generating schema summary."""
        summary = schema_extractor.get_schema_summary()
        
        assert isinstance(summary, dict)
        assert summary['table_count'] == 4
        assert summary['total_columns'] == 18  # 4 (customers) + 5 (orders) + 4 (products) + 5 (order_items)
        assert summary['total_primary_keys'] == 4  # 1 per table
        assert summary['total_foreign_keys'] == 3  # orders.customer_id + order_items.order_id + order_items.product_id
        assert 'type_distribution' in summary
        assert 'table_names' in summary


class TestForeignKeys:
    """Test foreign key detection and extraction."""
    
    def test_detect_foreign_keys(self, schema_extractor):
        """Test that foreign keys are correctly detected."""
        orders_info = schema_extractor.extract_table_info('orders')
        
        # orders table should have customer_id as foreign key
        assert 'customer_id' in orders_info.foreign_keys
        fk_info = orders_info.foreign_keys['customer_id']
        assert len(fk_info) == 1
        assert fk_info[0]['table'] == 'customers'
        assert fk_info[0]['column'] == 'id'
    
    def test_multiple_foreign_keys(self, schema_extractor):
        """Test table with multiple foreign keys."""
        order_items_info = schema_extractor.extract_table_info('order_items')
        
        # order_items has FK to orders and products
        assert 'order_id' in order_items_info.foreign_keys
        assert 'product_id' in order_items_info.foreign_keys
        
        # Check targets
        assert order_items_info.foreign_keys['order_id'][0]['table'] == 'orders'
        assert order_items_info.foreign_keys['product_id'][0]['table'] == 'products'
    
    def test_no_foreign_keys(self, schema_extractor):
        """Test table with no foreign keys."""
        products_info = schema_extractor.extract_table_info('products')
        
        # products table has no foreign keys
        assert len(products_info.foreign_keys) == 0


class TestTypeNormalization:
    """Test data type normalization."""
    
    def test_normalize_integer_type(self, schema_extractor):
        """Test integer type normalization."""
        columns = schema_extractor.extract_column_info('customers')
        id_col = [c for c in columns if c.name == 'id'][0]
        assert id_col.normalized_type == 'Integer'
    
    def test_normalize_string_type(self, schema_extractor):
        """Test string type normalization."""
        columns = schema_extractor.extract_column_info('customers')
        name_col = [c for c in columns if c.name == 'name'][0]
        assert name_col.normalized_type == 'String'
    
    def test_normalize_datetime_type(self, schema_extractor):
        """Test datetime type normalization."""
        columns = schema_extractor.extract_column_info('customers')
        created_col = [c for c in columns if c.name == 'created_at'][0]
        assert created_col.normalized_type == 'DateTime'
    
    def test_normalize_decimal_type(self, schema_extractor):
        """Test decimal/float type normalization."""
        columns = schema_extractor.extract_column_info('orders')
        total_col = [c for c in columns if c.name == 'total'][0]
        assert total_col.normalized_type == 'Float'
        assert total_col.precision == 10
        assert total_col.scale == 2


class TestConvenienceFunctions:
    """Test convenience functions."""
    
    def test_extract_schema_sqlite(self, sample_database):
        """Test SQLite convenience function."""
        schemas = extract_schema_sqlite(sample_database)
        
        assert isinstance(schemas, dict)
        assert len(schemas) == 4
        assert all(isinstance(table_info, TableInfo) for table_info in schemas.values())


class TestColumnInfo:
    """Test ColumnInfo dataclass."""
    
    def test_column_info_creation(self):
        """Test creating ColumnInfo objects."""
        col_info = ColumnInfo(
            name="test_col",
            table_name="test_table",
            data_type="VARCHAR(100)",
            normalized_type="String",
            is_nullable=True,
            max_length=100,
            precision=None,
            scale=None,
            default_value=None,
            is_primary_key=False,
            is_foreign_key=False,
            foreign_key_targets=[]
        )
        
        assert col_info.name == "test_col"
        assert col_info.table_name == "test_table"
        assert col_info.normalized_type == "String"
        assert col_info.is_nullable is True
        assert col_info.is_primary_key is False


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_nonexistent_table(self, schema_extractor):
        """Test querying a non-existent table."""
        with pytest.raises(Exception):
            schema_extractor.extract_table_info('nonexistent_table')
    
    def test_empty_database(self):
        """Test extraction from empty database."""
        fd, db_path = tempfile.mkstemp(suffix='.db')
        os.close(fd)
        
        # Create empty database
        conn = sqlite3.connect(db_path)
        conn.close()
        
        try:
            connection_string = f'sqlite:///{db_path}'
            extractor = SchemaExtractor.from_connection_string(connection_string)
            
            table_names = extractor.extract_table_names()
            assert len(table_names) == 0
            
            summary = extractor.get_schema_summary()
            assert summary['table_count'] == 0
            assert summary['total_columns'] == 0
            
            extractor.close()
        finally:
            os.unlink(db_path)


# Run tests if executed directly
if __name__ == "__main__":
    pytest.main([__file__, '-v'])
