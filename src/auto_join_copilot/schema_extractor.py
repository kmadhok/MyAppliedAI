"""
Schema Extractor: Extract database table and column schemas using SQLAlchemy.

This module provides utilities to connect to databases and extract structured
information about tables, columns, data types, and constraints.
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import logging
from sqlalchemy import create_engine, inspect, MetaData, Table
from sqlalchemy.engine import Engine
from sqlalchemy.engine.reflection import Inspector

logger = logging.getLogger(__name__)


@dataclass
class ColumnInfo:
    """Information about a database column."""
    name: str
    table_name: str
    data_type: str
    normalized_type: str
    is_nullable: bool
    max_length: Optional[int]
    precision: Optional[int]
    scale: Optional[int]
    default_value: Optional[Any]
    is_primary_key: bool
    is_foreign_key: bool
    foreign_key_targets: List[str]  # List of (table_name, column_name) tuples


@dataclass
class TableInfo:
    """Information about a database table."""
    name: str
    columns: Dict[str, ColumnInfo]
    primary_keys: List[str]
    foreign_keys: Dict[str, List[Dict[str, str]]]  # column -> [(foreign_table, foreign_column), ...]


class SchemaExtractor:
    """
    Extracts schema information from a database.
    
    Supports multiple database backends through SQLAlchemy (PostgreSQL, MySQL,
    SQLite, etc.).
    """
    
    def __init__(self, engine: Engine):
        """
        Initialize the schema extractor.
        
        Args:
            engine: SQLAlchemy database engine
        """
        self.engine = engine
        self.inspector = inspect(engine)
    
    @classmethod
    def from_connection_string(cls, connection_string: str) -> 'SchemaExtractor':
        """
        Create a SchemaExtractor from a SQLAlchemy connection string.
        
        Args:
            connection_string: SQLAlchemy connection URL
                (e.g., 'postgresql://user:pass@localhost/dbname',
                      'mysql://user:pass@localhost/dbname',
                      'sqlite:///path/to/database.db')
        
        Returns:
            SchemaExtractor instance
        """
        engine = create_engine(connection_string)
        return cls(engine)
    
    def extract_table_names(self) -> List[str]:
        """
        Get all table names from the database.
        
        Returns:
            List of table names
        """
        try:
            table_names = self.inspector.get_table_names()
            logger.info(f"Found {len(table_names)} tables")
            return table_names
        except Exception as e:
            logger.error(f"Failed to extract table names: {e}")
            raise
    
    def extract_view_names(self) -> List[str]:
        """
        Get all view names from the database.
        
        Returns:
            List of view names
        """
        try:
            view_names = self.inspector.get_view_names()
            logger.info(f"Found {len(view_names)} views")
            return view_names
        except Exception as e:
            logger.error(f"Failed to extract view names: {e}")
            raise
    
    def extract_column_info(self, table_name: str) -> List[ColumnInfo]:
        """
        Extract column information for a specific table.
        
        Args:
            table_name: Name of the table
        
        Returns:
            List of ColumnInfo objects
        """
        try:
            columns = self.inspector.get_columns(table_name)
            pk_columns = self.inspector.get_pk_constraint(table_name)['constrained_columns']
            fk_info = self.inspector.get_foreign_keys(table_name)
            
            # Build foreign key lookup
            fk_targets = {}
            for fk in fk_info:
                constrained_column = fk['constrained_columns'][0]
                ref_table = fk['referred_table']
                ref_columns = fk['referred_columns']
                fk_targets[constrained_column] = {
                    'table': ref_table,
                    'columns': ref_columns
                }
            
            column_infos = []
            for col in columns:
                col_name = col['name']
                col_type = str(col['type'])
                
                # Normalize data type
                normalized_type = self._normalize_type(col_type)
                
                # Extract type-specific attributes
                max_length = None
                precision = None
                scale = None
                
                # Check for length/precision/scale in type string
                if 'VARCHAR' in col_type.upper() or 'CHAR' in col_type.upper():
                    import re
                    length_match = re.search(r'(\d+)', col_type)
                    if length_match:
                        max_length = int(length_match.group(1))
                elif 'DECIMAL' in col_type.upper() or 'NUMERIC' in col_type.upper():
                    import re
                    precision_scale = re.search(r'(\d+),\s*(\d+)', col_type)
                    if precision_scale:
                        precision = int(precision_scale.group(1))
                        scale = int(precision_scale.group(2))
                
                # Check constraints
                is_pk = col_name in pk_columns
                is_fk = col_name in fk_targets
                foreign_target_list = []
                if is_fk:
                    target = fk_targets[col_name]
                    foreign_target_list = [f"{target['table']}.{target['columns'][0]}"]
                
                column_info = ColumnInfo(
                    name=col_name,
                    table_name=table_name,
                    data_type=col_type,
                    normalized_type=normalized_type,
                    is_nullable=col.get('nullable', True),
                    max_length=max_length,
                    precision=precision,
                    scale=scale,
                    default_value=col.get('default'),
                    is_primary_key=is_pk,
                    is_foreign_key=is_fk,
                    foreign_key_targets=foreign_target_list
                )
                column_infos.append(column_info)
            
            return column_infos
        
        except Exception as e:
            logger.error(f"Failed to extract column info for table {table_name}: {e}")
            raise
    
    def extract_table_info(self, table_name: str) -> TableInfo:
        """
        Extract complete information about a table.
        
        Args:
            table_name: Name of the table
        
        Returns:
            TableInfo object
        """
        try:
            columns = self.extract_column_info(table_name)
            
            # Build column map
            column_map = {col.name: col for col in columns}
            
            # Extract primary keys
            primary_keys = [col.name for col in columns if col.is_primary_key]
            
            # Extract foreign keys
            foreign_keys = {}
            fk_info = self.inspector.get_foreign_keys(table_name)
            for fk in fk_info:
                constrained_col = fk['constrained_columns'][0]
                foreign_keys[constrained_col] = [
                    {
                        'table': fk['referred_table'],
                        'column': fk['referred_columns'][0]
                    }
                ]
            
            return TableInfo(
                name=table_name,
                columns=column_map,
                primary_keys=primary_keys,
                foreign_keys=foreign_keys
            )
        
        except Exception as e:
            logger.error(f"Failed to extract table info for {table_name}: {e}")
            raise
    
    def extract_all_tables(self) -> Dict[str, TableInfo]:
        """
        Extract information for all tables in the database.
        
        Returns:
            Dictionary mapping table names to TableInfo objects
        """
        try:
            table_names = self.extract_table_names()
            
            all_tables = {}
            for table_name in table_names:
                table_info = self.extract_table_info(table_name)
                all_tables[table_name] = table_info
            
            logger.info(f"Extracted schema for {len(all_tables)} tables")
            return all_tables
        
        except Exception as e:
            logger.error(f"Failed to extract all table schemas: {e}")
            raise
    
    def get_schema_summary(self) -> Dict[str, Any]:
        """
        Get a high-level summary of the database schema.
        
        Returns:
            Dictionary with schema summary statistics
        """
        try:
            table_names = self.extract_table_names()
            
            total_columns = 0
            total_primary_keys = 0
            total_foreign_keys = 0
            type_counts = {}
            
            for table_name in table_names:
                table_info = self.extract_table_info(table_name)
                total_columns += len(table_info.columns)
                total_primary_keys += len(table_info.primary_keys)
                
                for col_name, fk_list in table_info.foreign_keys.items():
                    total_foreign_keys += len(fk_list)
                
                for col in table_info.columns.values():
                    norm_type = col.normalized_type
                    type_counts[norm_type] = type_counts.get(norm_type, 0) + 1
            
            return {
                'table_count': len(table_names),
                'total_columns': total_columns,
                'total_primary_keys': total_primary_keys,
                'total_foreign_keys': total_foreign_keys,
                'type_distribution': type_counts,
                'table_names': table_names
            }
        
        except Exception as e:
            logger.error(f"Failed to generate schema summary: {e}")
            raise
    
    def _normalize_type(self, sql_type: str) -> str:
        """
        Normalize SQL data type to a canonical form.
        
        Args:
            sql_type: Raw SQL type string
        
        Returns:
            Normalized type category (e.g., 'Integer', 'String', 'DateTime', etc.)
        """
        type_upper = sql_type.upper()
        
        # Integer types
        if any(t in type_upper for t in ['INT', 'SERIAL']):
            return 'Integer'
        
        # String types
        if any(t in type_upper for t in ['CHAR', 'TEXT', 'VARCHAR']):
            return 'String'
        
        # Float/Decimal types
        if any(t in type_upper for t in ['FLOAT', 'REAL', 'DOUBLE', 'DECIMAL', 'NUMERIC']):
            return 'Float'
        
        # Boolean type
        if 'BOOL' in type_upper:
            return 'Boolean'
        
        # Date/Time types
        if any(t in type_upper for t in ['DATE', 'TIME', 'TIMESTAMP']):
            return 'DateTime'
        
        # Binary types
        if any(t in type_upper for t in ['BLOB', 'BINARY', 'BYTEA']):
            return 'Binary'
        
        # Default: return the original type
        return sql_type
    
    def close(self):
        """Close the database connection."""
        if hasattr(self.engine, 'dispose'):
            self.engine.dispose()


def extract_schema_sqlite(db_path: str) -> Dict[str, TableInfo]:
    """
    Convenience function to extract schema from a SQLite database.
    
    Args:
        db_path: Path to SQLite database file
    
    Returns:
        Dictionary mapping table names to TableInfo objects
    """
    connection_string = f'sqlite:///{db_path}'
    extractor = SchemaExtractor.from_connection_string(connection_string)
    try:
        return extractor.extract_all_tables()
    finally:
        extractor.close()


def extract_schema_postgresql(
    host: str,
    database: str,
    username: str,
    password: str,
    port: int = 5432
) -> Dict[str, TableInfo]:
    """
    Convenience function to extract schema from a PostgreSQL database.
    
    Args:
        host: Database host
        database: Database name
        username: Database username
        password: Database password
        port: Database port (default: 5432)
    
    Returns:
        Dictionary mapping table names to TableInfo objects
    """
    connection_string = f'postgresql://{username}:{password}@{host}:{port}/{database}'
    extractor = SchemaExtractor.from_connection_string(connection_string)
    try:
        return extractor.extract_all_tables()
    finally:
        extractor.close()


def extract_schema_mysql(
    host: str,
    database: str,
    username: str,
    password: str,
    port: int = 3306
) -> Dict[str, TableInfo]:
    """
    Convenience function to extract schema from a MySQL database.
    
    Args:
        host: Database host
        database: Database name
        username: Database username
        password: Database password
        port: Database port (default: 3306)
    
    Returns:
        Dictionary mapping table names to TableInfo objects
    """
    connection_string = f'mysql+pymysql://{username}:{password}@{host}:{port}/{database}'
    extractor = SchemaExtractor.from_connection_string(connection_string)
    try:
        return extractor.extract_all_tables()
    finally:
        extractor.close()


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Example with SQLite (requires a database file)
    try:
        schemas = extract_schema_sqlite('/path/to/database.db')
        for table_name, table_info in schemas.items():
            print(f"\nTable: {table_name}")
            print(f"  Columns: {len(table_info.columns)}")
            print(f"  Primary Keys: {table_info.primary_keys}")
            print(f"  Foreign Keys: {list(table_info.foreign_keys.keys())}")
    except Exception as e:
        logger.info(f"Example usage requires a database file: {e}")
