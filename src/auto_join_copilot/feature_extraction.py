"""
Feature Extraction: Extract features from database columns for similarity scoring.

This module provides utilities to extract features from columns including:
- Name-based embeddings (using pre-trained NLP models)
- Data-type encoding
- Value statistics (for sampled data)
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import logging
import re
import numpy as np
from collections import Counter
from sqlalchemy import text

from .schema_extractor import ColumnInfo, SchemaExtractor

logger = logging.getLogger(__name__)


@dataclass
class ColumnFeatures:
    """
    Extracted features for a database column.
    
    Contains all features needed for similarity scoring between columns.
    """
    # Identification
    table_name: str
    column_name: str
    
    # Name-based features
    normalized_name: str
    name_embedding: Optional[np.ndarray] = None  # Pre-computed embedding
    name_length: int = 0
    name_keywords: List[str] = field(default_factory=list)
    
    # Type-based features
    data_type: str = ""
    normalized_type: str = ""
    is_nullable: bool = True
    max_length: Optional[int] = None
    precision: Optional[int] = None
    scale: Optional[int] = None
    
    # Value statistics (from sampled data)
    sample_count: int = 0
    unique_count: int = 0
    null_count: int = 0
    avg_length: float = 0.0
    min_value: Optional[Any] = None
    max_value: Optional[Any] = None
    
    # Semantic features
    is_id_column: bool = False
    is_code_column: bool = False
    is_ref_column: bool = False
    is_key_column: bool = False
    is_fk_column: bool = False
    is_pk_column: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (for serialization)."""
        result = {
            'table_name': self.table_name,
            'column_name': self.column_name,
            'normalized_name': self.normalized_name,
            'name_length': self.name_length,
            'name_keywords': self.name_keywords,
            'data_type': self.data_type,
            'normalized_type': self.normalized_type,
            'is_nullable': self.is_nullable,
            'max_length': self.max_length,
            'precision': self.precision,
            'scale': self.scale,
            'sample_count': self.sample_count,
            'unique_count': self.unique_count,
            'null_count': self.null_count,
            'avg_length': self.avg_length,
            'is_id_column': self.is_id_column,
            'is_code_column': self.is_code_column,
            'is_ref_column': self.is_ref_column,
            'is_key_column': self.is_key_column,
            'is_fk_column': self.is_fk_column,
            'is_pk_column': self.is_pk_column,
        }
        
        # Embedding if present
        if self.name_embedding is not None:
            result['name_embedding'] = self.name_embedding.tolist()
        
        # Min/max if present and serializable
        if self.min_value is not None:
            try:
                result['min_value'] = self.min_value
            except TypeError:
                result['min_value'] = str(self.min_value)
        
        if self.max_value is not None:
            try:
                result['max_value'] = self.max_value
            except TypeError:
                result['max_value'] = str(self.max_value)
        
        return result


class NameEmbedder:
    """
    Generate embeddings for column names using pre-trained NLP models.
    
    Uses sentence-transformers for semantic similarity.
    """
    
    # Keywords that indicate join-related columns
    JOIN_KEYWORDS = {
        'id', 'key', 'code', 'ref', 'fk', 'pk', 'uid', 'guid',
        'customer', 'order', 'product', 'user', 'employee',
        'ship', 'supplier', 'category', 'region', 'territory'
    }
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the name embedder.
        
        Args:
            model_name: Name of the sentence-transformers model
                (default: 'all-MiniLM-L6-v2' - fast and good for short text)
        """
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            logger.info(f"Loaded sentence-transformers model: {self.model_name}")
        except ImportError:
            logger.warning(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
            self.model = None
        except Exception as e:
            logger.error(f"Failed to load model {self.model_name}: {e}")
            self.model = None
    
    def is_available(self) -> bool:
        """Check if the embedder is available."""
        return self.model is not None
    
    def embed(self, name: str) -> Optional[np.ndarray]:
        """
        Generate embedding for a column name.
        
        Args:
            name: Column name
        
        Returns:
            Embedding vector (numpy array) or None if not available
        """
        if self.model is None:
            return None
        
        try:
            # Normalize name first
            normalized = self.normalize_name(name)
            embedding = self.model.encode(normalized, convert_to_numpy=True)
            return embedding
        except Exception as e:
            logger.error(f"Failed to embed name '{name}': {e}")
            return None
    
    def normalize_name(self, name: str) -> str:
        """
        Normalize column name for consistent embedding.

        - Convert to lowercase
        - Replace underscores, hyphens, spaces with underscores
        - Convert camelCase/PascalCase to snake_case

        Args:
            name: Raw column name

        Returns:
            Normalized name
        """
        # First, replace existing separators with underscores
        normalized = re.sub(r'[-\s]+', '_', name)

        # Convert camelCase to snake_case:
        # Insert underscore before uppercase letters that are followed by lowercase
        # and preceded by lowercase (handles "customerID" -> "customerID" then later)
        normalized = re.sub(r'([a-z])([A-Z])', r'\1_\2', normalized)

        # Also handle consecutive uppercase -> lowercase (e.g., "Customer" -> "Customer")
        # Actually, the above regex handles that too

        # Convert to lowercase
        normalized = normalized.lower()

        # Remove special characters except underscores
        normalized = re.sub(r'[^a-z0-9_]', '', normalized)

        # Collapse multiple underscores into single underscore
        normalized = re.sub(r'_+', '_', normalized)

        # Remove leading/trailing underscores
        normalized = normalized.strip('_')

        return normalized
    
    def extract_keywords(self, name: str) -> List[str]:
        """
        Extract relevant keywords from column name.
        
        Args:
            name: Column name
        
        Returns:
            List of keywords indicating join relevance
        """
        normalized = self.normalize_name(name)
        parts = normalized.split('_')
        
        keywords = []
        for part in parts:
            if part in self.JOIN_KEYWORDS:
                keywords.append(part)
        
        return keywords
    
    def classify_column_type(self, name: str) -> Dict[str, bool]:
        """
        Classify column type based on name patterns.

        Args:
            name: Column name

        Returns:
            Dictionary with classification flags
        """
        normalized = self.normalize_name(name)

        # Use word boundary or underscore as separator
        id_pattern = r'(^|[_])id([_]|$)'
        code_pattern = r'(^|[_])code([_]|$)'
        ref_pattern = r'(^|[_])ref([_]|$)'
        key_pattern = r'(^|[_])key([_]|$)'

        return {
            'is_id_column': bool(re.search(id_pattern, normalized) or normalized.endswith('_id')),
            'is_code_column': bool(re.search(code_pattern, normalized)),
            'is_ref_column': bool(re.search(ref_pattern, normalized)),
            'is_key_column': bool(re.search(key_pattern, normalized)),
            'is_fk_column': bool(normalized.endswith('_id') or 'fk' in normalized),
            'is_pk_column': bool('id' in normalized and normalized.count('_') < 2),
        }


class FeatureExtractor:
    """
    Extract comprehensive features from database columns.
    
    Combines schema information with sampled data statistics.
    """
    
    def __init__(
        self,
        schema_extractor: SchemaExtractor,
        embedder: Optional[NameEmbedder] = None,
        sample_size: int = 1000
    ):
        """
        Initialize the feature extractor.
        
        Args:
            schema_extractor: SchemaExtractor instance
            embedder: NameEmbedder instance (creates default if None)
            sample_size: Number of rows to sample for statistics
        """
        self.schema_extractor = schema_extractor
        self.embedder = embedder or NameEmbedder()
        self.sample_size = sample_size
    
    def extract_column_features(
        self,
        table_name: str,
        column_name: str
    ) -> ColumnFeatures:
        """
        Extract all features for a specific column.
        
        Args:
            table_name: Name of the table
            column_name: Name of the column
        
        Returns:
            ColumnFeatures object with all extracted features
        """
        # Get column info from schema
        table_info = self.schema_extractor.extract_table_info(table_name)
        col_info = table_info.columns[column_name]
        
        # Name-based features
        normalized_name = self.embedder.normalize_name(column_name)
        name_embedding = self.embedder.embed(column_name)
        name_length = len(normalized_name)
        name_keywords = self.embedder.extract_keywords(column_name)
        
        # Name classification
        classification = self.embedder.classify_column_type(column_name)
        
        # Type-based features
        data_type = col_info.data_type
        normalized_type = col_info.normalized_type
        is_nullable = col_info.is_nullable
        max_length = col_info.max_length
        precision = col_info.precision
        scale = col_info.scale
        
        # Create features object
        features = ColumnFeatures(
            table_name=table_name,
            column_name=column_name,
            normalized_name=normalized_name,
            name_embedding=name_embedding,
            name_length=name_length,
            name_keywords=name_keywords,
            data_type=data_type,
            normalized_type=normalized_type,
            is_nullable=is_nullable,
            max_length=max_length,
            precision=precision,
            scale=scale,
            is_pk_column=col_info.is_primary_key,
            is_fk_column=col_info.is_foreign_key,
            is_id_column=classification['is_id_column'],
            is_code_column=classification['is_code_column'],
            is_ref_column=classification['is_ref_column'],
            is_key_column=classification['is_key_column'],
        )
        
        # Value statistics (if possible)
        try:
            value_stats = self._compute_value_statistics(
                table_name,
                column_name,
                normalized_type
            )
            features.sample_count = value_stats['sample_count']
            features.unique_count = value_stats['unique_count']
            features.null_count = value_stats['null_count']
            features.avg_length = value_stats['avg_length']
            features.min_value = value_stats['min_value']
            features.max_value = value_stats['max_value']
        except Exception as e:
            logger.warning(
                f"Failed to compute value statistics for {table_name}.{column_name}: {e}"
            )
        
        return features
    
    def extract_all_features(self, table_names: Optional[List[str]] = None) -> Dict[str, ColumnFeatures]:
        """
        Extract features for all columns in specified tables.
        
        Args:
            table_names: List of table names (None for all tables)
        
        Returns:
            Dictionary mapping 'table.column' to ColumnFeatures
        """
        if table_names is None:
            table_names = self.schema_extractor.extract_table_names()
        
        all_features = {}
        
        for table_name in table_names:
            table_info = self.schema_extractor.extract_table_info(table_name)
            
            for column_name in table_info.columns.keys():
                try:
                    features = self.extract_column_features(table_name, column_name)
                    key = f"{table_name}.{column_name}"
                    all_features[key] = features
                except Exception as e:
                    logger.error(
                        f"Failed to extract features for {table_name}.{column_name}: {e}"
                    )
        
        logger.info(f"Extracted features for {len(all_features)} columns")
        return all_features
    
    def _compute_value_statistics(
        self,
        table_name: str,
        column_name: str,
        normalized_type: str
    ) -> Dict[str, Any]:
        """
        Compute statistics from sampled column values.
        
        Args:
            table_name: Table name
            column_name: Column name
            normalized_type: Normalized data type
        
        Returns:
            Dictionary with statistics
        """
        query = text(f"""
            SELECT 
                COUNT(*) as sample_count,
                COUNT(DISTINCT {column_name}) as unique_count,
                COUNT({column_name}) as non_null_count,
                AVG(LENGTH(CAST({column_name} AS TEXT))) as avg_length
            FROM {table_name}
            LIMIT {self.sample_size}
        """)
        
        with self.schema_extractor.engine.connect() as conn:
            result = conn.execute(query).fetchone()
            
            sample_count = result[0] or 0
            unique_count = result[1] or 0
            non_null_count = result[2] or 0
            avg_length = float(result[3] or 0)
            null_count = sample_count - non_null_count
        
        # Min/Max values
        min_value, max_value = None, None
        
        if normalized_type in ['Integer', 'Float']:
            query = text(f"""
                SELECT MIN({column_name}), MAX({column_name})
                FROM {table_name}
                WHERE {column_name} IS NOT NULL
                LIMIT {self.sample_size}
            """)
            with self.schema_extractor.engine.connect() as conn:
                result = conn.execute(query).fetchone()
                min_value = result[0]
                max_value = result[1]
        
        return {
            'sample_count': sample_count,
            'unique_count': unique_count,
            'null_count': null_count,
            'avg_length': avg_length,
            'min_value': min_value,
            'max_value': max_value,
        }


def extract_features_sqlite(db_path: str) -> Dict[str, ColumnFeatures]:
    """
    Convenience function to extract features from a SQLite database.
    
    Args:
        db_path: Path to SQLite database file
    
    Returns:
        Dictionary mapping 'table.column' to ColumnFeatures
    """
    from .schema_extractor import extract_schema_sqlite
    
    schemas = extract_schema_sqlite(db_path)
    extractor = FeatureExtractor(
        schema_extractor=schemas[''],
        embedder=NameEmbedder()
    )
    
    # This is a simplified version - in practice, we need to pass a SchemaExtractor
    # rather than the extracted schemas. This would need refactoring.
    raise NotImplementedError(
        "Use FeatureExtractor with SchemaExtractor for now. "
        "This convenience function needs to be implemented."
    )


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Example
    from .schema_extractor import SchemaExtractor
    
    # Create extractor
    extractor = FeatureExtractor(
        schema_extractor=SchemaExtractor.from_connection_string('sqlite:///database.db'),
        embedder=NameEmbedder()
    )
    
    # Extract features for all columns
    all_features = extractor.extract_all_features()
    
    # Print features for a specific column
    key = 'orders.customer_id'
    if key in all_features:
        features = all_features[key]
        print(f"Features for {key}:")
        print(f"  Normalized name: {features.normalized_name}")
        print(f"  Keywords: {features.name_keywords}")
        print(f"  Type: {features.normalized_type}")
        print(f"  Sample count: {features.sample_count}")
        print(f"  Unique count: {features.unique_count}")
