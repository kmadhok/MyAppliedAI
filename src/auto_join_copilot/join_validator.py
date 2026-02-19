"""
Join Validator: Validate and score join candidates between database tables.

This module provides utilities to:
- Generate SQL join queries for candidate column pairs
- Execute joins and analyze results (cardinality, data overlap, integrity)
- Score join correctness using heuristics and statistical patterns
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import logging
import numpy as np
from sqlalchemy import text, create_engine
from collections import Counter

from .schema_extractor import ColumnInfo
from .feature_extraction import ColumnFeatures
from .similarity_model import SimilarityScore

logger = logging.getLogger(__name__)


@dataclass
class JoinCandidate:
    """
    A candidate join between two tables.
    
    Contains the join condition and similarity score from the similarity model.
    """
    table1: str
    column1: str
    table2: str
    column2: str
    
    # Similarity score from similarity model
    similarity_score: float
    
    # Type of join (inner, left, right, full)
    join_type: str = 'inner'
    
    # Additional columns in join condition (for composite keys)
    additional_conditions: List[Tuple[str, str]] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'table1': self.table1,
            'column1': self.column1,
            'table2': self.table2,
            'column2': self.column2,
            'similarity_score': self.similarity_score,
            'join_type': self.join_type,
            'additional_conditions': self.additional_conditions,
        }


@dataclass
class JoinResult:
    """
    Result of executing and validating a join candidate.
    
    Contains execution statistics and validation heuristics.
    """
    # Join candidate details
    candidate: JoinCandidate
    
    # Execution statistics
    execution_time_seconds: float
    row_count: int
    
    # Validation scores
    row_count_sanity_score: float
    foreign_key_pattern_score: float
    integrity_score: float
    overall_validity_score: float
    
    # Additional metrics
    details: Dict[str, Any] = field(default_factory=list)
    
    def __post_init__(self):
        if self.details is None:
            self.details = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'candidate': self.candidate.to_dict(),
            'execution_time_seconds': self.execution_time_seconds,
            'row_count': self.row_count,
            'row_count_sanity_score': self.row_count_sanity_score,
            'foreign_key_pattern_score': self.foreign_key_pattern_score,
            'integrity_score': self.integrity_score,
            'overall_validity_score': self.overall_validity_score,
            'details': self.details,
        }


class SQLQueryRunner:
    """
    Execute SQL queries and capture results with statistics.
    """
    
    def __init__(self, engine):
        """
        Initialize the SQL query runner.
        
        Args:
            engine: SQLAlchemy engine instance
        """
        self.engine = engine
    
    def execute_query(
        self,
        query: str,
        capture_sample: int = 0
    ) -> Tuple[int, float, List[Tuple]]:
        """
        Execute SQL query and capture results.
        
        Args:
            query: SQL query string
            capture_sample: Number of rows to capture (0 for no sample)
        
        Returns:
            Tuple of (row_count, execution_time_seconds, sample_rows)
        """
        import time
        start_time = time.time()
        
        sample_rows = []
        row_count = 0
        
        try:
            with self.engine.connect() as conn:
                # Execute query
                if capture_sample > 0:
                    query = f"{query} LIMIT {capture_sample}"
                
                result = conn.execute(text(query))
                
                # Capture results
                sample_rows = list(result.fetchall())
                row_count = len(sample_rows)
                
                # If we limited sample, do a separate COUNT query
                if capture_sample > 0 and row_count == capture_sample:
                    count_query = f"SELECT COUNT(*) FROM ({query}) AS subq"
                    count_result = conn.execute(text(count_query)).fetchone()
                    row_count = count_result[0]
                
        except Exception as e:
            logger.error(f"Query execution failed: {e}")
            raise
        
        execution_time = time.time() - start_time
        
        return row_count, execution_time, sample_rows
    
    def get_table_stats(
        self,
        table_name: str
    ) -> Dict[str, Any]:
        """
        Get statistics about a table.
        
        Args:
            table_name: Name of the table
        
        Returns:
            Dictionary with table statistics
        """
        stats = {
            'row_count': 0,
            'column_count': 0,
            'columns': [],
        }
        
        try:
            # Row count
            count_query = f"SELECT COUNT(*) FROM {table_name}"
            with self.engine.connect() as conn:
                result = conn.execute(text(count_query)).fetchone()
                stats['row_count'] = result[0] if result else 0
            
            # Column info
            info_query = f"PRAGMA table_info({table_name})"  # SQLite
            with self.engine.connect() as conn:
                columns = conn.execute(text(info_query)).fetchall()
                stats['column_count'] = len(columns)
                stats['columns'] = [col[1] for col in columns]  # Column name at index 1
                
        except Exception as e:
            logger.warning(f"Failed to get table stats for {table_name}: {e}")
        
        return stats


class JoinValidator:
    """
    Validate join candidates using statistical heuristics.
    
    Implements validation heuristics:
    - Row-count sanity checks
    - Foreign-key-like patterns
    - Join cardinality analysis
    - Data overlap and integrity
    """
    
    def __init__(
        self,
        engine,
        similarity_threshold: float = 0.5
    ):
        """
        Initialize the join validator.
        
        Args:
            engine: SQLAlchemy engine instance
            similarity_threshold: Minimum similarity score to consider
        """
        self.engine = engine
        self.query_runner = SQLQueryRunner(engine)
        self.similarity_threshold = similarity_threshold
    
    def generate_join_query(
        self,
        candidate: JoinCandidate
    ) -> str:
        """
        Generate SQL join query for a candidate.
        
        Args:
            candidate: JoinCandidate to generate query for
        
        Returns:
            SQL query string
        """
        join_clauses = [
            f"{candidate.table1}.{candidate.column1} = {candidate.table2}.{candidate.column2}"
        ]
        
        # Add additional conditions if present (for composite keys)
        for col1, col2 in candidate.additional_conditions:
            join_clauses.append(
                f"{candidate.table1}.{col1} = {candidate.table2}.{col2}"
            )
        
        join_clause = " AND ".join(join_clauses)
        
        query = f"""
            SELECT *
            FROM {candidate.table1}
            {candidate.join_type.upper()} JOIN {candidate.table2}
            ON {join_clause}
        """
        
        return query.strip()
    
    def compute_row_count_sanity(
        self,
        row_count: int,
        table1_row_count: int,
        table2_row_count: int,
        join_type: str = 'inner'
    ) -> float:
        """
        Compute row-count sanity score.
        
        Checks if the join result row count makes sense given:
        - Inner join: should be reasonable given table sizes
        - Left join: row_count >= table1, ideally = table1
        - Right join: row_count >= table2, ideally = table2
        
        Score ranges from 0.0 to 1.0.
        
        For inner joins, the score is based on how close the result is to
        expected cardinality patterns (one-to-many, many-to-one, many-to-many).
        
        Args:
            row_count: Result row count from join
            table1_row_count: Row count of first table
            table2_row_count: Row count of second table
            join_type: Type of join
        
        Returns:
            Row-count sanity score (0.0 to 1.0)
        """
        if table1_row_count == 0 or table2_row_count == 0:
            return 0.0
        
        if join_type == 'inner':
            # Inner join: evaluate based on cardinality pattern
            min_rows = min(table1_row_count, table2_row_count)
            max_rows = table1_row_count * table2_row_count  # Worst case many-to-many
            
            # If row_count == min_rows: perfect one-to-one or one-to-many (no duplicates)
            if row_count == min_rows:
                return 1.0
            
            # If row_count > min_rows but <= max_rows:
            # Could be one-to-many with duplicates or many-to-many
            # Score based on how reasonable the expansion is
            if row_count <= max_rows:
                # Check if row_count is closer to min_rows (one-to-many)
                # or max_rows (many-to-many)
                # For one-to-many: row_count should be somewhat close to larger table
                max_table = max(table1_row_count, table2_row_count)
                
                if row_count <= max_table * 2:
                    # Reasonable expansion for one-to-many
                    return 1.0
                elif row_count <= max_table * 5:
                    # Some expansion but still reasonable
                    return 0.7
                else:
                    # Too much expansion, likely many-to-many
                    ratio = max_table / row_count
                    return max(0.3, ratio)
            
            # row_count > max_table: shouldn't happen in a valid join
            return 0.0
        
        elif join_type == 'left':
            # Left join: row_count should be >= table1, ideally = table1
            if row_count < table1_row_count:
                return 0.0  # Something is wrong
            elif row_count == table1_row_count:
                return 1.0  # Perfect: every row in table1 has 0 or 1 matches
            else:
                # Some rows have multiple matches, reduce score
                ratio = table1_row_count / row_count
                return max(0.3, ratio)  # Allow some many-to-many
        
        elif join_type == 'right':
            # Right join: similar to left join
            if row_count < table2_row_count:
                return 0.0
            elif row_count == table2_row_count:
                return 1.0
            else:
                ratio = table2_row_count / row_count
                return max(0.3, ratio)
        
        # Default
        return 0.5
    
    def compute_foreign_key_pattern(
        self,
        table1_name: str,
        column1_name: str,
        table2_name: str,
        column2_name: str,
        features1: Optional[ColumnFeatures] = None,
        features2: Optional[ColumnFeatures] = None
    ) -> float:
        """
        Compute foreign-key-like pattern score.
        
        Evaluates if the join looks like a foreign-key relationship:
        - Column names: one ends with _id/_uuid/etc., the other is just "id"/"uuid"
        - One column is unique (primary key), the other has duplicates
        - Both columns have similar data distributions
        
        Score ranges from 0.0 to 1.0.
        
        Args:
            table1_name: Name of first table
            column1_name: Name of first column
            table2_name: Name of second table
            column2_name: Name of second column
            features1: Features of first column (optional)
            features2: Features of second column (optional)
        
        Returns:
            Foreign-key pattern score (0.0 to 1.0)
        """
        score = 0.0
        components = 0
        penalty = 0.0
        
        # Common ID/key suffixes
        key_suffixes = ['_id', '_uid', '_gid', '_uuid', '_key']
        
        # Check if column names reference the other table
        table_ref_found = False
        for suffix in key_suffixes:
            if column1_name.endswith(suffix):
                ref_col = column1_name[:-len(suffix)]
                if column2_name == ref_col or \
                   table2_name.lower() == ref_col or \
                   table2_name.lower().startswith(ref_col) or \
                   ref_col + 's' in table2_name.lower() or \
                   ref_col + 'es' in table2_name.lower():
                    table_ref_found = True
                    break
            
            if column2_name.endswith(suffix):
                ref_col = column2_name[:-len(suffix)]
                if column1_name == ref_col or \
                   table1_name.lower() == ref_col or \
                   table1_name.lower().startswith(ref_col) or \
                   ref_col + 's' in table1_name.lower() or \
                   ref_col + 'es' in table1_name.lower():
                    table_ref_found = True
                    break
        
        # Name pattern evaluation
        name1_is_key = any(column1_name.endswith(suffix) or column1_name == suffix[1:] for suffix in key_suffixes)
        name2_is_key = any(column2_name.endswith(suffix) or column2_name == suffix[1:] for suffix in key_suffixes)
        
        if table_ref_found:
            # Strong signal: column references the other table
            score += 0.8
            components += 1
        elif name1_is_key and name2_is_key:
            # Both are key columns but no clear table reference - ambiguous
            score += 0.3
            components += 1
            penalty += 0.2
        elif name1_is_key or name2_is_key:
            # Only one is a key column
            score += 0.4
            components += 1
        
        # Feature-based patterns (if features available)
        if features1 and features2:
            # PK/FK pattern
            if (features1.is_pk_column and features2.is_fk_column) or \
               (features1.is_fk_column and features2.is_pk_column):
                score += 0.8
                components += 1
            elif features1.is_pk_column and features2.is_pk_column:
                # Both are PKs - penalize
                penalty += 0.4
                components += 1
            
            # Uniqueness patterns
            unique_ratio1 = features1.unique_count / max(features1.sample_count, 1)
            unique_ratio2 = features2.unique_count / max(features2.sample_count, 1)
            
            if unique_ratio1 > 0.95 and unique_ratio2 < 0.95:
                score += 0.6
                components += 1
            elif unique_ratio2 > 0.95 and unique_ratio1 < 0.95:
                score += 0.6
                components += 1
            elif unique_ratio1 > 0.95 and unique_ratio2 > 0.95 and components == 0:
                # Both unique but no other signals - penalize
                penalty += 0.3
                components += 1
        
        # Apply penalty (applied per component to keep score in [0,1])
        if penalty > 0 and components > 0:
            score = score - penalty
            score = max(0.0, score)
        
        return score / components if components > 0 else 0.0
    
    def compute_integrity_score(
        self,
        sample_rows: List[Tuple],
        num_columns: int,
    ) -> float:
        """
        Compute join integrity score from sample results.
        
        Checks:
        - No null in join columns (should match)
        - Reasonable cardinality (not exploding)
        - No data quality issues
        
        Score ranges from 0.0 to 1.0.
        
        Args:
            sample_rows: Sample rows from join result
            num_columns: Expected number of columns
        
        Returns:
            Integrity score (0.0 to 1.0)
        """
        if len(sample_rows) == 0:
            return 0.0
        
        score = 1.0
        
        # Check column count
        if len(sample_rows[0]) != num_columns:
            score *= 0.5  # Deduct score if column count mismatch
            logger.warning(f"Column count mismatch: expected {num_columns}, got {len(sample_rows[0])}")
        
        # Check for nulls in join columns (would be inner join only)
        # This is a simplified check
        for row in sample_rows:
            if None in row[:2]:  # Check first two columns (join keys)
                score *= 0.9
                break
        
        # Check for reasonable cardinality
        # If sample has many duplicates, might indicate many-to-many
        # This is OK but not ideal for FK relationships
        if len(sample_rows) > 10:
            value_counts = Counter(row[0] for row in sample_rows)
            max_count = max(value_counts.values())
            if max_count > 5:
                score *= 0.9
    
        return score
    
    def validate_join(
        self,
        candidate: JoinCandidate,
        features1: Optional[ColumnFeatures] = None,
        features2: Optional[ColumnFeatures] = None
    ) -> JoinResult:
        """
        Validate a join candidate by executing it and analyzing results.
        
        Args:
            candidate: JoinCandidate to validate
            features1: Features of first column (optional)
            features2: Features of second column (optional)
        
        Returns:
            JoinResult with validation scores
        """
        logger.info(f"Validating join: {candidate.table1}.{candidate.column1} <-> {candidate.table2}.{candidate.column2}")
        
        # Generate and execute join query
        query = self.generate_join_query(candidate)
        row_count, execution_time, sample_rows = self.query_runner.execute_query(
            query,
            capture_sample=100
        )
        
        # Get table statistics
        table1_stats = self.query_runner.get_table_stats(candidate.table1)
        table2_stats = self.query_runner.get_table_stats(candidate.table2)
        
        # Compute validation scores
        row_count_score = self.compute_row_count_sanity(
            row_count,
            table1_stats['row_count'],
            table2_stats['row_count'],
            candidate.join_type
        )
        
        fk_pattern_score = self.compute_foreign_key_pattern(
            candidate.table1,
            candidate.column1,
            candidate.table2,
            candidate.column2,
            features1,
            features2
        )
        
        integrity_score = self.compute_integrity_score(
            sample_rows,
            len(table1_stats['columns']) + len(table2_stats['columns'])
        )
        
        # Overall validity score (weighted combination)
        overall_score = (
            0.4 * row_count_score +
            0.4 * fk_pattern_score +
            0.2 * integrity_score
        )
        
        # Additional details
        details = {
            'table1_row_count': table1_stats['row_count'],
            'table2_row_count': table2_stats['row_count'],
            'join_query': query,
            'sample_rows_count': len(sample_rows),
            'row_count_ratio': row_count / max(min(table1_stats['row_count'], table2_stats['row_count']), 1),
        }
        
        result = JoinResult(
            candidate=candidate,
            execution_time_seconds=execution_time,
            row_count=row_count,
            row_count_sanity_score=row_count_score,
            foreign_key_pattern_score=fk_pattern_score,
            integrity_score=integrity_score,
            overall_validity_score=overall_score,
            details=details,
        )
        
        logger.info(
            f"Join validation complete: score={overall_score:.3f}, "
            f"rows={row_count}, time={execution_time:.3f}s"
        )
        
        return result


class JoinCandidateGenerator:
    """
    Generate join candidates from similarity scores.
    
    Creates top-k join candidates based on similarity scores.
    """
    
    def __init__(
        self,
        min_similarity: float = 0.5,
        max_candidates: int = 100
    ):
        """
        Initialize the join candidate generator.
        
        Args:
            min_similarity: Minimum similarity score to consider
            max_candidates: Maximum number of candidates to generate
        """
        self.min_similarity = min_similarity
        self.max_candidates = max_candidates
    
    def generate_candidates(
        self,
        similarity_scores: List[SimilarityScore]
    ) -> List[JoinCandidate]:
        """
        Generate join candidates from similarity scores.
        
        Filters by min_similarity and max_candidates, then creates JoinCandidate
        objects.
        
        Args:
            similarity_scores: List of SimilarityScore objects
        
        Returns:
            List of JoinCandidate objects, sorted by similarity descending
        """
        # Filter by min_similarity
        filtered = [
            s for s in similarity_scores
            if s.overall_score >= self.min_similarity
        ]
        
        # Sort by similarity descending
        filtered.sort(key=lambda s: s.overall_score, reverse=True)
        
        # Limit to max_candidates
        filtered = filtered[:self.max_candidates]
        
        # Create JoinCandidate objects
        candidates = []
        for score in filtered:
            candidate = JoinCandidate(
                table1=score.table1,
                column1=score.column1,
                table2=score.table2,
                column2=score.column2,
                similarity_score=score.overall_score,
                join_type='inner',  # Default to inner join
            )
            candidates.append(candidate)
        
        logger.info(f"Generated {len(candidates)} join candidates")
        return candidates


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Create engine
    engine = create_engine('sqlite:///database.db')
    
    # Create validator
    validator = JoinValidator(engine, similarity_threshold=0.5)
    
    # Generate candidate
    candidate = JoinCandidate(
        table1='orders',
        column1='customer_id',
        table2='customers',
        column2='id',
        similarity_score=0.85,
        join_type='inner'
    )
    
    # Validate
    result = validator.validate_join(candidate)
    print(f"Join score: {result.overall_validity_score:.3f}")
