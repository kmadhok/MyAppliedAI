"""
CLI: Command-line interface for Auto-Join Copilot.

Provides interactive and command-line tools for discovering joins between
database tables.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

import sqlalchemy
from sqlalchemy import create_engine

from .schema_extractor import SchemaExtractor
from .feature_extraction import FeatureExtractor
from .similarity_model import SimilarityScorer, JoinCandidateGenerator
from .join_validator import JoinValidator, JoinResult


# Configure logging
def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def find_joins(
    db_url: str,
    table1: Optional[str] = None,
    table2: Optional[str] = None,
    min_similarity: float = 0.5,
    top_k: int = 10,
    verbose: bool = False
):
    """
    Find join relationships between database tables.
    
    Args:
        db_url: Database connection string
        table1: First table to join (optional, if None uses all tables)
        table2: Second table to join (optional, if None uses all tables)
        min_similarity: Minimum similarity score to consider
        top_k: Number of top results to display
        verbose: Enable verbose output
    """
    setup_logging(verbose)
    logger = logging.getLogger(__name__)
    
    try:
        # Connect to database
        logger.info(f"Connecting to database: {db_url}")
        engine = create_engine(db_url)
        
        # Extract schema
        logger.info("Extracting schema...")
        schema_extractor = SchemaExtractor(engine)
        table_names = schema_extractor.extract_table_names()
        
        # Filter tables if specified
        if table1 and table2:
            if table1 not in table_names:
                logger.error(f"Table '{table1}' not found")
                sys.exit(1)
            if table2 not in table_names:
                logger.error(f"Table '{table2}' not found")
                sys.exit(1)
            target_tables = [table1, table2]
        elif table1:
            if table1 not in table_names:
                logger.error(f"Table '{table1}' not found")
                sys.exit(1)
            target_tables = table_names
        else:
            target_tables = table_names
        
        logger.info(f"Found {len(target_tables)} tables to analyze")
        
        # Extract features
        logger.info("Extracting column features...")
        feature_extractor = FeatureExtractor(schema_extractor)
        features_map = feature_extractor.extract_all_features(target_tables)
        logger.info(f"Extracted features for {len(features_map)} columns")
        
        # Compute similarity scores
        logger.info("Computing similarity scores...")
        similarity_scorer = SimilarityScorer(
            name_weight=0.4,
            type_weight=0.3,
            feature_weight=0.3
        )
        similarity_scores = similarity_scorer.compute_all_similarities(
            features_map,
            min_score=min_similarity,
            top_k=50
        )
        logger.info(f"Computed {len(similarity_scores)} similarity scores")
        
        # Generate join candidates (only between the specified tables if both given)
        candidate_generator = JoinCandidateGenerator(
            min_similarity=min_similarity,
            max_candidates=30
        )
        candidates = candidate_generator.generate_candidates(similarity_scores)
        
        # Filter by tables if specified
        if table1 and table2:
            # Filter to only candidates between the two tables
            def is_between_tables(c):
                return (c.table1 == table1 and c.table2 == table2) or \
                       (c.table1 == table2 and c.table2 == table1)
            candidates = [c for c in candidates if is_between_tables(c)]
        elif table1:
            # Filter to only candidates involving the specified table
            candidates = [c for c in candidates if c.table1 == table1 or c.table2 == table1]
        
        logger.info(f"Generated {len(candidates)} join candidates")
        
        # Validate joins
        logger.info("Validating joins...")
        join_validator = JoinValidator(engine, similarity_threshold=min_similarity)
        validated_results: List[JoinResult] = []
        
        for i, candidate in enumerate(candidates[:top_k], 1):
            logger.info(f"Validating {i}/{min(top_k, len(candidates))}: "
                       f"{candidate.table1}.{candidate.column1} <-> "
                       f"{candidate.table2}.{candidate.column2}")
            
            key1 = f"{candidate.table1}.{candidate.column1}"
            key2 = f"{candidate.table2}.{candidate.column2}"
            features1 = features_map.get(key1)
            features2 = features_map.get(key2)
            
            try:
                result = join_validator.validate_join(candidate, features1, features2)
                validated_results.append(result)
            except Exception as e:
                logger.warning(f"Failed to validate: {e}")
        
        # Display results
        print("\n" + "=" * 80)
        print("Discoverd Join Relationships")
        print("=" * 80 + "\n")
        
        if not validated_results:
            print("No join relationships found.")
            return
        
        # Sort by overall validity score
        validated_results.sort(key=lambda r: r.overall_validity_score, reverse=True)
        
        for i, result in enumerate(validated_results, 1):
            candidate = result.candidate
            print(f"{i}. {candidate.table1}.{candidate.column1} <-> {candidate.table2}.{candidate.column2}")
            print(f"   Overall Score: {result.overall_validity_score:.3f}")
            print(f"   Components:")
            print(f"     - Column Similarity: {candidate.similarity_score:.3f}")
            print(f"     - Row Count Sanity:  {result.row_count_sanity_score:.3f}")
            print(f"     - FK Pattern:        {result.foreign_key_pattern_score:.3f}")
            print(f"     - Integrity:         {result.integrity_score:.3f}")
            print(f"   Join Result: {result.row_count:,} rows in {result.execution_time_seconds:.4f}s")
            print(f"   Tables: {candidate.table1} ({result.details['table1_row_count']} rows) <-> "
                  f"{candidate.table2} ({result.details['table2_row_count']} rows)")
            print()
        
        # Summary
        print("=" * 80)
        print(f"Found {len(validated_results)} join relationships")
        high_quality = [r for r in validated_results if r.overall_validity_score > 0.7]
        medium_quality = [r for r in validated_results if 0.5 <= r.overall_validity_score <= 0.7]
        print(f"  High quality (score > 0.7):   {len(high_quality)}")
        print(f"  Medium quality (0.5-0.7):    {len(medium_quality)}")
        print("=" * 80)
        
    except sqlalchemy.exc.SQLAlchemyError as e:
        logger.error(f"Database error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)


def describe_schema(db_url: str, verbose: bool = False):
    """
    Describe the database schema.
    
    Args:
        db_url: Database connection string
        verbose: Enable verbose output
    """
    setup_logging(verbose)
    logger = logging.getLogger(__name__)
    
    try:
        logger.info(f"Connecting to database: {db_url}")
        engine = create_engine(db_url)
        
        logger.info("Extracting schema...")
        schema_extractor = SchemaExtractor(engine)
        table_names = schema_extractor.extract_table_names()
        
        print("\n" + "=" * 80)
        print("Database Schema")
        print("=" * 80 + "\n")
        
        for table_name in sorted(table_names):
            print(f"Table: {table_name}")
            table_info = schema_extractor.extract_table_info(table_name)
            print(f"  Columns: {len(table_info.columns)}")
            
            for col_name, col_info in sorted(table_info.columns.items()):
                pk_marker = " [PK]" if col_info.is_primary_key else ""
                fk_marker = " [FK]" if col_info.is_foreign_key else ""
                nullable = "NULL" if col_info.is_nullable else "NOT NULL"
                
                type_str = f"{col_info.data_type}"
                if col_info.max_length:
                    type_str += f"({col_info.max_length})"
                
                print(f"    {col_name:30} {type_str:20} {nullable:8}{pk_marker}{fk_marker}")
            
            print()
        
        print("=" * 80)
        print(f"Total tables: {len(table_names)}")
        print("=" * 80)
        
    except sqlalchemy.exc.SQLAlchemyError as e:
        logger.error(f"Database error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Auto-Join Copilot: Automatic join discovery for databases",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Find joins between all tables in a database
  %(prog)s find joins sqlite:///database.db
  
  # Find joins between specific tables
  %(prog)s find joins sqlite:///database.db --table1 employees --table2 departments
  
  # Show database schema
  %(prog)s describe sqlite:///database.db
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Find joins command
    find_parser = subparsers.add_parser('find', help='Find join relationships')
    find_subparsers = find_parser.add_subparsers(dest='subcommand', help='Subcommands')
    
    joins_parser = find_subparsers.add_parser('joins', help='Find join relationships')
    joins_parser.add_argument('db_url', help='Database connection string')
    joins_parser.add_argument('--table1', help='First table (optional)')
    joins_parser.add_argument('--table2', help='Second table (optional)')
    joins_parser.add_argument('--min-similarity', type=float, default=0.5,
                             help='Minimum similarity score (default: 0.5)')
    joins_parser.add_argument('--top-k', type=int, default=10,
                             help='Number of top results to display (default: 10)')
    joins_parser.add_argument('--verbose', '-v', action='store_true',
                             help='Enable verbose output')
    
    # Describe command
    describe_parser = subparsers.add_parser('describe', help='Describe database schema')
    describe_parser.add_argument('subcommand', choices=['schema'],
                                help='Schema description (use "schema")')
    describe_parser.add_argument('db_url', help='Database connection string')
    describe_parser.add_argument('--verbose', '-v', action='store_true',
                                help='Enable verbose output')
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(0)
    
    if args.command == 'find' and args.subcommand == 'joins':
        find_joins(
            db_url=args.db_url,
            table1=args.table1,
            table2=args.table2,
            min_similarity=args.min_similarity,
            top_k=args.top_k,
            verbose=args.verbose
        )
    elif args.command == 'describe':
        describe_schema(db_url=args.db_url, verbose=args.verbose)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
