"""
Demo script: End-to-end demonstration of Auto-Join Copilot.

This script demonstrates the complete workflow for automatically discovering
join relationships between database tables using the Auto-Join Copilot.

Workflow:
1. Load a sample database with multiple related tables
2. Extract schema information
3. Extract features from all columns
4. Compute similarity scores between column pairs
5. Generate join candidates
6. Validate joins and score them
7. Display the top discovered join relationships
"""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from sqlalchemy import create_engine, text

from auto_join_copilot.schema_extractor import SchemaExtractor
from auto_join_copilot.feature_extraction import FeatureExtractor
from auto_join_copilot.similarity_model import SimilarityScorer, JoinCandidateGenerator
from auto_join_copilot.join_validator import JoinValidator, JoinCandidate

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_sample_db(db_path: str):
    """Create a sample database with related tables for demonstration."""
    import os
    
    # Remove existing database if it exists
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.info(f"Removed existing database: {db_path}")
    
    logger.info(f"Creating sample database: {db_path}")
    
    engine = create_engine(f'sqlite:///{db_path}')
    
    with engine.connect() as conn:
        # Create departments table
        conn.execute(text("""
            CREATE TABLE departments (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                location TEXT
            )
        """))
        
        # Create employees table
        conn.execute(text("""
            CREATE TABLE employees (
                id INTEGER PRIMARY KEY,
                department_id INTEGER NOT NULL,
                first_name TEXT NOT NULL,
                last_name TEXT NOT NULL,
                email TEXT UNIQUE,
                hire_date TEXT,
                salary REAL,
                FOREIGN KEY (department_id) REFERENCES departments(id)
            )
        """))
        
        # Create projects table
        conn.execute(text("""
            CREATE TABLE projects (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                start_date TEXT,
                end_date TEXT,
                budget REAL
            )
        """))
        
        # Create employee_projects table (many-to-many)
        conn.execute(text("""
            CREATE TABLE employee_projects (
                id INTEGER PRIMARY KEY,
                employee_id INTEGER NOT NULL,
                project_id INTEGER NOT NULL,
                role TEXT,
                hours_allocated INTEGER DEFAULT 0,
                FOREIGN KEY (employee_id) REFERENCES employees(id),
                FOREIGN KEY (project_id) REFERENCES projects(id)
            )
        """))
        
        # Insert departments
        conn.execute(text("""
            INSERT INTO departments (id, name, location) VALUES
            (1, 'Engineering', 'Building A'),
            (2, 'Marketing', 'Building B'),
            (3, 'Sales', 'Building C'),
            (4, 'HR', 'Building A')
        """))
        
        # Insert employees
        conn.execute(text("""
            INSERT INTO employees (id, department_id, first_name, last_name, email, hire_date, salary) VALUES
            (1, 1, 'John', 'Doe', 'john.doe@example.com', '2020-01-15', 75000.0),
            (2, 1, 'Jane', 'Smith', 'jane.smith@example.com', '2019-06-20', 82000.0),
            (3, 2, 'Mike', 'Johnson', 'mike.j@example.com', '2021-03-10', 65000.0),
            (4, 1, 'Sarah', 'Williams', 'sarah.w@example.com', '2020-09-05', 78000.0),
            (5, 3, 'Tom', 'Brown', 'tom.brown@example.com', '2022-02-28', 60000.0),
            (6, 4, 'Emily', 'Davis', 'emily.d@example.com', '2018-11-12', 70000.0),
            (7, 1, 'Chris', 'Miller', 'chris.m@example.com', '2021-07-01', 72000.0),
            (8, 2, 'Lisa', 'Wilson', 'lisa.w@example.com', '2020-04-18', 68000.0),
            (9, 3, 'David', 'Taylor', 'david.t@example.com', '2019-08-22', 62000.0),
            (10, 1, 'Anna', 'Anderson', 'anna.a@example.com', '2021-12-03', 71000.0)
        """))
        
        # Insert projects
        conn.execute(text("""
            INSERT INTO projects (id, name, start_date, end_date, budget) VALUES
            (1, 'Website Redesign', '2024-01-01', '2024-06-30', 50000.0),
            (2, 'Mobile App', '2024-02-15', '2024-12-31', 80000.0),
            (3, 'Marketing Campaign', '2024-03-01', '2024-05-31', 30000.0),
            (4, 'Internal Tools', '2024-01-15', '2024-04-30', 40000.0)
        """))
        
        # Insert employee_projects (many-to-many relationships)
        conn.execute(text("""
            INSERT INTO employee_projects (id, employee_id, project_id, role, hours_allocated) VALUES
            (1, 1, 1, 'Lead Developer', 120),
            (2, 2, 1, 'Backend Developer', 80),
            (3, 3, 3, 'Marketing Manager', 50),
            (4, 4, 1, 'Frontend Developer', 70),
            (5, 1, 2, 'Lead Developer', 150),
            (6, 7, 2, 'Developer', 100),
            (7, 5, 3, 'Sales Representative', 30),
            (8, 8, 3, 'Marketing Specialist', 40),
            (9, 1, 4, 'Lead Developer', 60),
            (10, 2, 4, 'Backend Developer', 40),
            (11, 10, 2, 'Developer', 80),
            (12, 6, 4, 'Project Manager', 20)
        """))
        
        conn.commit()
    
    logger.info("Sample database created successfully")
    return engine


def run_demo(db_path: str = './sample_database.db', top_k: int = 10):
    """Run the Auto-Join Copilot demo."""
    logger.info("=" * 80)
    logger.info("Auto-Join Copilot Demo: End-to-end join discovery")
    logger.info("=" * 80)
    
    # Step 1: Create/connect to sample database
    logger.info("\n[Step 1] Setting up sample database...")
    engine = create_sample_db(db_path)
    
    # Step 2: Extract schema
    logger.info("\n[Step 2] Extracting database schema...")
    schema_extractor = SchemaExtractor(engine)
    table_names = schema_extractor.extract_table_names()
    logger.info(f"Found {len(table_names)} tables: {', '.join(table_names)}")
    
    for table_name in table_names:
        table_info = schema_extractor.extract_table_info(table_name)
        # print(f"  Table '{table_name}': {len(table_info.columns)} columns")
    
    # Step 3: Extract features
    logger.info("\n[Step 3] Extracting column features...")
    feature_extractor = FeatureExtractor(schema_extractor)
    features_map = feature_extractor.extract_all_features()
    logger.info(f"Extracted features for {len(features_map)} columns")
    
    # Step 4: Compute similarity scores
    logger.info("\n[Step 4] Computing similarity scores between columns...")
    similarity_scorer = SimilarityScorer(
        name_weight=0.4,
        type_weight=0.3,
        feature_weight=0.3
    )
    similarity_scores = similarity_scorer.compute_all_similarities(
        features_map,
        min_score=0.3,
        top_k=50
    )
    logger.info(f"Computed {len(similarity_scores)} similarity scores")
    
    # Step 5: Generate join candidates
    logger.info("\n[Step 5] Generating join candidates...")
    candidate_generator = JoinCandidateGenerator(min_similarity=0.5, max_candidates=30)
    candidates = candidate_generator.generate_candidates(similarity_scores)
    logger.info(f"Generated {len(candidates)} join candidates")
    
    # Step 6: Validate joins
    logger.info("\n[Step 6] Validating join candidates...")
    join_validator = JoinValidator(engine, similarity_threshold=0.5)
    validated_results = []
    
    for i, candidate in enumerate(candidates[:top_k], 1):
        logger.info(f"  Validating {i}/{min(top_k, len(candidates))}: {candidate.table1}.{candidate.column1} <-> {candidate.table2}.{candidate.column2}")
        
        # Get features for this candidate
        key1 = f"{candidate.table1}.{candidate.column1}"
        key2 = f"{candidate.table2}.{candidate.column2}"
        features1 = features_map.get(key1)
        features2 = features_map.get(key2)
        
        try:
            result = join_validator.validate_join(candidate, features1, features2)
            validated_results.append(result)
        except Exception as e:
            logger.warning(f"  Failed to validate: {e}")
    
    # Step 7: Display results
    logger.info("\n[Step 7] Top discovered join relationships:")
    logger.info("=" * 80)
    
    # Sort by overall validity score
    validated_results.sort(key=lambda r: r.overall_validity_score, reverse=True)
    
    for i, result in enumerate(validated_results[:5], 1):
        candidate = result.candidate
        print(f"\n{i}. {candidate.table1}.{candidate.column1} <-> {candidate.table2}.{candidate.column2}")
        print(f"   Overall Score: {result.overall_validity_score:.3f}")
        print(f"   Components:")
        print(f"     - Similarity: {candidate.similarity_score:.3f}")
        print(f"     - Row Count Sanity: {result.row_count_sanity_score:.3f}")
        print(f"     - FK Pattern: {result.foreign_key_pattern_score:.3f}")
        print(f"     - Integrity: {result.integrity_score:.3f}")
        print(f"   Join Result: {result.row_count} rows in {result.execution_time_seconds:.4f}s")
        print(f"   Details: table1={result.details['table1_row_count']} rows, table2={result.details['table2_row_count']} rows")
    
    # Summary metrics
    logger.info("\n" + "=" * 80)
    logger.info("Summary:")
    logger.info(f"  Tables analyzed: {len(table_names)}")
    logger.info(f"  Columns analyzed: {len(features_map)}")
    logger.info(f"  Similarity scores computed: {len(similarity_scores)}")
    logger.info(f"  Join candidates generated: {len(candidates)}")
    logger.info(f"  Joins validated: {len(validated_results)}")
    
    high_quality_joins = [r for r in validated_results if r.overall_validity_score > 0.7]
    logger.info(f"  High-quality joins (score > 0.7): {len(high_quality_joins)}")
    
    logger.info("\n" + "=" * 80)
    logger.info("Demo completed successfully!")
    logger.info("=" * 80)

    # Clean up
    import os
    if os.path.exists(db_path):
        logger.info(f"\nCleaning up sample database: {db_path}")
        os.remove(db_path)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Auto-Join Copilot: Automatic join discovery demo"
    )
    parser.add_argument(
        '--db-path',
        default='./sample_database.db',
        help="Path to sample database file (default: ./sample_database.db)"
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=10,
        help="Number of top joins to validate (default: 10)"
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        run_demo(db_path=args.db_path, top_k=args.top_k)
    except KeyboardInterrupt:
        logger.info("\nDemo interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Demo failed with error: {e}", exc_info=True)
        sys.exit(1)
