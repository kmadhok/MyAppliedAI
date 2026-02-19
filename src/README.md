# Auto-Join Copilot Source Code

This directory contains the source code for the Auto-Join Copilot project.

## Project Structure

```
src/
└── auto_join_copilot/
    ├── __init__.py              # Package initialization
    ├── schema_extractor.py      # Database schema extraction (Phase 2, DONE)
    ├── feature_extraction.py    # Column feature extraction (Phase 2, DONE)
    ├── similarity_model.py      # Similarity scoring model (Phase 2, DONE)
    ├── join_validator.py        # Join candidate validation (Phase 3, DONE)
    ├── cli.py                   # CLI interface (Phase 4, DONE)
    └── evaluation.py            # Evaluation framework (Phase 4, DONE)

examples/
└── demo.py                      # End-to-end demo script (Phase 4, DONE)
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Schema Extractor

Extract schema information from a database:

```python
from auto_join_copilot.schema_extractor import SchemaExtractor

# From connection string
extractor = SchemaExtractor.from_connection_string('postgresql://user:pass@localhost/db')

# Extract all tables
tables = extractor.extract_all_tables()

# Get schema summary
summary = extractor.get_schema_summary()
print(summary)

extractor.close()
```

### Convenience Functions

```python
from auto_join_copilot.schema_extractor import extract_schema_sqlite

# Extract from SQLite
schemas = extract_schema_sqlite('/path/to/database.db')
```

## Development

### Running Tests

```bash
# From project root
pytest tests/ -v
```

### Code Style

This project follows PEP 8 conventions. Consider using `black` and `isort` for consistent formatting.

## Phases

- **Phase 1**: ✅ Complete (Dataset Selection, Survey, Feature Extraction Design)
- **Phase 2**: ✅ Complete (Schema Extractor, Feature Extraction, Similarity Model)
- **Phase 3**: ✅ Complete (Join Validation, SQL Query Runner, Validation Heuristics)
- **Phase 4**: ✅ Complete (Evaluation, CLI/UI, Demo)
