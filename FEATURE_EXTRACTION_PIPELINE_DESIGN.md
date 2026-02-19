# Column Feature Extraction Pipeline Design

**Date**: 2026-02-18
**Phase**: Phase 1 - Research & Dataset Preparation
**Builder**: OpenClaw Builder Agent
**Task**: Design column‑feature extraction pipeline

---

## 1. Overview

The column feature extraction pipeline is responsible for analyzing database tables and extracting meaningful features from columns that will enable similarity scoring between columns. These features feed into the join discovery algorithm.

**Goals**:
- Extract features that indicate potential join relationships between columns
- Support both supervised and unsupervised learning approaches
- Handle various data types (text, numeric, date, categorical)
- Scale to large schemas (100+ tables, thousands of columns)
- Be extensible for custom feature types

---

## 2. Feature Categories

### 2.1 Name-Based Features

**Purpose**: Capture semantic similarity between column names using NLP techniques.

**Features**:
1. **Name Embedding**
   - Vector representation of column name (normalized)
   - Method: Pre-trained language model (e.g., SentenceTransformer, BERT)
   - Dimension: 384 (small) or 768 (medium)
   - Examples:
     - "customer_id" → [0.23, -0.45, 0.67, ...]
     - "Customer_ID" → [0.24, -0.46, 0.68, ...]  (nearly identical)

2. **Normalized Name**
   - Lowercased, underscore-separated (if camelCase)
   - Example: "CustomerID" → "customer_id", "FirstName" → "first_name"

3. **Name Length**
   - Character and token count
   - Use for filtering overly generic or overly specific names

4. **Keywords**
   - Common join keys: "id", "key", "code", "ref", "fk", "pk"
   - Example: "customer_id" has keywords ["id"]; "order_date" has ["date"]

**Rationale**:
- Columns that represent the same entity often have similar names (e.g., "customer_id" across tables)
- Embeddings capture semantic similarity even when names don't match exactly (e.g., "buyer_id" vs "customer_id")

---

### 2.2 Type-Based Features

**Purpose**: Encode data type information to ensure compatible joins and reduce false positives.

**Features**:
1. **Data Type Category**
   - Exact SQL type (e.g., INTEGER, VARCHAR(255), TIMESTAMP)
   - Normalized type (e.g., Integer, String, DateTime)
   - Nullability flag (allows NULL?)

2. **Type Compatibility Score**
   - Predefined compatibility matrix
   - Examples:
     - Integer ↔ INTEGER: 1.0 (compatible)
     - VARCHAR(50) ↔ VARCHAR(100): 1.0 (compatible)
     - INTEGER ↔ VARCHAR: 0.0 (incompatible for joins)

3. **String Length** (for text fields)
   - Max length
   - Average length
   - Use for filtering incompatible joins (e.g., VARCHAR(10) vs VARCHAR(255))

4. **Numeric Scale/Precision** (for numeric fields)
   - Integer vs Float vs Decimal
   - Scale (decimal places)
   - Precision (total digits)
   - Example: DECIMAL(10,2) vs DECIMAL(10,4)

**Rationale**:
- Joining mismatched types (Integer vs String) is almost always incorrect
- Type compatibility is a hard filter before similarity scoring

**Compatibility Matrix**:
| Type A | Type B | Compatible? | Score |
|--------|--------|-------------|-------|
| INTEGER | BIGINT | Yes | 1.0 |
| INTEGER | VARCHAR | No | 0.0 |
| VARCHAR(n) | VARCHAR(m) | Yes | 1.0 |
| TIMESTAMP | DATE | Yes | 0.8 (may need truncation) |
| DATE | DATE | Yes | 1.0 |
| DECIMAL(10,2) | FLOAT | Yes | 0.7 |

---

### 2.3 Value-Based Features

**Purpose**: Capture statistical characteristics of column values to infer similarity.

**Features**:
1. **Uniqueness**
   - Unique count / total rows (cardinality)
   - Binary flag: Is it a primary key candidate? (uniqueness ≈ 1.0)

2. **Null Count**
   - Null count / total rows
   - High null ratios indicate poor join candidates (e.g., >50% NULLs)

3. **Sample Values**
   - Top-N most frequent values
   - Bottom-N least frequent values
   - Random sample of values (for embedding/analysis)

4. **Value Distribution Statistics** (for numeric fields)
   - Mean, median, mode
   - Standard deviation, variance
   - Min, max, range
   - Quartiles (Q1, Q2, Q3)

5. **Value Overlap** (between two columns)
   - Intersection size / union size (Jaccard similarity)
   - Computed during similarity scoring phase
   - High overlap suggests strong join candidate

6. **Value Patterns**
   - Format patterns (e.g., email addresses, phone numbers, UUIDs)
   - Regular expression matches
   - Example: Columns with email-like values should join with other email columns

7. **Entropy**
   - Shannon entropy of value distribution
   - High entropy → diverse values (good for joins)
   - Low entropy → few distinct values (likely categorical/dimension, not join key)

**Rationale**:
- Columns used as foreign keys typically have moderate-to-high uniqueness
- Value overlap is a strong signal for join relationships
- Statistical patterns reduce false positives

---

### 2.4 Schema-Based Features

**Purpose**: Leverage database schema metadata (constraints, indexes) for join hints.

**Features**:
1. **Foreign Key Constraints**
   - Binary flag: Is column part of explicit FK?
   - Target table and column if FK exists
   - This is ground truth for evaluation!

2. **Primary Key Flag**
   - Binary flag: Is column part of PK?
   - PK columns are often join targets

3. **Unique Constraint**
   - Binary flag: UNIQUE constraint?
   - Similar to PK but not necessarily part of primary key

4. **Index Flag**
   - Binary flag: Is column indexed?
   - Indexed columns are frequently queried/joined

5. **Position in Table**
   - Ordinal position of column
   - Some applications use first few columns as join keys

**Rationale**:
- Explicit FK/PK constraints are the gold standard for join relationships
- Schema constraints should heavily influence similarity scoring
- These features are available pre-computation via database metadata queries

---

## 3. Pipeline Architecture

### 3.1 High-Level Flow

```
Database → Schema Extractor → Feature Extractor → Feature Store → Similarity Scorer → Join Candidates
```

### 3.2 Components

#### Component 1: Schema Extractor
**Input**: Database connection (SQLAlchemy or DB-API)
**Output**: List of tables with column metadata

**Responsibilities**:
- Connect to database
- Query table names
- Query column metadata (name, type, nullability, constraints)
- Build Table and Column objects
- Serialize to intermediate format (JSON/Parquet)

**Interface**:
```python
class SchemaExtractor:
    def __init__(self, db_url: str):
        self.db_url = db_url

    def extract_schema(self) -> List[Table]:
        """Extract all tables and columns from database."""
        pass

    def get_table_metadata(self, table_name: str) -> Table:
        """Get metadata for specific table."""
        pass
```

#### Component 2: Feature Extractor
**Input**: Schema metadata (List[Table])
**Output**: Features per column (ColumnFeatures object)

**Responsibilities**:
- For each column, extract name-based, type-based, value-based, schema-based features
- Handle feature extraction for all tables in parallel
- Serialize features to storage (JSON/Parquet/Database)

**Interface**:
```python
class FeatureExtractor:
    def __init__(self, schema: List[Table]):
        self.schema = schema

    def extract_features(self) -> Dict[str, ColumnFeatures]:
        """Extract features for all columns."""
        pass

    def extract_column_features(self, column: Column) -> ColumnFeatures:
        """Extract features for single column."""
        pass
```

#### Component 3: Sampler (for Value-Based Features)
**Input**: Table with column
**Output**: Sample values, statistics

**Responsibilities**:
- Execute SELECT queries to sample data
- Compute statistical aggregates (mean, std, etc.)
- Handle large tables efficiently (limit queries, use sampling)
- Cache results to avoid repeated queries

**Interface**:
```python
class ValueSampler:
    def __init__(self, db_url: str):
        self.db_url = db_url

    def sample_values(self, table: str, column: str, n: int = 1000) -> List[Any]:
        """Sample N values from column."""
        pass

    def compute_statistics(self, table: str, column: str) -> Dict[str, float]:
        """Compute statistical aggregates for column."""
        pass
```

#### Component 4: Embedding Model (Name-Based Features)
**Input**: Column name (normalized)
**Output: Vector embedding

**Responsibilities**:
- Load pre-trained language model
- Compute embeddings for column names
- Batch processing for efficiency
- Cache embeddings

**Interface**:
```python
class NameEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = load_model(model_name)

    def embed(self, name: str) -> np.ndarray:
        """Compute embedding for column name."""
        pass

    def embed_batch(self, names: List[str]) -> np.ndarray:
        """Compute embeddings for multiple names."""
        pass
```

#### Component 5: Feature Store
**Input**: Extracted features
**Output**: Persistent storage and retrieval

**Responsibilities**:
- Save features to disk/DB (JSON, Parquet, SQLite)
- Load features for similarity scoring
- Support incremental updates

**Interface**:
```python
class FeatureStore:
    def save_features(self, features: Dict[str, ColumnFeatures], path: str):
        """Save features to storage."""
        pass

    def load_features(self, path: str) -> Dict[str, ColumnFeatures]:
        """Load features from storage."""
        pass
```

---

## 4. Data Structures

### 4.1 ColumnFeatures Object

```python
@dataclass
class ColumnFeatures:
    table_name: str
    column_name: str

    # Name-based features
    name_embedding: np.ndarray  # Vector from language model
    normalized_name: str
    name_length: int
    keywords: List[str]

    # Type-based features
    data_type: str  # Exact SQL type
    type_category: str  # Normalized type (Integer, String, etc.)
    is_nullable: bool
    type_compatibility_score: Dict[str, float]  # Computed against other columns

    # Value-based features
    uniqueness: float  # Unique count / total rows
    null_ratio: float  # Null count / total rows
    sample_values: List[Any]
    statistics: Dict[str, float]  # For numeric: mean, std, etc.
    entropy: float
    value_patterns: List[str]

    # Schema-based features
    is_fk: bool
    is_pk: bool
    is_unique: bool
    is_indexed: bool
    ordinal_position: int

    # Metadata
    extracted_at: datetime
    row_count: int
```

### 4.2 Table Object

```python
@dataclass
class Table:
    name: str
    columns: List[Column]
    row_count: int
```

### 4.3 Column Object

```python
@dataclass
class Column:
    name: str
    data_type: str
    is_nullable: bool
    is_pk: bool
    is_fk: bool
    fk_target_table: Optional[str]
    fk_target_column: Optional[str]
    ordinal_position: int
```

---

## 5. Implementation Approach (Phase 2)

### 5.1 Week 1: Build Schema Extractor
**Task**: Implement SchemaExtractor component
- Use SQLAlchemy for cross-database compatibility
- Test on Northwind database
- Extract tables, columns, constraints
- Validate against known schema

### 5.2 Week 2: Implement Feature Extraction (Name, Type, Schema)
**Task**: Implement basic features
- Name embedding using SentenceTransformer
- Type encoding
- Schema-based features (FK, PK, indexes)
- Test feature extraction on Northwind

### 5.3 Week 3: Add Value-Based Features
**Task**: Implement ValueSampler
- Implement value sampling
- Compute statistics (mean, std, uniqueness, null ratio, entropy)
- Cache results to avoid repeated queries
- Test on Northwind and AdventureWorks

### 5.4 Week 4: Train/Test Similarity Model
**Task**: Build similarity scorer using extracted features
- Implement feature vector concatenation
- Train supervised model (if ground truth labels available)
- Or implement unsupervised similarity (cosine similarity on embeddings)
- Evaluate on Northwind ground truth

---

## 6. Similarity Scoring (High-Level)

Note: Detailed scoring is a separate task, but here's the integration point.

```
For each pair of columns (c1, c2):
  1) Type compatibility filter → reject if score = 0
  2) Compute feature similarity:
     - Name similarity: cos_similarity(c1.name_embedding, c2.name_embedding)
     - Schema similarity: 1.0 if both are PK/FK candidates, else 0
     - Value similarity: Jaccard index of sample values
  3) Aggregate scores (weighted average or ML model)
  4) Keep top-K pairs as join candidates
```

---

## 7. Evaluation Approach

### 7.1 Ground Truth
- Use explicit foreign keys from schema as ground truth
- Northwind: 11 documented FK relationships
- AdventureWorks: 70+ documented FK relationships

### 7.2 Metrics
- **Precision**: % of predicted joins that are actual FKs
- **Recall**: % of actual FKs that were predicted
- **F1-Score**: Harmonic mean of precision and recall
- **Rank Position**: Where does the correct join appear in top-K?

### 7.3 A/B Testing
- Test different feature combinations
- Compare:
  - Only name embedding vs full feature set
  - Supervised vs unsupervised similarity
  - Impact of value-based features

---

## 8. Performance Considerations

### 8.1 Scalability to Large Schemas
- **Parallelization**: Extract features for multiple tables concurrently
- **Sampling**: For large tables, sample subset for statistics (avoids full table scans)
- **Caching**: Cache schema metadata and embeddings
- **Batch Processing**: Batch embedding computation

### 8.2 Database Query Efficiency
- Use LIMIT in sampling queries
- Use COUNT(*) for row counts
- Use aggregate functions in single query where possible
- Avoid full table scans unless necessary

### 8.3 Storage
- Parquet format for features (columnar storage, efficient serialization)
- For embeddings, can use NumPy .npy or FAISS index for similarity search

---

## 9. Extensibility

### 9.1 Custom Feature Types
- Support for adding custom feature extractors
- Plugin architecture for specialized features (e.g., domain-specific patterns)

### 9.2 Custom Similarity Models
- Feature pipeline outputs standardized feature vectors
- Can plug in any ML model (SVM, Random Forest, Neural Net)

### 9.3 Support for Additional Data Types
- JSON/JSONB columns (nested structure)
- ARRAY columns
- PostGIS (geospatial) columns

---

## 10. Open Questions & Risks

### 10.1 Name Embedding Model
- **Which model?** SentenceTransformer `all-MiniLM-L6-v2` (small, fast) vs larger models
- **Model training?** Fine-tune on dataset of column names? (requires labeled data)

### 10.2 Value Sampling Strategy
- **How many samples?** 100 vs 1000 vs all values
- **Sampling method?** Random vs stratified vs top-N

### 10.3 Supervised vs Unsupervised
- **Ground truth available?** Yes (FK constraints)
- **Supervised approach:** Train classifier on labeled pairs
- **Unsupervised approach:** Similarity scoring heuristics
- **Hybrid:** Use unsupervised as baseline, supervised as refinement

### 10.4 Handling Many-to-Many Relationships
- Junction tables (e.g., EmployeeTerritory)
- Should we discover both sides of M:N relationship?
- Implementation: detect pairs where both columns are in junction table

---

## 11. Next Steps

1. **Immediate**: Implement SchemaExtractor (Phase 2, Task 1)
2. **Week 2**: Implement name and type feature extraction
3. **Week 3**: Add value-based features with sampling
4. **Week 4**: Build similarity scorer and evaluate on Northwind

---

**Deliverable Summary**:
- ✅ Designed comprehensive feature extraction pipeline
- ✅ Defined 4 feature categories (name, type, value, schema)
- ✅ Specified component interfaces and data structures
- ✅ Provided implementation approach mapped to Phase 2
- ✅ Documented evaluation approach and performance considerations
- ✅ Identified open questions and risks

**Next Phase**: Build schema extractor (Phase 2, Task 4)
