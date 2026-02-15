# Auto-Join Copilot Project

## Project Goal
Reduce manual data discovery time by automatically identifying and validating joins between database tables using NLP/feature analysis, creating a join knowledge base for future RAG applications.

## Current Understanding
1. **Data Source**: Public datasets (BigQuery, Kaggle) will be sampled and stored locally.
2. **Column Similarity**: Use NLP/feature analysis (character length, data type, statistical characteristics) to identify similar columns between tables.
3. **Join Validation**: Test candidate joins with actual SQL queries to verify correctness.
4. **Knowledge Base**: Output validated joins in a structured format (JSON/other) for future use.
5. **Long-term Vision**: This join knowledge base will feed a RAG application enabling natural‑language querying of databases.

## Team Structure
### Core Roles & Responsibilities

**CEO (Chief Claw Officer)**
- Overall project coordination, planning, and delegation.
- Ensures alignment with user vision and safety constraints.
- Creates sub‑agents for specialized tasks.

**Dataset Researcher (sub‑agent)**
- Find suitable public datasets (BigQuery, Kaggle, etc.).
- Download and sample data locally.
- Prepare dataset descriptions and known‑join ground truth where available.

**Schema Analyst (sub‑agent)**
- Extract database schemas (tables, columns, data types).
- Compute column features/embeddings (name, sample values, statistical characteristics).
- Implement similarity scoring (cosine similarity, feature‑based matching).

**Join Validator (sub‑agent)**
- Generate SQL join queries for candidate column pairs.
- Execute joins and validate results (cardinality, data overlap, integrity).
- Score join correctness (true/false, confidence).

**Evaluation Agent (sub‑agent)**
- Define evaluation metrics (precision, recall, accuracy).
- Run benchmarks on ground‑truth datasets.
- Produce performance reports.

## Phases
### Phase 1: Research & Dataset Preparation (Week 1)
- Survey public datasets with multiple related tables.
- Select 2‑3 datasets with known join relationships (for evaluation).
- Design column‑feature extraction pipeline.

### Phase 2: Column Similarity Implementation (Week 2)
- Build schema extractor (SQLAlchemy/DB‑API).
- Implement feature extraction (name embedding, data‑type encoding, value statistics).
- Train/test similarity model (supervised if ground truth exists, else unsupervised).

### Phase 3: Join Validation Implementation (Week 3)
- Create join‑candidate generator (top‑k similar column pairs).
- Build SQL‑query runner (execute joins, capture results).
- Implement validation heuristics (row‑count sanity, foreign‑key‑like patterns).

### Phase 4: Evaluation & Demo (Week 4)
- Evaluate on held‑out datasets.
- Build simple CLI/UI to show discovered joins.
- Create demo script with sample database.

## Success Metrics
- **Primary**: Accuracy of correctly identified join candidates (vs. ground truth).
- **Secondary**: Reduction in manual discovery time (qualitative).
- **Tertiary**: Scalability to large schemas (100+ tables).

## Next Immediate Steps
1. CEO spawns **Dataset Researcher** sub‑agent to identify BigQuery/Kaggle datasets.
2. CEO defines evaluation dataset requirements.
3. Begin Phase‑1 research.

## Constraints & Safety
- No secrets in git; use environment variables for DB credentials.
- Only work on openclaw/* branches; PRs but never approve.
- Ask before destructive actions.
- Prefer reversible, tested changes.

---

*Created by CEO on 2026‑02‑14*