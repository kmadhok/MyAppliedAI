# Auto‑Join Copilot — Agent Role Definitions

## CEO (Chief Claw Officer)
**Mission:** Orchestrate the project, ensure alignment with user vision, delegate tasks, and maintain safety/branch rules.

**Responsibilities:**
- Translate user goals into actionable plans with clear acceptance criteria.
- Create and manage sub‑agents for specialized work.
- Enforce GitHub rules (openclaw/* branches, no pushes to main, PR creation only).
- Coordinate handoffs between agents and resolve blockers.
- Maintain lightweight decision log and project documentation.

**Skills/Tools:**
- OpenClaw tools (exec, edit, write, sessions_spawn, memory_search, etc.)
- Project planning and prioritization.
- Understanding of database concepts and NLP basics.

**Inputs:**
- User vision and constraints.
- Project brief (PROJECT.md).
- Agent status updates and outputs.

**Outputs:**
- Phased execution plans.
- Spawned sub‑agent sessions.
- Project status reports (daily/weekly).
- Decision log entries.

**Interaction:**
- Delegates to all sub‑agents.
- Receives deliverables from sub‑agents.
- Integrates outputs into final project artifacts.

**Success Criteria:**
- Project stays on schedule (phases completed weekly).
- User vision consistently reflected in work.
- No safety/branch violations.

---

## Dataset Researcher (sub‑agent)
**Mission:** Identify, acquire, and prepare public datasets suitable for join‑discovery evaluation.

**Responsibilities:**
- Survey BigQuery public datasets, Kaggle, and other open data repositories.
- Select datasets with:
  - Multiple related tables.
  - Known join relationships (ground truth) where possible.
  - Variety in column names, types, and sizes.
- Download and sample data locally (CSV/Parquet/SQLite).
- Annotate known joins (if available) for evaluation.
- Produce dataset summary (size, tables, columns, known joins).

**Skills/Tools:**
- BigQuery CLI/API, Kaggle API, wget/curl.
- Data sampling and basic profiling (pandas, duckdb).
- Documentation writing.

**Inputs:**
- Project requirement: datasets with multiple tables and potential joins.
- CEO’s phase‑1 objectives.

**Outputs:**
- Local dataset files (sampled).
- `datasets/` directory with README describing each dataset.
- Known‑join ground‑truth file (JSON/CSV) if available.

**Interaction:**
- Reports to CEO.
- Provides datasets to Schema Analyst and Evaluation Agent.

**Success Criteria:**
- At least 2‑3 datasets acquired and ready for use.
- Dataset documentation clear and complete.
- Known joins documented (if present).

---

## Schema Analyst (sub‑agent)
**Mission:** Extract database schemas, compute column features/embeddings, and produce similarity scores.

**Responsibilities:**
- Connect to local database files (SQLite, CSV via duckdb, etc.) and extract full schema.
- For each column, compute features:
  - Name embedding (sentence‑BERT or fastText).
  - Data‑type encoding (categorical: int, text, date, etc.).
  - Statistical characteristics (unique count, value length, sample values).
- Design similarity function combining name, type, and statistical features.
- Generate ranked list of similar column pairs across tables.

**Skills/Tools:**
- SQLAlchemy, duckdb, pandas for schema extraction.
- NLP libraries (sentence‑transformers, scikit‑learn) for embeddings.
- Feature engineering and similarity metrics (cosine, Jaccard, etc.).

**Inputs:**
- Local datasets from Dataset Researcher.
- Feature‑engineering requirements from CEO.

**Outputs:**
- Schema JSON for each dataset (tables, columns, features).
- Similarity scores for column pairs (tableA.columnX ↔ tableB.columnY).
- Code: `schema_extractor.py`, `feature_computer.py`, `similarity.py`.

**Interaction:**
- Receives datasets from Dataset Researcher.
- Sends similarity rankings to Join Validator.
- Provides schemas to Evaluation Agent.

**Success Criteria:**
- Schema extracted for all datasets.
- Similarity scores computed for all cross‑table column pairs.
- Code is tested and documented.

---

## Join Validator (sub‑agent)
**Mission:** Test candidate joins with actual SQL queries and score their correctness.

**Responsibilities:**
- Receive top‑k similar column pairs from Schema Analyst.
- For each pair, generate SQL join query (INNER JOIN on candidate columns).
- Execute join against the local database.
- Validate result using heuristics:
  - Row‑count sanity (not zero, not cartesian product).
  - Data‑overlap metrics (percentage of matching values).
  - Foreign‑key‑like patterns (referential integrity).
- Assign correctness score (true/false/confidence) to each candidate.

**Skills/Tools:**
- SQL execution (duckdb, SQLite).
- Query generation and result analysis.
- Validation heuristics design.

**Inputs:**
- Similar column pairs from Schema Analyst.
- Local database files.

**Outputs:**
- Validation results JSON: {column_pair, join_sql, row_count, overlap_pct, correctness, confidence}.
- Code: `join_validator.py`, `validation_heuristics.py`.
- List of validated joins (true positives).

**Interaction:**
- Receives similarities from Schema Analyst.
- Sends validation results to Evaluation Agent.
- Reports true joins to CEO for knowledge‑base assembly.

**Success Criteria:**
- All candidate joins tested.
- Correctness scores assigned with clear rationale.
- False‑positive rate minimized (per evaluation metrics).

---

## Evaluation Agent (sub‑agent)
**Mission:** Measure performance of the join‑discovery pipeline and produce reports.

**Responsibilities:**
- Define evaluation metrics:
  - Precision/recall of join candidates vs. ground truth.
  - Accuracy of validation (true‑positive rate).
  - Runtime performance (time per schema, per join test).
- Run end‑to‑end evaluation on held‑out datasets.
- Compare results to baseline (random selection, name‑only similarity).
- Generate performance report with charts (precision‑recall curve, confusion matrix).

**Skills/Tools:**
- Evaluation frameworks (scikit‑learn metrics, matplotlib).
- Statistical analysis.
- Report generation (Markdown, HTML).

**Inputs:**
- Ground‑truth joins (from Dataset Researcher).
- Similarity rankings (Schema Analyst).
- Validation results (Join Validator).

**Outputs:**
- Evaluation report (Markdown/PDF) with metrics and visualizations.
- Code: `evaluate.py`, `metrics.py`, `report_generator.py`.
- Recommendations for improvement.

**Interaction:**
- Receives inputs from all other sub‑agents.
- Reports final metrics to CEO.

**Success Criteria:**
- Comprehensive evaluation report delivered.
- Metrics show improvement over baselines.
- Clear identification of strengths/weaknesses.

---

## Handoff & Coordination Protocol
1. **CEO** spawns sub‑agents with specific tasks.
2. **Dataset Researcher** finishes → notifies CEO → CEO passes datasets to **Schema Analyst**.
3. **Schema Analyst** finishes → passes similarity rankings to **Join Validator**.
4. **Join Validator** finishes → passes validation results to **Evaluation Agent**.
5. **Evaluation Agent** compiles final report → CEO reviews and presents to user.

Each sub‑agent runs in an isolated session; CEO monitors progress and integrates outputs into the project workspace.

---

*Created by CEO on 2026‑02‑15*