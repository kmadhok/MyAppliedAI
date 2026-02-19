# Survey of Public Datasets for Auto-Join Copilot

**Date**: 2026-02-18
**Phase**: Phase 1 - Research & Dataset Preparation
**Builder**: OpenClaw Builder Agent
**Task**: Survey public datasets with multiple related tables

## Executive Summary

This document surveys public datasets with multiple related tables that are suitable for the Auto-Join Copilot project. We focus on datasets that:
1. Have multiple interconnected tables with clear join relationships
2. Are publicly accessible (BigQuery, Kaggle, SQL sample databases)
3. Provide documented schemas and known join paths
4. Support our goal of training and evaluating join discovery algorithms

---

## Category 1: BigQuery Public Datasets

### 1.1 Google Analytics Public Dataset

**Source**: BigQuery Public Data (`bigquery-public-data.google_analytics_sample`)

**Overview**: E-commerce web traffic with user behavior and transaction data.

**Tables**:
- `ga_sessions_*`: Daily web session data (user visits, sources, device info)
- `ga_sessions_20160801` to `ga_sessions_20170801`: Partitioned by date
- Each session table contains nested structures equivalent to multiple related tables

**Key Join Paths**:
- Sessions → Hits (nested arrays → could flatten into separate table)
- Sessions → Traffic Source (campaign, medium, source)
- Sessions → User (via userId)
- Sessions → Product (via hits.product.* fields)

**Schema Characteristics**:
- 10-15 logical tables when denormalized
- Rich foreign-key-like relationships (userId, sessionId, productId, campaignId)
- Mix of categorical (sources, device types) and numerical (session duration, revenue)
- Volume: 90K+ sessions/month (good for testing scalability)

**Known Join Truth**: Well-documented GA data model with documented relationships.

**Access**:
```sql
# Example BigQuery query
SELECT * FROM `bigquery-public-data.google_analytics_sample.ga_sessions_*`
LIMIT 10
```

---

### 1.2 BigQuery USA Names Public Dataset

**Source**: BigQuery Public Data (`bigquery-public-data.usa_names.usa_1910_current`)

**Tables**:
- `usa_1910_current`: Birth records with demographic columns
- Can be split/joined with other census datasets

**Note**: Less complex than GA, but clean and easy to use for initial tests.

---

## Category 2: Kaggle Multi-Table Datasets

### 2.1 Northwind Database (Various Kaggle Mirrors)

**Source**: Kaggle - Search "Northwind SQL Database"

**Overview**: Classic sample e-commerce database used in SQL training.

**Tables** (~11 total):
- `Customers`: Customer information
- `Orders`: Customer orders
- `OrderDetails`: Line items per order
- `Products`: Product catalog
- `Categories`: Product categories
- `Suppliers`: Supplier information
- `Employees`: Employee records
- `Shippers`: Shipping providers
- `Regions`: Geographic regions
- `Territories`: Sales territories

**Key Join Paths**:
- Orders ← Customers (CustomerId)
- OrderDetails ← Orders (OrderId)
- OrderDetails ← Products (ProductId)
- Products ← Categories (CategoryId)
- Products ← Suppliers (SupplierId)
- Orders ← Employees (EmployeeId)
- Orders ← Shippers (ShipVia)
- Employees ← Territories (EmployeeId)

**Schema Characteristics**:
- Clean referential integrity
- Integer foreign keys
- 1:many and many:many relationships
- Small to medium size (2000-8000 records per table)
- Perfect for ground-truth join validation

**Known Join Truth**: Foreign keys are documented and enforceable constraints.

**Access**: Download as .mdb, .bak, or SQL scripts; can load into SQLite, PostgreSQL, MySQL.

---

### 2.2 AdventureWorks Database

**Source**: Kaggle / Microsoft (search "AdventureWorks SQL")

**Overview**: Comprehensive sample business database (bike manufacturer/distributor).

**Tables** (70+ tables):
- Core: Person, Customer, Sales, Product, HumanResources databases
- Notable example join chains:
  - SalesOrderHeader ← CustomerContact ← Person
  - SalesOrderDetail ← SalesOrderHeader ← Customer
  - Product ← ProductCategory ← ProductSubcategory
  - PurchaseOrderHeader ← Vendor

**Key Join Paths**:
- Order → Customer/BusinessEntity (complex via Person tables)
- Product → Category/Subcategory
- Order → Product via OrderDetail
- Employee → Department via EmployeeDepartmentHistory

**Schema Characteristics**:
- Realistic complexity
- Some self-joins (Person, Product hierarchies)
- Mix of surrogate and natural keys
- Good for advanced join scenarios (optional keys, multi-column joins)

**Known Join Truth**: Documented in Microsoft's AdventureWorks documentation.

**Access**: Available as .bak (SQL Server backup), .mdf, or SQL scripts.

---

### 2.3 IMDB Datasets

**Source**: Kaggle - IMDb Non-commercial Datasets

**Tables** (6-7 main tab-separated files):
- `title.basics`: Movies, shows, year, runtime, genres
- `title.principals`: Cast/crew per title
- `name.basics`: People (actors, directors)
- `title.crew`: Directors and writers per title
- `title.ratings`: Ratings per title
- `title.akas`: Alternative titles

**Key Join Paths**:
- title.principals ← title.basics (tconst, nconst)
- title.crew ← title.basics (tconst)
- title.ratings ← title.basics (tconst)
- name.basics ← title.principals (nconst)

**Schema Characteristics**:
- Very large scale (millions of records)
- Mixed key types (e.g., title IDs, person IDs)
- Good for scalability testing
- Some fields null (partial joins)

**Known Join Truth**: IMDB data model is well-documented; join paths are known.

**Access**: Download as .tsv.gz files; can load into any SQL database.

---

## Category 3: Open Source Sample Databases

### 3.1 Chinook Database

**Source**: GitHub (lerocha/chinook-database)

**Overview**: Digital music store database (multi-format sample DB).

**Tables** (11 tables):
- Artists, Albums, Tracks, Genres, MediaTypes
- Playlists, PlaylistTracks
- Employees, Customers, Invoices, InvoiceLines

**Key Join Paths**:
- Albums ← Artists (ArtistId)
- Tracks ← Albums (AlbumId)
- Invoices ← Customers (CustomerId)
- InvoiceLines ← Invoices (InvoiceId)
- PlaylistTracks ← Playlists (PlaylistId), Tracks (TrackId)

**Schema Characteristics**:
- Medium size (3.5K artists, 4K albums, 3.5K tracks)
- Clean, normalized
- SQLite, MySQL, PostgreSQL, SQL Server versions available

**Access**: Clone repo; run SQL scripts.

---

### 3.2 Pagila Database

**Source**: GitHub (devrimgunduz/pagila)

**Overview**: DVD rental database (PostgreSQL version of Sakila).

**Tables** (16 tables):
- Film, Actor, Category, Language
- Customer, Store, Rental, Payment, Inventory
- FilmActor, FilmCategory (junction tables)

**Key Join Paths**:
- Rental ← Customer (customer_id)
- Payment ← Rental (rental_id)
- FilmActor ← Film (film_id), Actor (actor_id)
- Inventory ← Film (film_id), Store (store_id)

**Schema Characteristics**:
- Full-text search columns (optional join complexity)
- Date/timestamp fields
- View definitions (additional derived "tables")

**Access**: PostgreSQL-specific; repo has restore scripts.

---

## Category 4: Real-World Open Data

### 4.1 NYC 311 Service Requests

**Source**: NYC Open Data (downloadable as CSV; also on BigQuery)

**Overview**: Service requests and responses (complaints, inquiries).

**Tables** (example join candidates):
- `311-Service-Requests-from-2010-to-Present` (main)
- Can relate to external datasets: neighborhoods, streets, agency metadata

**Note**: Single large table, but can be augmented with geographic/location reference tables for join testing.

---

## Recommended Datasets for Auto-Join Copilot (Priority Order)

### Primary Recommendation: Northwind
**Why**:
- Perfect for ground truth (FK constraints documented)
- Small but realistic complexity
- Easy to load and experiment
- Clear, unambiguous join paths

**Use Case**: Initial algorithm development, unit tests, early evaluation.

---

### Secondary Recommendation: AdventureWorks
**Why**:
- Realistic business complexity
- Some advanced scenarios (optional keys, multi-column joins)
- Larger but still manageable
- Good for stress-testing join heuristics

**Use Case**: Mid-stage evaluation, edge case testing, scalability preparation.

---

### Tertiary Recommendation: BigQuery Google Analytics
**Why**:
- Large-scale real data
- Rich nested structures (requires flattening → multi-table inference)
- Good for scalability testing (100+ table scenario)

**Use Case**: Late-stage evaluation, scalability benchmarks, production simulation.

---

### Dataset Diversity Recommendation: IMDB
**Why**:
- Very large (millions of records)
- Different data model (entertainment domain)
- Good for testing name similarity and feature matching (e.g., "title" vs "Title")

**Use Case**: Domain-agnostic validation, cross-domain join testing.

---

## Implementation Plan (Next Steps)

1. **Week 1 Dataset Setup**:
   - Download Northwind (primary) and AdventureWorks (secondary)
   - Load into PostgreSQL or SQLite (choose based on local preference)
   - Verify schema and constraints
   - Export schema metadata for pipeline testing

2. **Week 2 Feature Extraction Testing**:
   - Build schema extractor on Northwind
   - Validate extracted features against known FK documentation

3. **Week 3 Join Validation Evaluation**:
   - Run candidate generation pipeline on Northwind
   - Compare discovered joins against ground-truth FKs
   - Compute precision/recall

4. **Week 4 Demo & Scalability**:
   - Add BigQuery GA dataset for scale testing
   - Demo web UI showing discovered joins

---

## Access Notes for Each Recommended Dataset

### Northwind
```bash
# Download from Kaggle (requires Kaggle account)
# Search: "Northwind SQL Database"

# Or clone SQL scripts from GitHub mirrors
# Load into PostgreSQL:
psql -U username -d northwind < northwind_postgres.sql
```

### AdventureWorks
```bash
# Download from Microsoft or Kaggle
# For PostgreSQL, use community-converted scripts
# Example:
psql -U username -d adventureworks < AdventureWorks.sql
```

### BigQuery Google Analytics
```python
# Use BigQuery Python client to sample locally
from google.cloud import bigquery

client = bigquery.Client()
query = """
SELECT * FROM `bigquery-public-data.google_analytics_sample.ga_sessions_20170801`
LIMIT 10000
"""
df = client.query(query).to_dataframe()
df.to_csv('sample_ga_sessions.csv')
# Then load into local DB for testing
```

### IMDB
```bash
# Download .tsv.gz files from IMDb_datasets on Kaggle
# Load into local DB (PostgreSQL recommended for performance)
# Example:
psql -U username -d imdb < load_imdb_queries.sql
```

---

## Additional Notes

### Ground Truth Documentation
- Northwind / AdventureWorks: ER diagrams available online
- IMDB: Documented in IMDb dataset readme
- BigQuery GA: Documented in Google Analytics data model docs

### License Considerations
- Northwind/AdventureWorks: Sample licenses allow research use
- IMDB: Non-commercial license (confirm terms if needed)
- BigQuery: Public datasets available via BigQuery public data program

### Data Freshness
- All recommended datasets are stable/no-updating, suitable for reproducible experiments

---

**Deliverable Summary**:
- ✅ Surveyed 4 categories (BigQuery, Kaggle, open source, open data)
- ✅ Identified 8+ candidate datasets
- ✅ Prioritized 4 for implementation (Northwind, AdventureWorks, GA, IMDB)
- ✅ Documented access patterns and join paths
- ✅ Recommended implementation plan mapped to project phases

**Next Task**: Select 2‑3 datasets with known join relationships (Northwind + AdventureWorks confirmed).
