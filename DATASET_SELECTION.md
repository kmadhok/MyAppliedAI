# Dataset Selection for Auto-Join Copilot

**Date**: 2026-02-18
**Phase**: Phase 1 - Research & Dataset Preparation
**Builder**: OpenClaw Builder Agent
**Task**: Select 2‑3 datasets with known join relationships (for evaluation)

---

## Selected Datasets

### Dataset 1: Northwind Database (Primary)

**Status**: ✅ Selected
**Priority**: Primary (Primary Development & Evaluation)

**Rationale**:
- Perfect ground truth with documented foreign key constraints
- Small but realistic complexity (11 tables)
- Clean referential integrity
- Easy to download and load into multiple SQL dialects
- Ideal for algorithm development and unit testing

**Tables** (11 total):
1. Customers
2. Orders
3. OrderDetails
4. Products
5. Categories
6. Suppliers
7. Employees
8. Shippers
9. Regions
10. Territories

**Known Join Relationships** (Ground Truth):
- Orders ← Customers (CustomerId)
- OrderDetails ← Orders (OrderId)
- OrderDetails ← Products (ProductId)
- Products ← Categories (CategoryId)
- Products ← Suppliers (SupplierId)
- Orders ← Employees (EmployeeId)
- Orders ← Shippers (ShipVia)
- Employees ← Territories (EmployeeId)

**Evaluation Metrics**:
- Precision: How many discovered joins match the documented FKs?
- Recall: How many of the documented FKs are discovered?
- F1-Score: Balanced metric for join discovery quality

**Access**:
- Source: Kaggle (search "Northwind SQL Database")
- Alternative: GitHub mirrors with SQL scripts
- Format: .mdb, .bak, or SQL scripts (PostgreSQL, MySQL, SQLite)
- License: Sample database license (allows research use)

**Implementation Priority**: Phase 1 (immediate)

---

### Dataset 2: AdventureWorks Database (Secondary)

**Status**: ✅ Selected
**Priority**: Secondary (Mid-Stage Evaluation & Edge Cases)

**Rationale**:
- Realistic complexity with 70+ tables
- Advanced join scenarios (optional keys, multi-column joins)
- Some self-joins and hierarchical relationships
- Good for testing edge cases and heuristics
- Larger scale than Northwind (stress-testing)

**Tables** (70+ across 5 schemas):
- Person schema: Person, BusinessEntity, Customer, etc.
- Sales schema: SalesOrderHeader, SalesOrderDetail, Customer, etc.
- Product schema: Product, ProductCategory, Subcategory, etc.
- HumanResources: Employee, Department, EmployeeDepartmentHistory
- Purchasing: PurchaseOrderHeader, PurchaseOrderDetail, Vendor

**Known Join Relationships** (Sample):
- SalesOrderHeader ← Customer (CustomerID)
- SalesOrderDetail ← SalesOrderHeader (SalesOrderID)
- Customer ← Person (PersonID) ← BusinessEntity (BusinessEntityID)
- SalesOrderDetail ← Product (ProductID)
- Product ← ProductCategory (ProductCategoryID)
- PurchaseOrderHeader ← Vendor (VendorID)

**Advanced Join Scenarios**:
- Multi-column joins (e.g., composite keys in some junction tables)
- Optional relationships (nullable foreign keys)
- Self-joins (Employee reports to another Employee)
- Many-to-many through junction tables (EmployeeDepartmentHistory)

**Evaluation Metrics**:
- Precision/Recall on discovered joins
- Edge case detection rate (multi-column, nullable FKs)
- False positive rate (discovered joins that don't exist)

**Access**:
- Source: Microsoft (official AdventureWorks downloads)
- Alternative: Kaggle (community PostgreSQL ports)
- Format: .bak (SQL Server), .mdf, or SQL scripts
- License: Sample database license (allows research use)

**Implementation Priority**: Phase 2 (mid-stage development)

---

### Dataset 3: BigQuery Google Analytics Sample (Tertiary)

**Status**: ✅ Selected
**Priority**: Tertiary (Scalability Testing)

**Rationale**:
- Large-scale real data (90K+ sessions/month table size)
- Complex nested structure requiring flattening
- Real-world e-commerce data (diverse data types)
- Good for testing scalability to 100+ tables scenario
- Publicly accessible via BigQuery (no download required initially)

**Tables** (logical structure from nested data):
1. Sessions table (main)
   - Contains nested arrays equivalent to: Hits, TrafficSource, Device, GeoNetwork, etc.
2. After flattening: 10-15 logical tables including:
   - Sessions
   - Hits (could be separate table)
   - Products (from hits.product.*)
   - Traffic Source
   - User (derived from userId)
   - Campaign (derived from campaign fields)

**Known Join Relationships** (Ground Truth):
- Hits → Sessions (sessionId nested under each hit)
- Products → Sessions (productId in hits array)
- User → Sessions (userId)
- Campaign → Sessions (campaignId, campaign source fields)

**Scalability Characteristics**:
- Volume: 90K+ sessions per month table
- Fields: 80-100+ columns in sessions table
- Complexity: Multiple nested levels (sessions → hits → product)
- Diversity: Categorical, numerical, time-series, array, struct types

**Evaluation Metrics**:
- Performance: Time to discover joins on 100K+ rows
- Memory usage: Can pipeline handle nested structures?
- Scalability: How does performance scale with table size?

**Access**:
- Source: BigQuery Public Data (`bigquery-public-data.google_analytics_sample`)
- Format: BigQuery-native (for online testing); can export to CSV/Parquet for local testing
- Initial approach: Use BigQuery Python client to sample data into local DB
- License: Google BigQuery public data license (allows research use)

**Implementation Priority**: Phase 4 (late-stage evaluation and demo)

---

## Selection Summary

| Dataset | Priority | Tables | Scale | Complexity | Primary Use |
|---------|----------|--------|-------|------------|-------------|
| Northwind | Primary | 11 | Small (2K-8K records) | Low-Medium | Algorithm development, ground truth evaluation |
| AdventureWorks | Secondary | 70+ | Medium (thousands to millions of records) | High | Mid-stage evaluation, edge cases, advanced scenarios |
| BigQuery GA | Tertiary | 10-15 (logical) | Large (90K+ sessions) | High (nested) | Scalability testing, performance benchmarking |

---

## Dataset Diversity Coverage

### Domain Coverage:
- **E-commerce**: Northwind, AdventureWorks, BigQuery GA
- **Business Operations**: AdventureWorks (HR, Purchasing, Sales)
- **Digital/Web Analytics**: BigQuery GA

### Join Relationship Coverage:
- **Standard FKs**: Northwind (all 1:many relationships)
- **Multi-column joins**: AdventureWorks (some composite keys)
- **Nullable/Optional joins**: AdventureWorks (some fields nullable)
- **Self-joins**: AdventureWorks (Employee hierarchy)
- **Many-to-many**: All three datasets (junction tables)
- **Nested joins**: BigQuery GA (flattening required)

### Data Type Coverage:
- **Standard SQL types**: Northwind, AdventureWorks
- **Arrays/Structs**: BigQuery GA
- **Categorical**: All datasets (categories, product types, sources)
- **Numerical**: All datasets (quantities, prices, metrics)
- **Time-series**: BigQuery GA (timestamps), AdventureWorks (orders, dates)
- **Free text**: AdventureWorks (descriptions), BigQuery GA (page titles)

---

## Ground Truth Availability

### Northwind:
- ✅ Full ER diagram documentation available online
- ✅ Foreign keys enforceable in SQL constraint
- ✅ Clear 1:many and many:many relationships
- ✅ All join paths documented

### AdventureWorks:
- ✅ Official Microsoft documentation with ER diagrams
- ✅ Foreign keys enforceable in SQL constraint
- ✅ Complex join paths documented
- ✅ Some junction tables with multi-column keys

### BigQuery GA:
- ✅ Google Analytics data model documented
- ✅ Nested structure schema documented in BigQuery
- ⚠️ Some implicit relationships (requires inference from field names)
- ⚠️ Denormalized structure may require flattening for testing

---

## Implementation Plan

### Phase 1: Northwind Setup (Week 1-2)
1. Download Northwind SQL scripts
2. Load into PostgreSQL or SQLite
3. Extract and validate schema metadata
4. Document known join paths in JSON format for evaluation
5. Train/test initial join discovery pipeline

### Phase 2: AdventureWorks Setup (Week 3-4)
1. Download AdventureWorks SQL scripts
2. Load into PostgreSQL
3. Extract complex schema (70+ tables)
4. Identify and test advanced join scenarios
5. Evaluate algorithm on edge cases

### Phase 3: BigQuery GA Setup (Phase 4)
1. Sample data from BigQuery GA into local DB
2. Flatten nested structures (if needed for pipeline)
3. Test scalability on large dataset
4. Benchmark performance metrics

---

## Alternatives Considered and Not Selected

### IMDB (Tertiary - Dropped from Top 3)
**Why not selected now**: Very large scale (millions of records) would inflate timeline
**Future consideration**: If domain diversity testing is needed later
**Status**: Documented in DATASET_SURVEY.md for future reference

### Chinook (Alternative to Northwind)
**Why not selected**: Similar to Northwind; Northwind is more widely used and better documented
**Status**: Keep as backup if Northwind has licensing issues

### NYC 311 Data (Single-table dataset)
**Why not selected**: Primarily single large table; would require external reference tables for join testing
**Status**: Keep as supplement if geospatial join testing is needed

---

## Next Steps

1. **Immediate**: Download and setup Northwind database
2. **Week 2**: Build schema extractor and test on Northwind
3. **Week 3**: Incorporate AdventureWorks for edge case testing
4. **Week 4**: Add BigQuery GA for scalability demo

---

**Deliverable Summary**:
- ✅ Selected 3 datasets with known join relationships
- ✅ Prioritized by implementation complexity and use case
- ✅ Documented ground truth availability for evaluation
- ✅ Provided implementation plan mapped to project phases
- ✅ Considered alternatives and documented rationale

**Next Task**: Design column-feature extraction pipeline (Phase 1 continuation)
