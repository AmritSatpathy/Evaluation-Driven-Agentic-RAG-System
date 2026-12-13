# 0001 Use a local SQLite ingestion catalog

**Status** Accepted for M1 on 12 December 2026.

Use SQLite as the authority for provenance, normalized sections, and the current chunk set of each source/version. Document writes, reindexing and cascading deletes commit in one transaction. Short reads can see a consistent snapshot. The default chunker respects section boundaries and prefers structural breaks. This choice gives a deterministic starting configuration for later validation, with quality to be measured against fixed-size and token-aware windows.

A source/version identifies a logical document. Keep exact-byte duplicate sources independently addressable, and surface their IDs to the operator. Qdrant retrieval and evaluation should avoid duplicate evidence counting, using content identity alongside provenance. Normalize offsets to a stored text representation and store raw snapshots separately because HTML and PDF extraction is lossy. Storage and chunk IDs are deterministic apart from ingestion timestamps and local paths.

Use Qdrant as a derived search index in M2. Associate a collection with the exact model, distance settings and catalog fingerprint. If asynchronous indexing is needed, use idempotent writes and a readiness check against the committed catalog. Design replacement and deletion of stale index entries in M2 before serving queries.
