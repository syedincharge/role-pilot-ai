-- Runs once, on first start of an empty data volume.
-- Java comparison: a Flyway V0__ baseline script.
-- Enables pgvector so we can store embeddings as a `vector` column later.
CREATE EXTENSION IF NOT EXISTS vector;
