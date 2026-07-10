-- PaperLens Supabase schema — paste into Supabase SQL Editor and Run.
-- Creates pgvector store + persistence + tracing. No RLS/auth yet (single-user step 1).

create extension if not exists vector;

create table if not exists papers (
  id uuid primary key default gen_random_uuid(),
  title text, topic text, filename text,
  sections text[], page_count int, ocr_pages int, char_count int,
  created_at timestamptz default now()
);

create table if not exists runs (
  id uuid primary key default gen_random_uuid(),
  paper_id uuid references papers(id) on delete cascade,
  status text default 'running',
  elapsed_s numeric, model_config jsonb, embedding_model text,
  publishability text, factual boolean, fact_score numeric,
  suggestions text, qa_tokens int,
  created_at timestamptz default now()
);

create table if not exists chunks (
  id uuid primary key default gen_random_uuid(),
  paper_id uuid references papers(id) on delete cascade,
  content text not null,
  section_title text, section_index int, chunk_index int,
  page_start int, page_end int, token_count int,
  embedding vector(1024),
  tsv tsvector generated always as (to_tsvector('english', content)) stored
);
create index if not exists chunks_embedding_idx on chunks using hnsw (embedding vector_cosine_ops);
create index if not exists chunks_tsv_idx on chunks using gin (tsv);
create index if not exists chunks_paper_idx on chunks (paper_id);

create table if not exists retrieval_traces (
  id uuid primary key default gen_random_uuid(),
  run_id uuid references runs(id) on delete cascade,
  reviewer text, section text, query text, sub_query text,
  chunk_ids uuid[], scores jsonb, answer text, latency_ms int,
  created_at timestamptz default now()
);

-- Hybrid search: vector (pgvector cosine) + full-text (BM25-ish ts_rank),
-- fused with Reciprocal Rank Fusion (k=60). Runs server-side; returns candidates.
create or replace function hybrid_search(
  p_paper_id uuid, query_embedding vector(1024),
  query_text text, match_count int default 20
) returns table (
  id uuid, content text, section_title text, section_index int,
  chunk_index int, page_start int, page_end int,
  vector_rank int, bm25_rank int, rrf_score float
) language sql stable as $$
  with vec as (
    select id, row_number() over (order by embedding <=> query_embedding) as r
    from chunks where paper_id = p_paper_id
    order by embedding <=> query_embedding limit match_count
  ),
  bm as (
    select id, row_number() over (
      order by ts_rank_cd(tsv, websearch_to_tsquery('english', query_text)) desc) as r
    from chunks
    where paper_id = p_paper_id
      and tsv @@ websearch_to_tsquery('english', query_text)
    limit match_count
  ),
  fused as (
    select coalesce(vec.id, bm.id) as id, vec.r as vrank, bm.r as brank,
      coalesce(1.0/(60+vec.r),0) + coalesce(1.0/(60+bm.r),0) as rrf
    from vec full outer join bm on vec.id = bm.id
  )
  select c.id, c.content, c.section_title, c.section_index, c.chunk_index,
         c.page_start, c.page_end, f.vrank, f.brank, f.rrf
  from fused f join chunks c on c.id = f.id
  order by f.rrf desc limit match_count;
$$;
