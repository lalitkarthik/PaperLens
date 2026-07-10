-- PaperLens Step 2a migration — paste into Supabase SQL Editor and Run.
-- 1) adds chunk_type + heading_path columns
-- 2) fixes hybrid_search BM25 to OR-semantics (was AND -> matched nothing / brank None)
-- 3) returns chunk_type + heading_path from the RPC

alter table chunks add column if not exists chunk_type text default 'text';
alter table chunks add column if not exists heading_path text;

create or replace function hybrid_search(
  p_paper_id uuid, query_embedding vector(1024),
  query_text text, match_count int default 20
) returns table (
  id uuid, content text, section_title text, section_index int,
  chunk_index int, page_start int, page_end int,
  chunk_type text, heading_path text,
  vector_rank int, bm25_rank int, rrf_score float
) language sql stable as $$
  with q as (
    -- OR semantics: replace the AND-joined websearch tsquery with '|' so any
    -- query term can match (guard empty -> NULL so the CTE is simply empty).
    select nullif(
             replace(websearch_to_tsquery('english', query_text)::text, '&', '|'),
             '')::tsquery as tsq
  ),
  vec as (
    select id, row_number() over (order by embedding <=> query_embedding) as r
    from chunks where paper_id = p_paper_id
    order by embedding <=> query_embedding limit match_count
  ),
  bm as (
    select c.id, row_number() over (order by ts_rank_cd(c.tsv, q.tsq) desc) as r
    from chunks c, q
    where c.paper_id = p_paper_id and q.tsq is not null and c.tsv @@ q.tsq
    limit match_count
  ),
  fused as (
    select coalesce(vec.id, bm.id) as id, vec.r as vrank, bm.r as brank,
      coalesce(1.0/(60+vec.r),0) + coalesce(1.0/(60+bm.r),0) as rrf
    from vec full outer join bm on vec.id = bm.id
  )
  select c.id, c.content, c.section_title, c.section_index, c.chunk_index,
         c.page_start, c.page_end, c.chunk_type, c.heading_path,
         f.vrank, f.brank, f.rrf
  from fused f join chunks c on c.id = f.id
  order by f.rrf desc limit match_count;
$$;
