-- PaperLens Step 3 migration — paste into Supabase SQL Editor and Run.
-- Adds an error column to runs (for failed background jobs) + the evals table.

alter table runs add column if not exists error text;

create table if not exists evals (
  id uuid primary key default gen_random_uuid(),
  run_id uuid references runs(id) on delete cascade,
  faithfulness numeric,
  answer_relevancy numeric,
  context_precision numeric,
  sample_size int,
  created_at timestamptz default now()
);
create index if not exists evals_run_idx on evals (run_id);
