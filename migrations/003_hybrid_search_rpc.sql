-- 003_hybrid_search_rpc.sql
-- Add pyvi tokenized_content, generated FTS tsvector, GIN/HNSW/btree indexes,
-- and the hybrid_search_user_memories RRF RPC on public.user_memories.

ALTER TABLE public.user_memories
    ADD COLUMN IF NOT EXISTS tokenized_content TEXT;

ALTER TABLE public.user_memories
    ADD COLUMN IF NOT EXISTS fts TSVECTOR
    GENERATED ALWAYS AS (
        to_tsvector('simple', COALESCE(NULLIF(tokenized_content, ''), content, ''))
    ) STORED;

CREATE INDEX IF NOT EXISTS idx_user_memories_fts
    ON public.user_memories USING GIN (fts);

CREATE INDEX IF NOT EXISTS idx_user_memories_embedding_hnsw
    ON public.user_memories USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_user_memories_category_status
    ON public.user_memories (category, status);

CREATE OR REPLACE FUNCTION public.hybrid_search_user_memories(
    query_text TEXT,
    query_embedding vector(1536),
    category_filter TEXT,
    match_count INT DEFAULT 5,
    rrf_k INT DEFAULT 60
)
RETURNS TABLE (
    id INTEGER,
    category TEXT,
    content TEXT,
    fts_rank BIGINT,
    vec_rank BIGINT,
    rrf_score DOUBLE PRECISION
)
LANGUAGE sql
STABLE
AS $$
WITH params AS (
    SELECT
        GREATEST(COALESCE(match_count, 5), 0) AS lim,
        GREATEST(COALESCE(match_count, 5) * 3, 20) AS candidate_lim,
        GREATEST(COALESCE(rrf_k, 60), 1) AS k
),
parsed_query AS (
    SELECT
        NULLIF(
            REPLACE(
                plainto_tsquery('simple', COALESCE(query_text, ''))::TEXT,
                ' & ',
                ' | '
            ),
            ''
        )::TSQUERY AS tsq
),
fts_candidates AS (
    SELECT
        m.id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(m.fts, pq.tsq) DESC, m.id ASC
        ) AS fts_rank
    FROM public.user_memories AS m
    CROSS JOIN parsed_query AS pq
    CROSS JOIN params AS p
    WHERE pq.tsq IS NOT NULL
      AND m.status = 'Still true'::public.user_memory_status
      AND (category_filter IS NULL OR m.category = category_filter)
      AND m.fts @@ pq.tsq
    ORDER BY ts_rank_cd(m.fts, pq.tsq) DESC, m.id ASC
    LIMIT (SELECT candidate_lim FROM params)
),
vec_candidates AS (
    SELECT
        m.id,
        ROW_NUMBER() OVER (
            ORDER BY m.embedding <=> query_embedding ASC, m.id ASC
        ) AS vec_rank
    FROM public.user_memories AS m
    CROSS JOIN params AS p
    WHERE query_embedding IS NOT NULL
      AND m.embedding IS NOT NULL
      AND m.status = 'Still true'::public.user_memory_status
      AND (category_filter IS NULL OR m.category = category_filter)
    ORDER BY m.embedding <=> query_embedding ASC, m.id ASC
    LIMIT (SELECT candidate_lim FROM params)
),
rrf_merged AS (
    SELECT
        COALESCE(f.id, v.id) AS id,
        f.fts_rank,
        v.vec_rank,
        (
            COALESCE(1.0 / (p.k + f.fts_rank), 0.0)
            + COALESCE(1.0 / (p.k + v.vec_rank), 0.0)
        )::DOUBLE PRECISION AS rrf_score
    FROM fts_candidates AS f
    FULL OUTER JOIN vec_candidates AS v
        ON f.id = v.id
    CROSS JOIN params AS p
)
SELECT
    m.id,
    m.category::TEXT AS category,
    m.content,
    r.fts_rank,
    r.vec_rank,
    r.rrf_score
FROM rrf_merged AS r
JOIN public.user_memories AS m
    ON m.id = r.id
ORDER BY r.rrf_score DESC, m.id ASC
LIMIT (SELECT lim FROM params);
$$;
