-- 004_vi_compound_fts.sql
-- Preserve pyvi Vietnamese compound tokens (e.g., 'sinh_viên') in public.user_memories.fts
-- using array_to_tsvector and update hybrid_search_user_memories to use ts_rank.

DO $$
DECLARE
    current_expr TEXT;
BEGIN
    SELECT pg_get_expr(d.adbin, d.adrelid)
    INTO current_expr
    FROM pg_attribute AS a
    LEFT JOIN pg_attrdef AS d
        ON d.adrelid = a.attrelid AND d.adnum = a.attnum
    WHERE a.attrelid = 'public.user_memories'::regclass
      AND a.attname = 'fts'
      AND NOT a.attisdropped;

    IF current_expr IS NULL OR current_expr NOT LIKE '%array_to_tsvector%' THEN
        ALTER TABLE public.user_memories
            DROP COLUMN IF EXISTS fts;

        ALTER TABLE public.user_memories
            ADD COLUMN fts TSVECTOR
            GENERATED ALWAYS AS (
                array_to_tsvector(
                    array_remove(
                        string_to_array(
                            btrim(
                                regexp_replace(
                                    lower(COALESCE(NULLIF(tokenized_content, ''), content, '')),
                                    '[^[:alnum:]_]+',
                                    ' ',
                                    'g'
                                )
                            ),
                            ' '
                        ),
                        ''
                    )
                )
            ) STORED;
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS idx_user_memories_fts
    ON public.user_memories USING GIN (fts);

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
    SELECT (
        SELECT string_agg('''' || clean_tok || '''', ' | ')::TSQUERY
        FROM (
            SELECT DISTINCT btrim(tok, '_') AS clean_tok
            FROM unnest(
                array_remove(
                    string_to_array(
                        btrim(
                            regexp_replace(
                                lower(COALESCE(query_text, '')),
                                '[^[:alnum:]_]+',
                                ' ',
                                'g'
                            )
                        ),
                        ' '
                    ),
                    ''
                )
            ) AS tok
        ) AS cleaned
        WHERE clean_tok <> ''
    ) AS tsq
),
fts_candidates AS (
    SELECT
        m.id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank(m.fts, pq.tsq) DESC, m.id ASC
        ) AS fts_rank
    FROM public.user_memories AS m
    CROSS JOIN parsed_query AS pq
    CROSS JOIN params AS p
    WHERE pq.tsq IS NOT NULL
      AND m.status = 'Still true'::public.user_memory_status
      AND (category_filter IS NULL OR m.category = category_filter)
      AND m.fts @@ pq.tsq
    ORDER BY ts_rank(m.fts, pq.tsq) DESC, m.id ASC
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
