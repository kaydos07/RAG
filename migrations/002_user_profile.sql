CREATE TABLE IF NOT EXISTS public.user_profile (
    user_id TEXT PRIMARY KEY,
    full_name TEXT,
    birth_year INT,
    occupation_or_school TEXT,
    timezone TEXT NOT NULL DEFAULT 'Asia/Ho_Chi_Minh',
    communication_style TEXT,
    extra_info JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE OR REPLACE FUNCTION public.set_user_profile_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_user_profile_updated_at ON public.user_profile;

CREATE TRIGGER trg_user_profile_updated_at
BEFORE UPDATE ON public.user_profile
FOR EACH ROW
EXECUTE FUNCTION public.set_user_profile_updated_at();
