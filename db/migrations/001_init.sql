-- Step 6.1 — everything the system keeps. Applied by hiresense/db.py, once, in one transaction.
-- Ids sort with COLLATE "C" (byte order), like Python: ties in a search must break the same way.
-- The agent's own state lives in LangGraph's checkpoint tables, made by PostgresSaver.setup().

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE resumes (
    id          text COLLATE "C" PRIMARY KEY CHECK (id ~ '^R-[0-9]{3}$'),
    origin      text NOT NULL CHECK (origin IN ('synthetic', 'upload')),
    source      text NOT NULL,                  -- the file name
    pdf         bytea NOT NULL,                 -- here, not in a folder: deleting the row deletes the resume
    pdf_sha256  text NOT NULL UNIQUE,           -- the same file twice is refused
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- The text as read from the PDF, identity included: for HR's eyes. Models only get
-- judge.private_view of it, derived when it is loaded.
CREATE TABLE resume_lines (
    resume_id   text COLLATE "C" NOT NULL REFERENCES resumes ON DELETE CASCADE,
    no          integer NOT NULL,
    page        integer NOT NULL,
    section     text NOT NULL,
    text        text NOT NULL,
    PRIMARY KEY (resume_id, no)
);

CREATE TABLE resume_hidden_text (
    resume_id   text COLLATE "C" NOT NULL REFERENCES resumes ON DELETE CASCADE,
    seq         integer NOT NULL,
    page        integer NOT NULL,
    after_line  integer NOT NULL,
    reason      text NOT NULL,
    text        text NOT NULL,
    PRIMARY KEY (resume_id, seq)
);

-- What F1 read, as hiresense.schema.Extraction.
CREATE TABLE profiles (
    resume_id   text COLLATE "C" PRIMARY KEY REFERENCES resumes ON DELETE CASCADE,
    extraction  jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- Section chunks of the private view (hiresense.chunk), and their bge-m3 vectors. The search is
-- exact (no index): approximate search would change results that were measured with an exact one.
CREATE TABLE chunks (
    id          text COLLATE "C" PRIMARY KEY,
    resume_id   text COLLATE "C" NOT NULL REFERENCES resumes ON DELETE CASCADE,
    text        text NOT NULL
);
CREATE INDEX ON chunks (resume_id);

CREATE TABLE chunk_vectors (
    id          text COLLATE "C" PRIMARY KEY REFERENCES chunks ON DELETE CASCADE,
    embedding   vector(1024) NOT NULL
);

CREATE TABLE jobs (
    id          text COLLATE "C" PRIMARY KEY CHECK (id ~ '^job-[0-9]{3}$'),
    text        text NOT NULL,
    spec        jsonb
);

-- Slow LLM work (step 6.2).
CREATE TABLE tasks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind        text NOT NULL,
    payload     jsonb NOT NULL,
    status      text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'done', 'failed')),
    result      jsonb,
    error       text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    started_at  timestamptz,
    finished_at timestamptz
);
CREATE INDEX ON tasks (id) WHERE status = 'queued';

-- The outbox: one row = one thing done after HR approved it. The key is what makes a second
-- "send" of the same action impossible (it was open(..., "x") in Phase 5).
CREATE TABLE actions (
    thread      text COLLATE "C" NOT NULL,
    id          text COLLATE "C" NOT NULL,
    kind        text NOT NULL CHECK (kind IN ('send_email', 'shortlist')),
    args        jsonb NOT NULL,
    hash        text NOT NULL,
    done_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (thread, id)
);
