-- Step 6.7 — what HR decides and corrects by hand (docs/review-web.md).

-- Where a candidate stands for a job. HR writes it on the job's page; an approved shortlist from
-- the assistant writes it too (store_pg.write_action), so every page shows the same status.
CREATE TABLE decisions (
    job_id      text COLLATE "C" NOT NULL REFERENCES jobs ON DELETE CASCADE,
    resume_id   text COLLATE "C" NOT NULL REFERENCES resumes ON DELETE CASCADE,
    applied     boolean NOT NULL DEFAULT false,         -- they applied for this job; a decision does not erase it
    status      text CHECK (status IN ('shortlist', 'hold', 'rejected')),
    decided_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (job_id, resume_id),
    CHECK (applied OR status IS NOT NULL)
);

-- Jobs and degrees as HR corrected them. What the model read stays in `profiles`: reading the
-- resume again never overwrites a correction, and removing the correction brings it back.
CREATE TABLE profile_edits (
    resume_id   text COLLATE "C" PRIMARY KEY REFERENCES resumes ON DELETE CASCADE,
    edits       jsonb NOT NULL,
    edited_at   timestamptz NOT NULL DEFAULT now()
);

-- Ids of deleted resumes, never given out again: an approval that still waits, or an old letter,
-- must not point at somebody else. The id is all that is kept.
CREATE TABLE deleted_resumes (
    id          text COLLATE "C" PRIMARY KEY,
    deleted_at  timestamptz NOT NULL DEFAULT now()
);
