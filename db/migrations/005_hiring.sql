-- Step 6.9 — a job from draft to closed, and each candidate from "new" to hired, with why and when.

ALTER TABLE jobs ADD COLUMN state text NOT NULL DEFAULT 'open' CHECK (state IN ('draft', 'open', 'closed'));
ALTER TABLE jobs ADD COLUMN openings smallint CHECK (openings BETWEEN 1 AND 999);          -- null: HR did not say

-- A person is a candidate for a job exactly when the row has a status. `applied` only says how they
-- came: false means that HR added them from the pool. Without a status only a note is left.
ALTER TABLE decisions ADD COLUMN reason text NOT NULL DEFAULT '';
ALTER TABLE decisions DROP CONSTRAINT decisions_status_check;
ALTER TABLE decisions DROP CONSTRAINT decisions_not_empty;
UPDATE decisions SET status = 'new' WHERE applied AND status IS NULL;
ALTER TABLE decisions ADD CONSTRAINT decisions_status_check
    CHECK (status IN ('new', 'hold', 'shortlist', 'interview', 'offer', 'hired', 'rejected', 'withdrawn'));
ALTER TABLE decisions ADD CONSTRAINT decisions_not_empty CHECK (status IS NOT NULL OR (note <> '' AND NOT applied));
ALTER TABLE decisions ADD CONSTRAINT decisions_reason_check CHECK (reason = '' OR status IN ('rejected', 'withdrawn'));

-- Every change of status, oldest first. It goes when the resume or the job goes.
CREATE TABLE decision_events (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    job_id      text COLLATE "C" NOT NULL REFERENCES jobs ON DELETE CASCADE,
    resume_id   text COLLATE "C" NOT NULL REFERENCES resumes ON DELETE CASCADE,
    status      text,                                   -- null: no longer a candidate for this job
    reason      text NOT NULL DEFAULT '',
    actor       text CHECK (actor IN ('hr', 'assistant')),  -- assistant: HR approved its list. null: older than this table
    at          timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX decision_events_resume ON decision_events (resume_id, id);
INSERT INTO decision_events (job_id, resume_id, status, at)
    SELECT job_id, resume_id, status, decided_at FROM decisions WHERE status IS NOT NULL ORDER BY decided_at;
