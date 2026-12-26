-- Step 6.2 — what the API needs on top of 001.

-- HR's conversations with the agent. Their content is in LangGraph's checkpoints.
CREATE TABLE threads (
    id          text COLLATE "C" PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE tasks
    ADD COLUMN progress jsonb,
    ADD COLUMN attempts integer NOT NULL DEFAULT 0,
    ADD COLUMN thread   text COLLATE "C" REFERENCES threads;

-- One message at a time in a conversation: the second waits for the first one's answer.
CREATE UNIQUE INDEX one_open_task_per_thread ON tasks (thread) WHERE status IN ('queued', 'running');
