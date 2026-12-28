-- Step 6.8 — why HR decided as they did, or what to ask next. A note may stand alone, without a decision.
ALTER TABLE decisions ADD COLUMN note text NOT NULL DEFAULT '';
ALTER TABLE decisions DROP CONSTRAINT decisions_check;
ALTER TABLE decisions ADD CONSTRAINT decisions_not_empty CHECK (applied OR status IS NOT NULL OR note <> '');
