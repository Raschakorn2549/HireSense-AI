// Made by tools/api_types.py from the API's schema. Do not edit.

export type Accepted = {
  task: number;
};

export type Action = {
  id: string;
  kind: "send_email" | "shortlist";
  args: Record<string, unknown>;
};

export type ApprovalRequest = {
  approvals: Record<string, boolean>;
};

export type AskRequest = {
  question: string;
  nearby?: boolean;
};

export type AskResult = {
  question: string;
  method: "words" | "model" | "near";
  terms: string[];
  any_of: boolean;
  at_work: boolean;
  without: string[];
  without_at_work: boolean;
  min_years: number | null;
  max_years: number | null;
  pool: number;
  mentions: Mention[];
  unsure: Mention[];
  left_out: Mention[];
  nearby: Nearby[];
  searched: string[];
  answers: Candidate[];
};

export type Candidate = {
  resume: string;
  quotes: Citation[];
};

export type Check = {
  kind: "skill" | "years" | "degree";
  name: string;
  required: boolean;
  state: "met" | "listed" | "learning" | "missing" | "unknown";
  lines: number[];
  value: string;
};

export type Citation = {
  line: number;
  quote: string;
};

export type Decision = {
  job: string;
  applied: boolean;
  status: "new" | "hold" | "shortlist" | "interview" | "offer" | "hired" | "rejected" | "withdrawn" | null;
  reason: "" | "skills" | "experience" | "education" | "interview" | "salary" | "filled" | "other_offer" | "no_reply" | "other";
  note: string;
};

export type DecisionRequest = {
  applied: boolean;
  status: "new" | "hold" | "shortlist" | "interview" | "offer" | "hired" | "rejected" | "withdrawn" | null;
  reason?: "" | "skills" | "experience" | "education" | "interview" | "salary" | "filled" | "other_offer" | "no_reply" | "other" | null;
  note?: string | null;
};

export type Done = {
  id: string;
  kind: "send_email" | "shortlist";
  args: Record<string, unknown>;
  thread: string;
  done_at: string;
};

export type EditedEducation = {
  degree: "high_school" | "vocational" | "bachelor" | "master" | "phd" | null;
  field: string | null;
  institution: string | null;
  end_year: number | null;
  expected: boolean;
  lines: number[];
};

export type EditedJob = {
  title: string | null;
  employer: string | null;
  start: string | null;
  end: string | null;
  current: boolean;
  lines: number[];
};

export type Edits = {
  experience: EditedJob[];
  education: EditedEducation[];
};

export type Education = {
  degree: "high_school" | "vocational" | "bachelor" | "master" | "phd" | null;
  field: string | null;
  institution: string | null;
  end_year: number | null;
  expected: boolean;
  lines: number[];
};

export type Event = {
  job: string;
  status: "new" | "hold" | "shortlist" | "interview" | "offer" | "hired" | "rejected" | "withdrawn" | null;
  reason: "" | "skills" | "experience" | "education" | "interview" | "salary" | "filled" | "other_offer" | "no_reply" | "other";
  actor: "hr" | "assistant" | null;
  at: string;
};

export type Extraction = {
  resume_id: string;
  system: string;
  skills: Skill[];
  experience: Job[] | null;
  education: Education[] | null;
  oov: OOVSkill[] | null;
  not_attempted: string[];
};

export type Health = {
  status: "ok" | "degraded";
  db: Part;
  ollama: Part;
};

export type Hidden = {
  page: number;
  after_line: number;
  reason: string;
  text: string;
};

export type Job = {
  title: string | null;
  employer: string | null;
  start: string | null;
  end: string | null;
  current: boolean;
  lines: number[];
};

export type JobItem = {
  id: string;
  title: string;
  state: "draft" | "open" | "closed";
  openings: number | null;
  counts: Record<string, number>;
};

export type JobPosting = {
  id: string;
  title: string;
  state: "draft" | "open" | "closed";
  openings: number | null;
  counts: Record<string, number>;
  text: string;
  needs: Needs;
  personal: Personal[];
};

export type JobRequest = {
  title: string;
  text: string;
  needs: Needs;
  state?: "draft" | "open" | "closed";
  openings?: number | null;
};

export type LetterRequest = {
  subject: string;
  body: string;
};

export type Mention = {
  resume: string;
  quotes: Citation[];
  place: "work" | "other" | "learning" | null;
};

export type Message = {
  role: "user" | "assistant" | "note";
  text: string;
  tools: ToolUse[];
};

export type MessageRequest = {
  text: string;
};

export type MessageResult = {
  thread: string;
  status: "done" | "waiting";
};

export type Nearby = {
  change: "any" | "fewer" | "years" | "without" | "related";
  question: string;
  terms: string[];
  any_of: boolean;
  people: number;
};

export type Needs = {
  required: string[];
  preferred: string[];
  min_years: number | null;
  max_years: number | null;
  min_degree: "high_school" | "vocational" | "bachelor" | "master" | "phd" | null;
  fields: string[];
};

export type NotScored = {
  resume: string;
  why: string;
};

export type OOVSkill = {
  text: string;
  lines: number[];
};

export type Part = {
  ok: boolean;
  detail: string;
};

export type Personal = {
  kind: "sex" | "age";
  text: string;
};

export type PostingRead = {
  title: string | null;
  needs: Needs;
  personal: Personal[];
};

export type PostingRequest = {
  text: string;
};

export type Progress = {
  done: number;
  total: number;
};

export type RankRow = {
  resume: string;
  score: number;
  points: Record<string, number>;
  reasons: string[];
};

export type RankingRequest = {
  top?: number;
  resumes?: string[] | null;
};

export type RankingResult = {
  job: string;
  considered: number;
  rows: RankRow[];
  failed: NotScored[];
};

export type Resume = {
  id: string;
  name: string | null;
  title: string | null;
  years: number | null;
  decisions: Decision[];
  source: string;
  origin: "synthetic" | "upload";
  has_profile: boolean;
  created_at: string;
  history: Event[];
  lines: ResumeLine[];
  hidden: Hidden[];
  profile: Extraction | null;
  edits: Edits | null;
  unread: UnreadJob[];
  thai: boolean;
  skill_names: Record<string, string>;
};

export type ResumeItem = {
  id: string;
  name: string | null;
  title: string | null;
  years: number | null;
  decisions: Decision[];
  source: string;
  origin: "synthetic" | "upload";
  has_profile: boolean;
  created_at: string;
};

export type ResumeLine = {
  no: number;
  page: number;
  section: string;
  text: string;
  seen_as: number | null;
};

export type ResumeResult = {
  resume: string;
};

export type Screened = {
  resume: string;
  name: string | null;
  title: string | null;
  years: number | null;
  checks: Check[];
  applied: boolean;
  status: "new" | "hold" | "shortlist" | "interview" | "offer" | "hired" | "rejected" | "withdrawn" | null;
  reason: "" | "skills" | "experience" | "education" | "interview" | "salary" | "filled" | "other_offer" | "no_reply" | "other";
  note: string;
};

export type Skill = {
  id: string;
  lines: number[];
  listed_only: boolean;
};

export type Task = {
  id: number;
  kind: "add_resume" | "profile" | "ranking" | "ask" | "message";
  status: "queued" | "running" | "done" | "failed";
  ahead: number;
  progress: Progress | null;
  result: AskResult | RankingResult | MessageResult | ResumeResult | null;
  error: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
};

export type Thread = {
  id: string;
  created_at: string;
  title: string | null;
  status: "idle" | "working" | "waiting";
  task: number | null;
  error: string | null;
  messages: Message[];
  pending: Action[];
};

export type ThreadItem = {
  id: string;
  created_at: string;
  title: string | null;
};

export type ToolUse = {
  name: string;
  args: Record<string, unknown>;
  result: string;
};

export type UnreadJob = {
  title: string | null;
  start: string;
  end: string | null;
  current: boolean;
  line: number;
};

export type Uploaded = {
  resume: string;
  task: number;
};

export type WaitingThread = {
  thread: string;
  title: string | null;
  actions: Action[];
};
