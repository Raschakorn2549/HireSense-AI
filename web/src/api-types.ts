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
};

export type AskResult = {
  question: string;
  searched: string[];
  answers: Candidate[];
};

export type Candidate = {
  resume: string;
  quotes: Citation[];
};

export type Citation = {
  line: number;
  quote: string;
};

export type Done = {
  id: string;
  kind: "send_email" | "shortlist";
  args: Record<string, unknown>;
  thread: string;
  done_at: string;
};

export type Education = {
  degree: "high_school" | "vocational" | "bachelor" | "master" | "phd" | null;
  field: string | null;
  institution: string | null;
  end_year: number | null;
  expected: boolean;
  lines: number[];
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
};

export type JobPosting = {
  id: string;
  title: string;
  text: string;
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
  source: string;
  origin: "synthetic" | "upload";
  has_profile: boolean;
  created_at: string;
  lines: ResumeLine[];
  hidden: Hidden[];
  profile: Extraction | null;
  skill_names: Record<string, string>;
};

export type ResumeItem = {
  id: string;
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

export type Uploaded = {
  resume: string;
  task: number;
};
