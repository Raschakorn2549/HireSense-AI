import type {
  Accepted, DecisionRequest, Done, Edits, Health, JobItem, JobPosting, JobRequest, LetterRequest, PostingRead, Resume, ResumeItem,
  ResumeResult, Screened, Task, Thread, ThreadItem, Uploaded, WaitingThread,
} from "./api-types";

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

/** `body`: a file form goes as it is, anything else as JSON. */
async function call<T>(path: string, body?: unknown, method = body === undefined ? "GET" : "POST"): Promise<T> {
  const init = body === undefined || body instanceof FormData ? { method, body }
    : { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch {
    throw new ApiError(0, "");
  }
  if (!response.ok) {
    const detail = await response.json().then((x) => x.detail, () => "");
    throw new ApiError(response.status, typeof detail === "string" ? detail : "");
  }
  return response.json();
}

export const api = {
  health: () => call<Health>("/health"),
  jobs: () => call<JobItem[]>("/jobs"),
  job: (id: string) => call<JobPosting>(`/jobs/${id}`),
  newJob: (job: JobRequest) => call<JobPosting>("/jobs", job),
  changeJob: (id: string, job: JobRequest) => call<JobPosting>(`/jobs/${id}`, job, "PUT"),
  readPosting: (text: string) => call<PostingRead>("/postings", { text }),
  skills: () => call<string[]>("/skills"),
  candidates: (job: string) => call<Screened[]>(`/jobs/${job}/candidates`),
  decide: (job: string, resume: string, decision: DecisionRequest) => call<DecisionRequest>(`/jobs/${job}/candidates/${resume}`, decision, "PUT"),
  ask: (question: string, nearby = false) => call<Accepted>("/ask", { question, nearby }),
  resumes: () => call<ResumeItem[]>("/resumes"),
  resume: (id: string) => call<Resume>(`/resumes/${id}`),
  readProfile: (id: string) => call<Accepted>(`/resumes/${id}/profile`, {}),
  correct: (id: string, edits: Edits) => call<Resume>(`/resumes/${id}/edits`, edits, "PUT"),
  undoCorrections: (id: string) => call<Resume>(`/resumes/${id}/edits`, undefined, "DELETE"),
  remove: (id: string) => call<ResumeResult>(`/resumes/${id}`, undefined, "DELETE"),
  pdf: (id: string) => `/api/resumes/${id}/pdf`,
  upload: (file: File, job: string | null) => {
    const form = new FormData();
    form.append("file", file);
    if (job) form.append("job", job);
    return call<Uploaded>("/resumes", form);
  },
  task: (id: number) => call<Task>(`/tasks/${id}`),
  outbox: () => call<Done[]>("/outbox"),
  threads: () => call<ThreadItem[]>("/agent/threads"),
  newThread: () => call<ThreadItem>("/agent/threads", {}),
  thread: (id: string) => call<Thread>(`/agent/threads/${id}`),
  send: (id: string, text: string) => call<Accepted>(`/agent/threads/${id}/messages`, { text }),
  waiting: () => call<WaitingThread[]>("/agent/waiting"),
  editLetter: (id: string, action: string, letter: LetterRequest) => call<Thread>(`/agent/threads/${id}/letters/${action}`, letter, "PUT"),
  approve: (id: string, approvals: Record<string, boolean>) => call<Thread>(`/agent/threads/${id}/approvals`, { approvals }),
};
