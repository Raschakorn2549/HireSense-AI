import type {
  Accepted, Done, Health, JobItem, JobPosting, Resume, ResumeItem, Task, Thread, ThreadItem, Uploaded,
} from "./api-types";

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

/** `body`: a file form goes as it is, anything else as JSON. */
async function call<T>(path: string, body?: unknown): Promise<T> {
  const init = body === undefined ? undefined
    : body instanceof FormData ? { method: "POST", body }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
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
  lastRanking: (job: string) => call<Task | null>(`/jobs/${job}/ranking`),
  rank: (job: string, top: number) => call<Accepted>(`/jobs/${job}/ranking`, { top }),
  ask: (question: string) => call<Accepted>("/ask", { question }),
  resumes: () => call<ResumeItem[]>("/resumes"),
  resume: (id: string) => call<Resume>(`/resumes/${id}`),
  readProfile: (id: string) => call<Accepted>(`/resumes/${id}/profile`, {}),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return call<Uploaded>("/resumes", form);
  },
  task: (id: number) => call<Task>(`/tasks/${id}`),
  outbox: () => call<Done[]>("/outbox"),
  threads: () => call<ThreadItem[]>("/agent/threads"),
  newThread: () => call<ThreadItem>("/agent/threads", {}),
  thread: (id: string) => call<Thread>(`/agent/threads/${id}`),
  send: (id: string, text: string) => call<Accepted>(`/agent/threads/${id}/messages`, { text }),
  approve: (id: string, approvals: Record<string, boolean>) => call<Thread>(`/agent/threads/${id}/approvals`, { approvals }),
};
