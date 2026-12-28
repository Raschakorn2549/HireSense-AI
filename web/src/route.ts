import { useSyncExternalStore } from "react";
import { NEXT, type Status } from "./stages";

// The address says what is open, so a reload, the back button and a second tab all work:
//   #/resumes/R-012   #/resumes/R-156/31   #/match/job-001   #/match/new   #/ask/33   #/approvals/t-…   #/assistant/t-…
// The last number is the task that is working on it. A job's page has two more forms:
//   #/match/job-001/review/new/R-004   one after the other, of a status     #/match/job-001/review/R-004   only this one
//   #/match/job-001/pool   the people who are not candidates yet     #/match/job-001/R-004+R-047   side by side
const PAGES = ["match", "resumes", "ask", "approvals", "assistant"] as const;
export type Page = (typeof PAGES)[number];
export type Route = { page: Page; item: string | null; task: number | null; people: string[]; pool: boolean; review: Status | "one" | null };

/** What the menu shows. A search belongs to the resumes, and the assistant to what waits for approval. */
export const MENU = ["match", "resumes", "approvals"] as const;
export const menuOf = (page: Page): (typeof MENU)[number] => (page === "ask" ? "resumes" : page === "assistant" ? "approvals" : page);

export const address = (page: Page, item?: string | null, task?: number) =>
  `#/${[page, item, task].filter((x) => x !== undefined && x !== null).join("/")}`;

export const poolOf = (job: string) => `${address("match", job)}/pool`;
/** `stage`: everyone with this status, one after the other; null: only `person`. "done": the summary. */
export const reviewing = (job: string, stage: Status | null, person?: string) => [address("match", job), "review", stage, person].filter(Boolean).join("/");
export const comparing = (job: string, people: string[]) => `${address("match", job)}/${people.join("+")}`;

function read(hash: string): Route {
  const none = { item: null, task: null, people: [], pool: false, review: null };
  const [, its, stage, person] = hash.match(/^#\/match\/(job-\d{3})\/review(?:\/([a-z]+))?(?:\/(R-\d{3}|done))?$/) ?? [];
  if (its && (stage ? stage in NEXT : person && person !== "done")) {
    return { ...none, page: "match", item: its, review: (stage as Status) ?? "one", people: person ? [person] : [] };
  }
  const [, job, more] = hash.match(/^#\/match\/(job-\d{3})\/(pool|R-\d{3}(?:\+R-\d{3}){1,2})$/) ?? [];
  if (job && more) return { ...none, page: "match", item: job, pool: more === "pool", people: more === "pool" ? [] : [...new Set(more.split("+"))] };
  const [, page, item, task] = hash.match(/^#\/(\w+)(?:\/([\w-]+))?(?:\/(\d{1,15}))?$/) ?? [];
  const known = PAGES.find((x) => x === page);
  if (known === "ask") return { ...none, page: known, task: /^\d{1,15}$/.test(item ?? "") ? Number(item) : null };
  return known ? { ...none, page: known, item: item ?? null, task: task ? Number(task) : null } : { ...none, page: "match" };
}

const listen = (changed: () => void) => {
  addEventListener("hashchange", changed);
  return () => removeEventListener("hashchange", changed);
};

/** Only for App, which hands it to the page. If a page listened too, the one being left would
 *  see the next page's address for a moment and ask the API for it. */
export const useRoute = () => read(useSyncExternalStore(listen, () => location.hash));
