import { useSyncExternalStore } from "react";

// The address says what is open, so a reload, the back button and a second tab all work:
//   #/resumes/R-012   #/resumes/R-156/31   #/match/job-001   #/match/new   #/ask/33   #/assistant/t-…
// The last number is the task that is working on it.
const PAGES = ["match", "resumes", "ask", "assistant"] as const;
export type Page = (typeof PAGES)[number];
export type Route = { page: Page; item: string | null; task: number | null };

export const address = (page: Page, item?: string | null, task?: number) =>
  `#/${[page, item, task].filter((x) => x !== undefined && x !== null).join("/")}`;

function read(hash: string): Route {
  const [, page, item, task] = hash.match(/^#\/(\w+)(?:\/([\w-]+))?(?:\/(\d{1,15}))?$/) ?? [];
  const known = PAGES.find((x) => x === page);
  if (known === "ask") return { page: known, item: null, task: /^\d{1,15}$/.test(item ?? "") ? Number(item) : null };
  return known ? { page: known, item: item ?? null, task: task ? Number(task) : null } : { page: "match", item: null, task: null };
}

const listen = (changed: () => void) => {
  addEventListener("hashchange", changed);
  return () => removeEventListener("hashchange", changed);
};

/** Only for App, which hands it to the page. If a page listened too, the one being left would
 *  see the next page's address for a moment and ask the API for it. */
export const useRoute = () => read(useSyncExternalStore(listen, () => location.hash));
