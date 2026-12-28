import { useEffect, useState } from "react";
import { api, ApiError } from "./api";
import type { Task } from "./api-types";
import type { Words } from "./i18n";
import { address } from "./route";

/** A task, looked at until it ends. `lost`: there is no such task (any more). */
export function useTask(id: number | null, every = 700): { task: Task | null; lost: boolean; busy: boolean } {
  const [task, setTask] = useState<Task | "lost" | null>(null);
  useEffect(() => {
    setTask(null);
    if (id === null) return;
    let timer: ReturnType<typeof setTimeout>;
    let live = true;
    const look = async () => {
      try {
        const next = await api.task(id);
        if (!live) return;
        setTask(next);
        if (next.status === "done" || next.status === "failed") return;
      } catch (e) {
        if (live && e instanceof ApiError && e.status === 404) return setTask("lost");
      }
      if (live) timer = setTimeout(look, every);
    };
    look();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [id]);
  // Until the effect has run, `task` may still be the one before.
  const mine = task !== "lost" && task?.id === id ? task : null;
  const lost = task === "lost" && id !== null;
  return { task: mine, lost, busy: id !== null && !lost && (mine === null || mine.status === "queued" || mine.status === "running") };
}

const questions = new Map<number, string>();
/** `nearby`: the passages closest in meaning. Else searches every resume. Opens the answer's page. */
export async function searchPool(question: string, nearby = false) {
  const { task } = await api.ask(question, nearby);
  questions.set(task, question);
  location.hash = address("ask", null, task);
}
/** What was asked, until the answer comes: the API tells the question only with it. */
export const questionOf = (task: number | null) => (task === null ? "" : questions.get(task) ?? "");

/** Why a request did not work, for the person who made it. */
export const problemText = (e: unknown, t: Words, other = t.loadFailed) =>
  e instanceof ApiError && e.status === 429 ? t.queueFull : e instanceof ApiError && e.status === 0 ? t.apiDown : other;
