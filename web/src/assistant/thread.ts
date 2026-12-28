import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "../api";
import type { LetterRequest, Task, Thread } from "../api-types";
import { useWords } from "../i18n";
import { usePeople } from "../people";
import { address, type Page } from "../route";

/** A conversation, kept fresh while it works. `home`: the page to go to if there is no such conversation. */
export function useThread(id: string | null, home: Page) {
  const [thread, setThread] = useState<Thread | null>(null);
  const [task, setTask] = useState<Task | null>(null);
  const current = useRef(id);
  current.current = id;

  const load = useCallback(async (which: string) => {
    const next = await api.thread(which);
    const its = next.status === "working" && next.task ? await api.task(next.task) : null;
    if (current.current !== which) return null;
    setThread(next);
    setTask(its);
    return next;
  }, []);

  useEffect(() => {
    setThread(null);
    if (id) load(id).catch((e) => e instanceof ApiError && [404, 422].includes(e.status) && (location.hash = address(home)));
  }, [id, load, home]);

  useEffect(() => {
    if (thread?.status !== "working") return;
    const timer = setInterval(() => load(thread.id).catch(() => {}), 700);
    return () => clearInterval(timer);
  }, [thread?.status, thread?.id, load]);

  return { thread: thread?.id === id ? thread : null, task, load, setThread };
}

/** HR's answers to what a conversation proposed. The same on both pages that show it. */
export function useAnswers({ thread, load, setThread }: Pick<ReturnType<typeof useThread>, "thread" | "load" | "setThread">) {
  const { t } = useWords();
  const { reload, reloadWaiting } = usePeople();
  const [problem, setProblem] = useState<string | null>(null);

  const tried = async (work: () => Promise<Thread>, other: string) => {
    setProblem(null);
    try {
      setThread(await work());
      reloadWaiting();
      return true;
    } catch (e) {
      const stale = e instanceof ApiError && e.status === 409;
      setProblem(stale ? t.changed : other);
      if (stale) await load(thread!.id).catch(() => {});
      return false;
    }
  };
  const approve = async (answers: Record<string, boolean>) => {
    const ok = await tried(() => api.approve(thread!.id, answers), t.failed);
    if (ok) reload();
    return ok;
  };
  const edit = (action: string, letter: LetterRequest) => tried(() => api.editLetter(thread!.id, action, letter), t.saveFailed);
  return { approve, edit, problem, setProblem };
}
