import { createContext, type ReactNode, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { api } from "./api";
import type { ResumeItem, WaitingThread } from "./api-types";
import { useWords } from "./i18n";

// What every page needs to know: who an id is, whether names are hidden, and what waits for approval.
type Shared = {
  people: Map<string, ResumeItem>;
  items: ResumeItem[] | "failed" | null;
  reload: () => void;
  hideNames: boolean;
  setHideNames: (x: boolean) => void;
  waiting: WaitingThread[];
  reloadWaiting: () => void;
};
const Context = createContext<Shared | null>(null);

export function PeopleProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Shared["items"]>(null);
  const [waiting, setWaiting] = useState<WaitingThread[]>([]);
  const [hideNames, setHideNames] = useState(() => localStorage.getItem("hide-names") === "yes");
  // A list that is already shown stays when a later request fails.
  const reload = useCallback(() => void api.resumes().then(setItems, () => setItems((old) => (Array.isArray(old) ? old : "failed"))), []);
  const reloadWaiting = useCallback(() => void api.waiting().then(setWaiting, () => {}), []);
  useEffect(reload, [reload]);
  useEffect(() => {
    reloadWaiting();
    const timer = setInterval(reloadWaiting, 15_000);
    return () => clearInterval(timer);
  }, [reloadWaiting]);
  useEffect(() => localStorage.setItem("hide-names", hideNames ? "yes" : "no"), [hideNames]);
  const people = useMemo(() => new Map(Array.isArray(items) ? items.map((x) => [x.id, x]) : []), [items]);
  return <Context.Provider value={{ people, items, reload, hideNames, setHideNames, waiting, reloadWaiting }}>{children}</Context.Provider>;
}

export const usePeople = () => useContext(Context)!;

/** What to call somebody: the name if it could be read and is not hidden, else the id. */
export function useName() {
  const { people, hideNames } = usePeople();
  return (id: string) => (hideNames ? null : (people.get(id)?.name ?? null));
}

/** Name first, id beside it; only the id if there is no name to show. */
export function Who({ id }: { id: string }) {
  const name = useName()(id);
  return name ? <><span lang="en">{name}</span> <span className="whitespace-nowrap text-small font-normal text-soft">{id}</span></> : <>{id}</>;
}

/** Newest title and years, as far as they could be read. */
export function About({ id, className = "" }: { id: string; className?: string }) {
  const { t } = useWords();
  const person = usePeople().people.get(id);
  if (!person) return null;
  return (
    <p className={`text-small text-soft ${className}`}>
      {person.title ? <span lang="en">{person.title}</span> : t.people.noTitle}
      {person.years !== null && ` · ${t.people.years(person.years)}`}
    </p>
  );
}

export function HideNames() {
  const { t } = useWords();
  const { hideNames, setHideNames } = usePeople();
  return (
    <label className="flex w-fit cursor-pointer items-center gap-2 py-2 text-small">
      <input type="checkbox" className="size-4 accent-pen" checked={hideNames} onChange={(e) => setHideNames(e.target.checked)} />
      {t.people.hide}
    </label>
  );
}
