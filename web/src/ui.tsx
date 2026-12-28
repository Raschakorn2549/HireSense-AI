import { type FormEvent, type KeyboardEvent, type ReactNode, useEffect, useRef, useState } from "react";
import type { Resume } from "./api-types";
import { useWords, type Words } from "./i18n";
import { usePeople } from "./people";

// The pieces every page is made of: words on the left, the paper they are about on the desk to the right.

/** "Power BI or Tableau", in the page's language. The names themselves stay as they are. */
export const eitherOf = (name: string, t: Words) => name.split(" or ").join(t.ask.or);

export const isWide = () => matchMedia("(min-width: 64rem)").matches;
export const showDesk = () => document.getElementById("desk")?.scrollIntoView({ behavior: "smooth" });

/** `short`: on a narrow screen the desk follows at once, because it is what the page is for. */
export function Split({ label, children, foot, desk, short }: { label: string; children: ReactNode; foot?: ReactNode; desk: ReactNode; short?: boolean }) {
  return (
    <main tabIndex={-1} className="grid grid-cols-[minmax(0,1fr)] outline-none flex-1 lg:min-h-0 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
      {/* A narrow screen shows the desk below: a full screen of height keeps it from jumping while this side loads. */}
      <section aria-label={label} className={`relative flex flex-col lg:min-h-0 ${short ? "" : "min-h-[calc(100dvh-6rem)]"}`}>
        <div className="flex-1 px-5 sm:px-10 lg:overflow-y-auto">
          <div className="mx-auto flex min-h-full max-w-xl flex-col py-8">{children}</div>
        </div>
        {foot && (
          <div className="sticky bottom-0 bg-paper/90 px-5 pb-5 pt-2 backdrop-blur sm:px-10 lg:static">
            <div className="mx-auto max-w-xl">{foot}</div>
          </div>
        )}
      </section>
      {desk}
    </main>
  );
}

export function DeskSide({ label, children }: { label: string; children: ReactNode }) {
  return (
    <aside id="desk" aria-label={label} className="relative flex scroll-mt-24 flex-col bg-desk px-5 py-6 sm:px-10 sm:py-8 lg:min-h-0 lg:overflow-y-auto lg:py-10">
      <div className="mx-auto flex w-full max-w-2xl flex-1 flex-col">{children}</div>
    </aside>
  );
}

export const EmptyDesk = ({ children }: { children: ReactNode }) => (
  <p className="m-auto max-w-sm whitespace-pre-line text-balance py-16 text-center text-lead text-soft">{children}</p>
);

export const Sheet = ({ children }: { children: ReactNode }) => (
  <div className="rounded-sheet bg-paper px-6 py-8 shadow-sheet sm:px-10 sm:py-10">{children}</div>
);

export function Opening({ title, text, children }: { title: string; text: string; children?: ReactNode }) {
  return (
    <div className="my-auto py-10">
      <h1 className="whitespace-pre-line text-balance text-hero font-semibold tracking-tight">{title}</h1>
      <p className="mt-5 text-lead text-soft">{text}</p>
      {children}
    </div>
  );
}

export function Examples({ items }: { items: { label: string; onChoose: () => void }[] }) {
  const { t } = useWords();
  return (
    <>
      <p className="mt-10 text-small text-soft">{t.tryThese}</p>
      <ul className="mt-1">
        {items.map((x) => (
          <li key={x.label}><button type="button" className="press-text py-1.5 text-left" onClick={x.onChoose}>{x.label}</button></li>
        ))}
      </ul>
    </>
  );
}

/** A long list, a part at a time. `items` starts again from the first part when `of` changes. */
export function More<T>({ items, of, step = 20, children }: { items: T[]; of?: string; step?: number; children: (shown: T[]) => ReactNode }) {
  const { t } = useWords();
  const [state, setState] = useState({ of, n: step });
  const n = state.of === of ? state.n : step;
  return (
    <>
      {children(items.slice(0, n))}
      {items.length > n && (
        <button type="button" className="press mt-4 w-full border border-line hover:bg-paper" onClick={() => setState({ of, n: n + step })}>{t.more(items.length - n)}</button>
      )}
    </>
  );
}

/** Text that is on its way. */
export const Writing = ({ widths = [92, 78, 45] }: { widths?: number[] }) => (
  <div aria-hidden="true">{widths.map((w) => <div key={w} className="writing mt-4" style={{ width: `${w}%` }} />)}</div>
);

/** How long the work has taken, so that a slow model does not look like a stuck page. */
export function Elapsed({ since }: { since: string | null | undefined }) {
  const { t } = useWords();
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  const seconds = since ? Math.max(0, Math.floor((now - Date.parse(since)) / 1000)) : 0;
  return (
    <p className="text-small text-soft">
      {/* Not read out: it changes every second. */}
      {since && <span aria-hidden="true" className="mr-3 tabular-nums">{t.elapsed(`${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`)}</span>}
      {t.mayLeave}
    </p>
  );
}

type ComposerProps = {
  label: string; placeholder: string; send: string; help: ReactNode; max: number; min?: number;
  value: string; onChange: (x: string) => void; onSend: () => void; blocked: boolean;
};

export function Composer({ label, placeholder, send, help, max, min = 1, value, onChange, onSend, blocked }: ComposerProps) {
  const ready = !blocked && value.trim().length >= min;
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (ready) onSend();
  };
  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) submit(e);
  };
  return (
    <form onSubmit={submit}>
      <div className="flex items-end gap-2 rounded-field border border-line bg-paper p-1.5 pl-5 transition-colors duration-200 focus-within:border-pen">
        <textarea aria-label={label} aria-describedby="composer-help" value={value} maxLength={max} rows={1} placeholder={placeholder}
          onChange={(e) => onChange(e.target.value)} onKeyDown={onKey}
          className="field-sizing-content max-h-40 min-h-11 flex-1 resize-none bg-transparent py-2 outline-none placeholder:text-soft" />
        <button type="submit" aria-label={send} disabled={!ready}
          className="grid size-11 shrink-0 place-items-center rounded-full bg-pen text-paper transition duration-200 ease-settle hover:bg-pen-deep active:scale-95 disabled:bg-desk disabled:text-soft">
          <svg viewBox="0 0 20 20" className="size-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M10 16V4M5 9l5-5 5 5" /></svg>
        </button>
      </div>
      <div id="composer-help" className="mt-2 px-5 text-small text-soft">{help}</div>
    </form>
  );
}

/** The resume line by line, numbered as in the PDF. Marked lines are brought into view. */
export function ResumeLines({ resume, marked }: { resume: Resume; marked: number[] }) {
  const { t } = useWords();
  const { hideNames } = usePeople();
  const list = useRef<HTMLOListElement>(null);
  const key = marked.join();
  useEffect(() => {
    if (key) list.current?.querySelector("[aria-current]")?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [key, resume.id]);
  return (
    <>
      {resume.lines.some((x) => x.seen_as === null) && <p className="mb-6 max-w-prose text-small text-soft">{hideNames ? t.personalHidden : t.personal}</p>}
      {resume.hidden.length > 0 && <p className="mb-6 text-small text-no">{t.hidden}</p>}
      <ol ref={list}>
        {resume.lines.map((line) => {
          const here = marked.includes(line.no);
          return (
            <li key={line.no} aria-current={here || undefined}
              className={`-mx-3 grid grid-cols-[2.25rem_1fr] rounded-lg px-3 py-0.5 transition-colors duration-300 ${here ? "bg-pen-wash font-medium" : ""} ${line.seen_as === null ? "text-soft" : ""}`}>
              <span className="pt-1 text-small tabular-nums text-soft" aria-hidden="true">{line.no}</span>
              {line.seen_as === null && hideNames
                ? <span aria-label={t.hiddenLine} className="my-2 h-3 w-40 max-w-full rounded-full bg-line" />
                : <span lang="en" className="break-words">{line.text}</span>}
            </li>
          );
        })}
      </ol>
    </>
  );
}
