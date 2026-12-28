import { Fragment, useEffect, useState } from "react";
import { api } from "./api";
import type { Check, DecisionRequest, JobPosting, Screened } from "./api-types";
import { useWords, type Words } from "./i18n";
import { HideNames, usePeople, Who } from "./people";
import { useOpenResume } from "./ResumeDrawer";
import { Upload } from "./Resumes";
import { address, comparing, poolOf, reviewing } from "./route";
import { isOut, NEXT, REASONS, STAGES, type Status, tone } from "./stages";
import { problemText } from "./task";
import { eitherOf, More, Sheet } from "./ui";

// Everyone against a job's requirements: a short list, and two or three of them side by side.

type Filter = "active" | "all" | Status;
const MOST = 3;                                                // side by side; more do not fit
const MAX = "max";                                             // the filter "not above the highest number of years"

const passes = (x: Screened, f: Filter) => x.status !== null && (f === "all" || (f === "active" ? !isOut(x.status) : x.status === f));
export const has = (c: Check) => c.state === "met" || c.state === "listed";
export const keyOf = (c: Check) => `${c.kind}:${c.name}`;
const degreeName = (value: string, t: Words) => (value ? t.resumes.degrees[value as keyof typeof t.resumes.degrees] : t.match.degree);

/** What a check found, in words that stand on their own: a sign alone had to be looked up. */
export function told(c: Check, t: Words): string {
  const s = t.match.state;
  if (c.kind === "years") return c.state === "unknown" ? s.yearsUnread : c.state === "missing" ? s.fewYears(c.value) : t.match.worked(c.value);
  if (c.kind === "degree") return c.state === "unknown" ? s.degreeUnread : c.state === "missing" ? s.lowDegree(degreeName(c.value, t)) : degreeName(c.value, t);
  const name = eitherOf(c.name, t);
  if (c.state === "missing") return s.notFound(name);
  if (c.state === "learning") return s.learning(name);
  if (c.state === "listed") return s.listed(c.value || name);
  return c.value ? s.found(name, c.value) : name;
}

function CheckButton({ check, onShow }: { check: Check; onShow: (lines: number[]) => void }) {
  const { t } = useWords();
  const look = has(check) ? (check.state === "met" ? "border-line text-ink" : "border-dashed border-soft text-ink") : "border-transparent bg-desk text-soft";
  return (
    <button type="button" disabled={!check.lines.length} onClick={() => onShow(check.lines)}
      className={`min-h-8 rounded-full border px-3 py-0.5 text-left text-small transition-colors duration-200 enabled:hover:border-pen enabled:hover:text-pen ${look}`}>
      {has(check) && <span aria-hidden="true" className="mr-1 font-semibold">✓</span>}{told(check, t)}
    </button>
  );
}

const small = "min-h-10 rounded-full border px-3 text-small font-medium transition-colors duration-200 sm:min-h-8";

/** Where somebody stands: the usual next step is one press away, the others are behind the status itself. */
export function Stage({ person, onDecide }: { person: Screened; onDecide: (d: DecisionRequest) => void }) {
  const w = useWords().t.match;
  const [open, setOpen] = useState(false);
  const { status, applied, reason } = person;
  const move = (to: Status) => {
    onDecide({ applied, status: to });
    setOpen(isOut(to));                                        // out: the reasons are asked at once
  };
  if (!status) return <button type="button" className={`${small} border-pen text-pen hover:bg-pen-wash`} onClick={() => move("new")}>{w.addToJob}</button>;
  const next = NEXT[status];
  return (
    <>
      <div className="flex flex-wrap gap-1.5" role="group" aria-label={`${w.stage} ${person.resume}`}>
        <button type="button" aria-expanded={open} onClick={() => setOpen((x) => !x)} className={`${small} border-transparent bg-desk hover:bg-line ${tone(status)}`}>
          {w.statuses[status]}<span aria-hidden="true" className="ml-1.5">{open ? "▴" : "▾"}</span>
        </button>
        {next && <button type="button" className={`${small} border-pen text-pen hover:bg-pen-wash`} onClick={() => move(next)}>{w.moves[next]}</button>}
        {next && <button type="button" className={`${small} border-line hover:bg-desk`} onClick={() => move("rejected")}>{w.moves.rejected}</button>}
      </div>
      {open && (
        <div className="basis-full space-y-2 rounded-sheet bg-desk p-3">
          <div className="flex flex-wrap gap-1.5" role="group" aria-label={w.stage}>
            {STAGES.map((x) => (
              <button key={x} type="button" aria-pressed={x === status} onClick={() => x !== status && move(x)}
                className={`${small} ${x === status ? "border-ink bg-ink text-paper" : "border-line bg-paper hover:border-soft"}`}>{w.statuses[x]}</button>
            ))}
          </div>
          {(status === "rejected" || status === "withdrawn") && (
            <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label={w.reason}>
              <span className="basis-full text-small text-soft">{w.reason}</span>
              {REASONS[status].map((x) => (
                <button key={x} type="button" aria-pressed={x === reason} onClick={() => { onDecide({ applied, status, reason: x === reason ? "" : x }); setOpen(x === reason); }}
                  className={`${small} ${x === reason ? "border-ink bg-ink text-paper" : "border-line bg-paper hover:border-soft"}`}>{w.reasons[x]}</button>
              ))}
            </div>
          )}
          <button type="button" className="press-text py-1 text-small" onClick={() => { setOpen(false); onDecide({ applied: false, status: null }); }}>{w.takeOff}</button>
        </div>
      )}
    </>
  );
}

function Note({ person, onDecide }: { person: Screened; onDecide: (d: DecisionRequest) => Promise<boolean> }) {
  const { t } = useWords();
  const w = t.match;
  const [text, setText] = useState(person.note);
  const [saved, setSaved] = useState(false);
  const save = async () => setSaved(await onDecide({ applied: person.applied, status: person.status, note: text.trim() }));
  return (
    <div className="mt-4">
      <label><span className="text-small text-soft">{w.note}</span>
        <textarea value={text} maxLength={1000} rows={2} aria-label={w.noteFor(person.resume)} placeholder={w.notePlaceholder}
          onChange={(e) => { setText(e.target.value); setSaved(false); }} className="field field-sizing-content block max-h-60 w-full resize-none" /></label>
      <p role="status" className="text-small text-done">{saved ? w.noteSaved : ""}</p>
      {text.trim() !== person.note && <button type="button" className="press-text py-1.5 text-small" onClick={save}>{t.save}</button>}
    </div>
  );
}

export type People = (change: (old: Screened[] | "failed" | null) => Screened[] | "failed" | null) => void;

/** Stores a decision. It shows at once and is taken back if it could not be stored. */
export function useDecide(job: string, setPeople: People) {
  const { t } = useWords();
  const { reload } = usePeople();
  const [problem, setProblem] = useState<string | null>(null);
  const decide = async (person: Screened, d: DecisionRequest) => {
    const put = (x: Partial<Screened>) => setPeople((old) => (Array.isArray(old) ? old.map((p) => (p.resume === person.resume ? { ...p, ...x } : p)) : old));
    setProblem(null);
    put({ applied: d.applied, status: d.status, reason: d.reason ?? (d.status === person.status ? person.reason : ""), note: d.note ?? person.note });
    try {
      await api.decide(job, person.resume, d);
      reload();
      return true;
    } catch (e) {
      put({ applied: person.applied, status: person.status, reason: person.reason, note: person.note });
      setProblem(problemText(e, t, t.saveFailed));
      return false;
    }
  };
  return { decide, problem };
}

type Shared = { job: string; onDecide: (person: Screened, d: DecisionRequest) => Promise<boolean>; onInvite: (resume: string) => void; inviting: boolean; maxYears: number | null };

export function About({ person, maxYears }: { person: Screened; maxYears: number | null }) {
  const { t } = useWords();
  return (
    <p className="text-small text-soft">
      {person.title ? <span lang="en">{person.title}</span> : t.people.noTitle}
      {person.years !== null && ` · ${t.people.years(person.years)}`}
      {person.years !== null && maxYears !== null && person.years > maxYears && ` (${t.match.overMax})`}
      {person.status && ` · ${person.applied ? t.match.applied : t.match.addedByHr}`}
      {isOut(person.status) && person.reason && <span className="font-medium text-ink"> · {t.match.reasons[person.reason]}</span>}
    </p>
  );
}

/** One person in a few lines: what is not complete is named, the rest is one press away. */
function Row({ job, person, picked, full, onPick, onDecide, onInvite, inviting, maxYears }: Shared & { person: Screened; picked: boolean; full: boolean; onPick: () => void }) {
  const { t } = useWords();
  const w = t.match;
  const open = useOpenResume();
  const [all, setAll] = useState(false);
  const must = person.checks.filter((x) => x.required);
  const nice = person.checks.filter((x) => !x.required);
  const short = must.filter((x) => x.state !== "met");
  // The same finding is said once for all it holds for: "ไม่พบ SQL, Statistics".
  const names = (state: Check["state"]) => short.filter((x) => x.kind === "skill" && x.state === state).map((x) => x.value || eitherOf(x.name, t)).join(", ");
  const gaps = [
    names("missing") && w.state.notFound(names("missing")), ...short.filter((x) => x.kind !== "skill").map((x) => told(x, t)),
    names("learning") && w.state.learning(names("learning")), names("listed") && w.state.listed(names("listed")),
    person.years !== null && maxYears !== null && person.years > maxYears && w.state.manyYears,
  ].filter(Boolean);
  const extra = nice.filter(has).map((x) => x.value || eitherOf(x.name, t));
  const show = (lines: number[]) => open({ resume: person.resume, lines });
  const invite = <button type="button" className="press-text py-1.5 text-small" disabled={inviting} onClick={() => onInvite(person.resume)}>{w.invite}</button>;
  const list = (title: string, checks: Check[]) => checks.length > 0 && (
    <div className="mt-3">
      <h4 className="text-small text-soft">{title}</h4>
      <ul className="mt-1 flex flex-wrap gap-1.5">{checks.map((x) => <li key={keyOf(x)}><CheckButton check={x} onShow={show} /></li>)}</ul>
    </div>
  );
  return (
    <li id={`row-${person.resume}`} className="grid grid-cols-[1.75rem_minmax(0,1fr)] py-3">
      <input type="checkbox" className="mt-1.5 size-4 accent-pen" aria-label={w.pick(person.resume)} checked={picked} disabled={full && !picked} onChange={onPick} />
      <div>
        <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-1.5">
          <div className="min-w-0 flex-1 basis-60">
            <h3><button type="button" className="press-text text-left" onClick={() => open({ resume: person.resume })}><Who id={person.resume} /></button></h3>
            <About person={person} maxYears={null} />
          </div>
          <Stage person={person} onDecide={(d) => onDecide(person, d)} />
        </div>
        <p className="mt-0.5 text-small">
          {must.length > 0 && <span className={`font-semibold tabular-nums ${short.length ? "" : "text-done"}`}>{w.meets(must.filter(has).length, must.length)}</span>}
          {gaps.map((x, i) => <Fragment key={i}>{(i > 0 || must.length > 0) && " · "}{x}</Fragment>)}
          {extra.length > 0 && <span className="text-soft">{(must.length > 0 || gaps.length > 0) && " · "}{w.alsoHas(extra.join(", "))}</span>}{" "}
          <button type="button" className="press-text whitespace-nowrap py-1 text-small" aria-expanded={all} onClick={() => setAll((x) => !x)}>{all ? w.less : w.more}</button>
        </p>
        {person.note && !all && <p className="mt-1 line-clamp-2 whitespace-pre-line break-words text-small"><span className="text-soft">{w.note}:</span> {person.note}</p>}
        {(person.status === "shortlist" || person.status === "interview") && !all && invite}
        {all && (
          <div className="pb-2">
            {list(w.required, must)}
            {list(w.preferred, nice)}
            <Note person={person} onDecide={(d) => onDecide(person, d)} />
            <p className="mt-1">{invite} <span className="text-small text-soft">{w.inviteNote}</span></p>
            <a className="press-text block w-fit py-1.5 text-small" href={reviewing(job, null, person.resume)}>{w.review.beside}</a>
            <a className="press-text inline-block py-1.5 text-small" href={address("resumes", person.resume)}>{w.allAbout}</a>
          </div>
        )}
      </div>
    </li>
  );
}

/** Text for a spreadsheet. A cell that starts like a formula is kept from running as one. */
function csv(rows: (string | number | null)[][]): string {
  const cell = (x: string | number | null) => {
    const text = String(x ?? "");
    return `"${(typeof x === "string" && /^\s*[=+\-@]/.test(text) ? `'${text}` : text).replaceAll('"', '""')}"`;
  };
  return `\ufeff${rows.map((r) => r.map(cell).join(",")).join("\r\n")}\r\n`;
}

function download(name: string, text: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "text/csv;charset=utf-8" }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

const chip = (on: boolean) => `min-h-10 shrink-0 whitespace-nowrap rounded-full border px-3.5 text-small transition-colors duration-200 sm:min-h-9 ${on ? "border-ink bg-ink text-paper" : "border-line bg-paper hover:border-soft"}`;

type Props = { id: string; job: JobPosting | null; people: Screened[]; setPeople: People; onReload: () => void; side: string[]; pool: boolean };

/** Two lists of the same people: the candidates of this job, and everyone else in the pool. */
export function Candidates({ id, job, people, setPeople, onReload, side, pool }: Props) {
  const { t } = useWords();
  const w = t.match;
  const { hideNames } = usePeople();
  const [filter, setFilter] = useState<Filter>("active");
  // Whoever was just moved stays in sight until another filter is chosen: a reason or a note comes next.
  const [touched, setTouched] = useState<string[]>([]);
  const [moved, setMoved] = useState<{ person: Screened; text: string } | null>(null);
  // Open while the job has nobody. It must not close by itself when the first file makes a candidate: how it went is shown in it.
  const [adding, setAdding] = useState(false);
  const nobody = !people.some((x) => x.status !== null);
  useEffect(() => {
    setMoved(null);
    setAdding(nobody);
  }, [pool]);
  const [needs, setNeeds] = useState<string[]>([]);
  const [words, setWords] = useState("");
  const [picked, setPicked] = useState<string[]>(side);
  const [problem, setProblem] = useState<string | null>(null);
  const [inviting, setInviting] = useState(false);
  const maxYears = job?.needs.max_years ?? null;

  // Back from the comparison: the list goes on where the first of them is.
  const together = side.length > 0;
  useEffect(() => {
    if (together) setPicked(side);
    else if (picked.length) document.getElementById(`row-${picked[0]}`)?.scrollIntoView({ block: "center" });
  }, [together]);

  const { decide: store, problem: refused } = useDecide(id, setPeople);
  const decide = async (person: Screened, d: DecisionRequest) => {
    setTouched((old) => [...old, person.resume]);
    const ok = await store(person, d);
    if (ok && !person.status !== !d.status) setMoved({ person, text: (d.status ? w.wasAdded : w.wasTakenOff)(person.resume) });
    return ok;
  };
  const invite = async (resume: string) => {
    setInviting(true);
    setProblem(null);
    try {
      const thread = (await api.newThread()).id;
      await api.send(thread, `Draft an interview invitation for ${resume} for ${id} and ask me to approve sending it.`);
      location.hash = address("assistant", thread);
    } catch (e) {
      setProblem(problemText(e, t, t.taskFailed));
      setInviting(false);
    }
  };
  const undo = async () => {
    const { person } = moved!;
    const now = people.find((x) => x.resume === person.resume);
    if (now && await decide(now, { applied: person.applied, status: person.status, ...(person.reason && { reason: person.reason }) })) setMoved(null);
  };
  const shared = { job: id, onDecide: decide, onInvite: invite, inviting, maxYears };
  const failed = (problem ?? refused) && <p role="alert" className="mt-4 text-no">{problem ?? refused}</p>;
  if (together) return <>{failed}<Compare people={side.flatMap((x) => people.find((p) => p.resume === x) ?? [])} {...shared} /></>;

  const wanted = words.trim().toLowerCase();
  const meets = (x: Screened) => needs.every((n) => (n === MAX ? x.years !== null && maxYears !== null && x.years <= maxYears : x.checks.some((c) => keyOf(c) === n && has(c))));
  const candidates = people.filter((x) => x.status !== null);
  const rest = people.filter((x) => x.status === null);
  const mine = pool ? rest : candidates;
  // One after the other: the new ones, or those of the status that is chosen.
  const inTurn: Status = filter !== "active" && filter !== "all" && filter in NEXT ? filter : "new";
  const turns = pool ? 0 : candidates.filter((x) => x.status === inTurn).length;
  const filters: Filter[] = ["active", ...STAGES.filter((s) => s === filter || candidates.some((x) => x.status === s)), ...(candidates.some((x) => isOut(x.status)) ? ["all" as const] : [])];
  const shown = mine.filter((x) => (pool || passes(x, filter) || touched.includes(x.resume)) && meets(x) && `${x.resume} ${hideNames ? "" : (x.name ?? "")} ${x.title ?? ""}`.toLowerCase().includes(wanted));
  const toggle = (list: string[], x: string) => (list.includes(x) ? list.filter((y) => y !== x) : [...list, x]);
  const needName = (c: Check) => (c.kind === "skill" ? eitherOf(c.name, t) : c.kind === "years" ? w.yearRange(job?.needs.min_years ?? null, null) ?? w.years : w.degreeUp(degreeName(job?.needs.min_degree ?? "", t)));
  const save = () => download(`${id}-${filter}.csv`, csv([w.columns, ...shown.map((x) => {
    const must = x.checks.filter((c) => c.required);
    return [x.resume, hideNames ? "" : x.name, x.title, x.years, x.status && w.statuses[x.status], x.reason && w.reasons[x.reason],
      `${must.filter(has).length}/${must.length}`.replace("/", " / "), must.filter((c) => !has(c)).map((c) => told(c, t)).join("; "), x.note];
  })]));

  return (
    <>
      <nav aria-label={w.candidates} className="flex gap-x-6 border-b border-line">
        {[{ here: !pool, href: address("match", id), text: w.applicants, n: candidates.length }, { here: pool, href: poolOf(id), text: w.fromPool, n: rest.length }].map((x) => (
          <a key={x.href} href={x.href} aria-current={x.here ? "page" : undefined}
            className={`-mb-px border-b-2 pb-2 transition-colors duration-200 sm:text-lead ${x.here ? "border-pen font-semibold" : "border-transparent text-soft hover:text-ink"}`}>
            {x.text} <span className="text-small tabular-nums">{x.n}</span>
          </a>
        ))}
      </nav>
      {pool ? <p className="mt-3 text-small text-soft">{w.poolNote}</p> : (
        <details className="mt-3" open={adding} onToggle={(e) => setAdding(e.currentTarget.open)}>
          <summary className="press-text w-fit cursor-pointer py-1.5 text-small">{w.addApplicants}</summary>
          <div className="pb-4 pt-2"><Upload into={{ id, onChange: onReload, onStored: (x) => { const old = people.find((p) => p.resume === x); if (old) decide(old, { applied: true, status: old.status ?? "new" }); } }} /></div>
        </details>
      )}
      {moved && <p role="status" className="mt-3 rounded-sheet bg-pen-wash px-4 py-2 text-small">{moved.text} <button type="button" className="press-text ml-2 py-1" onClick={undo}>{w.undo}</button></p>}
      {!mine.length ? (
        <div className="py-8">
          <p className="text-lead">{!pool ? w.noApplicants : people.length ? w.poolEmpty : t.resumes.empty}</p>
          {!pool && rest.length > 0 && <a href={poolOf(id)} className="press-main mt-5">{w.lookInPool(rest.length)}</a>}
        </div>
      ) : <>
      <div className="mt-3 flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
        <h2 role="status" className="font-semibold">{w.everyone(shown.length, mine.length)}</h2>
        <input type="search" value={words} onChange={(e) => setWords(e.target.value)} aria-label={t.people.find} placeholder={t.people.find} className="field w-full sm:w-72" />
      </div>
      {turns > 0 && <a href={reviewing(id, inTurn)} className={`${inTurn === "new" ? "press-main" : "press border border-line bg-paper hover:border-soft"} mt-3 self-start`}>{w.review.start[inTurn]!(turns)}</a>}
      {/* One line that scrolls sideways on a phone, so that the people come sooner. */}
      {!pool && filters.length > 2 && (
        <div className="-mx-5 mt-3 flex gap-1.5 overflow-x-auto px-5 pb-1 sm:mx-0 sm:flex-wrap sm:px-0" role="group" aria-label={w.filter}>
          {filters.map((f) => (
            <button key={f} type="button" aria-pressed={f === filter} onClick={() => { setFilter(f); setTouched([]); }} className={chip(f === filter)}>
              {f === "active" ? w.active : f === "all" ? w.everybody : w.statuses[f]} <span className="tabular-nums">{candidates.filter((x) => passes(x, f)).length}</span>
            </button>
          ))}
        </div>
      )}
      <div className="mt-1 flex flex-wrap items-start gap-x-6 text-small">
        {people[0] && people[0].checks.length > 0 && (
          <details className="open:basis-full">
            <summary className="press-text w-fit cursor-pointer py-2">{w.byNeed}{needs.length > 0 && ` (${needs.length})`}</summary>
            <div className="flex flex-wrap gap-1.5 pb-1" role="group" aria-label={w.byNeed}>
              {people[0].checks.map((c) => <button key={keyOf(c)} type="button" aria-pressed={needs.includes(keyOf(c))} onClick={() => setNeeds(toggle(needs, keyOf(c)))} className={chip(needs.includes(keyOf(c)))}>{needName(c)}</button>)}
              {maxYears !== null && <button type="button" aria-pressed={needs.includes(MAX)} onClick={() => setNeeds(toggle(needs, MAX))} className={chip(needs.includes(MAX))}>{w.upTo(maxYears)}</button>}
            </div>
            <p className="text-soft">{w.byNeedNote} {needs.length > 0 && <button type="button" className="press-text" onClick={() => setNeeds([])}>{w.clear}</button>}</p>
          </details>
        )}
        <details className="open:basis-full"><summary className="press-text w-fit cursor-pointer py-2">{w.howTitle}</summary><p className="pb-2">{w.how}</p></details>
        <HideNames />
        {!picked.length && shown.length > 1 && <span className="hidden py-2 text-soft sm:inline">{w.pickHint(MOST)}</span>}
        {!pool && shown.length > 0 && <button type="button" className="press-text py-2" onClick={save}>{w.export}</button>}
      </div>
      {failed}
      {!shown.length ? <p className="py-10 text-soft">{wanted || needs.length ? t.resumes.none : w.nobodyHere}</p> : (
        <More items={shown} of={`${pool} ${filter} ${wanted} ${needs.join()}`}>
          {(part) => (
            <div className="mt-2 rounded-sheet bg-paper px-4 py-1 shadow-sheet sm:px-6">
              <ol className="divide-y divide-line">
                {part.map((x) => <Row key={x.resume} person={x} picked={picked.includes(x.resume)} full={picked.length >= MOST} onPick={() => setPicked(toggle(picked, x.resume))} {...shared} />)}
              </ol>
            </div>
          )}
        </More>
      )}
      </>}
      {picked.length > 0 && (
        <div role="status" className="sticky bottom-0 -mx-5 mt-4 flex flex-wrap items-center justify-end gap-x-5 gap-y-1 border-t border-line bg-desk px-5 py-3 sm:mx-0 sm:px-0 lg:-bottom-10">
          <span className="text-small">{w.picked(picked.length)}</span>
          <button type="button" className="press-text py-2 text-small" onClick={() => setPicked([])}>{w.clear}</button>
          {picked.length > 1 && <a className="press-main" href={comparing(id, picked)}>{w.compare}</a>}
        </div>
      )}
    </>
  );
}

/** Two or three people, one requirement after the other. HR reads across; nothing is added up. */
function Compare({ job, people, onDecide, onInvite, inviting, maxYears }: Shared & { people: Screened[] }) {
  const { t } = useWords();
  const w = t.match;
  const open = useOpenResume();
  const back = <a href={people.length && !people.some((x) => x.status) ? poolOf(job) : address("match", job)} className="press-text self-start py-2 text-small">{w.backToList}</a>;
  if (people.length < 2) return <>{back}<p className="py-10 text-soft">{w.gone}</p></>;
  const width = { width: `${100 / people.length}%` };
  const cell = (c: Check) =>
    c.kind !== "skill" ? told(c, t) : c.state === "met" || c.state === "listed" ? [c.value, w.cell[c.state]].filter(Boolean).join(" · ") : w.cell[c.state];
  const label = (c: Check) => (c.kind === "skill" ? <span lang="en">{eitherOf(c.name, t)}</span> : c.kind === "years" ? w.years : w.degree);
  const rows = (required: boolean) => people[0].checks.filter((c) => c.required === required).map((c) => (
    <tbody key={keyOf(c)} className="border-t border-line">
      <tr><th scope="rowgroup" colSpan={people.length} className="pt-2 text-left text-small font-medium text-soft">{label(c)}</th></tr>
      <tr>
        {people.map((p) => {
          const its = p.checks.find((x) => keyOf(x) === keyOf(c));
          if (!its) return <td key={p.resume} />;
          return (
            <td key={p.resume} className="pb-1.5 pr-3 align-top">
              <button type="button" disabled={!its.lines.length} onClick={() => open({ resume: p.resume, lines: its.lines })}
                className={`-mx-2 rounded-lg px-2 py-1 text-left text-small transition-colors duration-200 enabled:hover:bg-pen-wash enabled:hover:text-pen ${its.state === "met" ? "font-medium" : has(its) ? "" : "text-soft"}`}>
                <span aria-hidden="true" className="mr-1">{has(its) ? "✓" : its.state === "missing" ? "✕" : "?"}</span>{cell(its)}
              </button>
            </td>
          );
        })}
      </tr>
    </tbody>
  ));
  const heading = (text: string) => <tbody><tr><th scope="rowgroup" colSpan={people.length} className="pb-2 pt-7 text-left font-semibold">{text}</th></tr></tbody>;
  const some = (required: boolean) => people[0].checks.some((c) => c.required === required);
  return (
    <>
      {back}
      <h2 className="mt-2 text-lead font-semibold sm:text-title">{w.compareTitle(people.length)}</h2>
      <p className="mb-4 text-small text-soft">{w.compareNote}</p>
      <Sheet>
        <table className="w-full table-fixed border-collapse break-words">
          <thead>
            <tr>
              {people.map((p) => (
                <th key={p.resume} scope="col" style={width} className="pr-3 text-left align-top font-normal">
                  <button type="button" className="press-text text-left" onClick={() => open({ resume: p.resume })}><Who id={p.resume} /></button>
                  <About person={p} maxYears={maxYears} />
                </th>
              ))}
            </tr>
          </thead>
          {some(true) && heading(w.required)}
          {rows(true)}
          {some(false) && heading(w.preferred)}
          {rows(false)}
          <tbody className="border-t border-line">
            <tr>
              {people.map((p) => (
                <td key={p.resume} className="pr-3 pt-5 align-top">
                  <div className="flex flex-wrap gap-1.5"><Stage person={p} onDecide={(d) => onDecide(p, d)} /></div>
                  <Note person={p} onDecide={(d) => onDecide(p, d)} />
                  <button type="button" className="press-text py-1.5 text-left text-small" disabled={inviting} onClick={() => onInvite(p.resume)}>{w.invite}</button>
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </Sheet>
    </>
  );
}
