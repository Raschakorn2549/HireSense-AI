import { type ReactNode, useCallback, useEffect, useState } from "react";
import { api, ApiError } from "./api";
import type { Check, DecisionRequest, JobItem, JobPosting, Needs, Screened } from "./api-types";
import { useWords } from "./i18n";
import { JobForm } from "./JobForm";
import { HideNames, usePeople, Who } from "./people";
import { useOpenResume } from "./ResumeDrawer";
import { Failed } from "./Resumes";
import { address, type Route } from "./route";
import { problemText } from "./task";
import { DeskSide, EmptyDesk, isWide, More, Opening, Sheet, Split, Writing } from "./ui";

export function Match({ route: { item } }: { route: Route }) {
  return item === "new" ? <NewJob /> : item ? <OneJob key={item} id={item} /> : <AllJobs />;
}

function AllJobs() {
  const { t } = useWords();
  const [jobs, setJobs] = useState<JobItem[] | "failed" | null>(null);
  const load = () => {
    setJobs(null);
    api.jobs().then(setJobs, () => setJobs("failed"));
  };
  useEffect(load, []);
  return (
    <Split label={t.nav.match} desk={<DeskSide label={t.nav.match}><EmptyDesk>{t.match.emptyDesk}</EmptyDesk></DeskSide>}>
      <Opening title={t.match.title} text={t.match.text}>
        <a href={address("match", "new")} className="press-main mt-8">{t.match.newJob}</a>
        <div className="mt-6 min-h-80">
          {jobs === null && <Writing />}
          {jobs === "failed" && <Failed onRetry={load} />}
          {Array.isArray(jobs) && (
            <ul className="divide-y divide-line">
              {jobs.map((x) => (
                <li key={x.id}>
                  <a href={address("match", x.id)} className="flex flex-wrap items-baseline justify-between gap-x-4 py-3 transition-colors duration-200 hover:text-pen">
                    <span className="text-lead font-medium">{x.title}</span>
                    <span className="text-small text-soft">{x.shortlisted > 0 && `${t.match.shortlisted(x.shortlisted)} · `}{x.id}</span>
                  </a>
                </li>
              ))}
            </ul>
          )}
        </div>
      </Opening>
    </Split>
  );
}

function NewJob() {
  const { t } = useWords();
  return (
    <Split short label={t.match.newJob} desk={<DeskSide label={t.nav.match}><EmptyDesk>{t.match.newJobDesk}</EmptyDesk></DeskSide>}>
      <a href={address("match")} className="press-text self-start py-2 text-small">{t.match.all}</a>
      <h1 className="mb-6 mt-6 text-title font-semibold">{t.match.newJob}</h1>
      <JobForm onDone={(job) => (location.hash = address("match", job.id))} onCancel={() => (location.hash = address("match"))} />
    </Split>
  );
}

// ---- one job ----

const bold = (text: string): ReactNode[] =>
  text.split(/(\*\*[^*\n]+\*\*)/).map((x, i) => (x.startsWith("**") && x.length > 4 ? <strong key={i} className="font-semibold">{x.slice(2, -2)}</strong> : x));

/** The posting's own small part of Markdown: headings, lists, bold. Its first heading is the page's title.
 *  A pasted posting is not Markdown: its lines stay as they are. */
function Posting({ text }: { text: string }) {
  if (!/^# /.test(text.trim())) return <p className="whitespace-pre-wrap break-words">{text.trim()}</p>;
  const blocks = text.trim().split(/\n\s*\n/);
  return (
    <div lang="en" className="space-y-4">
      {blocks.map((block, i) => {
        if (block.startsWith("# ")) return null;
        if (block.startsWith("#")) return <h3 key={i} className="pt-4 text-lead font-semibold">{block.replace(/^#+ /, "")}</h3>;
        if (block.startsWith("- ")) {
          return (
            <ul key={i} className="list-disc space-y-1 pl-5 marker:text-soft">
              {block.slice(2).split(/\n- /).map((x, j) => <li key={j}>{bold(x.replace(/\s*\n\s*/g, " "))}</li>)}
            </ul>
          );
        }
        return <p key={i} className="whitespace-pre-line">{bold(block.startsWith("**") ? block : block.replace(/\s*\n\s*/g, " "))}</p>;
      })}
    </div>
  );
}

function NeedsList({ needs }: { needs: Needs }) {
  const { t } = useWords();
  const w = t.match;
  const rows: [string, ReactNode][] = [
    [w.required, needs.required.length ? needs.required.join(", ") : null],
    [w.preferred, needs.preferred.length ? needs.preferred.join(", ") : null],
    [w.years, w.yearRange(needs.min_years, needs.max_years)],
    [w.degree, needs.min_degree ? w.degreeUp(t.resumes.degrees[needs.min_degree]) : null],
    [w.fields, needs.fields.length ? <>{needs.fields.join(", ")} <span className="text-soft">({w.fieldsNote})</span></> : null],
  ];
  const stated = rows.filter(([, x]) => x);
  if (!stated.length) return <p className="mt-3 text-soft">{w.noNeeds}</p>;
  return (
    <dl className="mt-3 space-y-3">
      {stated.map(([name, value]) => <div key={name}><dt className="text-small text-soft">{name}</dt><dd>{value}</dd></div>)}
    </dl>
  );
}

function OneJob({ id }: { id: string }) {
  const { t } = useWords();
  const [job, setJob] = useState<JobPosting | "missing" | "failed" | null>(null);
  const [people, setPeople] = useState<Screened[] | "failed" | null>(null);
  const [editing, setEditing] = useState(false);

  const loadJob = useCallback(() => void api.job(id).then(setJob, (e) => setJob(e instanceof ApiError && [404, 422].includes(e.status) ? "missing" : "failed")), [id]);
  const loadPeople = useCallback(() => {
    setPeople(null);
    api.candidates(id).then(setPeople, () => setPeople("failed"));
  }, [id]);
  useEffect(loadJob, [loadJob]);
  useEffect(loadPeople, [loadPeople]);

  const posting = job && typeof job === "object" ? job : null;
  return (
    <Split short label={t.nav.match} desk={
      <DeskSide label={t.match.candidates}>
        {job === "missing" || job === "failed" ? null
          : people === null ? <Sheet><Writing widths={[60, 90, 75]} /></Sheet>
          : people === "failed" ? <Failed onRetry={loadPeople} />
          : people.length ? <Candidates job={id} maxYears={posting?.needs.max_years ?? null} people={people} setPeople={setPeople} />
          : <EmptyDesk>{t.resumes.empty}</EmptyDesk>}
      </DeskSide>
    }>
      <a href={address("match")} className="press-text self-start py-2 text-small">{t.match.all}</a>
      {job === null && <Writing widths={[60, 90, 75]} />}
      {job === "missing" && <p role="alert" className="mt-6 text-no">{t.match.missing(id)}</p>}
      {job === "failed" && <Failed onRetry={loadJob} />}
      {posting && editing && (
        <>
          <h1 className="mb-6 mt-6 text-title font-semibold">{t.match.editJob}</h1>
          <JobForm job={posting} onCancel={() => setEditing(false)} onDone={(x) => { setJob(x); setEditing(false); loadPeople(); }} />
        </>
      )}
      {posting && !editing && (
        <>
          <h1 className="mt-4 text-balance text-title font-semibold tracking-tight lg:text-hero">{posting.title}</h1>
          {/* Folded on a narrow screen: the candidates come below. */}
          <details className="mt-4" open={isWide()}>
            <summary className="w-fit cursor-pointer rounded-sm py-1 text-lead font-semibold">{t.match.needs}</summary>
            <NeedsList needs={posting.needs} />
          </details>
          <button type="button" className="press-text mt-2 self-start py-2" onClick={() => setEditing(true)}>{t.match.editJob}</button>
          <details className="mt-4 border-t border-line pt-4" open={isWide()}>
            <summary className="press-text w-fit cursor-pointer py-1">{t.match.posting}</summary>
            <div className="mt-3"><Posting text={posting.text} /></div>
          </details>
        </>
      )}
    </Split>
  );
}

// ---- everyone against the requirements ----

const STATUSES = ["shortlist", "hold", "rejected"] as const;
const FILTERS = ["all", "applied", ...STATUSES, "open"] as const;
type Filter = (typeof FILTERS)[number];

const passes = (x: Screened, f: Filter) =>
  f === "all" || (f === "applied" ? x.applied : f === "open" ? x.status === null : x.status === f);

function Candidates({ job, maxYears, people, setPeople }: { job: string; maxYears: number | null; people: Screened[]; setPeople: (f: (old: Screened[] | "failed" | null) => Screened[] | "failed" | null) => void }) {
  const { t } = useWords();
  const { reload, hideNames } = usePeople();
  const w = t.match;
  const [filter, setFilter] = useState<Filter>("all");
  const [words, setWords] = useState("");
  const [problem, setProblem] = useState<string | null>(null);

  const wanted = words.trim().toLowerCase();
  const shown = people.filter((x) => passes(x, filter) && `${x.resume} ${hideNames ? "" : (x.name ?? "")} ${x.title ?? ""}`.toLowerCase().includes(wanted));

  // Shown at once, taken back if it could not be stored.
  const decide = async (person: Screened, decision: DecisionRequest) => {
    const put = (d: DecisionRequest) => setPeople((old) => (Array.isArray(old) ? old.map((x) => (x.resume === person.resume ? { ...x, ...d } : x)) : old));
    setProblem(null);
    put(decision);
    try {
      await api.decide(job, person.resume, decision);
      reload();
    } catch (e) {
      put({ applied: person.applied, status: person.status });
      setProblem(problemText(e, t));
    }
  };
  return (
    <>
      <h2 className="text-title font-semibold">{w.everyone(people.length)}</h2>
      <p className="mt-1">{w.how}</p>
      <div className="mt-5 flex flex-wrap gap-2" role="group" aria-label={w.filter}>
        {FILTERS.map((f) => (
          <button key={f} type="button" aria-pressed={f === filter} onClick={() => setFilter(f)}
            className={`min-h-10 rounded-full border px-4 text-small transition-colors duration-200 ${f === filter ? "border-ink bg-ink text-paper" : "border-line bg-paper hover:border-soft"}`}>
            {w.filters[f]} <span className="tabular-nums">{people.filter((x) => passes(x, f)).length}</span>
          </button>
        ))}
      </div>
      <div className="mt-3 flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
        <input type="search" value={words} onChange={(e) => setWords(e.target.value)} aria-label={t.people.find} placeholder={t.people.find} className="field w-full sm:w-72" />
        <HideNames />
      </div>
      <p className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-small text-soft">
        {(["met", "listed", "learning", "missing", "unknown"] as const).map((x) => <span key={x}><span aria-hidden="true" className="mr-1 font-semibold">{SIGNS[x]}</span>{w.states[x]}</span>)}
      </p>
      {problem && <p role="alert" className="mt-4 text-no">{problem}</p>}
      {!shown.length ? <p className="py-10 text-soft">{filter === "all" || wanted ? t.resumes.none : w.nobodyHere}</p> : (
        <More items={shown} of={`${filter} ${wanted}`}>
          {(part) => <div className="mt-4"><Sheet><ol className="-my-6 divide-y divide-line">{part.map((x) => <Row key={x.resume} person={x} maxYears={maxYears} onDecide={(d) => decide(x, d)} />)}</ol></Sheet></div>}
        </More>
      )}
    </>
  );
}

const SIGNS: Record<Check["state"], string> = { met: "✓", listed: "○", learning: "…", missing: "✕", unknown: "?" };
const LOOKS: Record<Check["state"], string> = {
  met: "border-line text-ink", listed: "border-dashed border-soft text-ink", learning: "border-dashed border-soft text-soft",
  missing: "border-transparent bg-desk text-soft", unknown: "border-transparent bg-desk text-soft",
};

function Requirement({ check, onShow }: { check: Check; onShow: (lines: number[]) => void }) {
  const { t } = useWords();
  const w = t.match;
  const name = check.kind === "skill" ? <span lang="en">{check.name}</span>
    : check.kind === "years" ? w.worked(check.value)
    : check.value ? t.resumes.degrees[check.value as keyof typeof t.resumes.degrees] : w.degree;
  return (
    <button type="button" disabled={!check.lines.length} onClick={() => onShow(check.lines)} title={w.states[check.state]}
      className={`min-h-8 rounded-full border px-3 py-0.5 text-left text-small transition-colors duration-200 enabled:hover:border-pen enabled:hover:text-pen ${LOOKS[check.state]}`}>
      <span aria-hidden="true" className="mr-1 font-semibold">{SIGNS[check.state]}</span>{name}<span className="sr-only"> {w.states[check.state]}</span>
    </button>
  );
}

function Row({ person, maxYears, onDecide }: { person: Screened; maxYears: number | null; onDecide: (d: DecisionRequest) => void }) {
  const { t } = useWords();
  const w = t.match;
  const open = useOpenResume();
  const must = person.checks.filter((x) => x.required);
  const nice = person.checks.filter((x) => !x.required);
  const met = must.filter((x) => x.state === "met" || x.state === "listed").length;
  const list = (checks: Check[]) => (
    <ul className="mt-1 flex flex-wrap gap-1.5">
      {checks.map((x) => <li key={x.kind + x.name}><Requirement check={x} onShow={(lines) => open({ resume: person.resume, lines })} /></li>)}
    </ul>
  );
  return (
    <li className="py-6">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4">
        <h3><button type="button" className="press-text text-left text-lead" onClick={() => open({ resume: person.resume })}><Who id={person.resume} /></button></h3>
        {must.length > 0 && <p className="font-semibold tabular-nums">{w.meets(met, must.length)}</p>}
      </div>
      <p className="text-small text-soft">
        {person.title ? <span lang="en">{person.title}</span> : t.people.noTitle}
        {person.years !== null && ` · ${t.people.years(person.years)}`}
        {person.years !== null && maxYears !== null && person.years > maxYears && ` (${w.overMax})`}
        {person.applied && <span className="font-medium text-ink"> · {w.applied}</span>}
      </p>
      {must.length > 0 && <div className="mt-3"><h4 className="text-small text-soft">{w.required}</h4>{list(must)}</div>}
      {nice.length > 0 && <div className="mt-3"><h4 className="text-small text-soft">{w.preferred}</h4>{list(nice)}</div>}
      <div className="mt-4 flex flex-wrap gap-2" role="group" aria-label={w.decision}>
        {STATUSES.map((x) => {
          const on = person.status === x;
          return (
            <button key={x} type="button" aria-pressed={on} onClick={() => onDecide({ applied: person.applied, status: on ? null : x })}
              className={`min-h-10 rounded-full border px-4 text-small font-medium transition-colors duration-200 ${on ? `border-transparent text-paper ${x === "shortlist" ? "bg-done" : x === "hold" ? "bg-ink" : "bg-no"}` : "border-line hover:bg-desk"}`}>
              {w.statuses[x]}
            </button>
          );
        })}
      </div>
    </li>
  );
}
