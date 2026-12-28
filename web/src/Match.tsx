import { type ReactNode, useCallback, useEffect, useState } from "react";
import { api, ApiError } from "./api";
import type { JobItem, JobPosting, Needs, Screened } from "./api-types";
import { Candidates } from "./Candidates";
import { rememberJob } from "./AddToJob";
import { useWords } from "./i18n";
import { JobForm, PersonalNote } from "./JobForm";
import { useName, usePeople } from "./people";
import { Failed } from "./Resumes";
import { Review } from "./Review";
import { address, reviewing, type Route } from "./route";
import { isOut, STAGES, type Status } from "./stages";
import { problemText } from "./task";
import { DeskSide, eitherOf, EmptyDesk, isWide, Opening, Sheet, Split, Writing } from "./ui";

export function Match({ route: { item, people, pool, review } }: { route: Route }) {
  return item === "new" ? <NewJob /> : item ? <OneJob key={item} id={item} side={review ? [] : people} pool={pool} review={review} person={review ? people[0] ?? null : null} /> : <AllJobs />;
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
    <Split label={t.nav.match} desk={<DeskSide label={t.match.todo}>{Array.isArray(jobs) && <Todo jobs={jobs} />}</DeskSide>}>
      <Opening title={t.match.title} text={t.match.text}>
        <a href={address("match", "new")} className="press-main mt-8">{t.match.newJob}</a>
        <div className="mt-6 min-h-80">
          {jobs === null && <Writing />}
          {jobs === "failed" && <Failed onRetry={load} />}
          {Array.isArray(jobs) && (
            <>
              <JobList jobs={[...jobs.filter((x) => x.state === "open"), ...jobs.filter((x) => x.state === "draft")]} />
              {jobs.some((x) => x.state === "closed") && (
                <details className="mt-4">
                  <summary className="press-text w-fit cursor-pointer py-2">{t.match.closedJobs(jobs.filter((x) => x.state === "closed").length)}</summary>
                  <JobList jobs={jobs.filter((x) => x.state === "closed")} />
                </details>
              )}
            </>
          )}
        </div>
      </Opening>
    </Split>
  );
}

const count = (job: JobItem, x: Status) => job.counts[x] ?? 0;
const full = (job: JobItem) => job.openings !== null && count(job, "hired") >= job.openings;

/** The jobs, each with how many people stand where. */
function JobList({ jobs }: { jobs: JobItem[] }) {
  const { t } = useWords();
  const w = t.match;
  return (
    <ul className="divide-y divide-line">
      {jobs.map((x) => {
        const at = STAGES.filter((s) => !isOut(s) && count(x, s)).map((s) => `${w.statuses[s]} ${count(x, s)}`);
        return (
          <li key={x.id}>
            <a href={address("match", x.id)} className="group block py-3">
              <span className="flex flex-wrap items-baseline justify-between gap-x-4">
                <span className="text-lead font-medium transition-colors duration-200 group-hover:text-pen">{x.title}</span>
                <span className="text-small text-soft">{x.state === "draft" && <span className="font-medium text-ink">{w.states.draft} · </span>}{x.id}</span>
              </span>
              <span className="block text-small text-soft">{[x.openings && w.wanted(x.openings), at.length ? at.join(" · ") : w.nobodyApplied].filter(Boolean).join(" · ")}</span>
            </a>
          </li>
        );
      })}
    </ul>
  );
}

/** What nobody has answered or decided yet. An empty desk said nothing about where to go on. */
function Todo({ jobs }: { jobs: JobItem[] }) {
  const { t } = useWords();
  const w = t.match;
  const name = useName();
  const { waiting, reloadWaiting } = usePeople();
  useEffect(reloadWaiting, [reloadWaiting]);
  const open = jobs.filter((x) => x.state === "open");
  const toDecide = open.filter((x) => count(x, "new") > 0);
  const toClose = open.filter(full);
  // With no candidates anywhere this would only repeat the list on the left.
  const nobody = open.some((x) => Object.keys(x.counts).length) ? open.filter((x) => !Object.keys(x.counts).length) : [];
  if (!waiting.length && !toDecide.length && !toClose.length && !nobody.length) return <EmptyDesk>{w.nothingToDo}</EmptyDesk>;
  const part = (title: string, rows: { key: string; href: string; text: string; side?: string }[]) => rows.length > 0 && (
    <section className="mt-6 rounded-sheet bg-paper px-6 py-5 shadow-sheet">
      <h3 className="font-semibold">{title}</h3>
      <ul className="mt-1 divide-y divide-line">
        {rows.map((x) => (
          <li key={x.key}><a href={x.href} className="flex flex-wrap items-baseline justify-between gap-x-4 py-2 transition-colors duration-200 hover:text-pen">
            <span>{x.text}</span>{x.side && <span className="text-small text-soft">{x.side}</span>}
          </a></li>
        ))}
      </ul>
    </section>
  );
  return (
    <>
      <h2 className="text-title font-semibold">{w.todo}</h2>
      {part(w.toApprove, waiting.flatMap((x) => x.actions.map((a) => ({
        key: `${x.thread}-${a.id}`, href: address("approvals", x.thread),
        text: a.kind === "send_email" ? t.emailTo(name(String(a.args.to)) ?? String(a.args.to)) : t.shortlistFor(String(a.args.job)) }))))}
      {part(w.toDecide, toDecide.map((x) => ({ key: x.id, href: reviewing(x.id, "new"), text: x.title, side: `${x.id} · ${w.undecided(count(x, "new"))}` })))}
      {part(w.toClose, toClose.map((x) => ({ key: x.id, href: address("match", x.id), text: x.title, side: `${x.id} · ${w.hiredOf(count(x, "hired"), x.openings!)}` })))}
      {part(w.nobodyYet, nobody.map((x) => ({ key: x.id, href: address("match", x.id), text: x.title, side: x.id })))}
    </>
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
    [w.required, needs.required.length ? needs.required.map((x) => eitherOf(x, t)).join(", ") : null],
    [w.preferred, needs.preferred.length ? needs.preferred.map((x) => eitherOf(x, t)).join(", ") : null],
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

/** Whether the job is open, and how far the hiring is. One press moves it on. */
function State({ job, hired, onChange }: { job: JobPosting; hired: number; onChange: (job: JobPosting) => void }) {
  const { t } = useWords();
  const w = t.match;
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const turn = async (state: JobItem["state"]) => {
    setBusy(true);
    setProblem(null);
    try {
      const { title, text, needs, openings } = await api.job(job.id);          // as it is now, not as this page read it
      onChange(await api.changeJob(job.id, { title, text, needs, openings, state }));
    } catch (e) {
      setProblem(problemText(e, t, t.saveFailed));
    }
    setBusy(false);
  };
  const done = job.openings !== null && hired >= job.openings;
  return (
    <>
      <p className="mt-2 flex flex-wrap items-center gap-x-4 text-small">
        <span><span className="font-medium">{w.states[job.state]}</span>
          {(job.openings !== null || hired > 0) && <span className={done ? "text-done" : "text-soft"}> · {job.openings !== null ? w.hiredOf(hired, job.openings) : w.hired(hired)}</span>}</span>
        <button type="button" className="press-text py-1.5" disabled={busy} onClick={() => turn(job.state === "open" ? "closed" : "open")}>{w.turn[job.state]}</button>
      </p>
      {problem && <p role="alert" className="text-no">{problem}</p>}
    </>
  );
}

function OneJob({ id, side, pool, review, person }: { id: string; side: string[]; pool: boolean; review: Route["review"]; person: string | null }) {
  const { t } = useWords();
  const [job, setJob] = useState<JobPosting | "missing" | "failed" | null>(null);
  const [people, setPeople] = useState<Screened[] | "failed" | null>(null);
  const [editing, setEditing] = useState(false);

  const loadJob = useCallback(() => void api.job(id).then(setJob, (e) => setJob(e instanceof ApiError && [404, 422].includes(e.status) ? "missing" : "failed")), [id]);
  // A list that is already shown stays while it is loaded again: somebody may be writing a note in it.
  const loadPeople = useCallback(() => void api.candidates(id).then(setPeople, () => setPeople((old) => (Array.isArray(old) ? old : "failed"))), [id]);
  useEffect(loadJob, [loadJob]);
  useEffect(loadPeople, [loadPeople]);

  const posting = job && typeof job === "object" ? job : null;
  useEffect(() => {
    if (posting && posting.state !== "closed") rememberJob(posting.id);
  }, [posting?.id, posting?.state]);
  const about = posting && (
    <>
      <section className="mt-4">
        <h2 className="text-lead font-semibold">{t.match.needs}</h2>
        <NeedsList needs={posting.needs} />
      </section>
      <button type="button" className="press-text mt-2 self-start py-2" onClick={() => setEditing(true)}>{t.match.editJob}</button>
      <details className="mt-4 border-t border-line pt-4">
        <summary className="press-text w-fit cursor-pointer py-1">{t.match.posting}</summary>
        <div className="mt-3"><Posting text={posting.text} /></div>
      </details>
    </>
  );
  if (review && posting && Array.isArray(people)) {
    return <Review key={review === "one" ? person : review} job={posting} people={people} setPeople={setPeople} stage={review === "one" ? null : review} id={person} />;
  }
  return (
    <Split short label={t.nav.match} desk={
      <DeskSide label={t.match.candidates}>
        {job === "missing" || job === "failed" ? null
          : people === null ? <Sheet><Writing widths={[60, 90, 75]} /></Sheet>
          : people === "failed" ? <Failed onRetry={loadPeople} />
          : <Candidates id={id} job={posting} people={people} setPeople={setPeople} onReload={loadPeople} side={side} pool={pool} />}
      </DeskSide>
    }>
      <a href={address("match")} className="press-text self-start text-small sm:py-2">{t.match.all}</a>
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
          <h1 className="mt-2 text-balance text-title font-semibold tracking-tight sm:mt-4 lg:text-hero">{posting.title}</h1>
          <PersonalNote items={posting.personal} />
          <State job={posting} hired={Array.isArray(people) ? people.filter((x) => x.status === "hired").length : posting.counts.hired ?? 0} onChange={setJob} />
          {isWide() ? about : (
            // One fold on a narrow screen: the candidates come below.
            <details className="mt-2"><summary className="press-text w-fit cursor-pointer py-2">{t.match.postingAndNeeds}</summary>{about}</details>
          )}
        </>
      )}
    </Split>
  );
}
