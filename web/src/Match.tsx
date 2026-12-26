import { type ReactNode, useEffect, useState } from "react";
import { api, ApiError } from "./api";
import type { JobItem, JobPosting, RankingResult, RankRow, Task } from "./api-types";
import { useWords } from "./i18n";
import { useOpenResume } from "./ResumeDrawer";
import { Failed } from "./Resumes";
import { address, type Route } from "./route";
import { problemText, useTask } from "./task";
import { DeskSide, EmptyDesk, isWide, Opening, Sheet, showDesk, Split, Writing } from "./ui";

export function Match({ route: { item, task } }: { route: Route }) {
  return item ? <OneJob key={item} id={item} taskId={task} /> : <AllJobs />;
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
        <div className="mt-8 min-h-80">
          {jobs === null && <Writing />}
          {jobs === "failed" && <Failed onRetry={load} />}
          {Array.isArray(jobs) && (
            <ul className="divide-y divide-line">
              {jobs.map((x) => (
                <li key={x.id}>
                  <a href={address("match", x.id)} className="flex items-baseline justify-between gap-4 py-3 transition-colors duration-200 hover:text-pen">
                    <span lang="en" className="text-lead font-medium">{x.title}</span><span className="text-small text-soft">{x.id}</span>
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

// ---- one job ----

const bold = (text: string): ReactNode[] =>
  text.split(/(\*\*[^*\n]+\*\*)/).map((x, i) => (x.startsWith("**") && x.length > 4 ? <strong key={i} className="font-semibold">{x.slice(2, -2)}</strong> : x));

/** The posting's own small part of Markdown: headings, lists, bold. Its first heading is the page's title. */
function Posting({ text }: { text: string }) {
  const blocks = text.trim().split(/\n\s*\n/);
  return (
    <div lang="en" className="space-y-4">
      {blocks.map((block, i) => {
        if (block.startsWith("# ")) return null;
        if (block.startsWith("#")) return <h2 key={i} className="pt-4 text-lead font-semibold">{block.replace(/^#+ /, "")}</h2>;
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

function OneJob({ id, taskId }: { id: string; taskId: number | null }) {
  const { t } = useWords();
  const [job, setJob] = useState<JobPosting | "missing" | "failed" | null>(null);
  const [last, setLast] = useState<Task | "failed" | null | undefined>(undefined);     // null: never ranked
  const [top, setTop] = useState(10);
  const [problem, setProblem] = useState<string | null>(null);
  const { task, busy } = useTask(taskId);

  const loadJob = () => void api.job(id).then(setJob, (e) => setJob(e instanceof ApiError && [404, 422].includes(e.status) ? "missing" : "failed"));
  const loadLast = () => void api.lastRanking(id).then(setLast, () => setLast("failed"));
  useEffect(loadJob, [id]);
  useEffect(loadLast, [id]);

  const mine = task?.kind === "ranking" ? task : null;
  const result = [mine, last].map((x) => (x && x !== "failed" && x.status === "done" ? (x.result as RankingResult) : null)).find((x) => x?.job === id) ?? null;

  const rank = async () => {
    setProblem(null);
    try {
      location.hash = address("match", id, (await api.rank(id, top)).task);
      if (!isWide()) showDesk();
    } catch (e) {
      setProblem(problemText(e, t));
    }
  };
  const posting = job && typeof job === "object" ? job : null;
  return (
    <Split label={t.nav.match} desk={
      <DeskSide label={t.nav.match}>
        {busy ? <Reading task={mine} />
          : mine?.status === "failed" ? <Failed text={t.taskFailed} onRetry={rank} />
          : result ? <Ranking result={result} />
          : last === "failed" ? <Failed onRetry={loadLast} />
          : last === null && posting ? <EmptyDesk>{t.match.notYet}</EmptyDesk>
          : null}
      </DeskSide>
    }>
      <a href={address("match")} className="press-text self-start py-2 text-small">{t.match.all}</a>
      {job === null && <Writing widths={[60, 90, 75]} />}
      {job === "missing" && <p role="alert" className="mt-6 text-no">{t.match.missing(id)}</p>}
      {job === "failed" && <Failed onRetry={loadJob} />}
      {posting && (
        <>
          <h1 lang="en" className="mt-6 text-balance text-hero font-semibold tracking-tight">{posting.title}</h1>
          <div className="mb-8 mt-6 flex flex-wrap items-center gap-4">
            <label className="flex items-center gap-3">
              <span className="text-soft">{t.match.howMany}</span>
              <select value={top} disabled={busy} onChange={(e) => setTop(Number(e.target.value))}
                className="min-h-12 rounded-full border border-line bg-paper px-4 transition-colors duration-200 focus:border-pen">
                {[5, 10, 20].map((n) => <option key={n} value={n}>{t.match.people(n)}</option>)}
              </select>
            </label>
            <button type="button" className="press-main" disabled={busy} onClick={rank}>{result ? t.match.rankAgain : t.match.rank}</button>
          </div>
          {problem && <p role="alert" className="mb-6 text-no">{problem}</p>}
          <Posting text={posting.text} />
        </>
      )}
    </Split>
  );
}

function Reading({ task }: { task: Task | null }) {
  const { t } = useWords();
  const { done, total } = task?.progress ?? { done: 0, total: 0 };
  return (
    <Sheet>
      <p role="status" className="text-lead font-medium">
        {task?.status === "queued" ? t.queued(task.ahead) : total ? t.match.reading(done, total) : t.queued(0)}
      </p>
      <div className="mt-5 h-1.5 overflow-hidden rounded-full bg-line" aria-hidden="true">
        <div className="h-full origin-left rounded-full bg-pen transition-transform duration-400 ease-settle" style={{ transform: `scaleX(${total ? done / total : 0})` }} />
      </div>
      <div className="pt-4"><Writing widths={[90, 75, 82, 60]} /></div>
    </Sheet>
  );
}

function Ranking({ result }: { result: RankingResult }) {
  const { t } = useWords();
  const n = result.rows.length;
  return (
    <>
      <h2 className="text-title font-semibold" role="status">{t.match.result(n)}</h2>
      <p className="mt-1 text-small text-soft">{t.match.how(n + result.failed.length, result.considered)}</p>
      {/* Measured in step 6.5: experiments/07-system/README.md. The cache hides it, so the page has to say it. */}
      {n > 1 && <p className="mt-5 max-w-prose font-medium">{t.match.close}</p>}
      <div className="mt-5"><Sheet>
        <ol className="-my-6 divide-y divide-line">{result.rows.map((row, i) => <Row key={row.resume} row={row} place={i + 1} />)}</ol>
      </Sheet></div>
      {result.failed.length > 0 && <p className="mt-5 text-small text-no">{t.match.failed(result.failed.map((x) => x.resume).join(", "))}</p>}
      <p className="mt-5 text-small text-soft">{t.match.advice}</p>
    </>
  );
}

const MOST = 4;

function Row({ row, place }: { row: RankRow; place: number }) {
  const { t } = useWords();
  const open = useOpenResume();
  const criteria = Object.keys(t.match.criteria);
  // "skills 4: The resume lists … (L8, L13)"
  const reasons = Object.fromEntries(row.reasons.map((x) => {
    const [, name, text, lines] = x.match(/^(\w+) \d+: (.*) \(((?:L\d+(?:, )?)+)\)$/s) ?? [];
    return [name ?? x, { text: text ?? x, lines: (lines?.match(/\d+/g) ?? []).map(Number) }];
  }));
  return (
    <li className="py-6">
      <div className="flex items-baseline gap-4">
        <span className="w-6 text-soft tabular-nums">{place}</span>
        <button type="button" className="press-text text-lead" onClick={() => open({ resume: row.resume })}>{row.resume}</button>
        <span className="ml-auto text-lead font-semibold tabular-nums">{t.match.points(criteria.reduce((sum, x) => sum + (row.points[x] ?? 0), 0))}</span>
      </div>
      <dl className="mt-3 grid grid-cols-3 gap-4 sm:pl-10">
        {criteria.map((x) => (
          <div key={x}>
            <dt className="text-small text-soft">{t.match.criteria[x]}</dt>
            <dd className="mt-1.5 flex gap-1">
              <span className="sr-only">{row.points[x] ?? 0} / {MOST}</span>
              {Array.from({ length: MOST }, (_, i) => <span key={i} aria-hidden="true" className={`h-1.5 flex-1 rounded-full ${i < (row.points[x] ?? 0) ? "bg-ink" : "bg-line"}`} />)}
            </dd>
          </div>
        ))}
      </dl>
      <details className="mt-3 sm:pl-10">
        <summary className="press-text w-fit cursor-pointer list-none py-1 text-small">{t.match.why}</summary>
        <ul className="mt-2 space-y-3">
          {criteria.map((x) => {
            const why = reasons[x];
            return (
              <li key={x}>
                <span className="font-medium">{t.match.criteria[x]}</span>{" "}
                {why ? <span lang="en">{why.text}</span> : <span className="text-soft">{t.match.noEvidence}</span>}
                {why && why.lines.length > 0 && (
                  <button type="button" className="press-text ml-2 text-small" onClick={() => open({ resume: row.resume, lines: why.lines })}>{t.lines(why.lines)}</button>
                )}
              </li>
            );
          })}
        </ul>
      </details>
    </li>
  );
}
