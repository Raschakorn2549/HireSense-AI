import { type ReactNode, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { Check, DecisionRequest, JobPosting, Resume, Screened } from "./api-types";
import { About, has, keyOf, type People, Stage, told, useDecide } from "./Candidates";
import { useWords } from "./i18n";
import { HideNames, Who } from "./people";
import { asText, questionsFor } from "./questions";
import { useOpenResume } from "./ResumeDrawer";
import { Failed } from "./Resumes";
import { address, reviewing } from "./route";
import { NEXT, REASONS, type Reason, type Status, tone } from "./stages";
import { DeskSide, EmptyDesk, isWide, ResumeLines, Sheet, Split, Writing } from "./ui";

type Props = { job: JobPosting; people: Screened[]; setPeople: People; stage: Status | null; id: string | null };
type Step = { before: Screened; to: Status; reason: Reason | "" };

/** One candidate after the other, the resume beside the requirements. A decision opens the next one. */
export function Review({ job, people, setPeople, stage, id }: Props) {
  const { t } = useWords();
  const w = t.match.review;
  const { decide, problem } = useDecide(job.id, setPeople);
  // Who is looked at is settled at the start: a decision must not change the count or the order.
  const [line] = useState(() => {
    const all = people.filter((x) => (stage ? x.status === stage : x.resume === id)).map((x) => x.resume);
    return id && !all.includes(id) && people.some((x) => x.resume === id) ? [id, ...all] : all;
  });
  const [steps, setSteps] = useState<Step[]>([]);
  const [busy, setBusy] = useState(false);
  const load = useResumes();

  const at = id ? line.indexOf(id) : -1;
  const person = at < 0 ? undefined : people.find((x) => x.resume === id);
  const next = line[at + 1];
  const list = address("match", job.id);
  const to = (x: string | undefined) => (x ? reviewing(job.id, stage, x) : stage ? reviewing(job.id, stage, "done") : list);
  useEffect(() => {
    if (!id && line[0]) location.replace(to(line[0]));         // so that Back does not land here and be sent on again
  }, [id]);
  useEffect(() => {
    if (next) load(next).catch(() => {});                      // read ahead, so that the next page is there at once
  }, [next]);

  const move = async (d: DecisionRequest) => {
    if (busy || !person) return;
    setBusy(true);
    if (await decide(person, d)) {
      if (stage && d.status && d.status !== person.status) setSteps((old) => [...old.filter((x) => x.before.resume !== person.resume), { before: person, to: d.status!, reason: d.reason ?? "" }]);
      if (stage) location.hash = to(next);
    }
    setBusy(false);
  };
  const last = steps.at(-1);
  const undo = async () => {
    const { before } = last!;
    const now = people.find((x) => x.resume === before.resume);
    setBusy(true);
    if (now && await decide(now, { applied: before.applied, status: before.status, ...(before.reason && { reason: before.reason }) })) {
      setSteps((old) => old.slice(0, -1));
      location.hash = to(before.resume);
    }
    setBusy(false);
  };
  const undoBar = last && (
    <p role="status" className="rounded-sheet bg-pen-wash px-4 py-2 text-small">
      <Who id={last.before.resume} />: <span className={`font-medium ${tone(last.to)}`}>{t.match.statuses[last.to]}</span>{last.reason && ` · ${t.match.reasons[last.reason]}`}
      <button type="button" className="press-text ml-3 py-1" disabled={busy} onClick={undo}>{t.match.undo}</button>
    </p>
  );
  const head = (
    <div className="flex flex-wrap items-center justify-between gap-x-4 text-small">
      <a href={list} className="press-text py-2">{w.back(job.title)}</a>
      <HideNames />
    </div>
  );

  if (!person) {
    if (!id && line.length) return <Split label={w.title} desk={<DeskSide label={t.resume}><Sheet><Writing /></Sheet></DeskSide>}>{head}</Split>;
    return (
      <Split short label={w.title} desk={<DeskSide label={w.result}>{steps.length ? <Result steps={steps} job={job.id} /> : <EmptyDesk>{w.nothing}</EmptyDesk>}</DeskSide>}>
        {head}
        <h1 className="mt-6 text-title font-semibold tracking-tight">{steps.length ? w.done(steps.length) : w.nobody}</h1>
        {steps.length > 0 && line.length > steps.length && <p className="mt-2 text-soft">{w.left(line.length - steps.length)}</p>}
        <div className="mt-4">{undoBar}</div>
        <a href={list} className="press-main mt-6 self-start">{w.toList}</a>
      </Split>
    );
  }
  return (
    <One key={person.resume} person={person} job={job} load={load} busy={busy} onMove={move} onKeep={(d) => void decide(person, d)} head={head}
      top={(
        <>
          {stage && (
            <div className="mt-2 flex flex-wrap items-center justify-between gap-x-4 text-small">
              <p role="status" className="font-medium tabular-nums">{w.place(at + 1, line.length)}</p>
              <span className="flex gap-x-5">
                {at > 0 && <a className="press-text py-2" href={to(line[at - 1])}>{w.previous}</a>}
                <a className="press-text py-2" href={to(next)}>{next ? w.skip : w.finish}</a>
              </span>
            </div>
          )}
          {undoBar}
          {problem && <p role="alert" className="mt-2 text-no">{problem}</p>}
        </>
      )} />
  );
}

/** Resumes that were opened in this review, each asked for once. */
function useResumes() {
  const known = useRef(new Map<string, Promise<Resume>>());
  return (id: string) => {
    const old = known.current.get(id);
    if (old) return old;
    const asked = api.resume(id);
    known.current.set(id, asked);
    asked.catch(() => known.current.delete(id));
    return asked;
  };
}

const SETTLE = 400;                                  // ms; the second half of a double click must not decide about the next person

type OneProps = { person: Screened; job: JobPosting; load: (id: string) => Promise<Resume>; busy: boolean; onMove: (d: DecisionRequest) => void; onKeep: (d: DecisionRequest) => void; head: ReactNode; top: ReactNode };

function One({ person, job, load, busy, onMove, onKeep, head, top }: OneProps) {
  const { t } = useWords();
  const w = t.match;
  const open = useOpenResume();
  const [resume, setResume] = useState<Resume | "failed" | null>(null);
  const [marked, setMarked] = useState<number[]>([]);
  const [note, setNote] = useState(person.note);
  const [why, setWhy] = useState(false);
  const since = useRef(0);
  useEffect(() => { since.current = Date.now(); }, [why]);
  const look = () => {
    setResume(null);
    load(person.resume).then(setResume, () => setResume("failed"));
  };
  useEffect(look, []);
  // The button that was pressed is gone with the last person: go on from this one's name, at the top.
  const name = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    if (document.activeElement !== document.body) return;
    scrollTo(0, 0);
    name.current?.focus({ preventScroll: true });
  }, []);

  const paper = resume && resume !== "failed" ? resume : null;
  const show = (lines: number[]) => (isWide() ? setMarked(lines.join() === marked.join() ? [] : lines) : open({ resume: person.resume, lines }));
  const { status, applied } = person;
  const written = note.trim() !== person.note ? { note: note.trim() } : {};        // what was typed goes along with the decision
  // A note is kept too when this person is left without a decision: skipped, or by the back button.
  const leave = useRef(() => {});
  leave.current = () => { if ("note" in written) onKeep({ applied, status, ...written }); };
  useEffect(() => () => leave.current(), []);
  const go = (to: Status, reason?: Reason) => {
    if (Date.now() - since.current < SETTLE) return;
    setWhy(false);
    onMove({ applied, status: to, ...(reason && { reason }), ...written });
  };
  const step = status && NEXT[status];
  const list = (title: string, checks: Check[]) => checks.length > 0 && (
    <section className="mt-6">
      <h2 className="text-small text-soft">{title}</h2>
      <ul className="mt-1 divide-y divide-line">{checks.map((x) => <Finding key={keyOf(x)} check={x} resume={paper} on={x.lines.length > 0 && x.lines.join() === marked.join()} onShow={show} />)}</ul>
    </section>
  );
  const must = person.checks.filter((x) => x.required);
  return (
    <Split label={w.review.title}
      foot={!step ? undefined : why ? (
        <div role="group" aria-label={w.reason} className="border-t border-line pt-3">
          <p className="mb-2 text-small text-soft">{w.reason}</p>
          <div className="flex flex-wrap gap-1.5">
            {REASONS.rejected.filter((x) => x !== "interview" || status === "interview" || status === "offer").map((x) => <button key={x} type="button" disabled={busy} className="min-h-10 rounded-full border border-line px-3.5 text-small font-medium transition-colors duration-200 hover:border-soft" onClick={() => go("rejected", x)}>{w.reasons[x]}</button>)}
          </div>
          <div className="mt-2 flex flex-wrap gap-x-6 text-small">
            <button type="button" autoFocus className="press-text py-2" disabled={busy} onClick={() => go("rejected")}>{w.review.noReason}</button>
            <button type="button" className="press-text py-2" onClick={() => setWhy(false)}>{t.cancel}</button>
          </div>
        </div>
      ) : (
        <div role="group" aria-label={`${w.stage} ${person.resume}`} className="flex flex-wrap gap-2 border-t border-line pt-3">
          <button type="button" className="press-main px-5" disabled={busy} onClick={() => go(step)}>{w.moves[step]}</button>
          {status === "new" && <button type="button" className="press border border-line px-5 hover:bg-desk" disabled={busy} onClick={() => go("hold")}>{w.statuses.hold}</button>}
          <button type="button" className="press border border-line px-5 text-no hover:bg-desk" disabled={busy} onClick={() => setWhy(true)}>{w.moves.rejected}</button>
        </div>
      )}
      desk={(
        <DeskSide label={`${t.resume} ${person.resume}`}>
          {resume === "failed" ? <Failed onRetry={look} /> : <Sheet>{paper ? <ResumeLines resume={paper} marked={marked} /> : <Writing widths={[60, 90, 75, 85, 40]} />}</Sheet>}
        </DeskSide>
      )}>
      {head}
      {top}
      <h1 ref={name} tabIndex={-1} className="mt-4 text-title font-semibold tracking-tight outline-none"><Who id={person.resume} /></h1>
      <About person={person} maxYears={job.needs.max_years} />
      {status && <p className="text-small">{w.stage}: <span className={`font-medium ${tone(status)}`}>{w.statuses[status]}</span></p>}
      {!step && <div className="mt-3 flex flex-wrap gap-1.5"><Stage person={person} onDecide={onMove} /></div>}
      {must.length > 0 && <p className="mt-4 font-semibold">{w.meets(must.filter(has).length, must.length)}</p>}
      {list(w.required, must)}
      {list(w.preferred, person.checks.filter((x) => !x.required))}
      <label className="mt-6 block"><span className="text-small text-soft">{w.note}</span>
        <textarea value={note} maxLength={1000} rows={2} aria-label={w.noteFor(person.resume)} placeholder={w.notePlaceholder} onChange={(e) => setNote(e.target.value)}
          className="field field-sizing-content block max-h-60 w-full resize-none" /></label>
      {"note" in written && <p className="text-small text-soft">{step ? w.review.noteGoesAlong : null} <button type="button" className="press-text py-1.5" disabled={busy} onClick={() => onMove({ applied, status, ...written })}>{t.save}</button></p>}
      <Questions checks={person.checks} open={status === "shortlist" || status === "interview"} onShow={show} />
      {!isWide() && <a href="#desk" className="press-text mt-2 self-start py-2 text-small" onClick={(e) => { e.preventDefault(); document.getElementById("desk")?.scrollIntoView({ behavior: "smooth" }); }}>{w.review.paperBelow}</a>}
    </Split>
  );
}

/** A requirement and the line that shows it, in the resume's own words. */
function Finding({ check, resume, on, onShow }: { check: Check; resume: Resume | null; on: boolean; onShow: (lines: number[]) => void }) {
  const { t } = useWords();
  const ok = has(check);
  const quote = check.kind === "skill" && resume?.lines.find((x) => x.no === check.lines[0])?.text;
  return (
    <li>
      <button type="button" aria-pressed={check.lines.length ? on : undefined} disabled={!check.lines.length} onClick={() => onShow(check.lines)}
        className={`-mx-3 grid w-[calc(100%+1.5rem)] grid-cols-[1.25rem_minmax(0,1fr)] rounded-lg px-3 py-2 text-left transition-colors duration-200 ${on ? "bg-pen-wash" : "enabled:hover:bg-desk"}`}>
        <span aria-hidden="true" className={check.state === "met" ? "font-semibold text-done" : "text-soft"}>{ok ? "✓" : check.state === "missing" ? "✕" : "?"}</span>
        <span className="min-w-0">
          <span className={ok ? "" : "text-soft"}>{told(check, t)}</span>
          {quote && <span className="block break-words text-small text-soft"><span lang="en">“{quote}”</span> <span className="whitespace-nowrap font-medium text-pen">{t.lines(check.lines.slice(0, 3))}</span></span>}
        </span>
      </button>
    </li>
  );
}

function Questions({ checks, open, onShow }: { checks: Check[]; open: boolean; onShow: (lines: number[]) => void }) {
  const { t } = useWords();
  const w = t.match.questions;
  const [copied, setCopied] = useState<"yes" | "no" | null>(null);
  const questions = questionsFor(checks, t);
  if (!questions.length) return null;
  const copy = () => Promise.resolve().then(() => navigator.clipboard.writeText(asText(questions, w.follow))).then(() => setCopied("yes"), () => setCopied("no"));
  return (
    <details open={open} className="mt-6 border-t border-line pt-4">
      <summary className="press-text w-fit cursor-pointer py-1">{w.title(questions.length)}</summary>
      <p className="mt-2 text-small text-soft">{w.how}</p>
      <ol className="mt-3 list-decimal space-y-3 pl-5 marker:text-soft">
        {questions.map((x) => (
          <li key={x.ask}>{x.ask}
            <span className="block text-small text-soft">{x.why}{x.lines.length > 0 && <button type="button" className="press-text ml-2" onClick={() => onShow(x.lines)}>{t.lines(x.lines.slice(0, 3))}</button>}</span>
          </li>
        ))}
      </ol>
      <p className="mt-3">{w.follow}</p>
      <button type="button" className="press-text py-2 text-small" onClick={copy}>{w.copy}</button>
      <span role="status" className={`ml-3 text-small ${copied === "no" ? "text-no" : "text-done"}`}>{copied === "yes" ? w.copied : copied === "no" ? w.notCopied : ""}</span>
    </details>
  );
}

/** What was decided in this round, by status. */
function Result({ steps, job }: { steps: Step[]; job: string }) {
  const { t } = useWords();
  const w = t.match;
  const groups = [...new Set(steps.map((x) => x.to))];
  return (
    <>
      <h2 className="text-title font-semibold">{w.review.result}</h2>
      {groups.map((s) => {
        const its = steps.filter((x) => x.to === s);
        return (
          <section key={s} className="mt-6 rounded-sheet bg-paper px-6 py-5 shadow-sheet">
            <h3 className={`font-semibold ${tone(s)}`}>{w.statuses[s]} {its.length}</h3>
            <ul className="mt-1 divide-y divide-line">
              {its.map((x) => (
                <li key={x.before.resume} className="flex flex-wrap items-baseline justify-between gap-x-4 py-2">
                  <a className="press-text" href={reviewing(job, null, x.before.resume)}><Who id={x.before.resume} /></a>
                  {x.reason && <span className="text-small text-soft">{w.reasons[x.reason]}</span>}
                </li>
              ))}
            </ul>
          </section>
        );
      })}
    </>
  );
}
