import { type DragEvent, type FormEvent, type ReactNode, useCallback, useEffect, useId, useRef, useState } from "react";
import { api, ApiError } from "./api";
import type { Decision, Edits, Education, Extraction, Job, JobItem, Resume, Skill, EditedJob } from "./api-types";
import { useWords } from "./i18n";
import { HideNames, usePeople, Who } from "./people";
import { asJob, current, ProfileForm } from "./ProfileForm";
import { useOpenResume } from "./ResumeDrawer";
import { address, type Route } from "./route";
import { isOut, tone } from "./stages";
import { problemText, searchPool, useTask } from "./task";
import { DeskSide, Elapsed, EmptyDesk, isWide, More, Opening, ResumeLines, Sheet, Split, Writing } from "./ui";

const MAX_BYTES = 5 * 1024 * 1024;
const MAX_FILES = 20;                      // the queue takes 50 tasks, and each file is read by the model
type Sent = { name: string; resume?: string; task?: number; problem?: { text: string; stored?: string } };

export function Resumes({ route: { item, task } }: { route: Route }) {
  return item ? <OneResume key={item} id={item} taskId={task} /> : <AllResumes />;
}

// ---- all of them, and adding one ----

function useUploadProblem() {
  const { errors } = useWords().t.resumes;
  return (e: unknown): { text: string; stored?: string } => {
    if (!(e instanceof ApiError)) return { text: errors.other };
    if (e.status === 409) return { text: errors.stored, stored: e.message.match(/R-\d+/)?.[0] };
    if (e.status === 413) return { text: errors.size };
    if (e.status === 429) return { text: errors.queue };
    const why = ([["in Thai", errors.thai], ["not a PDF", errors.type], ["pages", errors.pages], ["cannot be opened", errors.damaged], ["no resume text", errors.empty]])
      .find(([words]) => e.message.includes(words));
    return { text: why?.[1] ?? errors.other };
  };
}

function useJobs(): JobItem[] {
  const [jobs, setJobs] = useState<JobItem[]>([]);
  useEffect(() => void api.jobs().then(setJobs, () => {}), []);
  return jobs;
}

/** Where somebody stands, in one line per job. */
function Standing({ decisions }: { decisions: Decision[] }) {
  const { t } = useWords();
  return decisions.flatMap((d) => (!d.status ? [] : (
    <span key={d.job} className="block whitespace-nowrap">
      {d.job} <span className={`font-medium ${tone(d.status)}`}>{t.match.statuses[d.status]}</span>
    </span>
  )));
}

type ForJob = { id: string; onChange: () => void; onStored: (resume: string) => void };

/** `into`: on a job's page, where the files are its applicants' and the page stays open. */
export function Upload({ into }: { into?: ForJob }) {
  const { t } = useWords();
  const explain = useUploadProblem();
  const { reload } = usePeople();
  const jobs = useJobs().filter((x) => x.state !== "closed");
  const [chosenJob, setJob] = useState("");
  const job = into?.id ?? chosenJob;
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [files, setFiles] = useState<Sent[]>([]);

  // One file opens its page; several stay here, each with how it went. They are sent one after the other.
  const add = async (list: FileList | null) => {
    const chosen = [...(list ?? [])];
    if (!chosen.length || sending) return;
    setProblem(chosen.length > MAX_FILES ? t.resumes.tooMany(MAX_FILES) : null);
    setFiles([]);
    if (chosen.length > MAX_FILES) return;
    setSending(true);
    const done: Sent[] = [];
    for (const file of chosen) {
      let one: Sent = { name: file.name };
      try {
        if (file.size > MAX_BYTES) one.problem = { text: t.resumes.errors.size };
        else one = { ...one, ...await api.upload(file, job || null) };
      } catch (e) {
        one.problem = explain(e);
      }
      done.push(one);
      if (chosen.length > 1 || one.problem || into) setFiles([...done]);
    }
    setSending(false);
    reload();
    into?.onChange();
    if (!into && chosen.length === 1 && done[0].resume) location.hash = address("resumes", done[0].resume, done[0].task);
  };
  const drop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    add(e.dataTransfer.files);
  };
  return (
    <div className={into ? "" : "mt-8"}>
      <p className={into ? "mb-3 text-small" : "mb-4 font-medium"}>{t.resumes.englishOnly}</p>
      {!into && <label className="mb-4 block"><span className="text-small text-soft">{t.resumes.forJob}</span>
        <select className="field w-full" value={job} onChange={(e) => setJob(e.target.value)}>
          <option value="">{t.resumes.noJob}</option>
          {jobs.map((x) => <option key={x.id} value={x.id}>{x.title} ({x.id})</option>)}
        </select></label>}
      <div onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={drop}
        className={`flex flex-wrap items-center justify-between gap-4 rounded-field px-6 py-6 transition-colors duration-200 ${over ? "bg-pen-wash" : into ? "border border-line bg-paper" : "bg-desk"}`}>
        <p role="status" className="font-medium">{sending ? t.resumes.sending : t.resumes.drop}</p>
        <input ref={input} type="file" multiple accept="application/pdf,.pdf" className="hidden" aria-label={t.resumes.choose}
          onChange={async (e) => { const box = e.target; await add(box.files); box.value = ""; }} />
        <button type="button" className="press-main" disabled={sending} onClick={() => input.current?.click()}>{t.resumes.choose}</button>
      </div>
      <p className="mt-3 px-6 text-small text-soft">{t.resumes.limits(MAX_FILES)}</p>
      {problem && <p role="alert" className="mt-3 px-6 text-no">{problem}</p>}
      {files.length > 0 && (
        <div className="mt-4 px-6">
          {files.length > 1 && !sending && <p role="status" className="font-medium">{t.resumes.added(files.filter((x) => x.resume).length, files.length)}</p>}
          <ul className="divide-y divide-line">{files.map((x, i) => <SentFile key={i} file={x} into={into} />)}</ul>
        </div>
      )}
    </div>
  );
}

function SentFile({ file, into }: { file: Sent; into?: ForJob }) {
  const { t } = useWords();
  const w = t.resumes;
  const { task } = useTask(file.task ?? null, 3000);
  const { reload } = usePeople();
  const status = task?.status;
  useEffect(() => {
    if (status !== "done") return;
    reload();
    into?.onChange();
  }, [status, reload]);
  return (
    <li className="py-2 text-small">
      <span className="break-words font-medium">{file.name}</span>
      {file.problem ? (
        <span role="alert" className="block text-no">
          {file.problem.text} {file.problem.stored && <a className="press-text ml-1" href={address("resumes", file.problem.stored)}>{w.errors.open(file.problem.stored)}</a>}
          {into && file.problem.stored && <button type="button" className="press-text ml-3" onClick={() => into.onStored(file.problem!.stored!)}>{t.match.addToJob}</button>}
        </span>
      ) : (
        <span className="block text-soft">
          {status === "done" ? w.readOne : status === "failed" ? <span className="text-no">{w.readFailed}</span> : status === "queued" && task?.ahead ? t.queued(task.ahead) : w.readingOne}
          {file.resume && <a className="press-text ml-3" href={address("resumes", file.resume, status === "done" ? undefined : file.task)}>{w.errors.open(file.resume)}</a>}
        </span>
      )}
    </li>
  );
}

export function AllResumes() {
  const { t } = useWords();
  const { items, reload, hideNames } = usePeople();
  const [words, setWords] = useState("");
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(reload, [reload]);
  const search = async (question: string) => {
    setSending(true);
    setProblem(null);
    await searchPool(question).catch((e) => {
      setProblem(problemText(e, t));
      setSending(false);
    });
  };

  // Those HR added come first: the newest are what HR is working on.
  const all = Array.isArray(items) ? [...items.filter((x) => x.origin === "upload").reverse(), ...items.filter((x) => x.origin !== "upload")] : [];
  const wanted = words.trim().toLowerCase();
  const shown = all.filter((x) => `${x.id} ${hideNames ? "" : `${x.name ?? ""} ${x.source}`} ${x.title ?? ""}`.toLowerCase().includes(wanted));
  const long = wanted.length >= 3;
  // Enter after a name or an id must not send it to the slow search: the list below has found it.
  const isPerson = long && shown.some((x) => `${x.id} ${hideNames ? "" : x.name ?? ""}`.toLowerCase().includes(wanted));
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (long && !isPerson && !sending) search(words.trim());
  };
  return (
    <Split short label={t.nav.resumes} desk={
      <DeskSide label={t.resumes.title}>
        {items === null && <Writing widths={[60, 80, 40]} />}
        {items === "failed" && <Failed onRetry={reload} />}
        {Array.isArray(items) && !items.length && <EmptyDesk>{t.resumes.empty}</EmptyDesk>}
        {all.length > 0 && (
          <>
            <form role="search" onSubmit={submit}>
              <input type="search" value={words} maxLength={300} onChange={(e) => setWords(e.target.value)} aria-label={t.ask.find} aria-describedby="search-help" placeholder={t.ask.find} className="field w-full" />
              <div id="search-help" className="mt-2 px-1 text-small">
                {long ? (
                  <button type={isPerson ? "button" : "submit"} disabled={sending} onClick={isPerson ? () => search(words.trim()) : undefined}
                    className={shown.length ? "press-text break-words py-1.5 text-left" : "press-main my-2 max-w-full break-words text-left"}>{sending ? t.ask.starting : t.ask.inside(words.trim())}</button>
                ) : (
                  <p className="py-1.5 text-soft">{t.ask.findHint}{" "}
                    {t.ask.examples.map((x) => <button key={x} type="button" lang="en" className="press-text mr-4" disabled={sending} onClick={() => search(x)}>{x}</button>)}
                  </p>
                )}
              </div>
            </form>
            {problem && <p role="alert" className="text-no">{problem}</p>}
            <div className="mt-3 flex flex-wrap items-center justify-between gap-x-6">
              <h2 className="text-lead font-semibold" role="status">{t.resumes.count(shown.length)}</h2>
              <HideNames />
            </div>
            {!shown.length && <p className="py-6 text-soft">{t.resumes.none}</p>}
            <More items={shown} of={wanted} step={30}>
              {(part) => part.length > 0 && (
                <div className="mt-3"><Sheet><ul className="-my-6 divide-y divide-line">
                  {part.map((x) => (
                    <li key={x.id}>
                      <a href={address("resumes", x.id)} className="-mx-3 flex flex-wrap items-baseline justify-between gap-x-6 rounded-lg px-3 py-3 transition-colors duration-200 hover:bg-pen-wash">
                        <span className="min-w-0">
                          <span className="font-medium"><Who id={x.id} /></span>
                          <span className="block text-small text-soft">
                            {x.title ? <span lang="en">{x.title}</span> : t.people.noTitle}{x.years !== null && ` · ${t.people.years(x.years)}`}
                          </span>
                        </span>
                        <span className="text-small text-soft"><Standing decisions={x.decisions} /></span>
                      </a>
                    </li>
                  ))}
                </ul></Sheet></div>
              )}
            </More>
          </>
        )}
      </DeskSide>
    }>
      {isWide() ? <Opening title={t.resumes.title} text={t.resumes.text}><Upload /></Opening> : (
        // On a narrow screen the search comes first: it is used more often than the upload.
        <>
          <h1 className="text-title font-semibold tracking-tight">{t.resumes.title}</h1>
          <details className="mt-2"><summary className="press-text w-fit cursor-pointer py-2">{t.resumes.add}</summary><p className="mt-2 text-soft">{t.resumes.text}</p><Upload /></details>
        </>
      )}
    </Split>
  );
}

export function Failed({ text, onRetry }: { text?: string; onRetry: () => void }) {
  const { t } = useWords();
  return (
    <div role="alert">
      <p className="text-no">{text ?? t.loadFailed}</p>
      <button type="button" className="press-text py-2" onClick={onRetry}>{t.tryAgain}</button>
    </div>
  );
}

// ---- one ----

function OneResume({ id, taskId }: { id: string; taskId: number | null }) {
  const { t } = useWords();
  const open = useOpenResume();
  const { task, busy: reading } = useTask(taskId);
  const [resume, setResume] = useState<Resume | "missing" | "failed" | null>(null);
  const [marked, setMarked] = useState<number[]>([]);
  const [editing, setEditing] = useState<{ extra: EditedJob | null } | null>(null);
  const { reload, hideNames } = usePeople();
  const [problem, setProblem] = useState<string | null>(null);

  const load = useCallback(() => {
    api.resume(id).then(setResume, (e) => setResume(e instanceof ApiError && [404, 422].includes(e.status) ? "missing" : "failed"));
  }, [id]);
  const status = task?.status;
  useEffect(load, [load, status === "done"]);

  const read = async () => {
    setProblem(null);
    try {
      location.hash = address("resumes", id, (await api.readProfile(id)).task);
    } catch (e) {
      setProblem(problemText(e, t));
    }
  };
  const saved = (next: Resume) => {
    setResume(next);
    setEditing(null);
    reload();
  };
  const undo = () => api.undoCorrections(id).then(saved, (e) => setProblem(problemText(e, t, t.saveFailed)));
  // Beside the paper on a wide screen; over it on a narrow one, where the paper is far below.
  const show = (lines: number[]) => (isWide() ? setMarked(lines) : open({ resume: id, lines }));

  const it = resume && typeof resume === "object" ? resume : null;
  const unread = status === "done" && it !== null && !it.profile;          // read, and about to be loaded again
  const busy = reading || unread;
  return (
    <Split label={t.nav.resumes} desk={
      <DeskSide label={`${t.resume} ${id}`}>
        {it ? <Sheet><ResumeLines resume={it} marked={marked} /></Sheet> : resume === null ? <Sheet><Writing widths={[60, 90, 75, 85, 40]} /></Sheet> : null}
      </DeskSide>
    }>
      <a href={address("resumes")} className="press-text self-start py-2 text-small">{t.resumes.all}</a>
      <h1 className="mt-4 text-balance text-title font-semibold tracking-tight">{it?.name && !hideNames ? <><span lang="en">{it.name}</span> <span className="text-lead font-normal text-soft">{id}</span></> : id}</h1>
      {it && (
        <>
          <p>{it.title ? <span lang="en">{it.title}</span> : t.people.noTitle}{it.years !== null && ` · ${t.people.years(it.years)}`}</p>
          {it.origin === "upload" && !hideNames && <p className="break-words text-small text-soft">{it.source}</p>}
          <p className="mt-2"><a className="press-text py-1" href={api.pdf(id)} target="_blank" rel="noreferrer">{t.openPdf}</a></p>
          <Jobs resume={it} onChange={() => { load(); reload(); }} />
          {it.thai && <p className="mt-5 font-medium text-no">{t.resumes.thaiPart}</p>}
        </>
      )}
      {resume === "missing" && <p role="alert" className="mt-4 text-no">{t.resumes.missing(id)}</p>}
      {resume === "failed" && <Failed onRetry={load} />}
      {it && busy && (
        <div className="mt-8">
          <p role="status">{task?.status === "queued" && task.ahead ? t.queued(task.ahead) : t.resumes.reading}</p>
          <p className="text-small text-soft">{t.waitHint}</p>
          {task && <Elapsed since={task.created_at} />}
          <Writing widths={[70, 90, 55, 80]} />
        </div>
      )}
      {it && !busy && status === "failed" && <div className="mt-8"><Failed text={t.taskFailed} onRetry={read} /></div>}
      {it && !busy && status !== "failed" && !it.profile && (
        <div className="mt-8">
          <p className="text-lead text-soft">{t.resumes.noProfile}</p>
          <button type="button" className="press-main mt-5" onClick={read}>{t.resumes.makeProfile}</button>
        </div>
      )}
      {problem && <p role="alert" className="mt-4 text-no">{problem}</p>}
      {it?.profile && !busy && editing && <ProfileForm resume={it} extra={editing.extra} onDone={saved} onCancel={() => setEditing(null)} />}
      {it?.profile && !busy && !editing && (
        <>
          {it.unread.length > 0 && <Unread jobs={it.unread} onShow={show} onAdd={(extra) => setEditing({ extra })} />}
          <div className="mt-6 flex flex-wrap items-center gap-x-6">
            <button type="button" className="press-text py-2" onClick={() => setEditing({ extra: null })}>{t.resumes.edit}</button>
            {it.edits && <><span className="text-small text-soft">{t.resumes.edited}</span><button type="button" className="press-text py-2 text-small" onClick={undo}>{t.resumes.undoEdits}</button></>}
          </div>
          <Profile profile={it.profile} facts={current(it)} has={new Set(it.lines.map((x) => x.section))} names={it.skill_names} marked={marked} onShow={show} />
        </>
      )}
      {it && !busy && !editing && <Remove id={id} />}
    </Split>
  );
}

/** The jobs this person applied for or was considered for. */
function Jobs({ resume, onChange }: { resume: Resume; onChange: () => void }) {
  const { t, language } = useWords();
  const w = t.resumes;
  const jobs = useJobs();
  const title = (job: string) => jobs.find((x) => x.id === job)?.title ?? job;
  const time = new Intl.DateTimeFormat(language === "th" ? "th-TH" : "en-GB", { dateStyle: "medium", timeStyle: "short" });
  const [problem, setProblem] = useState<string | null>(null);
  const put = (job: string, applied: boolean) => {
    const old = resume.decisions.find((d) => d.job === job);
    setProblem(null);
    // Taken back before anything was decided: they are no candidate at all.
    api.decide(job, resume.id, { applied, status: !applied && old?.status === "new" ? null : old?.status ?? null }).then(onChange, (e) => setProblem(problemText(e, t, t.saveFailed)));
  };
  const others = jobs.filter((x) => x.state !== "closed" && !resume.decisions.some((d) => d.job === x.id && d.applied));
  return (
    <section className="mt-5">
      <h2 className="text-small text-soft">{w.jobs}</h2>
      {resume.decisions.length > 0 && (
        <ul>
          {resume.decisions.map((d) => (
            <li key={d.job} className="flex flex-wrap items-baseline gap-x-4 py-1">
              <a className="press-text" href={address("match", d.job)}>{title(d.job)}</a>
              {d.status && <span className={`text-small font-medium ${tone(d.status)}`}>{t.match.statuses[d.status]}{isOut(d.status) && d.reason && ` · ${t.match.reasons[d.reason]}`}</span>}
              {d.status && <span className="text-small text-soft">{d.applied ? t.match.applied : t.match.addedByHr}</span>}
              {d.applied && <button type="button" className="press-text text-small" onClick={() => put(d.job, false)}>{w.notApplied}</button>}
              {d.note && <span className="basis-full whitespace-pre-line break-words text-small"><span className="text-soft">{t.match.note}:</span> {d.note}</span>}
            </li>
          ))}
        </ul>
      )}
      {resume.history.length > 0 && (
        <details>
          <summary className="press-text w-fit cursor-pointer py-1.5 text-small">{w.history(resume.history.length)}</summary>
          <ol className="mb-2 space-y-1 border-l-2 border-line pl-4 text-small">
            {resume.history.map((e, i) => (
              <li key={i}>
                <time dateTime={e.at} className="text-soft">{time.format(new Date(e.at))}</time> · {title(e.job)} ·{" "}
                <span className={e.status ? `font-medium ${tone(e.status)}` : ""}>{e.status ? t.match.statuses[e.status] : w.takenOff}</span>
                {e.reason && ` · ${t.match.reasons[e.reason]}`}{e.actor === "assistant" && <span className="text-soft"> · {w.byList}</span>}
              </li>
            ))}
          </ol>
        </details>
      )}
      <select aria-label={w.addApplied} className="field mt-2 w-full" value="" onChange={(e) => e.target.value && put(e.target.value, true)}>
        <option value="">{w.addApplied}</option>
        {others.map((x) => <option key={x.id} value={x.id}>{x.title} ({x.id})</option>)}
      </select>
      {problem && <p role="alert" className="mt-2 text-no">{problem}</p>}
    </section>
  );
}

/** Dates on the page that the profile leaves out: HR would not know that a job is missing. */
function Unread({ jobs, onShow, onAdd }: { jobs: Resume["unread"]; onShow: (lines: number[]) => void; onAdd: (job: EditedJob) => void }) {
  const { t } = useWords();
  const date = useDate();
  return (
    <section className="mt-6 rounded-sheet border border-no px-5 py-4">
      <h2 className="font-semibold text-no">{t.resumes.unread(jobs.length)}</h2>
      <ul>
        {jobs.map((x) => (
          <li key={x.line} className="mt-2">
            {x.title && <span lang="en" className="font-medium">{x.title} </span>}
            <span>{date(x.start)} – {x.current ? t.resumes.now : date(x.end)}</span>
            <span className="flex flex-wrap gap-x-5 text-small">
              <button type="button" className="press-text py-1" onClick={() => onShow([x.line])}>{t.lines([x.line])}</button>
              <button type="button" className="press-text py-1" onClick={() => onAdd(asJob(x))}>{t.resumes.addToProfile}</button>
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Remove({ id }: { id: string }) {
  const { t } = useWords();
  const w = t.resumes;
  const { reload, reloadWaiting } = usePeople();
  const dialog = useRef<HTMLDialogElement>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const remove = async () => {
    setBusy(true);
    setProblem(null);
    try {
      await api.remove(id);
      reload();
      reloadWaiting();
      location.replace(address("resumes"));
    } catch (e) {
      setProblem(e instanceof ApiError && e.status === 409 ? w.beingRead : problemText(e, t, w.notRemoved));
      setBusy(false);
    }
  };
  return (
    <div className="mt-6 border-t border-line pb-8 pt-4">
      <button type="button" className="rounded-sm py-2 font-medium text-no underline-offset-4 hover:underline" onClick={() => dialog.current?.showModal()}>{w.remove}</button>
      <dialog ref={dialog} aria-labelledby="remove-title" className="m-auto max-w-lg rounded-sheet bg-paper p-6 text-ink shadow-sheet backdrop:bg-ink/30 sm:p-8">
        <h2 id="remove-title" className="text-lead font-semibold">{w.removeTitle(id)}</h2>
        <p className="mt-3">{w.removed}</p>
        <p className="mt-3">{w.remains}</p>
        {problem && <p role="alert" className="mt-3 text-no">{problem}</p>}
        <div className="mt-6 flex flex-wrap justify-end gap-3">
          <button type="button" autoFocus className="press-quiet" onClick={() => dialog.current?.close()}>{t.cancel}</button>
          <button type="button" className="press bg-no text-paper disabled:bg-line disabled:text-soft" disabled={busy} onClick={remove}>{w.removeNow}</button>
        </div>
      </dialog>
    </div>
  );
}

function useDate() {
  const { language } = useWords();
  // The resume's own calendar, so that a date can be compared with its line.
  const month = new Intl.DateTimeFormat(language === "th" ? "th-TH-u-ca-gregory" : "en-GB", { month: "short", year: "numeric", timeZone: "UTC" });
  return (x: string | null) => (!x ? "?" : /^\d{4}-\d{2}/.test(x) ? month.format(new Date(`${x.slice(0, 7)}-01T00:00:00Z`)) : x);
}

type Show = { marked: number[]; onShow: (lines: number[]) => void };

function Fact({ lines, marked, onShow, children, className }: Show & { lines: number[]; children: ReactNode; className: string }) {
  const on = lines.length > 0 && lines.join() === marked.join();
  return (
    <button type="button" aria-pressed={on} disabled={!lines.length} onClick={() => onShow(on ? [] : lines)}
      className={`text-left transition-colors duration-200 ${on ? "bg-pen-wash text-pen" : "enabled:hover:bg-pen-wash"} ${className}`}>{children}</button>
  );
}

function Part({ title, empty, children }: { title: string; empty: string | null; children: ReactNode }) {
  const id = useId();
  return (
    <section className="mt-9" aria-labelledby={id}>
      <h2 id={id} className="text-lead font-semibold">{title}</h2>
      {empty ? <p className="mt-2 text-soft">{empty}</p> : children}
    </section>
  );
}

/** `facts`: the jobs and degrees to show, as HR corrected them. The skills are always as read. */
function Profile({ profile, facts, has, names, ...show }: Show & { profile: Extraction; facts: Edits; has: Set<string>; names: Record<string, string> }) {
  const { t } = useWords();
  const w = t.resumes;
  const date = useDate();
  const none = (list: unknown[] | null) => (list === null ? w.notRead : list.length ? null : w.nothing);
  // An empty part is a miss, not an answer, when the resume has a section for it.
  const missed = (section: string, list: unknown[] | null) => (list?.length === 0 && has.has(section) ? w.unreadable : none(list));
  const row = "-mx-3 block w-[calc(100%+1.5rem)] rounded-lg px-3 py-2";

  const job = (x: Job, i: number) => (
    <li key={i}>
      <Fact lines={x.lines} {...show} className={row}>
        <span className="font-medium" lang={x.title ? "en" : undefined}>{x.title ?? w.noTitle}</span>
        {x.employer && <span lang="en" className="block">{x.employer}</span>}
        <span className="block text-small text-soft">{date(x.start)} – {x.current ? w.now : date(x.end)}</span>
      </Fact>
    </li>
  );
  const school = (x: Education, i: number) => (
    <li key={i}>
      <Fact lines={x.lines} {...show} className={row}>
        <span className="font-medium">{x.degree ? w.degrees[x.degree] : w.noDegree}</span>
        {x.field && <span lang="en" className="block">{x.field}</span>}
        <span className="block text-small text-soft"><span lang="en">{x.institution}</span> {x.end_year && (x.expected ? w.expected(x.end_year) : x.end_year)}</span>
      </Fact>
    </li>
  );
  const skills = (list: Skill[]) => (
    <ul className="mt-3 flex flex-wrap gap-2">
      {list.map((x) => (
        <li key={x.id}><Fact lines={x.lines} {...show} className="min-h-10 rounded-full border border-line px-4 py-1.5"><span lang="en">{names[x.id] ?? x.id}</span></Fact></li>
      ))}
    </ul>
  );
  const used = profile.skills.filter((x) => !x.listed_only);
  const listed = profile.skills.filter((x) => x.listed_only);
  return (
    <div>
      <p className="mt-1 text-soft">{w.hint}</p>
      <Part title={w.experience} empty={missed("experience", facts.experience.length ? facts.experience : profile.experience && [])}><ul className="mt-2">{facts.experience.map(job)}</ul></Part>
      <Part title={w.usedSkills} empty={none(used)}>{skills(used)}</Part>
      <Part title={w.listedSkills} empty={none(listed)}>{skills(listed)}</Part>
      <Part title={w.education} empty={missed("education", facts.education.length ? facts.education : profile.education && [])}><ul className="mt-2">{facts.education.map(school)}</ul></Part>
    </div>
  );
}
