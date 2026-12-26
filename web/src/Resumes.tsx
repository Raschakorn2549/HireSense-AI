import { type DragEvent, type ReactNode, useCallback, useEffect, useId, useRef, useState } from "react";
import { api, ApiError } from "./api";
import type { Education, Extraction, Job, Resume, ResumeItem, Skill } from "./api-types";
import { useWords } from "./i18n";
import { useOpenResume } from "./ResumeDrawer";
import { address, type Route } from "./route";
import { problemText, useTask } from "./task";
import { DeskSide, EmptyDesk, isWide, Opening, ResumeLines, Sheet, Split, Writing } from "./ui";

const MAX_BYTES = 5 * 1024 * 1024;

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
    const why = ([["not a PDF", errors.type], ["pages", errors.pages], ["cannot be opened", errors.damaged], ["no resume text", errors.empty]])
      .find(([words]) => e.message.includes(words));
    return { text: why?.[1] ?? errors.other };
  };
}

function Upload() {
  const { t } = useWords();
  const explain = useUploadProblem();
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState<{ text: string; stored?: string } | null>(null);

  const add = async (file: File | undefined) => {
    if (!file || sending) return;
    setProblem(null);
    if (file.size > MAX_BYTES) return setProblem({ text: t.resumes.errors.size });
    setSending(true);
    try {
      const { resume, task } = await api.upload(file);
      location.hash = address("resumes", resume, task);
    } catch (e) {
      setProblem(explain(e));
      setSending(false);
    }
  };
  const drop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    add(e.dataTransfer.files[0]);
  };
  return (
    <div className="mt-10">
      <div onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={drop}
        className={`flex flex-wrap items-center justify-between gap-4 rounded-field px-6 py-6 transition-colors duration-200 ${over ? "bg-pen-wash" : "bg-desk"}`}>
        <p role="status" className="font-medium">{sending ? t.resumes.sending : t.resumes.drop}</p>
        <input ref={input} type="file" accept="application/pdf,.pdf" className="hidden" aria-label={t.resumes.choose}
          onChange={(e) => { add(e.target.files?.[0]); e.target.value = ""; }} />
        <button type="button" className="press-main" disabled={sending} onClick={() => input.current?.click()}>{t.resumes.choose}</button>
      </div>
      <p className="mt-3 px-6 text-small text-soft">{t.resumes.limits}</p>
      {problem && (
        <p role="alert" className="mt-3 px-6 text-no">
          {problem.text} {problem.stored && <a className="press-text ml-1" href={address("resumes", problem.stored)}>{t.resumes.errors.open(problem.stored)}</a>}
        </p>
      )}
    </div>
  );
}

function AllResumes() {
  const { t } = useWords();
  const [items, setItems] = useState<ResumeItem[] | "failed" | null>(null);
  const [words, setWords] = useState("");
  const load = useCallback(() => {
    setItems(null);
    api.resumes().then(setItems, () => setItems("failed"));
  }, []);
  useEffect(load, [load]);

  const all = Array.isArray(items) ? items : [];
  const wanted = words.trim().toLowerCase();
  const shown = all.filter((x) => `${x.id} ${x.source}`.toLowerCase().includes(wanted));
  const uploads = shown.filter((x) => x.origin === "upload");
  return (
    <Split label={t.nav.resumes} desk={
      <DeskSide label={t.resumes.title}>
        {items === null && <Writing widths={[60, 80, 40]} />}
        {items === "failed" && <Failed onRetry={load} />}
        {Array.isArray(items) && !items.length && <EmptyDesk>{t.resumes.empty}</EmptyDesk>}
        {all.length > 0 && (
          <>
            <div className="flex flex-wrap items-center justify-between gap-4">
              <h2 className="text-title font-semibold" role="status">{t.resumes.count(shown.length)}</h2>
              <input type="search" value={words} onChange={(e) => setWords(e.target.value)} aria-label={t.resumes.find} placeholder={t.resumes.find}
                className="min-h-12 w-full rounded-full border border-line bg-paper px-5 outline-none transition-colors duration-200 placeholder:text-soft focus:border-pen sm:w-72" />
            </div>
            {!shown.length && <p className="py-10 text-soft">{t.resumes.none}</p>}
            {uploads.length > 0 && (
              <ul className="mt-6 divide-y divide-line">
                {uploads.map((x) => (
                  <li key={x.id}>
                    <a href={address("resumes", x.id)} className="flex items-baseline gap-5 py-3 transition-colors duration-200 hover:text-pen">
                      <span className="font-medium">{x.id}</span><span className="truncate text-soft">{x.source}</span>
                    </a>
                  </li>
                ))}
              </ul>
            )}
            <ul className="mt-6 grid grid-cols-[repeat(auto-fill,minmax(6.5rem,1fr))] gap-2">
              {shown.filter((x) => x.origin !== "upload").map((x) => (
                <li key={x.id}>
                  <a href={address("resumes", x.id)}
                    className="flex h-20 flex-col justify-between rounded-sheet bg-paper px-3 py-2 font-medium transition duration-200 ease-settle hover:-translate-y-0.5 hover:text-pen hover:shadow-sheet">
                    {x.id}
                    {x.has_profile && <span className="text-small font-normal text-soft">{t.resumes.read}</span>}
                  </a>
                </li>
              ))}
            </ul>
          </>
        )}
      </DeskSide>
    }>
      <Opening title={t.resumes.title} text={t.resumes.text}><Upload /></Opening>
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
      <h1 className="mt-6 text-hero font-semibold tracking-tight">{id}</h1>
      {it?.origin === "upload" && <p className="break-words text-soft">{it.source}</p>}
      {resume === "missing" && <p role="alert" className="mt-4 text-no">{t.resumes.missing(id)}</p>}
      {resume === "failed" && <Failed onRetry={load} />}
      {it && busy && (
        <div className="mt-8">
          <p role="status">{task?.status === "queued" && task.ahead ? t.queued(task.ahead) : t.resumes.reading}</p>
          <p className="text-small text-soft">{t.waitHint}</p>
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
      {it?.profile && !busy && <Profile profile={it.profile} names={it.skill_names} marked={marked} onShow={show} />}
    </Split>
  );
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

function Profile({ profile, names, ...show }: Show & { profile: Extraction; names: Record<string, string> }) {
  const { t, language } = useWords();
  const w = t.resumes;
  // The resume's own calendar, so that a date can be compared with its line.
  const month = new Intl.DateTimeFormat(language === "th" ? "th-TH-u-ca-gregory" : "en-GB", { month: "short", year: "numeric", timeZone: "UTC" });
  const date = (x: string | null) => (!x ? "?" : /^\d{4}-\d{2}/.test(x) ? month.format(new Date(`${x.slice(0, 7)}-01T00:00:00Z`)) : x);
  const none = (list: unknown[] | null) => (list === null ? w.notRead : list.length ? null : w.nothing);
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
    <div className="pb-8">
      <p className="mt-3 text-soft">{w.hint}</p>
      <Part title={w.experience} empty={none(profile.experience)}><ul className="mt-2">{profile.experience?.map(job)}</ul></Part>
      <Part title={w.usedSkills} empty={none(used)}>{skills(used)}</Part>
      <Part title={w.listedSkills} empty={none(listed)}>{skills(listed)}</Part>
      <Part title={w.education} empty={none(profile.education)}><ul className="mt-2">{profile.education?.map(school)}</ul></Part>
    </div>
  );
}
