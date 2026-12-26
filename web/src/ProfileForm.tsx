import { type ReactNode, useState } from "react";
import { api } from "./api";
import type { EditedEducation, EditedJob, Edits, Resume, UnreadJob } from "./api-types";
import { useWords } from "./i18n";
import { DEGREES } from "./JobForm";
import { problemText } from "./task";

/** What is shown as the profile's jobs and degrees now: HR's correction, else what was read. */
export const current = (r: Resume): Edits =>
  r.edits ?? { experience: r.profile?.experience ?? [], education: r.profile?.education ?? [] };

export const asJob = ({ title, start, end, current: now, line }: UnreadJob): EditedJob => ({ title, employer: null, start, end, current: now, lines: [line] });

const MONTH = "(19|20)\\d{2}(-(0[1-9]|1[0-2]))?";
const orNull = (x: string) => (x.trim() ? x : null);

function Text({ label, value, onChange, ...rest }: { label: string; value: string | null; onChange: (x: string | null) => void; pattern?: string; placeholder?: string; disabled?: boolean; title?: string }) {
  return (
    <label className="block min-w-0 flex-1 basis-44"><span className="text-small text-soft">{label}</span>
      <input className="field w-full disabled:bg-desk disabled:text-soft" maxLength={200} value={value ?? ""} onChange={(e) => onChange(orNull(e.target.value))} {...rest} /></label>
  );
}

const Tick = ({ label, checked, onChange }: { label: string; checked: boolean; onChange: (x: boolean) => void }) => (
  <label className="flex cursor-pointer items-center gap-2 py-2"><input type="checkbox" className="size-4 accent-pen" checked={checked} onChange={(e) => onChange(e.target.checked)} />{label}</label>
);

function List<T>({ title, items, empty, add, onChange, children }: { title: string; items: T[]; empty: T; add: string; onChange: (x: T[]) => void; children: (x: T, put: (x: Partial<T>) => void) => ReactNode }) {
  const { t } = useWords();
  return (
    <fieldset className="mt-8">
      <legend className="text-lead font-semibold">{title}</legend>
      {items.map((x, i) => (
        <div key={i} className="mt-4 space-y-3 border-b border-line pb-5">
          {children(x, (part) => onChange(items.map((old, j) => (j === i ? { ...old, ...part } : old))))}
          <button type="button" className="press-text py-1 text-small" onClick={() => onChange(items.filter((_, j) => j !== i))}>{t.resumes.removeItem}</button>
        </div>
      ))}
      <button type="button" className="press-text mt-3 py-2" onClick={() => onChange([...items, empty])}>{add}</button>
    </fieldset>
  );
}

export function ProfileForm({ resume, extra, onDone, onCancel }: { resume: Resume; extra: EditedJob | null; onDone: (r: Resume) => void; onCancel: () => void }) {
  const { t } = useWords();
  const w = t.resumes;
  const [edits, setEdits] = useState<Edits>(() => {
    const now = current(resume);
    return extra ? { ...now, experience: [extra, ...now.experience] } : now;
  });
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const save = async () => {
    setBusy(true);
    setProblem(null);
    try {
      onDone(await api.correct(resume.id, edits));
    } catch (e) {
      setProblem(problemText(e, t, t.saveFailed));
      setBusy(false);
    }
  };
  const date = { pattern: MONTH, placeholder: "2024-05", title: w.dateHint };
  return (
    <form className="pb-8" onSubmit={(e) => { e.preventDefault(); save(); }}>
      <p className="mt-6">{w.editNote}</p>
      <List<EditedJob> title={w.experience} items={edits.experience} add={w.addJob} onChange={(experience) => setEdits({ ...edits, experience })}
        empty={{ title: null, employer: null, start: null, end: null, current: false, lines: [] }}>
        {(x, put) => (
          <>
            <div className="flex flex-wrap gap-3">
              <Text label={w.jobTitle} value={x.title} onChange={(title) => put({ title })} />
              <Text label={w.employer} value={x.employer} onChange={(employer) => put({ employer })} />
            </div>
            <div className="flex flex-wrap gap-3">
              <Text label={w.start} value={x.start} onChange={(start) => put({ start })} {...date} />
              <Text label={w.end} value={x.current ? null : x.end} disabled={x.current} onChange={(end) => put({ end })} {...date} />
            </div>
            <Tick label={w.stillThere} checked={x.current} onChange={(now) => put(now ? { current: true, end: null } : { current: false })} />
          </>
        )}
      </List>
      <List<EditedEducation> title={w.education} items={edits.education} add={w.addSchool} onChange={(education) => setEdits({ ...edits, education })}
        empty={{ degree: null, field: null, institution: null, end_year: null, expected: false, lines: [] }}>
        {(x, put) => (
          <>
            <div className="flex flex-wrap gap-3">
              <label className="block min-w-0 flex-1 basis-44"><span className="text-small text-soft">{w.degree}</span>
                <select className="field w-full" value={x.degree ?? ""} onChange={(e) => put({ degree: (e.target.value || null) as EditedEducation["degree"] })}>
                  <option value="">{w.noDegree}</option>
                  {DEGREES.map((d) => <option key={d} value={d}>{w.degrees[d]}</option>)}
                </select></label>
              <Text label={w.field} value={x.field} onChange={(field) => put({ field })} />
            </div>
            <div className="flex flex-wrap gap-3">
              <Text label={w.institution} value={x.institution} onChange={(institution) => put({ institution })} />
              <label className="block min-w-0 flex-1 basis-44"><span className="text-small text-soft">{w.endYear}</span>
                <input type="number" min={1900} max={2100} className="field w-full" value={x.end_year ?? ""} onChange={(e) => put({ end_year: e.target.value ? Number(e.target.value) : null })} /></label>
            </div>
            <Tick label={w.notFinished} checked={x.expected} onChange={(expected) => put({ expected })} />
          </>
        )}
      </List>
      <p className="mt-4 text-small text-soft">{w.dateHint}</p>
      {problem && <p role="alert" className="mt-4 text-no">{problem}</p>}
      <div className="mt-6 flex flex-wrap gap-3">
        <button type="submit" className="press-main" disabled={busy}>{t.save}</button>
        <button type="button" className="press-quiet" onClick={onCancel}>{t.cancel}</button>
      </div>
    </form>
  );
}
