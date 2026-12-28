import { type KeyboardEvent, useEffect, useId, useState } from "react";
import { api } from "./api";
import type { JobItem, JobPosting, Needs, Personal } from "./api-types";
import { useWords } from "./i18n";
import { problemText } from "./task";
import { eitherOf } from "./ui";

const NONE: Needs = { required: [], preferred: [], min_years: null, max_years: null, min_degree: null, fields: [] };
export const DEGREES = ["high_school", "vocational", "bachelor", "master", "phd"] as const;

/** Skills by name, one at a time. Any word is allowed; the known ones are suggested. */
function Skills({ label, value, known, onChange, add: hint }: { label: string; value: string[]; known: string[]; onChange: (x: string[]) => void; add?: string }) {
  const { t } = useWords();
  const id = useId();
  const [text, setText] = useState("");
  const add = () => {
    const more = text.split(",").map((x) => x.trim()).filter((x, i, all) => x && all.indexOf(x) === i && !value.some((v) => v.toLowerCase() === x.toLowerCase()));
    if (more.length) onChange([...value, ...more]);
    setText("");
  };
  const onKey = (e: KeyboardEvent) => {
    if ((e.key === "Enter" || e.key === ",") && !e.nativeEvent.isComposing) {
      e.preventDefault();
      add();
    }
  };
  return (
    <div>
      <label htmlFor={id} className="text-small text-soft">{label}</label>
      {value.length > 0 && (
        <ul className="mb-2 mt-1 flex flex-wrap gap-2">
          {value.map((x) => (
            <li key={x}>
              <button type="button" aria-label={t.match.removeSkill(x)} onClick={() => onChange(value.filter((v) => v !== x))}
                className="min-h-10 rounded-full border border-line px-4 text-small transition-colors duration-200 hover:border-no hover:text-no">{eitherOf(x, t)} <span aria-hidden="true">✕</span></button>
            </li>
          ))}
        </ul>
      )}
      {/* Leaving the field adds what was typed: nothing that HR wrote is dropped without a word. */}
      <input id={id} value={text} list={`${id}-known`} maxLength={60} placeholder={hint ?? t.match.addSkill} className="field w-full"
        onChange={(e) => setText(e.target.value)} onKeyDown={onKey} onBlur={add} />
      <datalist id={`${id}-known`}>{known.map((x) => <option key={x} value={x} />)}</datalist>
    </div>
  );
}

/** A posting that asks for a sex or an age: HR should see it before anybody else does. */
export function PersonalNote({ items }: { items: Personal[] }) {
  const w = useWords().t.match.personal;
  if (!items.length) return null;
  const kinds = (["sex", "age"] as const).filter((k) => items.some((x) => x.kind === k)).map((k) => w.kinds[k]);
  return (
    <div role="note" className="mt-4 rounded-sheet border border-no px-4 py-3">
      <p className="font-medium text-no">{w.title(kinds.join(w.and))}</p>
      <ul className="mt-1">{[...new Set(items.map((x) => x.text))].map((x) => <li key={x} className="break-words text-small">“{x.replace(/^[-•*]\s*/, "")}”</li>)}</ul>
      <p className="mt-2 text-small text-soft">{w.advice}</p>
    </div>
  );
}

const number = (x: string) => (x === "" ? null : Number(x));

export function JobForm({ job, onDone, onCancel }: { job?: JobPosting; onDone: (job: JobPosting) => void; onCancel: () => void }) {
  const { t } = useWords();
  const w = t.match;
  const [title, setTitle] = useState(job?.title ?? "");
  const [text, setText] = useState(job?.text ?? "");
  const [openings, setOpenings] = useState(job?.openings ?? null);
  const [state, setState] = useState<JobItem["state"]>(job?.state ?? "open");
  const [needs, setNeeds] = useState<Needs | null>(job?.needs ?? null);       // null: the posting was not read yet
  const [personal, setPersonal] = useState<Personal[]>(job?.personal ?? []);
  const [known, setKnown] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => void api.skills().then(setKnown, () => {}), []);

  const change = (x: Partial<Needs>) => setNeeds((old) => ({ ...(old ?? NONE), ...x }));
  const run = async (work: () => Promise<void>) => {
    setBusy(true);
    setProblem(null);
    try {
      await work();
    } catch (e) {
      setProblem(problemText(e, t, t.saveFailed));
    }
    setBusy(false);
  };
  const read = () => run(async () => {
    const found = await api.readPosting(text);
    setNeeds(found.needs);
    setPersonal(found.personal);
    if (found.title) setTitle((old) => old.trim() || found.title!);             // never over what HR typed
  });
  const save = () => run(async () => {
    const body = { title: title.trim(), text: text.trim(), needs: needs!, state, openings };
    onDone(await (job ? api.changeJob(job.id, body) : api.newJob(body)));
  });
  const longEnough = text.trim().length >= 20;
  const years = needs && needs.min_years !== null && needs.max_years !== null && needs.min_years > needs.max_years;
  return (
    <form className="space-y-5 pb-8" onSubmit={(e) => { e.preventDefault(); if (needs) save(); else read(); }}>
      <label className="block"><span className="text-small text-soft">{w.postingText}</span>
        <textarea className="field max-h-96 min-h-48 w-full" required minLength={20} maxLength={20000} value={text} onChange={(e) => setText(e.target.value)} /></label>
      <button type="button" className={needs ? "press-text py-2" : "press-main"} disabled={busy || !longEnough} onClick={read}>{needs ? w.readAgain : w.readPosting}</button>
      <PersonalNote items={personal.filter((x) => text.includes(x.text))} />
      {!needs && !longEnough && <p className="text-small text-soft">{w.pasteFirst}</p>}
      <label className="block"><span className="text-small text-soft">{w.jobTitle}</span>
        <input className="field w-full" required minLength={2} maxLength={120} value={title} onChange={(e) => setTitle(e.target.value)} /></label>
      <div className="flex flex-wrap gap-4">
        <label><span className="block text-small text-soft">{w.openings}</span>
          <input type="number" min={1} max={999} step={1} className="field w-40" placeholder={w.openingsNone} value={openings ?? ""} onChange={(e) => setOpenings(number(e.target.value))} /></label>
        <label><span className="block text-small text-soft">{w.jobState}</span>
          <select className="field" value={state} onChange={(e) => setState(e.target.value as JobItem["state"])}>
            {(["draft", "open", "closed"] as const).map((x) => <option key={x} value={x}>{w.states[x]}</option>)}
          </select></label>
      </div>
      {needs && (
        <fieldset className="space-y-5 border-t border-line pt-5">
          <legend className="sr-only">{w.needs}</legend>
          <p className="font-medium">{w.checkNeeds}</p>
          <p className="text-small text-soft">{w.eitherHint}</p>
          <Skills label={w.required} value={needs.required} known={known} onChange={(required) => change({ required })} />
          <Skills label={w.preferred} value={needs.preferred} known={known} onChange={(preferred) => change({ preferred })} />
          <div className="flex flex-wrap gap-4">
            <label><span className="block text-small text-soft">{w.minYears}</span>
              <input type="number" min={0} max={50} step={0.5} className="field w-32" value={needs.min_years ?? ""} onChange={(e) => change({ min_years: number(e.target.value) })} /></label>
            <label><span className="block text-small text-soft">{w.maxYears}</span>
              <input type="number" min={0} max={50} step={0.5} className="field w-32" value={needs.max_years ?? ""} onChange={(e) => change({ max_years: number(e.target.value) })} /></label>
            <label><span className="block text-small text-soft">{w.minDegree}</span>
              <select className="field" value={needs.min_degree ?? ""} onChange={(e) => change({ min_degree: (e.target.value || null) as Needs["min_degree"] })}>
                <option value="">{w.anyDegree}</option>
                {DEGREES.map((x) => <option key={x} value={x}>{t.resumes.degrees[x]}</option>)}
              </select></label>
          </div>
          <Skills label={`${w.fields} (${w.fieldsNote})`} add={w.addField} value={needs.fields} known={[]} onChange={(fields) => change({ fields })} />
          {years && <p role="alert" className="text-no">{w.yearsWrong}</p>}
        </fieldset>
      )}
      {problem && <p role="alert" className="text-no">{problem}</p>}
      <div className="flex flex-wrap gap-3">
        {needs && <button type="submit" className="press-main" disabled={busy || !!years}>{t.save}</button>}
        <button type="button" className="press-quiet" onClick={onCancel}>{t.cancel}</button>
      </div>
    </form>
  );
}
