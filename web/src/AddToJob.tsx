import { createContext, type ReactNode, useContext, useEffect, useState } from "react";
import { api } from "./api";
import type { JobItem } from "./api-types";
import { useWords } from "./i18n";
import { usePeople } from "./people";
import { reviewing } from "./route";
import { problemText } from "./task";

// The job that people found by a search go to: the one HR looked at last, until another is chosen.
const KEY = "job";
export const rememberJob = (id: string) => sessionStorage.setItem(KEY, id);

const Context = createContext<{ jobs: JobItem[]; job: JobItem | undefined; choose: (id: string) => void }>({ jobs: [], job: undefined, choose: () => {} });

export function JobChoice({ children }: { children: ReactNode }) {
  const [jobs, setJobs] = useState<JobItem[]>([]);
  const [id, setId] = useState(() => sessionStorage.getItem(KEY) ?? "");
  useEffect(() => void api.jobs().then((all) => setJobs(all.filter((x) => x.state !== "closed")), () => {}), []);
  const choose = (next: string) => {
    rememberJob(next);
    setId(next);
  };
  return <Context.Provider value={{ jobs, job: jobs.find((x) => x.id === id), choose }}>{children}</Context.Provider>;
}

export function ChooseJob() {
  const w = useWords().t.ask;
  const { jobs, job, choose } = useContext(Context);
  if (!jobs.length) return null;
  return (
    <label className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2 text-small">{w.addTo}
      <select className="field max-w-full py-1.5 text-small" value={job?.id ?? ""} onChange={(e) => choose(e.target.value)}>
        <option value="">{w.chooseJob}</option>
        {jobs.map((x) => <option key={x.id} value={x.id}>{x.title} ({x.id})</option>)}
      </select>
    </label>
  );
}

/** Makes one person a candidate of the chosen job, or says where they stand in it already. */
export function AddToJob({ resume }: { resume: string }) {
  const { t } = useWords();
  const w = t.ask;
  const { job } = useContext(Context);
  const { people, reload } = usePeople();
  const [busy, setBusy] = useState(false);
  const [added, setAdded] = useState<string | null>(null);         // the job, while it can be undone here
  const [problem, setProblem] = useState<string | null>(null);
  if (!job) return null;
  const known = people.get(resume)?.decisions.find((x) => x.job === job.id);
  const status = known?.status ?? (added === job.id ? "new" : null);
  const put = async (on: boolean) => {
    setBusy(true);
    setProblem(null);
    try {
      await api.decide(job.id, resume, { applied: false, status: on ? "new" : null });
      setAdded(on ? job.id : null);
      reload();
    } catch (e) {
      setProblem(problemText(e, t, t.saveFailed));
    }
    setBusy(false);
  };
  return (
    <div className="text-small">
      {status ? (
        <p role="status" className="flex flex-wrap gap-x-3 py-1.5">
          <a className="press-text" aria-label={`${w.standsIn(job.title, t.match.statuses[status])} ${resume}`} href={reviewing(job.id, null, resume)}>{w.standsIn(job.title, t.match.statuses[status])}</a>
          {added === job.id && status === "new" && <button type="button" className="press-text" disabled={busy} onClick={() => put(false)}>{t.match.undo}</button>}
        </p>
      ) : (
        <button type="button" disabled={busy} aria-label={`${w.add(job.title)} ${resume}`} onClick={() => put(true)}
          className="min-h-10 rounded-full border border-pen px-3.5 font-medium text-pen transition-colors duration-200 hover:bg-pen-wash sm:min-h-8">{w.add(job.title)}</button>
      )}
      {problem && <p role="alert" className="text-no">{problem}</p>}
    </div>
  );
}
