import { type ReactNode, useEffect, useState } from "react";
import type { AskResult, Candidate, Mention, Nearby } from "./api-types";
import { AddToJob, ChooseJob, JobChoice } from "./AddToJob";
import { useWords } from "./i18n";
import { About, HideNames, Who } from "./people";
import { useOpenResume } from "./ResumeDrawer";
import { AllResumes, Failed } from "./Resumes";
import { address, type Route } from "./route";
import { problemText, questionOf, searchPool, useTask } from "./task";
import { Composer, DeskSide, Elapsed, isWide, More, Sheet, showDesk, Split, Writing } from "./ui";

/** One search of every resume: the question and how it was answered on the left, the people on the right. */
export function Ask({ route: { task: id } }: { route: Route }) {
  return id === null ? <AllResumes /> : <Search key={id} id={id} />;
}

function Search({ id }: { id: number }) {
  const { t } = useWords();
  const { task, lost: gone, busy: answering } = useTask(id);
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  const done = task?.status === "done" && task.kind === "ask" ? (task.result as AskResult) : null;
  const lost = gone || (task !== null && task.kind !== "ask");
  const failed = task?.status === "failed";
  const busy = sending || answering;
  const question = done?.question ?? questionOf(id);

  useEffect(() => {
    if (done && !isWide()) showDesk();
  }, [done !== null]);

  const ask = async (words: string, nearby = false) => {
    setSending(true);
    setProblem(null);
    try {
      await searchPool(words, nearby);
    } catch (e) {
      setText(words);
      setProblem(problemText(e, t));
    }
    setSending(false);
  };

  return (
    <Split label={t.ask.title}
      foot={<Composer label={t.ask.label} placeholder={t.ask.placeholder} send={t.ask.send} help={t.ask.english} min={3} max={300}
        value={text} onChange={setText} onSend={() => ask(text.trim())} blocked={busy} />}
      desk={
        <DeskSide label={t.ask.title}>
          {done ? <JobChoice><Found result={done} onAsk={ask} /></JobChoice> : busy ? <Sheet><Writing widths={[25, 90, 70]} /></Sheet> : null}
        </DeskSide>
      }>
      <a href={address("resumes")} className="press-text self-start py-2 text-small">{t.resumes.all}</a>
      <p className="pt-4 text-small text-soft">{t.ask.title}</p>
      <h1 lang={question ? "en" : undefined} className="break-words text-title font-semibold">{question || t.ask.title}</h1>
      {busy && (
        <div className="pt-4">
          <p role="status" className="text-soft">{task?.status === "queued" && task.ahead ? t.queued(task.ahead) : t.ask.searching}</p>
          <p className="text-small text-soft">{t.waitHint}</p>
          {task && <Elapsed since={task.created_at} />}
          <Writing />
        </div>
      )}
      {lost && <p role="alert" className="pt-6 text-no">{t.ask.lost}</p>}
      {failed && <div className="pt-4"><Failed text={t.taskFailed} onRetry={() => (question ? ask(question) : (location.hash = address("resumes")))} /></div>}
      {done && <How result={done} />}
      {problem && <p role="alert" className="pt-4 text-no">{problem}</p>}
    </Split>
  );
}

const QUOTES = 3;

/** One person, with the lines that name what was asked. */
function Person({ person: { resume, quotes } }: { person: Candidate }) {
  const { t } = useWords();
  const open = useOpenResume();
  return (
    <li className="py-5">
      <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-1.5">
        <div className="min-w-0">
          <h4><button type="button" className="press-text text-left text-lead" onClick={() => open({ resume, lines: quotes.map((q) => q.line) })}><Who id={resume} /></button></h4>
          <About id={resume} />
        </div>
        <AddToJob resume={resume} />
      </div>
      <ul className="mt-2 space-y-1">
        {quotes.slice(0, QUOTES).map((q, i) => (
          <li key={i}>
            <button type="button" onClick={() => open({ resume, lines: [q.line] })}
              className="-mx-3 block w-[calc(100%+1.5rem)] rounded-lg px-3 py-1.5 text-left transition-colors duration-200 hover:bg-pen-wash">
              <span lang="en">“{q.quote}”</span>
              <span className="ml-2 whitespace-nowrap text-small font-medium text-pen">{t.lines([q.line])}</span>
            </button>
          </li>
        ))}
      </ul>
      {quotes.length > QUOTES && (
        <button type="button" className="press-text py-1 text-small" onClick={() => open({ resume, lines: quotes.map((q) => q.line) })}>{t.ask.moreLines(quotes.length - QUOTES)}</button>
      )}
    </li>
  );
}

function Group({ title, note, people }: { title: string; note?: string; people: Candidate[] }) {
  if (!people.length) return null;
  return (
    <section className="mt-8">
      <h3 className="text-lead font-semibold">{title}</h3>
      {note && <p className="text-soft">{note}</p>}
      <More items={people} of={title}>
        {(shown) => <div className="mt-3"><Sheet><ul className="-my-5 divide-y divide-line">{shown.map((x) => <Person key={x.resume} person={x} />)}</ul></Sheet></div>}
      </More>
    </section>
  );
}

const at = (mentions: Mention[], place: Mention["place"]) => mentions.filter((x) => x.place === place);

function Mentions({ mentions }: { mentions: Mention[] }) {
  const w = useWords().t.ask;
  return (
    <>
      {(["work", "other", "learning"] as const).map((place) => {
        const people = at(mentions, place);
        return <Group key={place} title={w.places[place](people.length)} note={w.placeNotes[place]} people={people} />;
      })}
    </>
  );
}

const Nobody = ({ title, children }: { title: string; children: ReactNode }) => (
  <div className="mx-auto max-w-sm py-8 text-center">
    <h2 className="text-balance text-lead font-semibold">{title}</h2>
    <p className="mt-3 text-soft">{children}</p>
  </div>
);

const useTerms = () => {
  const { t } = useWords();
  return (x: Pick<AskResult, "terms" | "any_of">) => x.terms.join(x.any_of ? t.ask.or : t.ask.and);
};

/** What was asked besides the skills: nobody has to guess how the question was read. */
const useLimits = () => {
  const w = useWords().t.ask;
  return (x: AskResult) => [
    x.without.length > 0 && (x.without_at_work ? w.withoutAtWork : w.without)(x.without.join(w.or)),
    (x.min_years !== null || x.max_years !== null) && w.worked(x.min_years, x.max_years),
  ].filter(Boolean).join(" · ");
};

/** Nobody fits: what could be asked instead, and how many would fit then. HR chooses, nothing widens by itself. */
function Wider({ result: x, onAsk }: { result: AskResult; onAsk: (question: string, nearby?: boolean) => void }) {
  const w = useWords().t.ask;
  const terms = useTerms();
  const label = (n: Nearby) => (n.change === "years" ? w.anyYears : n.change === "without" ? w.alsoWith(x.without.join(w.or)) : n.change === "any" ? w.oneOf(terms(n)) : n.change === "related" ? w.related(terms(n)) : w.only(terms(n)));
  return (
    <section className="mt-6 rounded-sheet bg-paper px-6 py-5 text-left shadow-sheet">
      <h3 className="font-semibold">{w.wider}</h3>
      <ul className="mt-1">
        {x.nearby.map((n) => (
          <li key={n.question}><button type="button" className="press-text py-1.5 text-left" onClick={() => onAsk(n.question)}>{label(n)}</button> <span className="whitespace-nowrap text-small text-soft">{w.people(n.people)}</span></li>
        ))}
        <li className="mt-2 border-t border-line pt-2 first:mt-0 first:border-0"><button type="button" className="press-text py-1.5 text-left" onClick={() => onAsk(x.question, true)}>{w.closest}</button>
          <span className="block text-small text-soft">{w.closestNote}</span></li>
      </ul>
    </section>
  );
}

function Found({ result: x, onAsk }: { result: AskResult; onAsk: (question: string, nearby?: boolean) => void }) {
  const w = useWords().t.ask;
  const terms = useTerms()(x);
  const limits = useLimits()(x);
  if (x.method === "words") {
    const work = at(x.mentions, "work").length;
    const plain = x.mentions.filter((m) => m.place === null);
    const n = x.terms.length ? work + (x.at_work ? 0 : at(x.mentions, "other").length) : plain.length;
    const several = limits !== "" || x.terms.length > 1;
    const rest = x.mentions.length + x.unsure.length > 0;
    return (
      <>
        {n > 0 || rest ? <h2 className="text-title font-semibold">{!x.terms.length ? w.foundFit(n) : (x.at_work ? w.foundAtWork : w.foundAny)(n, terms)}</h2>
          : <Nobody title={several ? w.nobodyFits : w.noWord(terms)}>{several ? w.nobodyHint(x.pool) : w.noWordHint(x.pool)}</Nobody>}
        {(n > 0 || rest) && limits && <p className="mt-1">{limits}</p>}
        {n === 0 && <Wider result={x} onAsk={onAsk} />}
        {rest && <div className="mt-2 flex flex-wrap items-center justify-between gap-x-6"><ChooseJob /><HideNames /></div>}
        {plain.length > 0 && <Group title={w.fits} people={plain} />}
        <Mentions mentions={x.mentions} />
        <Group title={w.unsure(x.unsure.length)} note={w.unsureNote} people={x.unsure} />
        {x.left_out.length > 0 && (
          <details className="mt-8 border-t border-line pt-4">
            <summary className="press-text w-fit cursor-pointer py-1">{w.leftOut(x.left_out.length, x.without.join(w.or))}</summary>
            <Group title={w.leftOutTitle} note={w.leftOutNote} people={x.left_out} />
          </details>
        )}
      </>
    );
  }
  if (x.method === "near") return (
    <>
      <h2 className="text-title font-semibold">{w.nearTitle(x.answers.length)}</h2>
      <p className="mt-2 font-medium">{w.nearNote}</p>
      <div className="mt-2 flex flex-wrap items-center justify-between gap-x-6"><ChooseJob /><HideNames /></div>
      <Group title={w.nearest} people={x.answers} />
    </>
  );
  // A model read a part of the resumes: whoever it named is a start, never "everyone".
  const answered = new Set(x.answers.map((a) => a.resume));
  const others = x.mentions.filter((m) => !answered.has(m.resume));
  return (
    <>
      <h2 className="text-title font-semibold">{x.answers.length ? w.modelFound(x.answers.length) : w.modelNobody}</h2>
      <p className="mt-2 font-medium">{w.incomplete}</p>
      <div className="mt-2 flex flex-wrap items-center justify-between gap-x-6"><ChooseJob /><HideNames /></div>
      <Group title={w.modelNamed} people={x.answers} />
      {others.length > 0 && (
        <section className="mt-12 border-t border-line pt-8">
          <h2 className="text-title font-semibold">{w.othersNaming(others.length, terms)}</h2>
          <p className="mt-1 text-soft">{w.othersNote}</p>
          <Mentions mentions={others} />
        </section>
      )}
    </>
  );
}

/** Where the answer comes from, so that HR knows what it can miss. */
function How({ result: x }: { result: AskResult }) {
  const w = useWords().t.ask;
  const open = useOpenResume();
  const terms = useTerms()(x);
  const limits = useLimits()(x);
  if (x.method === "words") return (
    <div className="pt-4">
      <p role="status">{x.terms.length ? w.howWords(terms, x.pool) : w.howAll(x.pool)}</p>
      {limits && <p className="mt-3">{w.andAlso}: <span className="font-medium">{limits}</span></p>}
      <ul className="mt-3 list-disc space-y-1 pl-5 text-soft marker:text-soft">
        {(x.min_years !== null || x.max_years !== null) && <li>{w.yearsNote(x.terms.length > 0)}</li>}
        {x.without.length > 0 && <li>{w.withoutNote}</li>}
        {x.terms.length > 0 && <li>{w.otherWords}</li>}
      </ul>
    </div>
  );
  return (
    <div className="pt-4">
      <p role="status">{x.method === "near" ? w.howNear : w.howModel}</p>
      {x.searched.length > 0 && (
        <>
          <h2 className="mt-6 text-small text-soft">{x.method === "near" ? w.nearest : w.searched}</h2>
          <ul className="mt-1">
            {x.searched.map((id) => <li key={id}><button type="button" className="press-text py-1 text-left" onClick={() => open({ resume: id })}><Who id={id} /></button></li>)}
          </ul>
        </>
      )}
    </div>
  );
}
