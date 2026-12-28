import { type ReactNode, useEffect, useState } from "react";
import type { AskResult, Candidate, Mention } from "./api-types";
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

  const ask = async (words: string) => {
    setSending(true);
    setProblem(null);
    try {
      await searchPool(words);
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
          {done ? <Found result={done} onAsk={ask} /> : busy ? <Sheet><Writing widths={[25, 90, 70]} /></Sheet> : null}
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
      <h4><button type="button" className="press-text text-left text-lead" onClick={() => open({ resume, lines: quotes.map((q) => q.line) })}><Who id={resume} /></button></h4>
      <About id={resume} />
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
  <div className="m-auto max-w-sm py-16 text-center">
    <p className="text-balance text-lead font-semibold">{title}</p>
    <p className="mt-3 text-soft">{children}</p>
  </div>
);

const useTerms = () => {
  const { t } = useWords();
  return (x: AskResult) => x.terms.join(x.any_of ? t.ask.or : t.ask.and);
};

function Found({ result: x, onAsk }: { result: AskResult; onAsk: (question: string) => void }) {
  const w = useWords().t.ask;
  const terms = useTerms()(x);
  if (x.method === "words") {
    if (!x.mentions.length) return (
      <Nobody title={w.noWord(terms)}>
        {w.noWordHint(x.pool)}
        {x.terms.length > 1 && (
          <span className="mt-4 block">{w.askOne}
            {x.terms.map((name) => <button key={name} type="button" className="press-text mx-auto block py-1" onClick={() => onAsk(`Who has used ${name}${x.at_work ? " at work" : ""}?`)}>{name}</button>)}
          </span>
        )}
      </Nobody>
    );
    const work = at(x.mentions, "work").length;
    return (
      <>
        <h2 className="text-title font-semibold">{x.at_work ? w.foundAtWork(work, terms) : w.foundAny(work + at(x.mentions, "other").length, terms)}</h2>
        <HideNames />
        <Mentions mentions={x.mentions} />
      </>
    );
  }
  // A model read a part of the resumes: whoever it named is a start, never "everyone".
  const answered = new Set(x.answers.map((a) => a.resume));
  const others = x.mentions.filter((m) => !answered.has(m.resume));
  return (
    <>
      <h2 className="text-title font-semibold">{x.answers.length ? w.modelFound(x.answers.length) : w.modelNobody}</h2>
      <p className="mt-2 font-medium">{w.incomplete}</p>
      <HideNames />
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
  return (
    <div className="pt-4">
      <p role="status">{x.method === "words" ? w.howWords(terms, x.pool) : w.howModel}</p>
      {x.method === "words" && <p className="mt-3 text-soft">{w.otherWords}</p>}
      {x.searched.length > 0 && (
        <>
          <h2 className="mt-6 text-small text-soft">{w.searched}</h2>
          <ul className="mt-1">
            {x.searched.map((id) => <li key={id}><button type="button" className="press-text py-1 text-left" onClick={() => open({ resume: id })}><Who id={id} /></button></li>)}
          </ul>
        </>
      )}
    </div>
  );
}
