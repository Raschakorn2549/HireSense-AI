import { useEffect, useState } from "react";
import { api } from "./api";
import type { AskResult } from "./api-types";
import { useWords } from "./i18n";
import { useOpenResume } from "./ResumeDrawer";
import { Failed } from "./Resumes";
import { address, type Route } from "./route";
import { problemText, useTask } from "./task";
import { Composer, DeskSide, EmptyDesk, Examples, isWide, Opening, Sheet, showDesk, Split, Writing } from "./ui";

export function Ask({ route: { task: id } }: { route: Route }) {
  const { t } = useWords();
  const open = useOpenResume();
  const { task, lost: gone, busy: answering } = useTask(id);
  const [text, setText] = useState("");
  const [asked, setAsked] = useState("");          // the API tells the question only with the answer
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  const done = task?.status === "done" && task.kind === "ask" ? (task.result as AskResult) : null;
  const lost = gone || (task !== null && task.kind !== "ask");
  const failed = task?.status === "failed";
  const busy = sending || answering;
  const question = done?.question ?? asked;

  useEffect(() => {
    if (done && !isWide()) showDesk();
  }, [done !== null]);

  const ask = async (words: string) => {
    setSending(true);
    setProblem(null);
    setAsked(words);
    setText("");
    try {
      location.hash = address("ask", null, (await api.ask(words)).task);
    } catch (e) {
      setText(words);
      setProblem(problemText(e, t));
    }
    setSending(false);
  };

  return (
    <Split label={t.nav.ask}
      foot={<Composer label={t.ask.label} placeholder={t.ask.placeholder} send={t.ask.send} help={t.ask.english} min={3} max={300}
        value={text} onChange={setText} onSend={() => ask(text.trim())} blocked={busy} />}
      desk={
        <DeskSide label={t.nav.ask}>
          {done && done.answers.length > 0 ? (
            <>
              <h2 className="text-title font-semibold">{t.ask.found(done.answers.length)}</h2>
              <ul className="mt-6 space-y-5">
                {done.answers.map((x) => (
                  <li key={x.resume}>
                    <Sheet>
                      <h3><button type="button" className="press-text text-lead" onClick={() => open({ resume: x.resume })}>{x.resume}</button></h3>
                      <ul className="mt-3 space-y-1">
                        {x.quotes.map((q, i) => (
                          <li key={i}>
                            <button type="button" onClick={() => open({ resume: x.resume, lines: [q.line] })}
                              className="-mx-3 block w-[calc(100%+1.5rem)] rounded-lg px-3 py-2 text-left transition-colors duration-200 hover:bg-pen-wash">
                              <span lang="en">“{q.quote}”</span>
                              <span className="ml-2 whitespace-nowrap text-small font-medium text-pen">{t.lines([q.line])}</span>
                            </button>
                          </li>
                        ))}
                      </ul>
                    </Sheet>
                  </li>
                ))}
              </ul>
            </>
          ) : done ? (
            <div className="m-auto max-w-sm py-16 text-center">
              <p className="text-balance text-lead font-semibold">{t.ask.nobody}</p>
              <p className="mt-3 text-soft">{t.ask.nobodyHint}</p>
            </div>
          ) : busy ? (
            <Sheet><Writing widths={[25, 90, 70]} /></Sheet>
          ) : <EmptyDesk>{t.ask.emptyDesk}</EmptyDesk>}
        </DeskSide>
      }>
      {id === null && !sending ? (
        <Opening title={t.ask.title} text={t.ask.text}>
          <Examples items={t.ask.examples.map((x) => ({ label: x, onChoose: () => ask(x) }))} />
        </Opening>
      ) : (
        <>
          <a href={address("ask")} className="press-text self-end py-2 text-small">{t.ask.again}</a>
          {question && <h1 lang="en" className="break-words pt-6 text-title font-semibold">{question}</h1>}
          {busy && (
            <div className="pt-4">
              <p role="status" className="text-soft">{task?.status === "queued" && task.ahead ? t.queued(task.ahead) : t.ask.searching}</p>
              <p className="text-small text-soft">{t.waitHint}</p>
              <Writing />
            </div>
          )}
          {lost && <p role="alert" className="pt-6 text-no">{t.ask.lost}</p>}
          {failed && <div className="pt-4"><Failed text={t.taskFailed} onRetry={() => (question ? ask(question) : (location.hash = address("ask")))} /></div>}
          {done && (
            <div className="pt-4">
              <p role="status" className="sr-only">{done.answers.length ? t.ask.found(done.answers.length) : t.ask.nobody}</p>
              <h2 className="text-small text-soft">{t.ask.searched}</h2>
              <p className="mt-1 flex flex-wrap gap-x-4 gap-y-1">
                {done.searched.map((x) => <button key={x} type="button" className="press-text" onClick={() => open({ resume: x })}>{x}</button>)}
              </p>
              <p className="mt-6 text-small text-soft">{t.ask.limit}</p>
            </div>
          )}
        </>
      )}
      {problem && <p role="alert" className="pt-4 text-no">{problem}</p>}
    </Split>
  );
}
