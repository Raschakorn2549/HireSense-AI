import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "../api";
import type { Done, LetterRequest, Task, Thread, ThreadItem } from "../api-types";
import { useWords } from "../i18n";
import { useName, usePeople } from "../people";
import { address, type Route } from "../route";
import { Composer, Examples, Opening, showDesk, Split } from "../ui";
import { Conversation } from "./Conversation";
import { Desk } from "./Desk";

const asked = (thread: Thread | null) => thread?.messages.filter((x) => x.role === "user").length ?? 0;

/** Letters and lists that wait in other conversations: nobody should have to open each one to find them. */
function Waiting({ but }: { but: string | null }) {
  const { t } = useWords();
  const name = useName();
  const others = usePeople().waiting.filter((x) => x.thread !== but);
  if (!others.length) return null;
  return (
    <section className="mt-3 rounded-sheet border border-pen px-5 py-3">
      <h2 className="font-semibold">{but ? t.waitingElsewhere : t.waitingHere}</h2>
      <ul>
        {others.map((x) => (
          <li key={x.thread}>
            <a href={address("assistant", x.thread)} className="press-text block py-1.5">
              {x.actions.map((a) => (a.kind === "send_email" ? t.emailTo(name(String(a.args.to)) ?? String(a.args.to)) : t.shortlistFor(String(a.args.job)))).join(", ")}
            </a>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** The thread in the address bar (so a reload or a shared tab shows the same one), kept fresh while it works. */
function useThread(id: string | null) {
  const [thread, setThread] = useState<Thread | null>(null);
  const [task, setTask] = useState<Task | null>(null);
  const current = useRef(id);
  current.current = id;

  const load = useCallback(async (which: string) => {
    const next = await api.thread(which);
    const its = next.status === "working" && next.task ? await api.task(next.task) : null;
    if (current.current !== which) return null;
    setThread(next);
    setTask(its);
    return next;
  }, []);

  useEffect(() => {
    setThread(null);
    if (id) load(id).catch((e) => e instanceof ApiError && [404, 422].includes(e.status) && (location.hash = address("assistant")));
  }, [id, load]);

  useEffect(() => {
    if (thread?.status !== "working") return;
    const timer = setInterval(() => load(thread.id).catch(() => {}), 700);
    return () => clearInterval(timer);
  }, [thread?.status, thread?.id, load]);

  return { thread: thread?.id === id ? thread : null, task, load, setThread };
}

function History({ onChoose }: { onChoose: () => void }) {
  const { t } = useWords();
  const [items, setItems] = useState<ThreadItem[] | null>(null);
  useEffect(() => {
    api.threads().then((all) => setItems(all.filter((x) => x.title)), () => setItems([]));
  }, []);
  if (items && !items.length) return <p className="py-3 text-soft">{t.noHistory}</p>;
  return (
    <ul className="max-h-80 divide-y divide-line overflow-y-auto">
      {items?.map((x) => (
        <li key={x.id}>
          <a href={address("assistant", x.id)} onClick={onChoose} className="block truncate py-3 transition-colors duration-200 hover:text-pen">{x.title ?? t.untitled}</a>
        </li>
      ))}
    </ul>
  );
}

export function Assistant({ route: { item: id } }: { route: Route }) {
  const { t } = useWords();
  const { thread, task, load, setThread } = useThread(id);
  const { reload, reloadWaiting } = usePeople();
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const [sent, setSent] = useState<{ to: string | null; text: string; before: number } | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const [outbox, setOutbox] = useState<Done[]>([]);
  const end = useRef<HTMLDivElement>(null);

  const loadOutbox = useCallback(() => api.outbox().then(setOutbox, () => {}), []);
  useEffect(() => void loadOutbox(), [loadOutbox]);
  useEffect(() => setProblem(null), [id]);
  useEffect(reloadWaiting, [thread?.status, reloadWaiting]);
  useEffect(() => {
    if (id || sent) end.current?.scrollIntoView({ block: "end", behavior: "smooth" });
  }, [thread?.messages.length, thread?.status, sent]);

  const send = async (words: string) => {
    setText("");
    const before = asked(thread);
    setSending(true);
    setSent({ to: id, text: words, before });
    setProblem(null);
    try {
      const to = id ?? (await api.newThread()).id;
      await api.send(to, words);
      setSent({ to, text: words, before });
      if (to !== id) location.hash = address("assistant", to);
      await load(to);
    } catch {
      setText(words);
      setSent(null);
      setProblem(t.unanswered);
    }
    setSending(false);
  };

  const approve = async (answers: Record<string, boolean>) => {
    setProblem(null);
    try {
      setThread(await api.approve(thread!.id, answers));
      loadOutbox();
      reload();
      return true;
    } catch (e) {
      return refused(e, t.failed);
    }
  };

  const refused = async (e: unknown, other: string) => {
    const stale = e instanceof ApiError && e.status === 409;
    setProblem(stale ? t.changed : other);
    if (stale) await load(thread!.id).catch(() => {});
    return false;
  };

  const editLetter = async (action: string, letter: LetterRequest) => {
    setProblem(null);
    try {
      setThread(await api.editLetter(thread!.id, action, letter));
      reloadWaiting();
      return true;
    } catch (e) {
      return refused(e, t.saveFailed);
    }
  };

  const unseen = sent && (sent.to === id || sending) && asked(thread) <= sent.before ? sent.text : null;
  const empty = !id && !sending;
  const waiting = thread?.status === "waiting";
  return (
    <Split label={t.nav.assistant}
      desk={<Desk key={id ?? "new"} pending={thread?.pending ?? []} outbox={outbox} problem={problem} onApprove={approve} onEdit={editLetter} />}
      foot={
        <Composer label={t.message} placeholder={t.placeholder} send={t.send} max={2000} value={text} onChange={setText} onSend={() => send(text.trim())}
          blocked={waiting || sending || thread?.status === "working"}
          help={waiting ? (
            <>
              {t.answerFirst}
              {/* On a narrow screen the approval card lies below the conversation. */}
              <button type="button" className="press-text ml-2 lg:hidden" onClick={showDesk}>{t.goToApproval}</button>
            </>
          ) : t.english} />
      }>
      <div className="flex items-center justify-between gap-4 text-small">
        <button type="button" className="press-text py-2" aria-expanded={showHistory} onClick={() => setShowHistory((x) => !x)}>{t.history}</button>
        {!empty && <a href={address("assistant")} className="press-text py-2">{t.newThread}</a>}
      </div>
      {showHistory && <History onChoose={() => setShowHistory(false)} />}
      <Waiting but={id} />
      {empty ? (
        <Opening title={t.heroTitle} text={t.heroText}>
          <Examples items={t.examples.map(([label, request]) => ({ label, onChoose: () => send(request) }))} />
        </Opening>
      ) : (
        <div className="pt-6"><h1 className="sr-only">{t.nav.assistant}</h1><Conversation thread={thread} task={task} sent={unseen} /></div>
      )}
      <div ref={end} />
    </Split>
  );
}
