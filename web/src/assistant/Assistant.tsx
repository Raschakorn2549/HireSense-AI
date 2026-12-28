import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { Done, Thread, ThreadItem } from "../api-types";
import { useWords } from "../i18n";
import { usePeople } from "../people";
import { address, type Route } from "../route";
import { problemText, searchPool } from "../task";
import { Composer, Examples, Opening, showDesk, Split } from "../ui";
import { Conversation } from "./Conversation";
import { Desk } from "./Desk";
import { useAnswers, useThread } from "./thread";

const asked = (thread: Thread | null) => thread?.messages.filter((x) => x.role === "user").length ?? 0;

/** A search for people, not an order. The assistant reads only a part of the resumes, so it can miss some. */
const isSearch = (text: string) => !/\b(job|r)-\d/i.test(text)
  && /^\s*(who\b|which (people|person|candidates?|resumes?)\b|(does|has|is there) any(one|body)\b|find (people|someone|anyone|candidates?|resumes?) (with|who|that)\b|ใคร|มีใคร|มีคน|หาคน)/i.test(text);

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
  const conversation = useThread(id, "assistant");
  const { thread, task, load } = conversation;
  const decided = useAnswers(conversation);
  const { problem, setProblem } = decided;
  const { reloadWaiting } = usePeople();
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const [sent, setSent] = useState<{ to: string | null; text: string; before: number } | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const [outbox, setOutbox] = useState<Done[]>([]);
  const end = useRef<HTMLDivElement>(null);

  const loadOutbox = useCallback(() => api.outbox().then(setOutbox, () => {}), []);
  useEffect(() => void loadOutbox(), [loadOutbox]);
  useEffect(() => setProblem(null), [id, setProblem]);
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
    const ok = await decided.approve(answers);
    if (ok) loadOutbox();
    return ok;
  };

  const unseen = sent && (sent.to === id || sending) && asked(thread) <= sent.before ? sent.text : null;
  const empty = !id && !sending;
  const waiting = thread?.status === "waiting";
  const question = [text, sent?.text ?? "", thread?.messages.filter((x) => x.role === "user").at(-1)?.text ?? ""].find((x) => x.trim())?.trim() ?? "";
  const search = () => searchPool(question.slice(0, 300)).catch((e) => setProblem(problemText(e, t)));
  return (
    <Split label={t.nav.assistant}
      desk={<Desk key={id ?? "new"} pending={thread?.pending ?? []} outbox={outbox} problem={problem} onApprove={approve} onEdit={decided.edit} />}
      foot={
        <Composer label={t.message} placeholder={t.placeholder} send={t.send} max={2000} value={text} onChange={setText} onSend={() => send(text.trim())}
          blocked={waiting || sending || thread?.status === "working"}
          help={waiting ? (
            <>
              {t.answerFirst}
              {/* On a narrow screen the approval card lies below the conversation. */}
              <button type="button" className="press-text ml-2 lg:hidden" onClick={showDesk}>{t.goToApproval}</button>
            </>
          ) : isSearch(question) ? (
            <>{t.searchInstead} <button type="button" className="press-text" onClick={search}>{t.searchAll}</button></>
          ) : t.english} />
      }>
      <div className="flex flex-wrap items-center gap-x-6 text-small">
        <a href={address("approvals")} className="press-text mr-auto py-2">{t.approvals.back}</a>
        <button type="button" className="press-text py-2" aria-expanded={showHistory} onClick={() => setShowHistory((x) => !x)}>{t.history}</button>
        {!empty && <a href={address("assistant")} className="press-text py-2">{t.newThread}</a>}
      </div>
      {showHistory && <History onChoose={() => setShowHistory(false)} />}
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
