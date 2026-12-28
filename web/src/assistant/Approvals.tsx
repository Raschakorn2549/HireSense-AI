import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { Done } from "../api-types";
import { useWords } from "../i18n";
import { useName, usePeople } from "../people";
import { address, type Route } from "../route";
import { Opening, Split } from "../ui";
import { Desk } from "./Desk";
import { useAnswers, useThread } from "./thread";

const TICK = 1300;                                   // how long the signed sheet stays before the next one comes

/** Everything that waits for HR's yes, whichever conversation it came from. */
export function Approvals({ route: { item } }: { route: Route }) {
  const { t } = useWords();
  const w = t.approvals;
  const name = useName();
  const { waiting, reloadWaiting } = usePeople();
  const [held, setHeld] = useState<string | null>(null);
  const id = item ?? held ?? waiting[0]?.thread ?? null;
  const conversation = useThread(id, "approvals");
  const { approve, edit, problem, setProblem } = useAnswers(conversation);
  const [outbox, setOutbox] = useState<Done[]>([]);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);

  const loadOutbox = useCallback(() => void api.outbox().then(setOutbox, () => {}), []);
  useEffect(loadOutbox, [loadOutbox]);
  useEffect(reloadWaiting, [reloadWaiting]);
  useEffect(() => setProblem(null), [id, setProblem]);
  useEffect(() => () => clearTimeout(timer.current), []);

  const answer = async (answers: Record<string, boolean>) => {
    setHeld(id);
    const ok = await approve(answers);
    if (ok) loadOutbox();
    timer.current = setTimeout(() => {
      setHeld(null);
      if (ok && location.hash === address("approvals", id)) location.hash = address("approvals");
    }, ok ? TICK : 0);
    return ok;
  };

  const pending = conversation.thread?.pending ?? [];
  const order = (main: boolean) => <a href={address("assistant")} className={`${main ? "press-main" : "press border border-line hover:bg-desk"} mt-8 self-start`}>{w.order}</a>;
  return (
    <Split short label={t.nav.approvals} desk={<Desk key={id ?? "none"} pending={pending} outbox={outbox} problem={problem} onApprove={answer} onEdit={edit} />}>
      {waiting.length ? (
        <>
          <h1 className="mt-4 text-title font-semibold tracking-tight">{t.nav.approvals}</h1>
          <p className="mt-2 text-soft">{w.text}</p>
          <ul className="mt-6 divide-y divide-line border-y border-line">
            {waiting.map((x) => (
              <li key={x.thread}>
                <a href={address("approvals", x.thread)} aria-current={x.thread === id ? "true" : undefined}
                  className={`-mx-3 block rounded-lg px-3 py-3 transition-colors duration-200 ${x.thread === id ? "bg-pen-wash font-medium" : "hover:bg-desk"}`}>
                  {x.actions.map((a) => <span key={a.id} className="block">{a.kind === "send_email" ? t.emailTo(name(String(a.args.to)) ?? String(a.args.to)) : t.shortlistFor(String(a.args.job))}</span>)}
                </a>
              </li>
            ))}
          </ul>
          {id && pending.length > 0 && <a href={address("assistant", id)} className="press-text mt-3 self-start py-2 text-small">{w.conversation}</a>}
          {order(false)}
        </>
      ) : (
        <Opening title={w.nothing} text={w.nothingText}>{order(true)}</Opening>
      )}
    </Split>
  );
}
