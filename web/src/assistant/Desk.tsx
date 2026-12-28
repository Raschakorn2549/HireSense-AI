import * as m from "motion/react-m";
import { useState } from "react";
import type { Action, Done, LetterRequest } from "../api-types";
import { useWords } from "../i18n";
import { useName, Who } from "../people";
import { useOpenResume } from "../ResumeDrawer";
import { address } from "../route";
import { DeskSide, EmptyDesk } from "../ui";
import { LetterForm } from "./LetterForm";

type EmailArgs = { to: string; subject: string; body: string; based_on: string[] };
type ShortlistArgs = { job: string; resumes: string[] };

/** What is done if HR approves, word for word: the letter itself, or the list itself. */
function Content({ action }: { action: Action }) {
  const { t } = useWords();
  const open = useOpenResume();
  if (action.kind === "shortlist") {
    const { job, resumes } = action.args as ShortlistArgs;
    return (
      <>
        <h3 className="text-title font-semibold">{t.shortlistFor(job)}</h3>
        <ol className="mt-6 divide-y divide-line">
          {resumes.map((id, i) => (
            <li key={id} className="flex items-baseline gap-5 py-3">
              <span className="w-5 text-soft tabular-nums">{i + 1}</span>
              <button type="button" className="press-text text-left text-lead" onClick={() => open({ resume: id })}><Who id={id} /></button>
            </li>
          ))}
        </ol>
        <p className="mt-4 text-small"><a className="press-text" href={address("match", job)}>{t.seeJob}</a></p>
      </>
    );
  }
  const { to, subject, body, based_on } = action.args as EmailArgs;
  return (
    <>
      <p className="text-soft">
        {t.to} <button type="button" className="press-text" onClick={() => open({ resume: to })}><Who id={to} /></button>
      </p>
      <h3 className="mt-1 text-lead font-semibold">{subject}</h3>
      {/* Above the letter: below it nobody saw it before they approved. */}
      {!based_on.length ? <p className="mt-3 text-small text-soft">{t.noEvidence}</p> : (
        <section className="mt-4 rounded-sheet bg-desk px-4 py-3">
          <h4 className="text-small font-medium">{t.evidence}</h4>
          <ul className="mt-1">
            {based_on.map((quote) => {
              const [, line, words] = quote.match(/^L(\d+): (.*)$/s) ?? [null, "", quote];
              return (
                <li key={quote}>
                  <button type="button" onClick={() => open({ resume: to, seen: line ? Number(line) : undefined })}
                    className="-mx-2 block w-[calc(100%+1rem)] rounded-lg px-2 py-1.5 text-left text-small transition-colors duration-200 hover:bg-pen-wash">
                    <span lang="en">“{words}”</span>
                    {line && <span className="ml-2 whitespace-nowrap font-medium text-pen">{t.seeInResume}</span>}
                  </button>
                </li>
              );
            })}
          </ul>
        </section>
      )}
      <p className="mt-6 max-w-prose whitespace-pre-line break-words">{body}</p>
    </>
  );
}

function Tick() {
  return (
    <svg viewBox="0 0 64 48" className="h-12 w-16 text-pen" aria-hidden="true">
      <m.path d="M6 26 C11 30 16 36 20 43 C28 25 40 11 59 4" fill="none" stroke="currentColor" strokeWidth="4.5" strokeLinecap="round"
        strokeLinejoin="round" initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 0.4, ease: "easeOut" }} />
    </svg>
  );
}

type SheetProps = { action: Action; answer?: boolean; signed: boolean; busy: boolean; onAnswer: (yes: boolean) => void; alone: boolean; onEdit: (letter: LetterRequest) => Promise<boolean> };

function Sheet({ action, answer, signed, busy, onAnswer, alone, onEdit }: SheetProps) {
  const { t } = useWords();
  const [editing, setEditing] = useState(false);
  const [saving, setSaving] = useState(false);
  const email = action.kind === "send_email";
  const save = async (letter: LetterRequest) => {
    setSaving(true);
    await onEdit(letter);             // a saved letter has a new id, so a new sheet takes this one's place
    setSaving(false);
  };
  // One sheet: a click is the answer. Several: a click only marks it, and says so by looking like a choice.
  const look = (yes: boolean) =>
    alone ? (yes ? "press-main" : "press-quiet")
      : answer === yes ? `press text-paper ${yes ? "bg-pen" : "bg-ink"}`
      : "press border border-line hover:bg-desk";
  return (
    <m.article initial={{ opacity: 0, y: 48 }} animate={{ opacity: 1, y: 0 }}
      aria-label={email ? t.email : t.shortlist} className="rounded-sheet bg-paper px-6 pt-8 shadow-sheet sm:px-10 sm:pt-10">
      {editing && !signed ? <div className="pb-8"><LetterForm action={action} busy={saving} onSave={save} onCancel={() => setEditing(false)} /></div> : (
      <>
      {/* The assistant's own letters open like this (hiresense/drafts.py); one that HR rewrote needs no warning. */}
      {email && !signed && String(action.args.body).startsWith("Dear candidate,") && <p className="mb-5 border-b border-line pb-4">{t.checkLetter}</p>}
      <Content action={action} />
      <div className={`-mx-6 mt-6 flex min-h-12 flex-wrap items-center justify-end gap-3 rounded-b-sheet border-t border-line bg-paper px-6 py-4 sm:-mx-10 sm:px-10 ${alone ? "sticky bottom-0 lg:-bottom-10" : ""}`}>
        {signed ? (
          <p role="status" className="flex items-center gap-3 font-medium text-pen"><Tick />{t.signed}</p>
        ) : (
          <>
            <p className="basis-full text-small">{email ? t.outboxNote : t.shortlistNote}</p>
            {email && <button type="button" className="press mr-auto border border-line hover:bg-desk" disabled={busy} onClick={() => setEditing(true)}>{t.letter.edit}</button>}
            <button type="button" disabled={busy} aria-pressed={alone ? undefined : answer === false}
              className={look(false)} onClick={() => onAnswer(false)}>{email ? t.rejectEmail : t.rejectList}</button>
            <button type="button" disabled={busy} aria-pressed={alone ? undefined : answer === true}
              className={look(true)} onClick={() => onAnswer(true)}>{email ? t.approveEmail : t.approveList}</button>
          </>
        )}
      </div>
      </>
      )}
    </m.article>
  );
}

function Outbox({ items }: { items: Done[] }) {
  const { t, language } = useWords();
  const name = useName();
  const time = new Intl.DateTimeFormat(language === "th" ? "th-TH" : "en-GB", { dateStyle: "medium", timeStyle: "short" });
  if (!items.length) {
    return <EmptyDesk>{t.outboxEmpty}</EmptyDesk>;
  }
  return (
    <section>
      <h2 className="text-lead font-semibold">{t.outbox}</h2>
      <p className="text-small text-soft">{t.outboxNote}</p>
      <ul className="mt-5 divide-y divide-line">
        {items.map((item) => (
          <li key={`${item.thread}-${item.id}`}>
            <details className="group">
              <summary className="flex cursor-pointer list-none items-baseline justify-between gap-4 rounded-sm py-4">
                <span className="font-medium group-hover:text-pen">
                  {item.kind === "send_email" ? t.emailTo(name(String(item.args.to)) ?? String(item.args.to)) : t.shortlistFor(String(item.args.job))}
                </span>
                <time dateTime={item.done_at} className="whitespace-nowrap text-small text-soft">{time.format(new Date(item.done_at))}</time>
              </summary>
              <div className="mb-5 rounded-sheet bg-paper p-6 sm:p-8"><Content action={item} /></div>
            </details>
          </li>
        ))}
      </ul>
    </section>
  );
}

type DeskProps = {
  pending: Action[];
  outbox: Done[];
  problem: string | null;
  onApprove: (answers: Record<string, boolean>) => Promise<boolean>;
  onEdit: (action: string, letter: LetterRequest) => Promise<boolean>;
};

/** The right side: what waits for HR's signature, or else what was signed before. */
export function Desk({ pending, outbox, problem, onApprove, onEdit }: DeskProps) {
  const { t } = useWords();
  const [answers, setAnswers] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState(false);
  const [signed, setSigned] = useState<Action[]>([]);       // stays a moment after the answer, with the tick
  const alone = (pending.length || signed.length) === 1;
  const complete = pending.every((a) => a.id in answers);

  const send = async (all: Record<string, boolean>) => {
    setBusy(true);
    const approved = pending.filter((a) => all[a.id]);
    // Only what is on the page now: a letter that was edited after its answer has another id.
    if (await onApprove(Object.fromEntries(pending.map((x) => [x.id, all[x.id]])))) {
      setSigned(approved);
      setTimeout(() => setSigned([]), 1300);
    }
    setAnswers({});
    setBusy(false);
  };

  const sheets = pending.length ? pending : signed;
  return (
    <DeskSide label={pending.length ? t.waiting(pending.length) : t.outbox}>
      {problem && <p role="alert" className="mb-5 text-no">{problem}</p>}
      <div aria-live="polite">
        {pending.length > 0 && (
          <header className="mb-6">
            <h2 className="text-title font-semibold">{t.waiting(pending.length)}</h2>
            <p className="text-soft">{t.nothingYet}</p>
          </header>
        )}
      </div>
      {/* No exit animation: a sheet that is done must never stay on the page. */}
      {sheets.length > 0 ? (
        <div className="space-y-6">
          {sheets.map((a) => (
            <Sheet key={a.id} action={a} alone={alone} busy={busy} signed={!pending.length} answer={answers[a.id]} onEdit={(letter) => onEdit(a.id, letter)}
              onAnswer={(yes) => (alone ? send({ [a.id]: yes }) : setAnswers((old) => ({ ...old, [a.id]: yes })))} />
          ))}
          {pending.length > 1 && (
            <div className="sticky bottom-0 flex flex-wrap items-center justify-end gap-4 border-t border-line bg-desk py-4 lg:-bottom-10">
              {!complete && <p className="text-small text-soft">{t.chooseAll}</p>}
              <button type="button" className="press-main" disabled={!complete || busy} onClick={() => send(answers)}>{t.confirm(pending.length)}</button>
            </div>
          )}
        </div>
      ) : (
        <m.div className="flex flex-1 flex-col" initial={{ opacity: 0 }} animate={{ opacity: 1 }}><Outbox items={outbox} /></m.div>
      )}
    </DeskSide>
  );
}
