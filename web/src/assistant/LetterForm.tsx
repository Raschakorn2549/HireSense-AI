import { useState } from "react";
import type { Action } from "../api-types";
import { type Language, useWords } from "../i18n";
import { useName } from "../people";

// Letters HR can start from. They say nothing about the candidate that HR did not type, and not that
// they applied: many people in the pool did not.
type Facts = { name: string; job: string; date: string; time: string; place: string };
type Kind = "invite" | "no";
/** "คุณสมชาย", but "คุณ Somchai": Thai puts a space before other letters. */
const khun = (name: string) => (/^[฀-๿]/.test(name) ? `คุณ${name}` : `คุณ ${name}`);
const TEMPLATES: Record<Language, Record<Kind, (x: Facts) => { subject: string; body: string }>> = {
  th: {
    invite: (x) => ({
      subject: `เชิญสัมภาษณ์งาน ตำแหน่ง ${x.job}`,
      body: `เรียน ${khun(x.name)}\n\nเราสนใจประวัติการทำงานของคุณสำหรับตำแหน่ง ${x.job} จึงขอเชิญสัมภาษณ์ตามรายละเอียดนี้\n\nวันที่: ${x.date}\nเวลา: ${x.time}\nสถานที่: ${x.place}\n\nหากไม่สะดวกตามเวลานี้ โปรดตอบกลับพร้อมเวลาที่สะดวก\n\nขอแสดงความนับถือ\nฝ่ายบุคคล`,
    }),
    no: (x) => ({
      subject: `ผลการพิจารณา ตำแหน่ง ${x.job}`,
      body: `เรียน ${khun(x.name)}\n\nขอบคุณที่สนใจตำแหน่ง ${x.job} เราพิจารณาแล้ว และครั้งนี้ขอไม่ดำเนินการต่อ\n\nขอให้คุณประสบความสำเร็จในการทำงาน\n\nขอแสดงความนับถือ\nฝ่ายบุคคล`,
    }),
  },
  en: {
    invite: (x) => ({
      subject: `Interview invitation: ${x.job}`,
      body: `Dear ${x.name},\n\nWe were interested to read about your work and would like to invite you to an interview for the ${x.job} position.\n\nDate: ${x.date}\nTime: ${x.time}\nPlace: ${x.place}\n\nIf this time does not suit you, please reply with times that do.\n\nBest regards,\nHR team`,
    }),
    no: (x) => ({
      subject: `${x.job} position`,
      body: `Dear ${x.name},\n\nThank you for your interest in the ${x.job} position. After careful review, we will not be moving forward at this time.\n\nWe wish you every success.\n\nBest regards,\nHR team`,
    }),
  },
};
/** What was left empty stays visible in the letter, and stops it from being saved. */
const GAP = /\[[^\]\n]{1,30}…\]/;

type Props = { action: Action; busy: boolean; onSave: (letter: { subject: string; body: string }) => void; onCancel: () => void };

export function LetterForm({ action, busy, onSave, onCancel }: Props) {
  const { t, language } = useWords();
  const w = t.letter;
  const args = action.args as { to: string; subject: string; body: string };
  const name = useName();
  const [subject, setSubject] = useState(args.subject);
  const [body, setBody] = useState(args.body);
  const [facts, setFacts] = useState<Facts>({ name: name(args.to) ?? "", job: args.subject.split(": ").slice(1).join(": "), date: "", time: "", place: "" });

  const use = (lang: Language, kind: Kind) => {
    const filled = Object.fromEntries(Object.entries(facts).map(([k, v]) => [k, v.trim() || `[${w.facts[k as keyof Facts]}…]`])) as Facts;
    const letter = TEMPLATES[lang][kind](filled);
    setSubject(letter.subject);
    setBody(letter.body);
  };
  const gap = GAP.test(subject + body);
  return (
    <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); onSave({ subject: subject.trim(), body: body.trim() }); }}>
      <fieldset className="rounded-sheet bg-desk p-4">
        <legend className="sr-only">{w.template}</legend>
        <p className="text-small">{w.templateNote}</p>
        <div className="mt-3 grid gap-3 sm:grid-cols-2">
          {(["name", "job", "date", "time", "place"] as const).map((k) => (
            <label key={k} className={k === "place" ? "sm:col-span-2" : ""}><span className="text-small text-soft">{w.facts[k]}</span>
              <input className="field w-full" maxLength={150} value={facts[k]} onChange={(e) => setFacts({ ...facts, [k]: e.target.value })} /></label>
          ))}
        </div>
        <div className="mt-3 flex flex-wrap gap-x-5">
          {([language, language === "th" ? "en" : "th"] as const).flatMap((lang) => (["invite", "no"] as const).map((kind) => (
            <button key={lang + kind} type="button" className="press-text py-1.5 text-small" onClick={() => use(lang, kind)}>{w.use[lang][kind]}</button>
          )))}
        </div>
      </fieldset>
      <label className="block"><span className="text-small text-soft">{t.subject}</span>
        <input className="field w-full" required maxLength={300} value={subject} onChange={(e) => setSubject(e.target.value)} /></label>
      <label className="block"><span className="text-small text-soft">{w.body}</span>
        <textarea className="field field-sizing-content min-h-64 w-full" required maxLength={10000} value={body} onChange={(e) => setBody(e.target.value)} /></label>
      {gap && <p role="alert" className="text-no">{w.gap}</p>}
      <div className="flex flex-wrap gap-3">
        <button type="submit" className="press-main" disabled={busy || gap || !subject.trim() || !body.trim()}>{w.save}</button>
        <button type="button" className="press-quiet" disabled={busy} onClick={onCancel}>{t.cancel}</button>
      </div>
    </form>
  );
}
