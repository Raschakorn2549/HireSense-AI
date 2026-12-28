import type { Check } from "./api-types";
import type { Words } from "./i18n";
import { eitherOf } from "./ui";

export type Question = { ask: string; why: string; lines: number[] };
const DEEPER = 2;

/** What to ask at the interview: first what the resume does not show, then a closer look at what it does.
 *  Made from the comparison by rules, so nothing is claimed that the job's page does not show too. */
export function questionsFor(checks: Check[], t: Words): Question[] {
  const w = t.match.questions;
  const must = checks.filter((x) => x.required);
  const ask = (state: Check["state"], from = must) => from.filter((x) => x.kind === "skill" && x.state === state);
  const name = (x: Check) => (x.state === "missing" ? "" : x.value) || eitherOf(x.name, t);
  const skill = (kind: "missing" | "learning" | "listed" | "met") => (x: Check): Question => ({ ask: w.ask[kind](name(x)), why: w.why[kind], lines: x.lines });
  const other = must.filter((x) => x.kind !== "skill" && x.state !== "met").map((x): Question => {
    const kind = x.kind === "years" ? (x.state === "missing" ? "fewYears" : "yearsUnread") : x.state === "missing" ? "lowDegree" : "degreeUnread";
    return { ask: w.fact[kind][0], why: w.fact[kind][1], lines: x.lines };
  });
  return [
    ...ask("missing").map(skill("missing")), ...ask("listed").map(skill("listed")), ...ask("learning").map(skill("learning")),
    ...other, ...ask("met").slice(0, DEEPER).map(skill("met")),
  ];
}

export const asText = (questions: Question[], follow: string) => [...questions.map((x, i) => `${i + 1}. ${x.ask}`), "", follow].join("\n");
