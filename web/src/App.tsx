import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { Health } from "./api-types";
import { Ask } from "./Ask";
import { Approvals } from "./assistant/Approvals";
import { Assistant } from "./assistant/Assistant";
import { useWords } from "./i18n";
import { Match } from "./Match";
import { ResumeDrawer } from "./ResumeDrawer";
import { usePeople } from "./people";
import { Resumes } from "./Resumes";
import { address, MENU, menuOf, type Page, useRoute } from "./route";

type System = Health | "down" | null;

function useSystem(): System {
  const [system, setSystem] = useState<System>(null);
  useEffect(() => {
    let live = true;
    const look = () => api.health().then((h) => live && setSystem(h), () => live && setSystem("down"));
    look();
    const timer = setInterval(look, 10_000);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, []);
  return system;
}

const PAGES = { resumes: Resumes, match: Match, ask: Ask, approvals: Approvals, assistant: Assistant };

function TopBar({ system, page }: { system: System; page: Page }) {
  const { t, toggle, language } = useWords();
  const waiting = usePeople().waiting.reduce((sum, x) => sum + x.actions.length, 0);
  const ready = system !== null && system !== "down" && system.status === "ok";
  return (
    <header className="sticky top-0 z-10 flex min-h-16 flex-wrap items-center gap-x-8 border-b border-line/70 bg-paper/75 px-5 pt-2 md:pt-0 backdrop-blur-xl sm:px-8">
      <span className="text-lead font-semibold tracking-tight">HireSense</span>
      <nav className="order-last -mx-3 flex basis-full overflow-x-auto md:order-none md:mx-0 md:basis-auto">
        {MENU.map((x) => (
          <a key={x} href={address(x)} aria-current={x === page ? "page" : x === menuOf(page) ? "true" : undefined}
            className={`whitespace-nowrap rounded-lg px-3 py-2 transition-colors duration-200 focus-visible:-outline-offset-3 ${x === menuOf(page) ? "font-semibold" : "text-soft hover:text-ink"}`}>
            {t.nav[x]}
            {x === "approvals" && waiting > 0 && (
              <span className="ml-1.5 inline-grid min-w-6 place-items-center rounded-full bg-pen px-1.5 text-small font-semibold text-paper">
                <span aria-hidden="true">{waiting}</span><span className="sr-only">{t.waiting(waiting)}</span>
              </span>
            )}
          </a>
        ))}
      </nav>
      <div className="ml-auto flex items-center gap-5 text-small">
        <span className="flex items-center gap-2 text-soft">
          <span className={`size-2 rounded-full ${ready ? "bg-done" : system === null ? "bg-line" : "bg-no"}`} />
          <span className="sr-only sm:not-sr-only">{system === null ? t.checking : ready ? t.ready : ""}</span>
        </span>
        <button type="button" className="press-text py-2" lang={language === "th" ? "en" : "th"} onClick={toggle}>{t.otherLanguage}</button>
      </div>
    </header>
  );
}

export function App() {
  const { t } = useWords();
  const system = useSystem();
  const route = useRoute();
  const opened = useRef(false);
  const { page } = route;
  const Page = PAGES[page];
  useEffect(() => {
    document.title = `${t.nav[page]} | HireSense`;
  }, [page, t]);
  useEffect(() => {
    // The link that was used may be gone: go on from the new page, not from the top of the menu.
    if (opened.current && document.activeElement === document.body) document.querySelector("main")?.focus({ preventScroll: true });
    opened.current = true;
  }, [page, route.item]);
  const problem = system === null ? null
    : system === "down" ? t.apiDown
    : !system.db.ok ? t.dbDown
    : !system.ollama.ok ? t.ollamaDown
    : null;
  return (
    <div className="flex min-h-dvh flex-col lg:h-dvh">
      <TopBar system={system} page={page} />
      <p role="status" className={problem ? "bg-no px-5 py-3 text-center text-paper sm:px-8" : "sr-only"}>{problem}</p>
      <ResumeDrawer><Page route={route} /></ResumeDrawer>
    </div>
  );
}
