import { createContext, type ReactNode, useContext, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { Resume } from "./api-types";
import { useWords } from "./i18n";
import { useName, Who } from "./people";
import { address } from "./route";
import { ResumeLines, Writing } from "./ui";

// Opens a resume from anywhere, at the line an answer refers to.
// `lines`: line numbers of the PDF, the only ones people see.
// `seen`: the number the assistant uses for a line (see ResumeLine.seen_as); translated here.
type Place = { resume: string; lines?: number[]; seen?: number };
const Open = createContext<(place: Place) => void>(() => {});
export const useOpenResume = () => useContext(Open);

export function ResumeDrawer({ children }: { children: ReactNode }) {
  const { t } = useWords();
  const dialog = useRef<HTMLDialogElement>(null);
  const [place, setPlace] = useState<Place | null>(null);
  const [resume, setResume] = useState<Resume | "failed" | null>(null);

  const name = useName();

  // An open drawer is a step in the browser's history, so that Back closes it and stays on the page.
  const open = (next: Place) => {
    setPlace(next);
    if (dialog.current?.open) return;
    dialog.current?.showModal();
    history.pushState({ drawer: true }, "");
  };
  const closed = () => history.state?.drawer && history.back();
  useEffect(() => {
    if (history.state?.drawer) history.replaceState(null, "");               // reloaded while it was open
    const moved = () => !history.state?.drawer && dialog.current?.close();
    addEventListener("popstate", moved);
    return () => removeEventListener("popstate", moved);
  }, []);

  useEffect(() => {
    if (!place) return;
    let live = true;
    setResume(null);
    api.resume(place.resume).then((r) => live && setResume(r), () => live && setResume("failed"));
    return () => {
      live = false;
    };
  }, [place]);

  return (
    <Open.Provider value={open}>
      {children}
      <dialog ref={dialog} className="drawer" aria-labelledby="resume-title" onClose={closed}
        onClick={(e) => e.target === dialog.current && dialog.current.close()}>
        <div className="min-h-full px-6 pb-16 sm:px-10">
          <div className="sticky top-0 flex items-center justify-between bg-paper/90 py-5 backdrop-blur">
            <h2 id="resume-title" className="text-title font-semibold">{place && (name(place.resume) ? <Who id={place.resume} /> : `${t.resume} ${place.resume}`)}</h2>
            <button type="button" className="press-quiet -mr-4" onClick={() => dialog.current?.close()}>{t.close}</button>
          </div>
          {place && (
            <p className="mb-6 flex flex-wrap gap-x-6 text-small">
              {/* Takes the drawer's place in the history: Back then leads to the page it was opened from. */}
              <a className="press-text py-1" href={address("resumes", place.resume)}
                onClick={(e) => { e.preventDefault(); location.replace(address("resumes", place.resume)); dialog.current?.close(); }}>{t.openProfile}</a>
              <a className="press-text py-1" href={api.pdf(place.resume)} target="_blank" rel="noreferrer">{t.openPdf}</a>
            </p>
          )}
          {resume === "failed" && <p role="alert" className="text-no">{t.loadFailed}</p>}
          {resume === null && place && <Writing />}
          {resume && resume !== "failed" && (
            <ResumeLines resume={resume}
              marked={place?.lines ?? resume.lines.filter((x) => place?.seen !== undefined && x.seen_as === place.seen).map((x) => x.no)} />
          )}
        </div>
      </dialog>
    </Open.Provider>
  );
}

// Text from the assistant: resume ids open the resume, **bold** is bold. Nothing else is interpreted.
export function AgentText({ children }: { children: string }) {
  const open = useOpenResume();
  return children.split(/(\bR-\d{3}\b|\*\*[^*\n]+\*\*)/).map((part, i) =>
    /^R-\d{3}$/.test(part) ? (
      <button key={i} type="button" className="press-text" onClick={() => open({ resume: part })}><Who id={part} /></button>
    ) : part.startsWith("**") && part.length > 4 ? <strong key={i} className="font-semibold">{part.slice(2, -2)}</strong> : part,
  );
}
