import type { Screened } from "./api-types";

// The steps of hiring, in the order a job's page shows them.
export type Status = NonNullable<Screened["status"]>;
export type Reason = Exclude<Screened["reason"], "">;

export const STAGES: Status[] = ["new", "hold", "shortlist", "interview", "offer", "hired", "rejected", "withdrawn"];
export const isOut = (x: Status | null) => x === "rejected" || x === "withdrawn";
/** The usual next step. Any other can be chosen too. */
export const NEXT: Partial<Record<Status, Status>> = { new: "shortlist", hold: "shortlist", shortlist: "interview", interview: "offer", offer: "hired" };
/** Reasons that are about the job. What the law forbids to decide by is not on the list on purpose. */
export const REASONS: Record<"rejected" | "withdrawn", Reason[]> = {
  rejected: ["skills", "experience", "education", "interview", "salary", "filled", "other"],
  withdrawn: ["other_offer", "salary", "no_reply", "other"],
};
export const tone = (x: Status) => (x === "hired" ? "text-done" : isOut(x) ? "text-no" : "text-ink");
