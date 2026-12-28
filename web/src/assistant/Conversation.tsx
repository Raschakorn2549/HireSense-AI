import type { Action, Message, Task, Thread, ToolUse } from "../api-types";
import { useWords } from "../i18n";
import { AgentText } from "../ResumeDrawer";
import { Elapsed } from "../ui";

function Step({ tool }: { tool: ToolUse }) {
  const { t } = useWords();
  const label = t.steps[tool.name]?.(tool.args) ?? tool.name;
  const failed = tool.result.startsWith("Error");
  return (
    <details className="group text-small text-soft">
      <summary className="cursor-pointer list-none rounded-sm py-1">
        {label}
        {failed && <span className="text-no"> {t.failedStep}</span>}
        <span className="ml-2 text-pen opacity-0 transition-opacity duration-200 group-hover:opacity-100 group-focus-within:opacity-100 group-open:opacity-0 [@media(hover:none)]:opacity-100">{t.details}</span>
      </summary>
      <p lang="en" className="my-2 max-h-72 overflow-y-auto whitespace-pre-wrap break-words rounded-lg bg-desk p-4 text-ink"><AgentText>{tool.result}</AgentText></p>
    </details>
  );
}

function Note({ text }: { text: string }) {
  const { t } = useWords();
  const [, verb, kind] = text.match(/^HR (approved|rejected) a\d+ \((send_email|shortlist)\)\.$/) ?? [];
  const finished = /^a\d+ done\.$/.test(text);
  const words = finished ? t.doneNote : verb ? t[verb === "approved" ? "approvedNote" : "rejectedNote"][kind as Action["kind"]] : text;
  return <p className={`text-small font-medium ${finished ? "text-done" : verb === "rejected" ? "text-no" : "text-pen"}`}>{words}</p>;
}

function Entry({ message }: { message: Message }) {
  if (message.role === "user") {
    return <h2 className="break-words pt-10 text-lead font-semibold first:pt-0">{message.text}</h2>;
  }
  if (message.role === "note") return <Note text={message.text} />;
  return (
    <div>
      {message.tools.filter((x) => x.result).map((x, i) => <Step key={i} tool={x} />)}
      {message.text && <p lang="en" className="whitespace-pre-wrap break-words py-1"><AgentText>{message.text}</AgentText></p>}
    </div>
  );
}

function Working({ messages, task }: { messages: Message[]; task: Task | null }) {
  const { t } = useWords();
  const running = messages.at(-1)?.tools.find((x) => !x.result);
  const label = running && t.steps[running.name]?.(running.args);
  const text = task?.status === "queued" ? t.queued(task.ahead) : label ? t.doing(label) : t.thinking;
  return (
    <div className="pt-2">
      <p role="status" className="font-medium">{text}</p>
      <Elapsed since={task?.created_at} />
      {[92, 78, 45].map((w) => <div key={w} className="writing mt-4" style={{ width: `${w}%` }} />)}
    </div>
  );
}

/** `sent`: the message just sent, shown until the API shows it itself (it does when its task starts). */
export function Conversation({ thread, task, sent }: { thread: Thread | null; task: Task | null; sent: string | null }) {
  const { t } = useWords();
  const messages = thread?.messages ?? [];
  const working = thread?.status === "working" || sent !== null;
  return (
    <div className="space-y-3">
      {messages.map((x, i) => <Entry key={i} message={x} />)}
      {sent !== null && <Entry message={{ role: "user", text: sent, tools: [] }} />}
      {working && <Working messages={messages} task={task} />}
      {!working && thread?.error && <p role="alert" className="text-no">{t.unanswered}</p>}
    </div>
  );
}
