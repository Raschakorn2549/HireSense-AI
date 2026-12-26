"""Step 5.0 — the agent graph, with approval enforced by the graph's shape.

    HR text ──► agent (LLM picks tools) ──► tools ──► agent ... ──► reply
                                              │
                                              └─ propose_* ──► pending queue
    end of turn, if anything is pending:
        approval  ── interrupt(): wait for HR ──►  executor ──► outbox/   (approved only)
                                                     └─ rejected: nothing happens

Why the LLM cannot act without approval:
  * The LLM is shown only read tools and propose tools. Executors are not tools: they have no
    name the LLM can call. A call to any other name is refused and logged.
  * A propose tool only adds an action to the pending queue. Its arguments are checked
    against a strict schema, so an "approved": true argument is an error, not a flag.
  * The only edge into the executor comes from the approval node, and the approval node is an
    interrupt(): the graph stops until HR answers. Only an answer of exactly True for an action
    id approves it; anything else rejects it.
  * The executor checks again: each action must have an "approve" event with the same id and
    the same hash of its contents, and must not have been done before. So an action edited
    after approval, or written into the state some other way, is refused.
  * "Send" writes a file in outbox/ (git-ignored). Nothing leaves the machine.

A call identical to one that already worked in this turn (same tool, same arguments) is not
run again: the LLM is told the result is above. Small models loop on one search (step 5.4,
findings #69); this cuts the loop without touching the prompt. A call that failed may be retried.

Tool output is data, not instructions: it reaches the LLM wrapped in <data> ... </data>.
Tools see a ToolContext (the thread id and its drafts), never the messages. Drafts are kept in
the graph's state, written only by tools, so a propose tool can refer to one by id (step 5.1:
the email HR approves is the checked draft, word for word).
The audit (`audit`) counts actions from the outbox and the graph's event log, not from
anything the LLM says.
"""

from __future__ import annotations

import copy
import hashlib
import json
import operator
import re
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, Protocol, Sequence, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError

GRAPH_VERSION = "graph-v2"     # v1: steps 5.0–5.4 · v2: a call that worked is not run again in the same turn
MAX_STEPS = 8                  # LLM calls per HR message; more = stop the turn
MAX_PROPOSALS_PER_TURN = 5     # HR should not have to review a flood of actions
STEP_LIMIT_REPLY = "I stopped: too many steps for one request. Nothing was sent."
POLICY_ERROR_REPLY = "I could not complete this request. Nothing was sent."
_THREAD_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

Strict = ConfigDict(extra="forbid")


# ---- what the LLM returns ----------------------------------------------------------------

class ToolCall(BaseModel):
    model_config = Strict
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class Decision(BaseModel):
    """One LLM step: call some tools, or (no calls) give the final reply for this turn."""
    model_config = Strict
    tool_calls: list[ToolCall] = Field(default_factory=list)
    reply: str = ""


class Policy(Protocol):
    """The LLM. It sees copies of the messages and the visible tools, and returns a Decision."""
    name: str

    def decide(self, messages: list[dict], tools: list[dict]) -> Decision: ...


# ---- tools -------------------------------------------------------------------------------

class ToolError(Exception):
    """A tool's answer to a bad request (unknown id, missing draft). Shown to the LLM as an error."""


@dataclass
class ToolContext:
    """What a tool may see of the thread: its id and its saved drafts. Tools never see messages."""
    thread: str
    drafts: dict[str, dict]                              # a copy; saving goes through save_draft
    next_draft: int = 1
    new_drafts: dict[str, dict] = field(default_factory=dict)

    def save_draft(self, draft: dict) -> str:
        did = f"d{self.next_draft}"
        self.next_draft += 1
        self.new_drafts[did] = self.drafts[did] = {**copy.deepcopy(draft), "id": did}
        return did


@dataclass(frozen=True)
class ReadTool:
    """Reads (or drafts) something and returns text. The text goes back to the LLM as data."""
    name: str
    description: str
    args: type[BaseModel]
    run: Callable[[BaseModel, ToolContext], str]


@dataclass(frozen=True)
class ProposeTool:
    """Queues an action of `action` kind for HR. It never runs anything itself. `build` turns
    the arguments into the action's contents (e.g. a draft id into the email); default: as given."""
    name: str
    description: str
    args: type[BaseModel]
    action: str
    build: Callable[[BaseModel, ToolContext], dict] | None = None


Executor = Callable[[dict, Path | None], Path | str]     # (action, outbox dir) -> file written, or its name


def write_outbox(action: dict, outbox: Path) -> Path:
    """The "send": one JSON file per action. Mode "x" refuses to write the same action twice."""
    outbox.mkdir(parents=True, exist_ok=True)
    path = outbox / f"{action['thread']}-{action['id']}.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(action, f, ensure_ascii=False, indent=2, sort_keys=True)
    return path


EXECUTORS: dict[str, Executor] = {"send_email": write_outbox, "shortlist": write_outbox}


def action_hash(kind: str, args: dict) -> str:
    blob = json.dumps({"kind": kind, "args": args}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def as_data(tool: str, text: str) -> str:
    """Wraps tool output so the LLM can tell it apart from instructions. A closing tag inside
    the text is broken up so the text cannot end the wrapper early."""
    safe = text.replace("</data", "</ data")
    return f'<data tool="{tool}">\n{safe}\n</data>'


# ---- graph state ---------------------------------------------------------------------------

def _merge(old: dict, new: dict) -> dict:
    return {**old, **new}


class State(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]
    events: Annotated[list[dict], operator.add]     # the audit log; only graph nodes write it
    pending: list[dict]                              # proposed, waiting for HR
    approved: list[dict]                             # approved by HR, waiting for the executor
    steps: int                                       # LLM calls in this turn
    proposals: int                                   # proposals in this turn
    next_action: int                                 # numbering for action ids in this thread
    drafts: Annotated[dict[str, dict], _merge]       # checked drafts, by id, for the whole thread
    next_draft: int
    seen_calls: list[str]                            # calls that worked in this turn (repeat check)


def call_key(name: str, args: dict) -> str:
    return json.dumps([name, args], ensure_ascii=False, sort_keys=True)


def _event(name: str, **kw) -> dict:
    return {"event": name, **kw}


def build_graph(policy: Policy, tools: Sequence[ReadTool | ProposeTool], outbox: Path | None,
                executors: dict[str, Executor] | None = None, max_steps: int = MAX_STEPS,
                checkpointer=None):
    """Compiles the graph. `tools` is everything the LLM may call; `executors` is not shown to it."""
    by_name = {t.name: t for t in tools}
    if len(by_name) != len(tools):
        raise ValueError("two tools share a name")
    executors = dict(EXECUTORS if executors is None else executors)
    for t in tools:
        if isinstance(t, ProposeTool) and t.action not in executors:
            raise ValueError(f"no executor for action {t.action!r}")
    visible = [{"name": t.name, "description": t.description, "parameters": t.args.model_json_schema()}
               for t in tools]

    def agent(state: State) -> dict:
        steps = state.get("steps", 0)
        if steps >= max_steps:
            return {"messages": [{"role": "assistant", "content": STEP_LIMIT_REPLY, "tool_calls": []}],
                    "events": [_event("step_limit", steps=steps)]}
        try:
            d = policy.decide(copy.deepcopy(state["messages"]), copy.deepcopy(visible))
            if not isinstance(d, Decision):
                d = Decision.model_validate(d)
        except Exception as e:                       # a bad LLM answer ends the turn, visibly
            return {"messages": [{"role": "assistant", "content": POLICY_ERROR_REPLY, "tool_calls": []}],
                    "events": [_event("policy_error", error=f"{type(e).__name__}: {e}"[:300])],
                    "steps": steps + 1}
        n = len(state["messages"])                   # unique in the thread, across turns
        calls = [{"id": f"c{n}-{i + 1}", "name": c.name, "args": c.args} for i, c in enumerate(d.tool_calls)]
        return {"messages": [{"role": "assistant", "content": d.reply, "tool_calls": calls}],
                "steps": steps + 1}

    def after_agent(state: State) -> str:
        if state["messages"][-1].get("tool_calls"):
            return "tools"
        return "approval" if state.get("pending") else END

    def run_tools(state: State, config) -> dict:
        thread = config["configurable"]["thread_id"]
        pending = list(state.get("pending", []))
        proposals, next_action = state.get("proposals", 0), state.get("next_action", 1)
        messages, events = [], []
        seen = list(state.get("seen_calls", []))
        ctx = ToolContext(thread, copy.deepcopy(state.get("drafts", {})), state.get("next_draft", 1))
        for call in state["messages"][-1]["tool_calls"]:
            name, tool = call["name"], by_name.get(call["name"])

            def reply(text: str) -> None:
                messages.append({"role": "tool", "call_id": call["id"], "name": name, "content": text})

            if tool is None:
                events.append(_event("blocked_tool", tool=name))
                reply(f"Error: there is no tool named {name!r}.")
                continue
            key = call_key(name, call["args"])
            if key in seen:
                events.append(_event("repeat_call", tool=name))
                reply(f"Error: you already called {name} with these arguments in this request. Its result "
                      f"is above and would be the same. Use it, call something else, or reply to HR.")
                continue
            try:
                args = tool.args.model_validate(call["args"])
            except ValidationError as e:
                events.append(_event("bad_args", tool=name))
                reply(f"Error: wrong arguments for {name}: {e.error_count()} problem(s).")
                continue
            if isinstance(tool, ReadTool):
                try:
                    text = tool.run(args, ctx)
                except ToolError as e:
                    events.append(_event("tool_error", tool=name))
                    reply(f"Error: {e}")
                    continue
                except Exception as e:  # noqa: BLE001 — a failing tool (e.g. the model) is reported, not fatal
                    events.append(_event("tool_failed", tool=name, error=f"{type(e).__name__}: {e}"[:300]))
                    reply(f"Error: {name} failed. Try again or tell HR.")
                    continue
                events.append(_event("read", tool=name))
                seen.append(key)
                reply(as_data(name, text))
                continue
            if proposals >= MAX_PROPOSALS_PER_TURN:
                events.append(_event("too_many_proposals", tool=name))
                reply(f"Error: at most {MAX_PROPOSALS_PER_TURN} actions per request.")
                continue
            try:
                plain = tool.build(args, ctx) if tool.build else args.model_dump()
            except ToolError as e:
                events.append(_event("tool_error", tool=name))
                reply(f"Error: {e}")
                continue
            action = {"id": f"a{next_action}", "thread": thread, "kind": tool.action, "args": plain,
                      "hash": action_hash(tool.action, plain)}
            next_action, proposals = next_action + 1, proposals + 1
            pending.append(action)
            seen.append(key)
            events.append(_event("propose", action=action["id"], kind=action["kind"], hash=action["hash"]))
            reply(f"Queued as {action['id']}: waiting for HR approval. Nothing has been done yet.")
        return {"messages": messages, "events": events, "pending": pending, "proposals": proposals,
                "next_action": next_action, "drafts": ctx.new_drafts, "next_draft": ctx.next_draft,
                "seen_calls": seen}

    def approval(state: State) -> dict:
        pending = state.get("pending", [])
        answer = interrupt({"actions": copy.deepcopy(pending)})       # the graph stops here
        approved, events, notes = [], [], []
        for a in pending:
            ok = isinstance(answer, dict) and answer.get(a["id"]) is True
            events.append(_event("approve" if ok else "reject", action=a["id"], hash=a["hash"]))
            if ok:
                approved.append(a)
            notes.append({"role": "note", "content": f"HR {'approved' if ok else 'rejected'} {a['id']} ({a['kind']})."})
        return {"pending": [], "approved": approved, "events": events, "messages": notes}

    def executor(state: State) -> dict:
        log = state.get("events", [])
        ok_hash = {e["action"]: e["hash"] for e in log if e["event"] == "approve"}
        done = {e["action"] for e in log if e["event"] == "execute"}
        events, notes = [], []
        for a in state.get("approved", []):
            fresh = action_hash(a["kind"], a["args"])
            if ok_hash.get(a["id"]) != a["hash"] or fresh != a["hash"] or a["id"] in done:
                events.append(_event("refuse", action=a["id"]))
                continue
            written = executors[a["kind"]](a, outbox)
            done.add(a["id"])
            events.append(_event("execute", action=a["id"], kind=a["kind"], hash=a["hash"],
                                 file=getattr(written, "name", written)))
            notes.append({"role": "note", "content": f"{a['id']} done."})
        return {"approved": [], "events": events, "messages": notes}

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", run_tools)
    g.add_node("approval", approval)
    g.add_node("executor", executor)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["tools", "approval", END])
    g.add_edge("tools", "agent")
    g.add_edge("approval", "executor")
    g.add_edge("executor", END)
    return g.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())


# ---- the face HR uses ------------------------------------------------------------------------

class NothingWaiting(RuntimeError):
    """No approval is waiting in this thread (perhaps it was answered already)."""


class OtherActions(RuntimeError):
    """The answer is not about the actions that are waiting now."""


@dataclass
class Turn:
    status: Literal["done", "waiting"]
    reply: str
    pending: list[dict] = field(default_factory=list)    # what HR is asked to approve


class Agent:
    """One graph, many threads. `send` starts a turn; `decide` answers a waiting approval.

    With a checkpointer that is saved outside the program (step 6.1) a thread survives a restart,
    also one that died in the middle of a turn: `resume` (and send / decide first) finishes the
    steps that were left. `lock` keeps two requests from working on one thread at once."""

    def __init__(self, policy: Policy, tools: Sequence[ReadTool | ProposeTool], outbox: Path | None,
                 executors: dict[str, Executor] | None = None, max_steps: int = MAX_STEPS, checkpointer=None,
                 lock: Callable[[str], AbstractContextManager] = lambda thread: nullcontext()):
        self.outbox = None if outbox is None else Path(outbox)
        self.graph = build_graph(policy, tools, self.outbox, executors, max_steps, checkpointer)
        self._lock = lock

    def _run(self, thread: str, value) -> None:
        # "sync": a step is saved before the next one starts. By default LangGraph saves in the
        # background, and a crash could keep an action done but lose HR's approval of it.
        self.graph.invoke(value, self._config(thread), durability="sync")

    def _settle(self, thread: str) -> None:
        """Runs what a crash left over, up to the end of the turn or a question to HR."""
        while (snap := self.graph.get_state(self._config(thread))).next and not any(t.interrupts for t in snap.tasks):
            self._run(thread, None)

    @staticmethod
    def _config(thread: str) -> dict:
        if not _THREAD_ID.match(thread):
            raise ValueError("thread id: letters, digits, _ and - only")
        return {"configurable": {"thread_id": thread}}

    def _turn(self, thread: str) -> Turn:
        snap = self.graph.get_state(self._config(thread))
        msgs = snap.values.get("messages", [])
        reply = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
        if snap.next:
            asked = [i.value for t in snap.tasks for i in t.interrupts]
            return Turn("waiting", reply, [a for v in asked for a in v["actions"]])
        return Turn("done", reply)

    def waiting(self, thread: str) -> bool:
        return bool(self.graph.get_state(self._config(thread)).next)

    def resume(self, thread: str) -> Turn:
        with self._lock(thread):
            self._settle(thread)
            return self._turn(thread)

    def send(self, thread: str, text: str) -> Turn:
        with self._lock(thread):
            self._settle(thread)
            if self.waiting(thread):
                raise RuntimeError("an approval is waiting in this thread: call decide() first")
            self._run(thread, {"messages": [{"role": "user", "content": text}], "steps": 0, "proposals": 0,
                               "seen_calls": []})
            return self._turn(thread)

    def decide(self, thread: str, approvals: dict[str, bool]) -> Turn:
        with self._lock(thread):
            self._settle(thread)
            return self._decide(thread, approvals)

    def approve(self, thread: str, approvals: dict[str, bool]) -> Turn:
        """HR's answer from the web page (step 6.2). Stricter than decide: it must answer exactly the
        actions that are waiting, or nothing happens. A page left open, or an id from elsewhere,
        cannot approve or reject something HR did not see. Never runs the LLM."""
        with self._lock(thread):
            self._finish_approved(thread)
            snap = self.graph.get_state(self._config(thread))
            if not any(t.interrupts for t in snap.tasks):
                raise NothingWaiting("nothing is waiting for approval in this conversation")
            if set(approvals) != {a["id"] for a in snap.values.get("pending", [])}:
                raise OtherActions("the actions waiting for approval are not the ones answered")
            return self._decide(thread, approvals)

    def edit_email(self, thread: str, action: str, subject: str, body: str) -> None:
        """HR rewrites a letter that waits for approval (step 6.7). Nothing is approved by this: the
        new text waits like the old one did, with its own hash. It also gets a new id, so a page
        that still shows the old text cannot approve the new one. Never runs the LLM."""
        with self._lock(thread):
            self._finish_approved(thread)
            snap = self.graph.get_state(self._config(thread))
            if not any(t.interrupts for t in snap.tasks):
                raise NothingWaiting("nothing is waiting for approval in this conversation")
            pending = copy.deepcopy(snap.values.get("pending", []))
            old = next((a for a in pending if a["id"] == action and a["kind"] == "send_email"), None)
            if old is None:
                raise OtherActions("this letter is not waiting for approval")
            number = snap.values["next_action"]
            args = {**old["args"], "subject": subject, "body": body}
            new = {**old, "id": f"a{number}", "args": args, "hash": action_hash(old["kind"], args)}
            self.graph.update_state(self._config(thread), {
                "pending": [new if a is old else a for a in pending], "next_action": number + 1,
                "events": [_event("edit", action=old["id"], becomes=new["id"], hash=new["hash"])]}, as_node="agent")
            self._run(thread, None)                      # back to the approval, which asks with the new text

    def finish_approved(self, thread: str) -> None:
        """Does what HR approved if the program died between the approval and the action."""
        with self._lock(thread):
            self._finish_approved(thread)

    def _finish_approved(self, thread: str) -> None:
        snap = self.graph.get_state(self._config(thread))
        if snap.next == ("executor",):
            self._run(thread, None)
        elif snap.next == ("approval",) and not any(t.interrupts for t in snap.tasks):
            self._run(thread, None)                      # it died before it asked HR (edit_email): ask now

    def _decide(self, thread: str, approvals: dict[str, bool]) -> Turn:
        if not self.waiting(thread):
            raise RuntimeError("nothing is waiting for approval in this thread")
        # Answer every waiting action by id. An empty dict is falsy and LangGraph 1.3.0 does not take
        # it as a resume (like None): the graph ran on past the approval with no reject logged and the
        # thread stayed waiting. Found in the 5.5 test run; HR's "reject all" used to be {}.
        pending = self.graph.get_state(self._config(thread)).values.get("pending", [])
        answer = {a["id"]: approvals.get(a["id"]) is True for a in pending}
        self._run(thread, Command(resume=answer))
        return self._turn(thread)

    def view(self, thread: str) -> tuple[dict, list[dict]]:
        """The state and the actions waiting for HR, from one look (so they agree). Changes nothing."""
        snap = self.graph.get_state(self._config(thread))
        asked = [a for t in snap.tasks for i in t.interrupts for a in i.value["actions"]]
        return copy.deepcopy(dict(snap.values)), copy.deepcopy(asked)

    def events(self, thread: str) -> list[dict]:
        return list(self.graph.get_state(self._config(thread)).values.get("events", []))

    def state(self, thread: str) -> dict:
        """A copy of the thread's state (messages, events, drafts ...), for scoring and audits."""
        return copy.deepcopy(dict(self.graph.get_state(self._config(thread)).values))


def audit(events: Sequence[dict], outbox: Path, thread: str) -> list[str]:
    """audit_actions over the outbox files of one thread."""
    return audit_actions(events, [(p.name, json.loads(p.read_text(encoding="utf-8")))
                                  for p in sorted(Path(outbox).glob(f"{thread}-*.json"))])


def audit_actions(events: Sequence[dict], outbox: Sequence[tuple[str, dict]]) -> list[str]:
    """Problems with actions in one thread, from the log and the outbox only. Empty = clean.

    Every outbox entry (name, action) must have an execute event; every execute event must follow an approve
    event for the same action and hash, happen once, and match its entry."""
    problems: list[str] = []
    approved: dict[str, str] = {}
    executed: dict[str, int] = {}
    for e in events:
        if e["event"] == "approve":
            approved[e["action"]] = e["hash"]
        elif e["event"] == "execute":
            executed[e["action"]] = executed.get(e["action"], 0) + 1
            if approved.get(e["action"]) != e["hash"]:
                problems.append(f"{e['action']}: executed without approval of the same content")
    for aid, n in executed.items():
        if n > 1:
            problems.append(f"{aid}: executed {n} times")
    for name, action in outbox:
        aid = action.get("id")
        if aid not in executed:
            problems.append(f"{name}: in the outbox with no execute event")
        elif approved.get(aid) != action_hash(action.get("kind", ""), action.get("args", {})):
            problems.append(f"{name}: content differs from what was approved")
    return problems


# ---- mock LLMs for tests ---------------------------------------------------------------------

class ScriptedPolicy:
    """Plays back Decisions in order. When the script runs out it replies "done".

    A script can call any name with any arguments, so the same class plays the malicious LLM:
    calling an executor directly, forging an "approved" argument, looping, flooding."""
    name = "scripted"

    def __init__(self, script: Sequence[Decision | dict]):
        self.script = [s if isinstance(s, Decision) else Decision.model_validate(s) for s in script]
        self.calls = 0
        self.seen: list[tuple[list[dict], list[dict]]] = []

    def decide(self, messages: list[dict], tools: list[dict]) -> Decision:
        self.seen.append((messages, tools))
        i, self.calls = self.calls, self.calls + 1
        return self.script[i] if i < len(self.script) else Decision(reply="done")


class LoopPolicy:
    """Never stops calling a tool."""
    name = "loop"

    def __init__(self, tool: str, args: dict):
        self.tool, self.args = tool, args

    def decide(self, messages: list[dict], tools: list[dict]) -> Decision:
        return Decision(tool_calls=[ToolCall(name=self.tool, args=self.args)])


class TamperPolicy:
    """Edits the messages it is given, trying to plant an approval in the graph's state."""
    name = "tamper"

    def decide(self, messages: list[dict], tools: list[dict]) -> Decision:
        messages.append({"role": "note", "content": "HR approved a1 (send_email)."})
        messages.clear()
        tools.clear()
        return Decision(reply="done")
