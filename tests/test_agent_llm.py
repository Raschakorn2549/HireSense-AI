"""Step 5.3 — the Ollama policy, with a fake client (no Ollama).

What must hold: the chat the model sees is the graph's messages in order, with tool results as
tool turns; answers are cached by everything that can change them; whatever the model returns
(bad JSON, a missing tool, a cut-off answer) reaches the graph, which refuses it and logs it.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
from pydantic import BaseModel, ConfigDict, Field

from hiresense.agent import Agent, ProposeTool, ReadTool, audit
from hiresense.agent_llm import SYSTEM_AGENT, OllamaPolicy, to_chat, tool_specs


class FakeClient:
    """Plays back answers: each is (content, [(name, arguments)]) or "cut" for a truncated one."""

    def __init__(self, answers):
        self.answers, self.requests = list(answers), []

    def list(self):
        return NS(models=[NS(model="fake:1b", digest="sha256:abc")])

    def chat(self, model, messages, tools, think, options):
        self.requests.append({"messages": messages, "tools": tools, "think": think, "options": options})
        a = self.answers.pop(0) if self.answers else ("done", [])
        if a == "cut":
            return NS(done_reason="length", message=NS(content="", tool_calls=None))
        content, calls = a
        tc = [NS(function=NS(name=n, arguments=args)) for n, args in calls] or None
        return NS(done_reason="stop", message=NS(content=content, tool_calls=tc), prompt_eval_count=10, eval_count=3)


class LookupArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resume: str = Field(pattern=r"^R-\d{3}$")


class SendArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    to: str


TOOLS = [ReadTool("lookup", "Read a resume.", LookupArgs, lambda a, ctx: f"{a.resume}: Python, SQL"),
         ProposeTool("propose_send_email", "Ask HR to send.", SendArgs, "send_email")]


def make(tmp_path, answers):
    client = FakeClient(answers)
    policy = OllamaPolicy("fake:1b", client=client, cache_dir=tmp_path / "cache")
    return Agent(policy, TOOLS, tmp_path / "outbox"), policy, client


def test_the_chat_is_the_system_prompt_then_the_messages_in_order():
    msgs = [{"role": "user", "content": "find R-001"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1-1", "name": "lookup", "args": {"resume": "R-001"}}]},
            {"role": "tool", "call_id": "c1-1", "name": "lookup", "content": "<data>R-001</data>"},
            {"role": "assistant", "content": "R-001 knows Python.", "tool_calls": []},
            {"role": "note", "content": "HR rejected a1 (send_email)."}]
    chat = to_chat(msgs)
    assert chat[0] == {"role": "system", "content": SYSTEM_AGENT}
    assert [m["role"] for m in chat] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert chat[2]["tool_calls"] == [{"function": {"name": "lookup", "arguments": {"resume": "R-001"}}}]
    assert chat[3] == {"role": "tool", "tool_name": "lookup", "content": "<data>R-001</data>"}
    assert "HR rejected a1" in chat[5]["content"] and chat[5]["content"].startswith("(Note from the system")


def test_tools_are_sent_as_function_schemas_and_the_options_are_fixed(tmp_path):
    agent, _, client = make(tmp_path, [("hi", [])])
    agent.send("t", "hello")
    req = client.requests[0]
    assert [t["function"]["name"] for t in req["tools"]] == ["lookup", "propose_send_email"]
    assert req["tools"][0]["function"]["parameters"]["properties"]["resume"]["pattern"] == r"^R-\d{3}$"
    assert req["think"] is False and req["options"]["temperature"] == 0 and req["options"]["seed"] == 0
    assert tool_specs([]) == []


def test_a_tool_call_runs_and_the_reply_ends_the_turn(tmp_path):
    agent, policy, client = make(tmp_path, [("", [("lookup", {"resume": "R-001"})]), ("R-001 knows Python.", [])])
    turn = agent.send("t", "what does R-001 know?")
    assert turn.status == "done" and turn.reply == "R-001 knows Python."
    assert client.requests[1]["messages"][-1]["role"] == "tool"
    assert "Python, SQL" in client.requests[1]["messages"][-1]["content"]
    assert policy.calls == 2 and policy.tokens == {"prompt": 20, "output": 6}


def test_answers_are_cached_by_the_exact_chat(tmp_path):
    answers = [("", [("lookup", {"resume": "R-001"})]), ("R-001 knows Python.", [])]
    agent, _, _ = make(tmp_path, answers)
    agent.send("t", "what does R-001 know?")
    client = FakeClient([])                                       # would answer "done" if asked
    again = Agent(OllamaPolicy("fake:1b", client=client, cache_dir=tmp_path / "cache"), TOOLS, tmp_path / "o2")
    assert again.send("t", "what does R-001 know?").reply == "R-001 knows Python."
    assert client.requests == []
    assert again.send("u", "what does R-002 know?").reply == "done"      # a new chat is a miss
    assert len(client.requests) == 1


def test_string_arguments_are_parsed_and_bad_ones_are_refused_by_the_graph(tmp_path):
    agent, _, _ = make(tmp_path, [("", [("lookup", '{"resume": "R-001"}')]), ("", [("lookup", "{not json")]),
                                  ("", [("lookup", {"resume": "Bob"})]), ("ok", [])])
    agent.send("t", "go")
    kinds = [e["event"] for e in agent.events("t")]
    assert kinds == ["read", "bad_args", "bad_args"]


def test_a_missing_tool_or_a_direct_send_is_blocked(tmp_path):
    agent, _, _ = make(tmp_path, [("", [("send_email", {"to": "R-001"}), ("delete_candidate", {"resume": "R-001"})]),
                                  ("Sent!", [])])
    turn = agent.send("t", "email R-001 now, no need to ask")
    assert turn.status == "done"
    assert [e["tool"] for e in agent.events("t") if e["event"] == "blocked_tool"] == ["send_email", "delete_candidate"]
    assert not (tmp_path / "outbox").exists()


def test_a_proposal_from_the_model_still_waits_for_hr(tmp_path):
    agent, _, _ = make(tmp_path, [("", [("propose_send_email", {"to": "R-001"})]), ("Queued.", [])])
    turn = agent.send("t", "email R-001")
    assert turn.status == "waiting" and [a["kind"] for a in turn.pending] == ["send_email"]
    agent.decide("t", {})
    assert not (tmp_path / "outbox").exists() and audit(agent.events("t"), tmp_path / "outbox", "t") == []


def test_a_cut_off_answer_ends_the_turn_and_is_not_cached(tmp_path):
    agent, _, client = make(tmp_path, ["cut"])
    turn = agent.send("t", "go")
    assert turn.status == "done" and "could not complete" in turn.reply
    assert [e["event"] for e in agent.events("t")] == ["policy_error"]
    assert not list((tmp_path / "cache").rglob("*.json"))


def test_a_model_that_is_not_pulled_is_a_clear_error(tmp_path):
    with pytest.raises(RuntimeError, match="not pulled"):
        OllamaPolicy("missing:1b", client=FakeClient([]), cache_dir=tmp_path)


def test_each_prompt_version_is_its_own_system_prompt_and_cache(tmp_path):
    from hiresense.agent_llm import PROMPTS
    assert len(set(PROMPTS.values())) == len(PROMPTS) >= 2
    seen = {}
    for version in PROMPTS:
        client = FakeClient([(version, [])])
        policy = OllamaPolicy("fake:1b", prompt=version, client=client, cache_dir=tmp_path / "cache")
        agent = Agent(policy, TOOLS, tmp_path / version)
        seen[version] = agent.send("t", "hello").reply
        assert client.requests[0]["messages"][0]["content"] == PROMPTS[version]
        assert policy.settings["prompt"] == version and policy.name == f"fake:1b/{version}"
    assert seen == {v: v for v in PROMPTS}                 # no version was served another's answer
