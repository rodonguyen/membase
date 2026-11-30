from membase.react import Decision, Fact, ask_once, ask_react, parse_decision


def test_parse_decision_strips_fence():
    raw = '```json\n{"enough": false, "next_query": "city", "answer": null}\n```'
    decision = parse_decision(raw)
    assert decision.enough is False
    assert decision.next_query == "city"
    assert decision.answer is None


def test_react_stops_when_enough():
    calls = []

    def search(query):
        calls.append(query)
        return [Fact("e1", "Rodo lives in Brisbane")], 0.1

    def decide(question, facts, sent, omitted=0):
        return Decision(enough=True, answer="from the decision prompt")

    result = ask_react(
        "Where does Rodo live?",
        search,
        decide,
        lambda q, f: "Brisbane",
    )
    assert result.stopped_because == "enough"
    assert result.answer == "Brisbane"
    assert calls == ["Where does Rodo live?"]
    assert len(result.rounds) == 1


def test_oneshot_and_react_share_the_answer_step():
    def search(query):
        return [Fact("e1", "Brisbane")], 0.0

    def decide(question, facts, sent, omitted=0):
        return Decision(enough=True, answer="from the decision prompt")

    def answer(question, facts):
        return f"{question}:{facts[0].text}"

    once = ask_once("Where?", search, answer)
    react = ask_react("Where?", search, decide, answer, max_rounds=2)
    assert once.answer == react.answer == "Where?:Brisbane"


def test_react_stops_when_the_next_query_repeats():
    def search(query):
        return [Fact(query, f"fact for {query}")], 0.2

    def decide(question, facts, sent, omitted=0):
        if len(sent) == 1:
            return Decision(enough=False, action="search", next_query="follow up")
        return Decision(enough=False, action="search", next_query="follow up")

    result = ask_react(
        "q",
        search,
        decide,
        lambda q, f: "forced",
        max_rounds=3,
    )
    assert result.stopped_because == "no_new_query"
    assert [r.query for r in result.rounds] == ["q", "follow up"]
    assert result.answer == "forced"


def test_react_expands_one_uuid_then_stops():
    calls = []

    def search(query):
        return [Fact("e1", "a fact", "edge")], 0.0

    def expand(kind, uuid):
        calls.append((kind, uuid))
        return [Fact("n1", "neighbour", "entity")], 0.2

    def decide(question, facts, sent, omitted=0):
        if len(sent) == 1 and not calls:
            return Decision(enough=False, action="expand_entity", uuid="e1")
        return Decision(enough=True)

    result = ask_react("q", search, decide, lambda q, f: "done", expand=expand, max_rounds=5)
    assert calls == [("expand_entity", "e1")]
    assert result.stopped_because == "enough"
    assert [r.query for r in result.rounds] == ["q", "expand_entity e1"]


def test_round_returns_at_most_50_new_facts():
    seen = {}

    def search(query):
        return [Fact(str(i), f"fact {i}") for i in range(80)], 0.0

    def decide(question, facts, sent, omitted=0):
        seen["n"] = len(facts)
        seen["omitted"] = omitted
        return Decision(enough=True)

    ask_react("q", search, decide, lambda q, f: "done")
    assert seen == {"n": 50, "omitted": 30}


def test_react_hits_cap():
    n = {"i": 0}

    def search(query):
        n["i"] += 1
        return [Fact(str(n["i"]), query)], 0.0

    def decide(question, facts, sent, omitted=0):
        return Decision(enough=False, action="search", next_query=f"q{len(sent)}")

    result = ask_react("start", search, decide, lambda q, f: "capped", max_rounds=3)
    assert result.stopped_because == "cap"
    assert len(result.rounds) == 3
    assert result.answer == "capped"


def test_oneshot_searches_once():
    calls = []

    def search(query):
        calls.append(query)
        return [Fact("1", "a fact")], 0.05

    result = ask_once("q", search, lambda q, facts: f"{len(facts)} facts")
    assert result.mode == "oneshot"
    assert result.answer == "1 facts"
    assert calls == ["q"]


def test_decision_prompt_is_the_balanced_rule():
    from membase.prompts import SYSTEM_PROMPT

    assert "One reply may contain one tool call, or no tool call." in SYSTEM_PROMPT
    assert "not run" in SYSTEM_PROMPT
    assert "can support an answer" in SYSTEM_PROMPT
