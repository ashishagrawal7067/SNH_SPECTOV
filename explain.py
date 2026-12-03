"""Plain-language reasons and the evidence graph."""
import networkx as nx


def label(field):
    return "repayment burden" if field == "burden" else field.replace("_", " ")


def sentences(contributions, top=3):
    """The facts that moved the risk the most."""
    ordered = sorted(contributions.items(), key=lambda item: -abs(item[1]))[:top]
    return [f"Your {label(name)} {'raised' if push > 0 else 'lowered'} the estimated risk "
            f"(compared with a typical applicant)." for name, push in ordered
            if abs(push) > 0.01]


def evidence_graph(trace):
    """source -> fact -> decision, as a NetworkX directed graph."""
    graph = nx.DiGraph()
    decision = f"Decision: {trace['decision']}"
    graph.add_node(decision, kind="decision")
    conflicted = {c["field"] for c in trace["conflicts"]}
    for fact in trace["evidence_used"]:
        name = f"{label(fact['field'])} = {fact['value']:g}"
        graph.add_node(name, kind="conflict" if fact["field"] in conflicted else "fact")
        graph.add_node(fact["source"], kind="source")
        graph.add_edge(fact["source"], name)
        graph.add_edge(name, decision)
    for c in trace["conflicts"]:
        name = f"other {label(c['field'])} = {c['other']:g}"
        graph.add_node(name, kind="conflict")
        graph.add_node(c["other_source"], kind="source")
        graph.add_edge(c["other_source"], name)
        graph.add_edge(name, decision, style="dashed")
    for field in trace["missing"]:
        name = f"MISSING: {label(field)}"
        graph.add_node(name, kind="missing")
        graph.add_edge(name, decision, style="dashed")
    return graph


def to_dot(graph):
    """Convert to the text format Streamlit can draw."""
    colours = {"source": "#cfe2ff", "fact": "#e2f0d9", "conflict": "#f8b4b4",
               "missing": "#ffe69c", "decision": "#d9d2e9"}
    lines = ["digraph G {", "rankdir=LR;",
             'node [shape=box, style="rounded,filled", fontname=Arial, fontcolor=black];']
    for node, data in graph.nodes(data=True):
        lines.append(f'"{node}" [fillcolor="{colours[data["kind"]]}"];')
    for a, b, data in graph.edges(data=True):
        lines.append(f'"{a}" -> "{b}" [style={data.get("style", "solid")}];')
    return "\n".join(lines + ["}"])
