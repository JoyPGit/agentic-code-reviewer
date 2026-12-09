import operator
from typing import TypedDict, Annotated, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.types import Command, interrupt

class PRReviewState(TypedDict):
    pr_id: str
    code_snippet: str
    findings: Annotated[list[str], operator.add] # accumulating reducer
    human_approved: bool
    status: str #(e.g., "pending", "published", "rejected")

# 2. Specialist Subgraph (security_subgraph)
def scan_secrets(state: PRReviewState) -> dict:
    snippet_lower = state["code_snippet"].lower()
    if "secret_key" in snippet_lower or "password" in snippet_lower:
        return {"findings": ["Hardcoded secret detected"]}
    return {"findings": ["No hardcoded secrets"]}

def scan_injection(state: PRReviewState) -> dict:
    snippet = state["code_snippet"]
    if "eval(" in snippet or "SELECT * FROM" in snippet:
        return {"findings": ["Unsafe dynamic execution/query"]}
    return {"findings": ["No injection patterns"]}


sub_builder = StateGraph(PRReviewState)
sub_builder.add_node("scan_secrets", scan_secrets)
sub_builder.add_node("scan_injection", scan_injection)

sub_builder.add_edge(START, "scan_secrets")
sub_builder.add_edge("scan_secrets", "scan_injection")
sub_builder.add_edge("scan_injection", END)

security_subgraph = sub_builder.compile()


# 3. Parent Graph Nodes & interrupt() Gate
# Command from langgraph.types
def approval_gate_node(
    state: PRReviewState,
) -> Command[Literal["publish_node", "reject_node"]]:
    decision = interrupt(
        {
            "pr_id": state["pr_id"],
            "findings": state["findings"],
            "question": "Approve posting these review findings?",
        }
    )

    is_approved = decision is True or (
        isinstance(decision, dict) and decision.get("approved") is True
    )

    if is_approved:
        return Command(
            update={"human_approved": True},
            goto="publish_node",
        )
    return Command(
        update={"human_approved": False},
        goto="reject_node",
    )


def publish_node(state: PRReviewState) -> dict:
    return {"status": "published"}


def reject_node(state: PRReviewState) -> dict:
    return {"status": "rejected"}

# Build and Compile Parent Graph
parent_builder = StateGraph(PRReviewState)

parent_builder.add_node("security_review", security_subgraph)
parent_builder.add_node("approval_gate_node", approval_gate_node)
parent_builder.add_node("publish_node", publish_node)
parent_builder.add_node("reject_node", reject_node)

parent_builder.add_edge(START, "security_review")
parent_builder.add_edge("security_review", "approval_gate_node")
parent_builder.add_edge("publish_node", END)
parent_builder.add_edge("reject_node", END)

memory = InMemorySaver()
graph = parent_builder.compile(checkpointer=memory)


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "pr-202"}}
    initial_state: PRReviewState = {
        "pr_id": "PR-202",
        "code_snippet": "SECRET_KEY = '12345'\nprint(data)",
        "findings": [],
        "human_approved": False,
        "status": "pending",
    }

    paused = graph.invoke(initial_state, config=config)
    print("Interrupt payload:", paused.get("__interrupt__"))
    print("Next node while paused:", graph.get_state(config).next)

    final_state = graph.invoke(Command(resume={"approved": True}), config=config)
    print("Final status:", final_state["status"])
    print("Accumulated findings:", final_state["findings"])