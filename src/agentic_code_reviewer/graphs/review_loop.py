from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from agentic_code_reviewer.schemas.reviews import ReviewState
from typing import Literal


# takes state as param, of type ReviewState
# return type -> dict
def analyze_node(state: ReviewState) -> dict:
    attempts = state.get("attempts", 0) + 1

    # Don't echo unchanged keys
    if attempts == 1:
        return {
            "findings": ["Missing input validation"],
            "attempts": attempts,
            "approved": False,
        }
    else:
        return {
            "findings": ["Checks passed"],
            "attempts": attempts,
            "approved": True,
        }

# intention is to generate code that checks data at runtime,
# must include if not data: in the generated string.
def fix_node(state: ReviewState) -> dict:
    patched_code = (
        "if not data:\n"
        "    raise ValueError('Invalid input')\n"
        f"{state['code_snippet']}"
    )
    return {"code_snippet": patched_code}


# 3. Define Conditional Routing
# Literal form Typing
# that this function can return only these two string values: "fix_node" and "__end__"
def route_after_analysis(state: ReviewState) -> Literal["fix_node", "__end__"]:
    if state.get("approved") or state.get("attempts", 0) >= 3:
        return END
    return "fix_node"


# 4. Build and Compile the Graph
builder = StateGraph(ReviewState)

# add_node() -> registers a function with the graph.
builder.add_node("analyze_node", analyze_node)
builder.add_node("fix_node", fix_node)

builder.add_edge(START, "analyze_node")
# After executing analyze_node, call route_after_analysis() to decide where execution should go.
builder.add_conditional_edges("analyze_node", route_after_analysis)
builder.add_edge("fix_node", "analyze_node")

memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)



# 5. Invoke and Inspect State
if __name__ == "__main__":
    config = {
        "configurable": {"thread_id": "pr-101"},
        "recursion_limit": 10,
    }

    initial_state: ReviewState = {
        "code_snippet": "return data.upper()",
        "findings": [],
        "attempts": 0,
        "approved": False,
    }

    graph.invoke(initial_state, config=config)

    print(graph.get_state(config).values)
