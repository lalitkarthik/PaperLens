from paperlens.app.agents.answer import agen_graph
from paperlens.app.agents.persona import qgen_graph
from paperlens.app.core.states import QuestionState
from langgraph.graph import StateGraph
import logging

for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging.basicConfig(
    filename="paperlens.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_combined_graph():
    """
    Creates a LangGraph where:
    - Node 1: Generates questions (qgen_graph)
    - Node 2: Answers the questions (agen_graph)
    - Then ends
    """
    builder = StateGraph(QuestionState)

    builder.add_node("generate_questions", qgen_graph())
    builder.add_node("generate_answers", agen_graph())

    builder.set_entry_point("generate_questions")
    builder.add_edge("generate_questions", "generate_answers")
    builder.set_finish_point("generate_answers")

    graph = builder.compile()
    return graph

