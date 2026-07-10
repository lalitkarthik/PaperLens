from langgraph.graph import StateGraph, START, END
import logging
from paperlens.app.core.states import PaperState
from paperlens.app.agents.critic import run_combined_graph
from paperlens.app.agents.checker import create_fact_checker_graph

logging.basicConfig(
    filename="paperlens.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def qa_node(state: PaperState) -> dict:
    critic_graph = run_combined_graph()
    updated_qa_results = critic_graph.invoke(state.qa_results)
    return {"qa_results": updated_qa_results}


def fact_checker_node(state: PaperState) -> dict:
    fact_checker_graph = create_fact_checker_graph()
    updated_fc_state = fact_checker_graph.invoke(
        state.fact_checker_results,
        {"recursion_limit": 1000}
    )
    return {"fact_checker_results": updated_fc_state}

def combine_results_node(state: PaperState) -> PaperState:
    state.overall_assessment.factual = state.fact_checker_results.is_factual
    state.overall_assessment.fact_checker_score = state.fact_checker_results.average_score
    state.overall_assessment.publishability = state.qa_results.publishability
    state.overall_assessment.suggestions = state.qa_results.suggestions
    return state


def create_paperlens_pipeline():
    builder = StateGraph(PaperState)
    builder.add_node("qa_node", qa_node)
    builder.add_node("fact_checker_node", fact_checker_node)
    builder.add_node("combine_results_node", combine_results_node)

    builder.add_edge(START, "qa_node")
    builder.add_edge(START, "fact_checker_node")

    builder.add_edge(["qa_node", "fact_checker_node"], "combine_results_node")
    builder.add_edge("combine_results_node", END)

    return builder.compile()
