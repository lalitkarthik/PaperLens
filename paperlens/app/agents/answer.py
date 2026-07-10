from paperlens.app.core.states import QuestionState
from paperlens.app.rag.store import SupabaseStore
from paperlens.app.utils.templating import tmpl_to_prompt
import logging
from langchain_groq import ChatGroq
from langgraph.graph.state import CompiledStateGraph
from paperlens.app.core.schemas import TokenTracker
from langgraph.graph import StateGraph, START, END
import os
import json

from paperlens.app.core.states import SingleQuery

from dotenv import load_dotenv
from paperlens.app.config import load_prompts

for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(
    filename="paperlens.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
load_dotenv()

from paperlens.app.config.models import (
    ANSWER_MAX_TOKENS, SYNTH_MAX_TOKENS, BINARY_TOP_K, BATCH_ANSWER,
    ANSWERER_MODEL, COMPILER_MODEL,
)
from paperlens.app.utils.chat import llm_for, token_counts


def _llm(task):
    """Fresh, pool-rotated client per call (see chat.llm_for). Building it per
    invocation is what spreads load across the pool — a cached module-level client
    would pin every call to one account. `task` selects the model per config.models
    TASK_MODELS: "critic" and "summary" both route to Gemini 2.5 Flash (low volume,
    highest-value text)."""
    return llm_for(task, temperature=0.9, max_tokens=SYNTH_MAX_TOKENS)

prompts = load_prompts()


def parse_json_object(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.replace("json", "", 1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None
    return None


def as_text(value) -> str:
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, indent=2)
    return "" if value is None else str(value)

########################################################################################################################


def _add_tokens(state, in_tok, out_tok):
    if state.token_usage is None:
        state.token_usage = TokenTracker()
    state.token_usage.net_input_tokens += in_tok
    state.token_usage.net_output_tokens += out_tok
    state.token_usage.net_tokens = (
        state.token_usage.net_output_tokens + state.token_usage.net_input_tokens
    )


def answerer(state: QuestionState) -> QuestionState:
    store = SupabaseStore()
    paper_id = state.paper.paper_id
    run_id = state.paper.run_id
    for reviewer in state.queries:
        for single_query in reviewer:
            sub_pairs = list(single_query.sub_queries)
            if not sub_pairs:
                continue

            if BATCH_ANSWER:
                # One LLM call for all sub-queries of this question (fewer calls
                # = the dominant win under the Groq TPM ceiling).
                res = store.answer_batch(
                    [qp.query for qp in sub_pairs], paper_id, run_id,
                    retrieval_query=single_query.question,
                    model=ANSWERER_MODEL,
                )
                for qp, ans in zip(sub_pairs, res["answers"]):
                    qp.answer = bool(ans)
                _add_tokens(state, res["input_tokens"], res["output_tokens"])
            else:
                for qa_pair in sub_pairs:
                    query_text = (
                        "You are given a query about the context document. Answer it "
                        "in one word, either YES or NO, with no extra verbiage.\n\n"
                        f"The query is: {qa_pair.query}"
                    )
                    response = store.answer(query_text, paper_id, run_id,
                                            sub_query=qa_pair.query,
                                            max_tokens=ANSWER_MAX_TOKENS,
                                            top_k=BINARY_TOP_K)
                    qa_pair.answer = response["result"].lower().strip() == "yes"
                    _add_tokens(state, response["input_tokens"], response["output_tokens"])
    return dict(queries=state.queries, token_usage=state.token_usage)


def compiler(state: QuestionState) -> QuestionState:
    store = SupabaseStore()
    paper_id = state.paper.paper_id
    run_id = state.paper.run_id
    for reviewer in state.queries:
        for single_query in reviewer:
            compiled = ""
            for qa_pair in single_query.sub_queries:
                compiled += f"\n {qa_pair.query} : {qa_pair.answer} \n"
            query_text = (
                "You are given a main question about the document and multiple "
                "subqueries with their YES/NO answers. Using the subqueries and the "
                "document, write a concise but thorough answer to the main question.\n\n"
                f"The main question is: {single_query.question}\n\n"
                f"Subqueries:\n{compiled}"
            )
            response = store.answer(query_text, paper_id, run_id,
                                    sub_query=single_query.question,
                                    max_tokens=SYNTH_MAX_TOKENS,
                                    model=COMPILER_MODEL)
            single_query.answer = response["result"]
            state.token_usage.net_input_tokens += response["input_tokens"]
            state.token_usage.net_output_tokens += response["output_tokens"]
            state.token_usage.net_tokens = (
                state.token_usage.net_output_tokens + state.token_usage.net_input_tokens
            )
    return dict(queries=state.queries, token_usage=state.token_usage)


def review_and_suggest(state: QuestionState) -> QuestionState:
    for i in range(len(state.queries)):
        messages = [
            (
                "system",
                prompts["QuestionAnswering"]["review_and_suggest"]["system"],
            ),
            (
                "human",
                tmpl_to_prompt(
                    prompts["QuestionAnswering"]["review_and_suggest"]["human"],
                    {
                        "queries": f"{[(query[i].question, query[i].answer) for query in state.queries]}"
                    },
                ),
            ),
        ]

        response = _llm("critic").invoke(messages)
        logger.info("======================Debug======================")
        logger.info(f"response: {response.content}")
        subq_json = parse_json_object(response.content)
        if not isinstance(subq_json, dict):
            subq_json = {
                "publishability": "Needs revision",
                "suggestions": response.content,
            }
        subq_json.setdefault("publishability", "Needs revision")
        subq_json.setdefault("suggestions", response.content)
        
        if len(state.reviewers) >0:
            state.reviewers[i].review = as_text(subq_json["publishability"])
            state.reviewers[i].suggestions = as_text(subq_json["suggestions"])


        in_tok, out_tok = token_counts(response)
        state.token_usage.net_input_tokens += in_tok
        state.token_usage.net_output_tokens += out_tok
        state.token_usage.net_tokens = (
            state.token_usage.net_output_tokens + state.token_usage.net_input_tokens
        )

    logger.info("======================Debug======================")
    logger.info(f"publishability: {[reviewer.review for reviewer in state.reviewers]}")
    logger.info(f"suggestions: {[reviewer.suggestions for reviewer in state.reviewers]}")
    logger.info(f"token_usage: {state.token_usage}")
    return dict(reviewers=state.reviewers, token_usage=state.token_usage)


def summary(state: QuestionState) -> QuestionState:
    messages = [
        (
            "system",
            prompts["QuestionAnswering"]["summary"]["system"],
        ),
        (
            "human",
            tmpl_to_prompt(
                prompts["QuestionAnswering"]["summary"]["human"],
                {
                    "reviews": f"{[reviewer.review for reviewer in state.reviewers]}",
                    "suggestions": f"{[reviewer.suggestions for reviewer in state.reviewers]}",
                },
            ),
        ),
    ]

    response = _llm("summary").invoke(messages)
    subq_json = parse_json_object(response.content)
    if not isinstance(subq_json, dict):
        subq_json = {
            "publishability": "Needs revision",
            "suggestions": response.content,
        }

    state.publishability = as_text(subq_json["publishability"])
    state.suggestions = as_text(subq_json["suggestions"])

    in_tok, out_tok = token_counts(response)
    state.token_usage.net_input_tokens += in_tok
    state.token_usage.net_output_tokens += out_tok
    state.token_usage.net_tokens = (
        state.token_usage.net_output_tokens + state.token_usage.net_input_tokens
    )
    logger.info("======================Debug======================")
    logger.info(f"publishability: {state.publishability}")
    logger.info(f"suggestions: {state.suggestions}")
    logger.info(f"token_usage: {state.token_usage}")
    return dict(
        publishability=state.publishability,
        suggestions=state.suggestions,
        token_usage=state.token_usage,
    )


def agen_graph() -> CompiledStateGraph:
    graph_builder = StateGraph(QuestionState)
    graph_builder.add_node("answerer", answerer)
    graph_builder.add_node("compiler", compiler)
    graph_builder.add_node("review_and_suggest", review_and_suggest)
    graph_builder.add_node("summary", summary)
    graph_builder.add_edge(START, "answerer")
    graph_builder.add_edge("answerer", "compiler")
    graph_builder.add_edge("compiler", "review_and_suggest")
    graph_builder.add_edge("review_and_suggest", "summary")

    graph = graph_builder.compile()
    return graph
