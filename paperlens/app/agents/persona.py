from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langchain_groq import ChatGroq
from langchain_core.runnables.graph import CurveStyle, MermaidDrawMethod, NodeStyles

from paperlens.app.core.states import QuestionState, SingleQuery
from paperlens.app.core.schemas import Reviewer, QAPair
from paperlens.app.utils.templating import tmpl_to_prompt

import os
import json
from dotenv import load_dotenv
from typing import List
import nest_asyncio
from paperlens.app.config import load_prompts

nest_asyncio.apply()
load_dotenv()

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
        return " ".join(as_text(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value)
    return "" if value is None else str(value)

from paperlens.app.config.models import SYNTH_MAX_TOKENS
from paperlens.app.utils.chat import llm_for, token_counts


def _llm(task):
    """Fresh, pool-rotated client per call (see chat.llm_for). Building it per
    invocation is what spreads load across the pool — a cached module-level client
    would pin every call to one account. `task` picks the model per config.models
    TASK_MODELS: "reviewers" -> Gemini 2.5 Flash (personas frame the run);
    "questions"/"subqueries" -> qwen (reasoning_effort='none' handled in llm_for)."""
    return llm_for(task, temperature=0.9, max_tokens=SYNTH_MAX_TOKENS)


########################################################################################################################
def generate_reviewers(state: QuestionState) -> QuestionState:
    """
    Generates reviewers to simulate a real-life review
    scenario. Keep in mind that usually the list of reviewers
    for a paper includes both junior and senior reviewers and
    also sometimes people working in an entirely different domain
    than the paper's topic.

    Args:
        state: the state object

    Returns: A list of reviewers which follow the Reviewer schema
    """

    list_reviewers: List[Reviewer] = []
    ai_messages: list[BaseMessage] = []

    for i in range(state.num_reviewers):
        messages = [
            ("system", prompts["QuestionAnswering"]["generate_reviewers"]["system"]),
            (
                "human",
                tmpl_to_prompt(
                    prompts["QuestionAnswering"]["generate_reviewers"]["human"],
                    {"topics": state.paper.topic},
                ),
            ),
        ]
        response = _llm("reviewers").invoke(messages)

        ai_messages.append(response)
        reviewer = response.content.replace("\n", "")
        if isinstance(reviewer, dict):
            list_reviewers.append(Reviewer(**reviewer))

        elif isinstance(reviewer, str):
            json_data = parse_json_object(reviewer)
            if isinstance(json_data, dict):
                list_reviewers.append(Reviewer(**json_data))
            else:
                list_reviewers.append(
                    Reviewer(
                        id=i + 1,
                        specialisation=state.paper.topic or "Research Methods",
                        questions=[],
                    )
                )

        in_tok, out_tok = token_counts(response)
        state.token_usage.net_input_tokens += in_tok
        state.token_usage.net_output_tokens += out_tok
        state.token_usage.net_tokens = (
            state.token_usage.net_output_tokens + state.token_usage.net_input_tokens
        )

    return dict(
        messages=[
            SystemMessage(prompts["QuestionAnswering"]["generate_reviewers"]["system"]),
            HumanMessage(
                tmpl_to_prompt(
                    prompts["QuestionAnswering"]["generate_reviewers"]["human"],
                    {"topics": state.paper.topic},
                )
            ),
            *ai_messages,
        ],
        reviewers=list_reviewers,
        num_reviewers=state.num_reviewers,
        token_usage=state.token_usage,
    )


def generate_questions(state: QuestionState) -> QuestionState:
    """
    Generates some questions about each section of the paper
    Args:
        state: the state object

    Returns: A list of questions per reviewer on each of the sections
    """
    messages = (
        [("system", prompts["QuestionAnswering"]["generate_questions"]["system"])]
        + state.messages[-state.num_reviewers :]
        + [
            (
                "human",
                tmpl_to_prompt(
                    prompts["QuestionAnswering"]["generate_questions"]["human"],
                    {
                        "topic": state.paper.topic,
                        "specialisations": f"{[reviewer.specialisation for reviewer in state.reviewers]}",
                        "num_reviewers": f"{state.num_reviewers}",
                        "sections": f"{state.paper.sections}",
                    },
                ),
            ),
        ]
    )

    response = _llm("questions").invoke(messages)
    in_tok, out_tok = token_counts(response)
    state.token_usage.net_input_tokens += in_tok
    state.token_usage.net_output_tokens += out_tok
    state.token_usage.net_tokens = (
        state.token_usage.net_output_tokens + state.token_usage.net_input_tokens
    )

    list_questions = []
    json_questions = parse_json_object(response.content)
    if isinstance(json_questions, dict):
        for reviewer in json_questions.keys():
            questions = json_questions[reviewer].get("questions", {})
            if isinstance(questions, dict):
                list_questions.append([as_text(item) for item in questions.values()])
            elif isinstance(questions, list):
                list_questions.append([as_text(item) for item in questions])
    if not list_questions:
        list_questions = [
            [f"Does the {section} section clearly support the paper's contribution?" for section in state.paper.sections]
            for _ in range(state.num_reviewers)
        ]

    state.queries = [
        [SingleQuery() for _ in range(len(state.paper.sections))]
        for _ in range(state.num_reviewers)
    ]
    for i, reviewer in enumerate(state.queries):
        for j, single_query in enumerate(reviewer):
            single_query.question = as_text(list_questions[i][j])

    return dict(
        messages=[
            (
                "human",
                tmpl_to_prompt(
                    prompts["QuestionAnswering"]["generate_questions"]["human"],
                    {
                        "topic": state.paper.topic,
                        "specialisations": f"{[reviewer.specialisation for reviewer in state.reviewers]}",
                        "num_reviewers": f"{state.num_reviewers}",
                        "sections": f"{state.paper.sections}",
                    },
                ),
            )
        ]
        + [response],
        token_usage=state.token_usage,
        queries=state.queries,
    )


def generate_subqueries(state: QuestionState) -> QuestionState:
    """
    Generates subqueries for each question asked by the reviewers
    Args:
        state: the state object
        num_subqueries: the number of subqueries to be generated per broad question
    Returns: a set of subqueries
    """
    ai_messages = []
    for i, reviewer in enumerate(state.queries):
        for j, single_query in enumerate(reviewer):

            messages = [
                (
                    "system",
                    prompts["QuestionAnswering"]["generate_subqueries"]["system"],
                ),
                (
                    "human",
                    tmpl_to_prompt(
                        prompts["QuestionAnswering"]["generate_subqueries"]["human"],
                        {
                            "topics": state.paper.topic,
                            "num_subqueries": f"{state.num_subqueries}",
                            "query": single_query.question,
                            "specialisation": state.reviewers[i].specialisation,
                        },
                    ),
                ),
            ]

            response = _llm("subqueries").invoke(messages)

            subq_json = parse_json_object(response.content)
            if not isinstance(subq_json, dict) or "sub-queries" not in subq_json:
                subq_json = {
                    "sub-queries": [
                        f"What evidence in the paper addresses: {single_query.question}?"
                    ]
                }

            state.queries[i][j].sub_queries = [
                QAPair(query=q) for q in subq_json["sub-queries"]
            ]
            ai_messages.append(response)

            in_tok, out_tok = token_counts(response)
            state.token_usage.net_input_tokens += in_tok
            state.token_usage.net_output_tokens += out_tok
            state.token_usage.net_tokens = (
                state.token_usage.net_output_tokens + state.token_usage.net_input_tokens
            )

    messages += ai_messages

    return dict(messages=messages, token_usage=state.token_usage, queries=state.queries)


def qgen_graph() -> CompiledStateGraph:
    graph_builder = StateGraph(QuestionState)
    graph_builder.add_node("generate_reviewers", generate_reviewers)
    graph_builder.add_node("generate_questions", generate_questions)
    graph_builder.add_node("generate_subqueries", generate_subqueries)
    graph_builder.add_edge(START, "generate_reviewers")
    graph_builder.add_edge("generate_reviewers", "generate_questions")
    graph_builder.add_edge("generate_questions", "generate_subqueries")

    graph = graph_builder.compile()
    return graph
