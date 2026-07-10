from typing import Dict, List, Any
from langgraph.graph import StateGraph, START, END
import json
import logging
from paperlens.app.rag.webs import TavilySearchTool, ArixvSearchTool, GoogleScholarSearchTool
from paperlens.app.rag.fscorer import LikertScorer
from paperlens.app.core.schemas import FRPair, Paper
from paperlens.app.core.states import FactCheckerState
from paperlens.app.rag.store import SupabaseStore
from paperlens.app.config import load_prompts
import gc  # For explicit garbage collection

logging.basicConfig(
    filename="paperlens.log",
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

prompts = load_prompts()

def generate_search_query(claim: str) -> str:
    """Use the claim itself as the search query.

    The old LLM query-refiner (PromptGenerator) added a fragile per-claim 8b call and
    a brittle `.content[9:-1]` slice. Tavily handles raw claim sentences well, so we
    search the claim directly — fewer failure points, faster, more reliable.
    """
    return (claim or "").strip()


def academic_search(query: str) -> List[Dict[str, Any]]:
    """Best-effort supplement from ArXiv / Google Scholar.

    Both tools return a single formatted STRING (not a list of dicts), so we wrap each
    tool's output as one evidence blob rather than iterating it as records — the old
    code did `result.get(...)` on characters of the string, which always threw and left
    the fact-checker with zero references.
    """
    results = []
    for make_tool in (ArixvSearchTool, GoogleScholarSearchTool):
        try:
            # Construct INSIDE the try: Google Scholar raises at init if its SERP key
            # is missing, and that must not take down the whole academic search.
            tool = make_tool()
            out = tool.invoke_tool(query)
            text = out if isinstance(out, str) else str(out)
            text = text.strip()
            if text and not text.startswith("Error"):
                results.append({
                    "title": tool.__class__.__name__,
                    "url": "",
                    "source": tool.__class__.__name__,
                    "content": text[:1500],
                })
        except Exception as e:
            logger.warning(f"Error with {make_tool.__name__}: {e}")
        gc.collect()

    return results


def general_search(query: str) -> List[Dict[str, Any]]:
    """Primary source: Tavily general web search."""
    try:
        tool = TavilySearchTool()
        tool_msg = tool.invoke_tool(query)
        # Tavily output shape drifts across langchain versions: a ToolMessage whose
        # .content is a JSON string, a raw JSON string, or an already-parsed list.
        raw = getattr(tool_msg, "content", tool_msg)
        if isinstance(raw, list):
            results = raw
        elif isinstance(raw, str):
            results = json.loads(raw)
        else:
            results = raw or []

        compact_results = []
        if results:
            # Process only top 5 results with limited content
            for result in results[:5]:
                if isinstance(result, dict):
                    compact_result = {
                        "title": result.get("title", ""),
                        "url": result.get("url", ""),
                        "source": tool.__class__.__name__,
                    }
                    
                    # Keep only a snippet of content, not the full text
                    if "content" in result and result["content"]:
                        compact_result["content"] = result["content"][:500]  # Limit content size
                    elif "snippet" in result and result["snippet"]:
                        compact_result["snippet"] = result["snippet"][:500]  # Limit snippet size
                        
                    compact_results.append(compact_result)
            
            return compact_results
        return []
    except (Exception, json.JSONDecodeError) as e:
        logger.warning(f"Error with {tool.__class__.__name__}: {e}")
        return []
    finally:
        # Clean up to free memory
        gc.collect()


def score_fact(claim: str, references: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Score the claim against references"""
    scorer = LikertScorer()
    reference_texts = []
    
    for ref in references:
        content = ""
        if "content" in ref and ref["content"]:
            content = ref["content"]
        elif "snippet" in ref and ref["snippet"]:
            content = ref["snippet"]

        if content:
            source = ref.get("source", "Unknown")
            url = ref.get("url", "")
            reference_texts.append(f"Source ({source}): {content} [URL: {url}]")

    combined_references = "\n\n".join(reference_texts)

    if not combined_references:
        return {"score": 0}

    # Score the claim
    result, token = scorer.score_text(claim, combined_references)
    return {"score": result, "token": token}


def parse_claims(state: FactCheckerState) -> FactCheckerState:
    """Parse the input text into separate claims to check"""
    try:
        # For simplicity, we'll treat each line as a separate claim
        claims = [
            line.strip() for line in state.inputs.strip().split("\n") if line.strip()
        ]

        if not claims:
            state.errors = "No valid claims found in input"
            return state

        # Initialize pairs with claims - only store claims, not search results yet
        state.pairs = [FRPair(claim=claim) for claim in claims]
        state.no_claims = len(state.pairs)
        
        # Pre-allocate scores array for memory efficiency
        state.claim_scores = [0] * state.no_claims
        
        logger.info(f"Parsed {len(state.pairs)} claims from input")
    except Exception as e:
        state.errors = f"Error parsing claims: {str(e)}"
        logger.error(f"Error in parse_claims: {e}")
    finally:
        # Clean up to free memory
        gc.collect()

    return state

def retrieve_facts(state: FactCheckerState) -> FactCheckerState:
    """Pull key factual claims from the paper via the persisted store."""
    if not state.paper.paper_id:
        state.errors = "No paper_id; ingestion did not run"
        return state
    try:
        store = SupabaseStore()
        query_text = prompts["fchecker"]["human_message"].format(
            paper_name=state.paper.title)
        response = store.answer(query_text, state.paper.paper_id,
                                state.paper.run_id, section="fact_check")
        state.inputs = response["result"]
    except Exception as e:
        state.errors = f"Error retrieving facts: {str(e)}"
        logger.error(f"Error in retrieve_facts: {e}")
    finally:
        gc.collect()
    return state

def generate_query(state: FactCheckerState) -> FactCheckerState:
    """Generate search queries for the current claim"""
    if state.current_index >= len(state.pairs):
        return state

    try:
        current_claim = state.pairs[state.current_index].claim
        logger.info(f"Generating query for claim: {current_claim}")
        query = generate_search_query(current_claim)
        
        # Store query directly in the current pair
        state.pairs[state.current_index].search_query = query
        logger.info(f"Generated query: {query}")
    except Exception as e:
        state.errors = f"Error generating query: {str(e)}"
        logger.error(f"Error in generate_query: {e}")
    finally:
        # Clean up to free memory
        gc.collect()

    return state


def search_web(state: FactCheckerState) -> FactCheckerState:
    """Perform web search using the generated query"""
    if state.current_index >= len(state.pairs) or state.errors:
        return state

    try:
        current_pair = state.pairs[state.current_index]
        if not current_pair.search_query:
            state.errors = "Missing search query"
            return state

        logger.info(f"Searching for: {current_pair.search_query}")

        # Tavily is the primary, reliable source for every claim. Only top up with the
        # flakier academic sources when Tavily comes back thin — this avoids the old
        # trap of routing every research-y claim into a path that returned nothing.
        search_results = general_search(current_pair.search_query)
        if len(search_results) < 2:
            search_results = search_results + academic_search(current_pair.search_query)

        # Store results directly in the current pair
        current_pair.search_results = search_results[:5]
        logger.info(f"Found {len(search_results)} results")
    except Exception as e:
        state.errors = f"Error in web search: {str(e)}"
        logger.error(f"Error in search_web: {e}")
    finally:
        # Clean up to free memory
        gc.collect()

    return state


def verify_claim(state: FactCheckerState) -> FactCheckerState:
    """Verify the current claim against search results"""
    if state.current_index >= len(state.pairs) or state.errors:
        return state
    
    try:
        current_pair = state.pairs[state.current_index]
        logger.info(f"Verifying claim: {current_pair.claim}")
        
        # Score the claim
        verification = score_fact(
            claim=current_pair.claim, 
            references=current_pair.search_results
        )
        
        # Store only the verification score, not the full results
        score = verification.get("score", 0)
        state.claim_scores[state.current_index] = score
        
        # Store minimal verification info
        current_pair.verification = {"score": score}
        
        if score == 0:
            logger.info(f"Claim is Unverified")
        else:
            logger.info(f"Verification complete: Score={score}")
        
        # Memory optimization: Clear search results after verification
        current_pair.search_results = []
            
        # Add to total score
        state.total_score += score
        
    except Exception as e:
        state.errors = f"Error in verification: {str(e)}"
        logger.error(f"Error in verify_claim: {e}")
    
    # Always increment the index and calculate average
    state.current_index += 1

    # Average over claims that actually had evidence. Likert is 1-5; a 0 means
    # "no evidence / unverified" (e.g. a transient search miss), and counting those
    # as 0 unfairly drags the whole paper down — exclude them from the mean instead.
    valid = [s for s in state.claim_scores[:state.current_index]
             if isinstance(s, (int, float)) and 1 <= s <= 5]
    state.average_score = (sum(valid) / len(valid)) if valid else 0.0

    # Determine if the paper is factual
    state.is_factual = state.average_score > 3

    # Force garbage collection
    gc.collect()
        
    return state

def should_continue(state: FactCheckerState) -> str:
    """Determine whether to process the next claim or end"""
    if state.errors:
        logger.error(f"Ending workflow due to error: {state.errors}")
        return END
    if state.current_index >= state.no_claims:
        logger.info("All claims processed, ending workflow")
        logger.info(f"Average score: {state.average_score}")
        logger.info(f"Is factual: {state.is_factual}")
        return END

    logger.info(f"Moving to next claim ({state.current_index+1}/{state.no_claims})")
    return "generate_query"


def create_fact_checker_graph() -> StateGraph:
    """Create the fact checker workflow graph"""
    workflow = StateGraph(FactCheckerState)
    workflow.add_node("paper_parser", retrieve_facts)
    workflow.add_node("parse_claims", parse_claims)
    workflow.add_node("generate_query", generate_query)
    workflow.add_node("search_web", search_web)
    workflow.add_node("verify_claim", verify_claim)

    # Define the edges
    workflow.add_edge(START, "paper_parser")
    workflow.add_edge("paper_parser", "parse_claims")
    workflow.add_edge("parse_claims", "generate_query")
    workflow.add_edge("generate_query", "search_web")
    workflow.add_edge("search_web", "verify_claim")
    workflow.add_conditional_edges("verify_claim", should_continue)
    
    return workflow.compile()


def fact_check(paper: Paper) -> List[FRPair]:
    """Run the fact checking process on a text input"""
    logger.info("Starting fact checking process")
    checker = create_fact_checker_graph()
    final_state = checker.invoke({"paper": paper}, {"recursion_limit": 1000})

    # Verify we have the scores
    for i, score in enumerate(final_state["claim_scores"]):
        final_state["pairs"][i].verification = {"score": score}

    return final_state["pairs"]


def format_results(pairs: List[FRPair]) -> str:
    """Format the fact checking results into a readable string"""
    results = []
    for i, pair in enumerate(pairs):
        result = f"Claim {i+1}: {pair.claim}\n"
        if hasattr(pair, "verification") and pair.verification:
            v = pair.verification
            if v.get("score", "N/A") == 0:
                result += "Claim is Unverified\n"
            else:
                result += f"Score: {v.get('score', 'N/A')}/5\n"
        else:
            result += "Verification failed\n"
        results.append(result)

    return "\n" + "-" * 50 + "\n".join(results)


