"""
Intelligent search routing system using LangChain RunnableBranch.
Routes queries to shallow or deep search based on complexity and LLM analysis.
"""

from typing import Dict, Any, List, Optional
import re
from langchain_core.runnables import RunnableBranch
from langchain_google_genai import ChatGoogleGenerativeAI
from core.hybrid_indexer import HybridIndexer
from core.vector_store import VectorStore
from utils.config import GOOGLE_API_KEY, LLM_MODEL
from utils.utils import get_logger

logger = get_logger(__name__)

class SearchRouter:
    """Routes search queries to appropriate search strategy (shallow vs deep)"""

    def __init__(self, hybrid_indexer=None):
        """Initialize SearchRouter with a shared HybridIndexer and optional LLM.

        Example — called from main.py with a shared indexer (recommended):
            hybrid_indexer = HybridIndexer()
            hybrid_indexer.index_resumes(resumes)
            router = SearchRouter(hybrid_indexer=hybrid_indexer)
            # router.hybrid_indexer  → same object, BM25 index already populated
            # router.vector_store    → same Pinecone client, no re-initialization

        Example — called standalone (creates its own indexer):
            router = SearchRouter()
            # router.hybrid_indexer  → fresh HybridIndexer, BM25 index is empty
            # router.vector_store    → new Pinecone connection

        After init, self.llm is either:
            <ChatGoogleGenerativeAI model="gemini-2.5-flash">  ← if GOOGLE_API_KEY is set
            None                                                ← if key missing or LLM init fails
                (routing falls back to word-count heuristic,
                 reranking is skipped)

        self.search_chain = RunnableBranch built by build_search_chain()
            → ready to call via self.search_chain.invoke(inputs)
        """
        self.hybrid_indexer = hybrid_indexer if hybrid_indexer is not None else HybridIndexer()
        self.vector_store = self.hybrid_indexer.vector_store  # reuse already-initialized store

        self.llm = None
        if GOOGLE_API_KEY:
            try:
                self.llm = ChatGoogleGenerativeAI(
                    model=LLM_MODEL,
                    google_api_key=GOOGLE_API_KEY,
                    temperature=0.1
                )
            except Exception as e:
                pass

        self.search_chain = self.build_search_chain()

    def build_search_chain(self):
        """Build the RunnableBranch search chain"""

        def shallow_search(inputs: Dict[str, Any]) -> Dict[str, Any]:
            """Fast vector-only search.

            Example input:
                inputs = {
                    "query": "accountant",
                    "top_k": 3,
                    "filters": None,
                    "search_mode": "shallow"
                }

            Example output:
                {
                    "results": [
                        {
                            "candidate_id": "c_jane_smith",
                            "name": "Jane Smith",
                            "score": 0.87,
                            "metadata": { "skills": ["Excel", "QuickBooks"], "experience": 5 },
                            "search_type": "shallow_vector",
                            "source_query": "accountant"
                        },
                        ...
                    ],
                    "search_type": "shallow_vector",
                    "query": "accountant",
                    "top_k": 3
                }
            """
            query = inputs["query"]
            top_k = inputs.get("top_k", 5)
            filters = inputs.get("filters")

            pass

            try:
                if self.vector_store.is_ready():
                    results = self.vector_store.search_resumes(query, top_k, filters)

                    # Format results for consistency
                    formatted_results = []
                    for result in results:
                        formatted_results.append({
                            'candidate_id': result.get('metadata', {}).get('candidate_id', 'unknown'),
                            'name': result.get('metadata', {}).get('name', 'Unknown'),
                            'score': result.get('score', 0.0),
                            'metadata': result.get('metadata', {}),
                            'search_type': 'shallow_vector',
                            'source_query': query
                        })

                    return {
                        "results": formatted_results,
                        "search_type": "shallow_vector",
                        "query": query,
                        "top_k": top_k
                    }
                else:
                    return deep_search(inputs)

            except Exception as e:
                logger.error(f"Shallow search failed: {e}")
                return deep_search(inputs)

        def deep_search(inputs: Dict[str, Any]) -> Dict[str, Any]:
            """Comprehensive hybrid search with multi-query and reranking.

            Example input:
                inputs = {
                    "query": "senior accountant with QuickBooks and tax experience",
                    "top_k": 5,
                    "filters": None,
                    "search_mode": "deep",
                    "jd_context": "CPA firm looking for 5+ years experience"
                }

            Example output:
                {
                    "results": [
                        {
                            "candidate_id": "c_jane_smith",
                            "name": "Jane Smith",
                            "score": 14.32,
                            "metadata": {},
                            "search_type": "deep_hybrid_reranked",
                            "source_query": "senior accountant with QuickBooks and tax experience",
                            "query_count": 1,
                            "llm_reranked": True
                        },
                        ...
                    ],
                    "search_type": "deep_hybrid_reranked",
                    "query": "senior accountant with QuickBooks and tax experience",
                    "top_k": 5
                }
            """
            query = inputs["query"]
            top_k = inputs.get("top_k", 5)
            filters = inputs.get("filters")
            jd_context = inputs.get("jd_context", "")

            pass

            try:
                # Perform hybrid search
                results = self.hybrid_indexer.search_resumes(query, top_k)

                if results and self.llm:
                    # LLM reranking
                    reranked_results = self.llm_rerank(results, query, jd_context, top_k)
                    results = reranked_results

                # Format results
                formatted_results = []
                for result in results:
                    formatted_results.append({
                        'candidate_id': result.get('candidate_id', 'unknown'),
                        'name': result.get('name', 'Unknown'),
                        'score': result.get('combined_score', result.get('combined_rrf_score', result.get('rrf_score', 0.0))),
                        'metadata': result.get('metadata', {}),
                        'search_type': 'deep_hybrid_reranked',
                        'source_query': query,
                        'query_count': result.get('query_count', 1),
                        'llm_reranked': 'llm_reranked' in result
                    })

                return {
                    "results": formatted_results,
                    "search_type": "deep_hybrid_reranked",
                    "query": query,
                    "top_k": top_k
                }

            except Exception as e:
                logger.error(f"Deep search failed: {e}")
                # Fallback to shallow search
                return shallow_search(inputs)

        def route_search(inputs: Dict[str, Any]) -> str:
            """Route to appropriate search strategy based on query complexity and user preference.

            Example input (explicit mode):
                inputs = { "query": "accountant", "search_mode": "shallow" }
            Example output: "shallow"

            Example input (auto mode, short query):
                inputs = { "query": "accountant", "search_mode": "auto" }
            Example output: "shallow"   (≤3 words → shallow)

            Example input (auto mode, complex query):
                inputs = { "query": "senior accountant with QuickBooks and CPA", "search_mode": "auto" }
            Example output: "deep"      (LLM decides, or >3 words fallback)
            """
            query = inputs.get("query", "")
            search_mode = inputs.get("search_mode", "auto")

            if search_mode == "shallow":
                return "shallow"
            elif search_mode == "deep":
                return "deep"

            if self.llm:
                try:
                    routing_prompt = f"""
                    Analyze this search query and determine if it needs deep search or shallow search.

                    Query: "{query}"

                    Choose:
                    - "shallow" for simple, specific queries (e.g., "accountant", "Python developer")
                    - "deep" for complex, nuanced queries (e.g., "senior accountant with QuickBooks and tax experience")

                    Return only "shallow" or "deep".
                    """

                    response = self.llm.invoke(routing_prompt)
                    decision = response.content.strip().lower()

                    if decision in ["shallow", "deep"]:
                        return decision
                    else:
                        pass

                except Exception as e:
                    pass

            query_words = len(query.split())
            if query_words <= 3:
                return "shallow"
            else:
                return "deep"

        chain = RunnableBranch(
            (lambda x: route_search(x) == "shallow", shallow_search),
            (lambda x: route_search(x) == "deep", deep_search),
            deep_search  # Default fallback
        )

        return chain

    def llm_rerank(self, results: List[Dict], query: str, jd_context: str, top_k: int) -> List[Dict]:
        """Use LLM to intelligently rerank search results.

        Example input:
            results = [
                { "name": "Jane Smith",  "combined_score": 14.2, "metadata": { "skills": ["Excel"], "experience": 6 } },
                { "name": "Bob Jones",   "combined_score": 12.1, "metadata": { "skills": ["QuickBooks"], "experience": 3 } },
                { "name": "Alice Brown", "combined_score": 11.8, "metadata": { "skills": ["CPA", "Tax"], "experience": 8 } },
            ]
            query      = "senior accountant with QuickBooks and tax experience"
            jd_context = "CPA firm, 5+ years required"
            top_k      = 3

        LLM is shown:
            "1. Jane Smith  - Score: 14.2000, Skills: Excel,      Experience: 6 years"
            "2. Bob Jones   - Score: 12.1000, Skills: QuickBooks, Experience: 3 years"
            "3. Alice Brown - Score: 11.8000, Skills: CPA, Tax,   Experience: 8 years"
        LLM responds: "3,2,1"   ← Alice fits best despite lower score

        Example output:
            [
                { "name": "Alice Brown", "combined_score": 11.8, "llm_reranked": True, "llm_rank": 1, ... },
                { "name": "Bob Jones",   "combined_score": 12.1, "llm_reranked": True, "llm_rank": 2, ... },
                { "name": "Jane Smith",  "combined_score": 14.2, "llm_reranked": True, "llm_rank": 3, ... },
            ]
        """
        if not results or not self.llm:
            return results

        try:
            pass

            candidates_info = []
            for i, result in enumerate(results):
                candidate_info = f"{i+1}. {result.get('name', 'Unknown')} - "
                candidate_info += f"Score: {result.get('combined_rrf_score', result.get('rrf_score', 0)):.4f}"

                metadata = result.get('metadata', {})
                if 'skills' in metadata:
                    candidate_info += f", Skills: {', '.join(metadata['skills'][:3])}"
                if 'experience' in metadata:
                    candidate_info += f", Experience: {metadata['experience']} years"

                candidates_info.append(candidate_info)

            rerank_prompt = f"""
            You are an expert recruiter. Given a job search query and candidate results, rerank the candidates by their fit for the role.

            Search Query: "{query}"
            Job Context: "{jd_context if jd_context else 'General search'}"

            Current Results (ranked by algorithm):
            {chr(10).join(candidates_info)}

            Instructions:
            1. Consider the search query and job context
            2. Reorder the candidates by their fit for the role
            3. Return only the numbers in the new order (e.g., "3,1,2,4,5")
            4. Focus on semantic fit, not just scores

            Reranked order:
            """

            response = self.llm.invoke(rerank_prompt)
            reranked_order = response.content.strip()

            try:
                numbers = [int(x) for x in re.findall(r'\d+', reranked_order)]

                if len(numbers) == len(results):
                    reranked_results = []
                    for num in numbers:
                        if 1 <= num <= len(results):
                            result = results[num - 1].copy()
                            result['llm_reranked'] = True
                            result['llm_rank'] = len(reranked_results) + 1
                            reranked_results.append(result)

                    return reranked_results
                else:
                    pass

            except Exception as e:
                pass

        except Exception as e:
            pass

        return results

    def search(self, query: str, top_k: int = 5, filters: Optional[Dict] = None,
               search_mode: str = "auto", jd_context: str = "") -> Dict[str, Any]:
        """Execute search with routing between shallow and deep strategies.

        Example input:
            query       = "senior accountant with QuickBooks and tax experience"
            top_k       = 3
            filters     = None
            search_mode = "auto"
            jd_context  = ""

        Example output:
            {
                "results": [
                    {
                        "candidate_id": "c_alice_brown",
                        "name": "Alice Brown",
                        "score": 11.8,
                        "metadata": { "skills": ["CPA", "Tax"], "experience": 8 },
                        "search_type": "deep_hybrid_reranked",
                        "source_query": "senior accountant with QuickBooks and tax experience",
                        "query_count": 1,
                        "llm_reranked": True
                    },
                    ...
                ],
                "search_type": "deep_hybrid_reranked",
                "query": "senior accountant with QuickBooks and tax experience",
                "top_k": 3
            }

        On error, returns:
            {
                "results": [],
                "search_type": "fallback",
                "query": "senior accountant with QuickBooks and tax experience",
                "top_k": 3,
                "error": "<exception message>"
            }
        """

        inputs = {
            "query": query,
            "top_k": top_k,
            "filters": filters,
            "search_mode": search_mode,
            "jd_context": jd_context
        }

        try:
            result = self.search_chain.invoke(inputs)
            return result

        except Exception as e:
            # Fallback to simple search
            return {
                "results": [],
                "search_type": "fallback",
                "query": query,
                "top_k": top_k,
                "error": str(e)
            }

    def get_search_stats(self) -> Dict[str, Any]:
        """Get search router statistics.

        Example output:
            {
                "llm_available": True,
                "vector_store_ready": True,
                "hybrid_indexer_ready": True,
                "search_modes": ["auto", "shallow", "deep"]
            }
        """
        return {
            "llm_available": self.llm is not None,
            "vector_store_ready": self.vector_store.is_ready(),
            "hybrid_indexer_ready": self.hybrid_indexer.get_index_stats()['hybrid_ready'],
            "search_modes": ["auto", "shallow", "deep"]
        }



    