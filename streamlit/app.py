"""HireFlow - Clean Architecture Implementation"""

import streamlit as st
from pathlib import Path
import sys
from typing import Any

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from core.hybrid_indexer import HybridIndexer
from core.vector_store import VectorStore
from core.re_ranker import ReRanker
from core.ingestion import load_resumes, DocumentProcessor
from core.parsing import ResumeParser, JobParser
from utils.schemas import JobDescription, Resume
from utils.config import GOOGLE_API_KEY, LLM_MODEL
from langchain_google_genai import ChatGoogleGenerativeAI
from core.memory_rag import MemoryRAG

# Data directory
DATA_RESUMES_DIR = project_root / "data" / "resumes"

# Page config
st.set_page_config(page_title="HireFlow", page_icon="🎯", layout="wide")

# ============================================================================
# SYSTEM INITIALIZATION (Clean, minimal)
# ============================================================================

class SystemManager:
    """Manages system components without business logic"""

    def __init__(self):
        self._components = {}
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize core system components.

        Called once at Streamlit app startup via st.cache_resource or direct call.

        Example: system_manager = SystemManager(); system_manager.initialize()

        On success, self._components is populated:
            {
                "vector_store":       <VectorStore connected to Pinecone>,
                "hybrid_indexer":     <HybridIndexer with BM25 + Pinecone>,
                "llm":                <ChatGoogleGenerativeAI gemini-2.5-flash>,
                "document_processor": <DocumentProcessor chunk_size=1000>,
                "resume_parser":      <ResumeParser using Gemini>,
                "job_parser":         <JobParser using Gemini>,
                "reranker":           <ReRanker using Gemini>,
                "memory_rag":         <MemoryRAG ConversationBufferMemory>,
                "vector_store_ready": True
            }

        Returns True on success, False if any critical component fails.
        """
        if self._initialized:
            return True

        try:
            # Initialize VectorStore
            vector_store = VectorStore()
            vector_store_ready = vector_store.initialize()

            # Create LLM
            llm = None
            try:
                llm = ChatGoogleGenerativeAI(
                    model=LLM_MODEL,
                    google_api_key=GOOGLE_API_KEY,
                    temperature=0.2,
                )
            except Exception as e:
                st.warning(f"LLM initialization failed: {e}")

            # Create core components
            hybrid_indexer = HybridIndexer() if vector_store_ready else None
            document_processor = DocumentProcessor()
            resume_parser = ResumeParser()
            job_parser = JobParser()
            reranker = ReRanker()
            memory_rag = MemoryRAG()

            # Auto-index existing resumes using core module
            if hybrid_indexer and vector_store_ready:
                try:
                    existing_resumes = load_resumes(str(DATA_RESUMES_DIR))
                    if existing_resumes:
                        hybrid_indexer.index_resumes(existing_resumes)
                        st.success(f"Indexed {len(existing_resumes)} existing resumes")
                except Exception as e:
                    st.warning(f"Auto-indexing failed: {e}")

            # Store components
            self._components = {
                'vector_store': vector_store,
                'hybrid_indexer': hybrid_indexer,
                'llm': llm,
                'document_processor': document_processor,
                'resume_parser': resume_parser,
                'job_parser': job_parser,
                'reranker': reranker,
                'memory_rag': memory_rag,
                'vector_store_ready': vector_store_ready
            }

            self._initialized = True
            return True

        except Exception as e:
            st.error(f"System initialization failed: {e}")
            return False

    def get_component(self, name: str) -> Any:
        """Get component by name.

        Example input:  name = "hybrid_indexer"
        Example output: <HybridIndexer object>

        Example input:  name = "memory_rag"
        Example output: <MemoryRAG object>

        Returns None if name is not found in _components.
        Raises RuntimeError if system has not been initialized yet.
        """
        if not self._initialized:
            raise RuntimeError("System not initialized")
        return self._components.get(name)

    def is_ready(self) -> bool:
        """Check if system is ready.

        Example output: True   ← initialized and Pinecone connected
        Example output: False  ← not yet initialized or Pinecone failed
        """
        return self._initialized and self._components.get('vector_store_ready', False)

# ============================================================================
# UI LAYER (Only UI logic, no business logic)
# ============================================================================

class HireFlowUI:
    """Clean UI layer that delegates to core modules"""

    def __init__(self, system_manager: SystemManager):
        self.system_manager = system_manager

    def render_upload_section(self):
        """Render resume upload section.

        Displays:
            - Header: "Add Resumes"
            - st.file_uploader accepting multiple PDFs
            - "Process & Index Resumes" button

        On button click → calls handle_resume_upload(resume_files).
        No return value; renders directly into Streamlit column.
        """
        st.header("Add Resumes")
        st.info("Upload PDF resumes to search through")

        resume_files = st.file_uploader("Select PDF Resumes", type="pdf", accept_multiple_files=True)

        if resume_files:
            st.success(f"Selected {len(resume_files)} resume(s)")
            if st.button("Process & Index Resumes", type="primary"):
                self.handle_resume_upload(resume_files)

    def render_search_section(self):
        """Render candidate search section.

        Displays a form with:
            - job_title      (text input)
            - job_description (text area)
            - required_skills (text area, one skill per line)
            - top_k          (slider 3–10, default 5)
            - "Find Candidates" submit button

        Example form values:
            job_title         = "Senior Accountant"
            job_description   = "Looking for CPA with QuickBooks experience..."
            required_skills   = "CPA\nQuickBooks\nExcel"
            top_k             = 5

        On submit → calls handle_search(job_title, job_description, required_skills, top_k).
        """
        st.header("Search Candidates")
        st.info("Enter job details to find matching candidates")

        with st.form("search_form"):
            job_title = st.text_input("Job Title", placeholder="e.g., Senior Accountant")
            job_description = st.text_area("Job Description", placeholder="Enter detailed job requirements...", height=100)
            required_skills = st.text_area("Required Skills (one per line)", placeholder="Python\nJavaScript\nReact")
            top_k = st.slider("Number of Results", 3, 10, 5)

            submitted = st.form_submit_button("Find Candidates", type="primary")

        if submitted and job_description:
            self.handle_search(job_title, job_description, required_skills, top_k)

    def render_status_sidebar(self):
        """Render system status in sidebar.

        Displays in sidebar:
            - Resumes Indexed count (from hybrid_indexer.resume_texts)
            - System: Ready / Initializing
            - Memory stats: Total Interactions / Searches / Candidate Views
            - Navigation buttons: Memory & Evaluation | Main Page

        Example sidebar output when system is ready and 3 searches done:
            System Status
            Resumes Indexed: 12
            System: Ready
            ---
            Memory & Evaluation:
            • Total Interactions: 8
            • Searches: 3
            • Candidate Views: 6
        """
        st.sidebar.header("System Status")

        if self.system_manager.is_ready():
            hybrid_indexer = self.system_manager.get_component('hybrid_indexer')
            if hybrid_indexer:
                st.sidebar.write(f"**Resumes Indexed:** {len(hybrid_indexer.resume_texts)}")
            st.sidebar.write("**System:** Ready")
        else:
            st.sidebar.write("**System:** Initializing...")

        # Add Memory & Evaluation section
        st.sidebar.markdown("---")
        st.sidebar.write("**Memory & Evaluation:**")

        memory_rag = self.system_manager.get_component('memory_rag')
        if memory_rag:
            stats = memory_rag.get_memory_stats()
            st.sidebar.write(f"• Total Interactions: {stats['total_messages']}")
            st.sidebar.write(f"• Searches: {stats['search_count']}")
            st.sidebar.write(f"• Candidate Views: {stats['candidate_views']}")

        # Navigation
        st.sidebar.markdown("---")
        st.sidebar.write("**Navigation:**")
        if st.sidebar.button("📊 Memory & Evaluation", use_container_width=True):
            st.session_state.page = "memory_eval"
        if st.sidebar.button("🏠 Main Page", use_container_width=True):
            st.session_state.page = "main"

    def render_memory_evaluation_page(self):
        """Render Memory & Evaluation page.

        Shown when st.session_state.page == "memory_eval".

        Sections rendered:
            1. Search Memory — 3 metric columns (Total / Searches / Candidate Views)
            2. Recent Search History — last 5 queries as numbered list
            3. Recent Interactions — last 10 raw messages from ConversationBufferMemory
            4. RAG Quality Evaluation form — runs RAGAS on demand

        Example Recent Interactions display:
            🔍 Search: senior accountant with CPA
            💬 Found 5 results
            👀 Viewed candidate: Jane Smith
            💬 Candidate interaction recorded
        """
        st.header("🧠 Memory & Evaluation Dashboard")

        # Memory RAG Section
        st.subheader("📝 Search Memory")
        memory_rag = self.system_manager.get_component('memory_rag')

        if memory_rag:
            # Show memory stats
            col1, col2, col3 = st.columns(3)
            stats = memory_rag.get_memory_stats()

            with col1:
                st.metric("Total Interactions", stats['total_messages'])
            with col2:
                st.metric("Searches", stats['search_count'])
            with col3:
                st.metric("Candidate Views", stats['candidate_views'])

            # Show recent search history
            st.subheader("🔍 Recent Search History")
            search_history = memory_rag.get_search_history()
            if search_history:
                for i, query in enumerate(search_history, 1):
                    st.write(f"{i}. **{query}**")
            else:
                st.info("No search history yet. Perform some searches to see them here!")

            # Show recent interactions
            st.subheader("👥 Recent Interactions")
            messages = memory_rag.memory.chat_memory.messages[-10:]  # Last 10 messages
            for msg in messages:
                if hasattr(msg, 'content'):
                    if "Search:" in msg.content:
                        st.write(f"🔍 **{msg.content}**")
                    elif "Viewed candidate:" in msg.content:
                        st.write(f"👀 **{msg.content}**")
                    else:
                        st.write(f"💬 {msg.content}")
        else:
            st.warning("Memory RAG not available")

        # RAG Evaluation Section
        st.subheader("📊 RAG Quality Evaluation")
        st.info("Evaluate the quality of your search results using RAGAS metrics")

        # Simple evaluation form
        with st.form("evaluation_form"):
            eval_query = st.text_input("Query to Evaluate", placeholder="e.g., Senior Accountant with QuickBooks")
            expected_skills = st.text_area("Expected Skills (one per line)", placeholder="QuickBooks\nAccounting\nExcel")
            eval_top_k = st.slider("Number of Results to Evaluate", 3, 10, 5)

            if st.form_submit_button("Evaluate Search Quality"):
                if eval_query and expected_skills:
                    self.run_evaluation(eval_query, expected_skills.split('\n'), eval_top_k)
                else:
                    st.warning("Please provide both query and expected skills")

    def run_evaluation(self, query: str, expected_skills: list, top_k: int):
        """Run RAG evaluation and display RAGAS metrics in the UI.

        Example input:
            query           = "senior accountant with CPA"
            expected_skills = ["QuickBooks", "Accounting", "Excel"]
            top_k           = 5

        Internally calls RAGEvaluator.evaluate_search_quality(query, skills, "deep", top_k).

        Example UI output on success:
            Answer Relevancy   0.82
            Context Precision  0.76
            Faithfulness       0.91
            Answer Correctness 0.78
            Overall Score      0.81  (delta shown vs 5.0 baseline)
            → "Excellent search quality! 🎉"   if overall_score >= 8
            → "Good search quality."           if overall_score >= 6
            → "Search quality needs improvement." otherwise

        On failure: st.error with exception message.
        """
        try:
            from core.evaluator import RAGEvaluator

            evaluator = RAGEvaluator()
            st.info("Running evaluation... This may take a moment.")

            # Clean up skills list
            skills = [s.strip() for s in expected_skills if s.strip()]

            # Run evaluation
            metrics = evaluator.evaluate_search_quality(query, skills, "deep", top_k)

            if metrics:
                st.success("Evaluation completed!")

                # Display metrics
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Answer Relevancy", f"{metrics.answer_relevancy:.2f}")
                    st.metric("Context Precision", f"{metrics.context_precision:.2f}")

                with col2:
                    st.metric("Faithfulness", f"{metrics.faithfulness:.2f}")
                    st.metric("Answer Correctness", f"{metrics.answer_correctness:.2f}")

                st.metric("Overall Score", f"{metrics.overall_score:.2f}", delta=f"{metrics.overall_score - 5:.2f}")

                # Interpretation
                if metrics.overall_score >= 8:
                    st.success("Excellent search quality! 🎉")
                elif metrics.overall_score >= 6:
                    st.info("Good search quality. Room for improvement.")
                else:
                    st.warning("Search quality needs improvement. Consider refining your query or adding more relevant resumes.")
            else:
                st.warning("Evaluation returned no results. Check your query and available data.")

        except Exception as e:
            st.error(f"Evaluation failed: {e}")
            st.info("This might be due to missing dependencies or configuration issues.")

    def handle_resume_upload(self, resume_files):
        """Process and index uploaded PDF resumes.

        Example input:
            resume_files = [<UploadedFile "jane_smith.pdf">, <UploadedFile "bob_jones.pdf">]

        For each file the pipeline is:
            1. Save PDF to  data/resumes/<filename>.pdf
            2. DocumentProcessor.load_pdf(path)   → raw text (str)
            3. ResumeParser.parse_resume(text, candidate_id)  → structured Resume dict (metadata)
            4. HybridIndexer.index_resumes([Document])
               → BM25 index updated
               → Pinecone upsert

        Example UI output per file:
            "jane_smith.pdf - Indexed successfully"   ← if indexing returns True
            "bob_jones.pdf - Indexing failed"         ← if indexing returns False
            "bad_file.pdf - Could not extract text"   ← if load_pdf returns None

        On completion:
            "Successfully processed and indexed 2 resumes!"
            st.rerun() → sidebar resume count updates
        """
        try:
            document_processor = self.system_manager.get_component('document_processor')
            resume_parser = self.system_manager.get_component('resume_parser')
            hybrid_indexer = self.system_manager.get_component('hybrid_indexer')

            if not all([document_processor, resume_parser, hybrid_indexer]):
                st.error("System not ready for resume processing")
                return

            st.info(f"Processing {len(resume_files)} resume(s)...")

            processed = 0
            for file in resume_files:
                try:
                    # Use core module to process resume
                    import os
                    os.makedirs(DATA_RESUMES_DIR, exist_ok=True)
                    temp_path = str(DATA_RESUMES_DIR / file.name)

                    with open(temp_path, "wb") as f:
                        f.write(file.getbuffer())

                    # Use core DocumentProcessor to get text
                    text = document_processor.load_pdf(temp_path)
                    if text:
                        # Create proper Document object for indexing
                        from langchain_core.documents import Document
                        resume_doc = Document(
                            page_content=text,
                            metadata={
                                'source': temp_path,
                                'filename': file.name,
                                'candidate_id': f"c_{file.name.replace('.pdf', '')}",
                                'name': file.name.replace('.pdf', '').replace('_', ' ').title()
                            }
                        )

                        # Use core ResumeParser for metadata extraction
                        candidate_id = f"c_{file.name.replace('.pdf', '')}"
                        resume_parser.parse_resume(text, candidate_id)

                        # Use core HybridIndexer with proper Document object
                        indexing_result = hybrid_indexer.index_resumes([resume_doc])

                        if indexing_result:
                            processed += 1
                            st.success(f"{file.name} - Indexed successfully")
                        else:
                            st.warning(f"{file.name} - Indexing failed")
                    else:
                        st.error(f"{file.name} - Could not extract text")

                except Exception as e:
                    st.error(f"Failed to process {file.name}: {e}")

            if processed > 0:
                st.success(f"Successfully processed and indexed {processed} resumes!")
                st.rerun()

        except Exception as e:
            st.error(f"Resume upload failed: {e}")

    def handle_search(self, job_title: str, job_description: str, required_skills: str, top_k: int):
        """Search candidates using HybridIndexer and display ranked results.

        Example input:
            job_title         = "Senior Accountant"
            job_description   = "Looking for CPA with 5+ years in tax and reporting"
            required_skills   = "CPA\nQuickBooks\nExcel"
            top_k             = 5

        Internal steps:
            1. Build search_query = "Senior Accountant CPA QuickBooks Excel <job_description>"
            2. MemoryRAG.record_search(search_query, 0)           ← log before search
            3. HybridIndexer.search_resumes(search_query, top_k)  ← BM25 + vector
            4. MemoryRAG.record_search(search_query, N)           ← update with real count
            5. MemoryRAG.record_candidate_view(name) for top 3
            6. display_search_results(candidates_data, ...)

        Example candidates_data returned by HybridIndexer:
            [
                { "candidate_id": "c_jane_smith", "name": "Jane Smith",
                  "combined_score": 14.32, "skills": ["CPA", "Excel"], "experience": 6 },
                { "candidate_id": "c_bob_jones",  "name": "Bob Jones",
                  "combined_score": 11.10, "skills": ["QuickBooks"],   "experience": 3 },
            ]

        UI output:
            "Found 2 candidates!"
            → calls display_search_results()
        """
        try:
            hybrid_indexer = self.system_manager.get_component('hybrid_indexer')
            reranker = self.system_manager.get_component('reranker')

            if not hybrid_indexer:
                st.error("Search service not available")
                return

            with st.spinner("Searching candidates..."):
                # Use core HybridIndexer for search
                skills_list = [s.strip() for s in required_skills.split('\n') if s.strip()] if required_skills else []
                search_query = f"{job_title} {' '.join(skills_list)} {job_description}"

                # Record search in Memory RAG
                memory_rag = self.system_manager.get_component('memory_rag')
                if memory_rag:
                    memory_rag.record_search(search_query, 0)  # Will update with actual count

                # Core module handles the search logic
                candidates_data = hybrid_indexer.search_resumes(search_query, top_k=top_k)

                # Update search count in Memory RAG
                if memory_rag and candidates_data:
                    memory_rag.record_search(search_query, len(candidates_data))

                if candidates_data:
                    st.success(f"Found {len(candidates_data)} candidates!")

                    # Record candidate views in Memory RAG
                    if memory_rag:
                        for candidate in candidates_data[:3]:  # Record top 3 candidates
                            candidate_name = candidate.get('name', 'Unknown Candidate')
                            memory_rag.record_candidate_view(candidate_name)

                    self.display_search_results(candidates_data, job_title or "Position", job_description, reranker)
                else:
                    st.warning("No matching candidates found")

        except Exception as e:
            st.error(f"Search failed: {e}")

    def display_search_results(self, candidates_data: list, job_title: str, job_description: str, reranker: ReRanker):
        """Display ranked candidate cards with scores and AI evaluation for top 3.

        Example input:
            candidates_data = [
                { "name": "Jane Smith", "combined_score": 14.32,
                  "skills": ["CPA", "Excel"], "experience": 6,
                  "location": "New York", "text": "Jane Smith CPA..." },
                { "name": "Bob Jones",  "combined_score": 11.10,
                  "skills": ["QuickBooks"], "experience": 3,
                  "location": "Chicago",  "text": "Bob Jones..." },
            ]
            job_title       = "Senior Accountant"
            job_description = "Looking for CPA with 5+ years..."
            reranker        = <ReRanker object>

        Each candidate is shown in an st.expander:
            Left column:
                Final Score: 14.32
                Skills: CPA, Excel
                Experience: 6
                Location: New York
                Resume Preview: "Jane Smith CPA..." (first 300 chars)
                AI Evaluation: (only for i < 3) → calls display_ai_evaluation()

            Right column:
                Metric "Final Score": 14.32
        """
        st.header(f"Top Matches for: {job_title}")

        for i, candidate in enumerate(candidates_data):
            with st.expander(f"{candidate.get('name', f'Candidate {i+1}')}"):
                col1, col2 = st.columns([2, 1])

                with col1:
                    st.write(f"**Final Score:** {candidate.get('combined_score', 0):.2f}")
                    st.write(f"**Skills:** {', '.join(candidate.get('skills', []))}")
                    st.write(f"**Experience:** {candidate.get('experience', 'N/A')}")
                    st.write(f"**Location:** {candidate.get('location', 'N/A')}")

                    if candidate.get('text'):
                        st.markdown("**Resume Preview:**")
                        text = candidate.get('text', '')
                        st.text(text[:300] + "..." if len(text) > 300 else text)

                    # AI evaluation for top candidates using core ReRanker
                    if i < 3 and reranker:
                        self.display_ai_evaluation(candidate, job_title, job_description, reranker)

                with col2:
                    # Show only the final score
                    final_score = candidate.get('combined_score', 0)

                    if final_score > 0:
                        st.metric("Final Score", f"{final_score:.2f}")

    def display_ai_evaluation(self, candidate: dict, job_title: str, job_description: str, reranker: ReRanker):
        """Run and display ReRanker AI evaluation for a single candidate.

        Called only for the top 3 candidates in display_search_results().

        Example input:
            candidate = {
                "candidate_id": "c_jane_smith",
                "name":         "Jane Smith",
                "skills":       ["CPA", "Excel"],
                "text":         "Jane Smith CPA with 6 years..."
            }
            job_title       = "Senior Accountant"
            job_description = "Looking for CPA with 5+ years..."
            reranker        = <ReRanker object>

        Internally builds:
            JobDescription(jd_id="jd_senior_accountant", title="Senior Accountant", text=job_description)
            Resume(candidate_id="c_jane_smith", name="Jane Smith", skills=["CPA","Excel"], text="Jane Smith CPA...")

        Calls ReRanker.evaluate_candidate(resume, jd) → CandidateEvaluation

        Example UI output:
            AI Evaluation:
            ✅ AI Score: 80/10     ← green if fit_score >= 8
            Strengths:
            • Has CPA certification
            • 6 years of relevant experience
            Gaps:
            • No QuickBooks listed
            Summary:
            Strong candidate with solid accounting background...

        On any exception: st.info("AI evaluation not available")
        """
        try:
            # Create objects for core ReRanker
            jd = JobDescription(
                jd_id=f"jd_{job_title.lower().replace(' ', '_')}",
                title=job_title or "Position",
                text=job_description
            )

            resume = Resume(
                candidate_id=candidate.get('candidate_id', 'unknown'),
                name=candidate.get('name', 'Unknown'),
                email="candidate@example.com",
                phone="+1-555-0000",
                experience=5,
                skills=candidate.get('skills', []),
                education="Bachelor's Degree",
                text=candidate.get('text', '')
            )

            # Use core ReRanker for evaluation
            evaluation = reranker.evaluate_candidate(resume, jd)
            if evaluation:
                eval_data = evaluation.model_dump()
                fit_score = eval_data.get('fit_score', 0)

                st.markdown("**AI Evaluation:**")
                if fit_score >= 8:
                    st.success(f"**AI Score: {fit_score}/10**")
                elif fit_score >= 6:
                    st.info(f"**AI Score: {fit_score}/10**")
                else:
                    st.warning(f"**AI Score: {fit_score}/10**")

                # Show strengths and gaps from core evaluation
                strengths = eval_data.get('strengths', [])
                if strengths:
                    st.write("**Strengths:**")
                    for s in strengths[:2]:
                        st.write(f"• {s}")

                gaps = eval_data.get('gaps', [])
                if gaps:
                    st.write("**Gaps:**")
                    for g in gaps[:2]:
                        st.write(f"• {g}")

                summary = eval_data.get('summary', '')
                if summary:
                    st.write("**Summary:**")
                    st.write(summary)

        except Exception as e:
            st.info("AI evaluation not available")

# ============================================================================
# APPLICATION ENTRY POINT
# ============================================================================

def main():
    """Streamlit application entry point.

    Page routing via st.session_state.page:
        "main"       → two-column layout: Upload (left) + Search (right)
        "memory_eval"→ full-width Memory & Evaluation dashboard

    Sidebar is always rendered regardless of page.

    Startup sequence:
        1. Initialize session state (page = "main")
        2. SystemManager.initialize()
           → VectorStore → HybridIndexer → LLM → Parsers → ReRanker → MemoryRAG
           → Auto-index any PDFs already in data/resumes/
        3. HireFlowUI created with injected SystemManager
        4. render_status_sidebar()  ← always shown
        5. Route to correct page renderer
    """
    st.title("HireFlow - AI Resume Search")

    # Initialize session state for page navigation
    if 'page' not in st.session_state:
        st.session_state.page = 'main'

    # Initialize system manager
    system_manager = SystemManager()
    if not system_manager.initialize():
        st.error("System initialization failed. Please check configuration.")
        return

    # Create UI with dependency injection
    ui = HireFlowUI(system_manager)

    # Render status sidebar (always visible)
    ui.render_status_sidebar()

    # Render page based on navigation state
    if st.session_state.get('page') == 'memory_eval':
        ui.render_memory_evaluation_page()
    else:
        # Render main page UI components
        col1, col2 = st.columns([1, 1])

        with col1:
            ui.render_upload_section()

        with col2:
            ui.render_search_section()

if __name__ == "__main__":
    main()
