# HireFlow — Complete System Flow Charts

---

## FLOW 1 — Document Ingestion
**File:** `core/ingestion.py`

```
 data/resumes/         data/jds/
 *.pdf files           *.pdf files
      │                     │
      ▼                     ▼
 load_pdf(path)        load_pdf(path)
 [utils/utils.py]      [utils/utils.py]
      │                     │
      ▼                     ▼
 raw text (str)        raw text (str)
      │                     │
      ▼                     ▼
 Document(              Document(
   page_content=text,     page_content=text,
   metadata={             metadata={
     candidate_id,          jd_id,
     name,                  title,
     source,                source,
     filename               filename
   }                      }
 )                      )
      │                     │
      ▼                     ▼
 List[Document]         List[Document]
 (resumes)              (job_descriptions)
      │                     │
      └──────────┬──────────┘
                 │
                 ▼
         passed into FLOW 2
         (Indexing)
```

> **No parsing or embedding happens here.** Raw text is carried
> as-is in `page_content`.

---

## FLOW 2 — Indexing (HybridIndexer)
**File:** `core/hybrid_indexer.py`

```
List[Document]  ◄── from FLOW 1
      │
      ▼
HybridIndexer.index_resumes(resumes)
      │
      ├──────────── BM25 PATH (in-memory keyword index) ──────────────┐
      │                                                                │
      │   doc.page_content.lower()  for each doc                      │
      │          │                                                     │
      │          ▼                                                     │
      │   self.resume_texts = ["text1", "text2", ...]  ← stored in RAM│
      │          │                                                     │
      │          ▼                                                     │
      │   tokenized = [text.split() for text in resume_texts]         │
      │          │                                                     │
      │          ▼                                                     │
      │   self.bm25_resumes = BM25Okapi(tokenized)  ← model in RAM    │
      │                                                                │
      └──────────── VECTOR PATH (Pinecone semantic index) ────────────┘
                 │
                 ▼
         VectorStore.add_resumes(resumes)
         [core/vector_store.py]
                 │
                 ▼
         for each doc:
           embed_documents([doc.page_content])
           → Google text-embedding-004
           → vector: [float x 768]
                 │
                 ▼
         Pinecone.index.upsert([
           {
             id: "resume_i_c_<name>",
             values: [0.12, -0.03, ...],   ← 768-dim embedding
             metadata: {
               candidate_id, name,
               page_content,    ← raw text stored HERE for retrieval
               type: "resume"
             }
           }
         ])

── Same symmetric flow for index_job_descriptions() ──
   bm25_jds  +  Pinecone type:"job_description"
```

> **Key fact:** Pinecone stores `page_content` inside `metadata`
> so searches can return the original text without a second lookup.

---

## FLOW 3 — Vector Store Search
**File:** `core/vector_store.py`

```
query: str
      │
      ▼
embed_documents([query])
→ Google text-embedding-004
→ query_vector: [float x 768]
      │
      ▼
Pinecone.index.query(
  vector=query_vector,
  top_k=top_k,
  filter={"type": "resume"},   ← only resumes, not JDs
  include_metadata=True
)
      │
      ▼
results.matches  (list of Pinecone matches)
      │
      ▼
[
  {
    page_content: metadata["page_content"],
    metadata: { candidate_id, name, skills, ... },
    score: 0.87   ← cosine similarity
  },
  ...
]
```

---

## FLOW 4 — Hybrid Search (BM25 + Vector Combined)
**File:** `core/hybrid_indexer.py`

```
query: str
      │
      ▼
HybridIndexer.search_resumes(query, top_k)
      │
      ├──── BM25 branch ──────────────────────────────────────────────┐
      │                                                                │
      │  query.lower().split()  → tokens                              │
      │         │                                                      │
      │         ▼                                                      │
      │  bm25_resumes.get_scores(tokens)                              │
      │  → [score_for_doc0, score_for_doc1, ...]   (one per indexed doc)│
      │                                                                │
      │  Build bm25_results list:                                      │
      │  [{ candidate_id, text, name, combined_score=bm25_score }, ...]│
      │                                                                │
      └──── Vector branch ─────────────────────────────────────────────┘
                 │
                 ▼
         VectorStore.search_resumes(query, top_k*2,
           filter={"type": "resume"})       ← FLOW 3
                 │
                 ▼
         vector_results: [{page_content, metadata, score}, ...]
                 │
                 ▼
         Build vector_formatted list:
         [{ candidate_id, text, name, combined_score=vector_score }, ...]

      ──────────────────────────────────
                 │
                 ▼
         combine_results(bm25_results, vector_formatted)
                 │
                 ▼
         all_results = bm25_results + vector_formatted
         sorted by combined_score (descending)
         return top_k results as List[Dict]

OUTPUT shape:
  {
    candidate_id: "c_0",
    name: "Jane Smith",
    text: "<resume text>",
    skills: [],
    experience: 5,
    combined_score: 12.34,
    bm25_score: 12.34,
    vector_score: 0.0
  }
```

---

## FLOW 5 — Search Routing
**File:** `core/search_router.py`

```
SearchRouter.search(query, search_mode="auto")
      │
      ▼
RunnableBranch — route_search(inputs)
      │
      ├── if search_mode == "shallow" → SHALLOW
      ├── if search_mode == "deep"    → DEEP
      │
      └── if search_mode == "auto":
              │
              ▼
          LLM prompt:
          "Is this query simple or complex?
           Return only 'shallow' or 'deep'"
              │
              ▼  (fallback if LLM unavailable)
          word count ≤ 3 → shallow
          word count > 3 → deep
              │
      ┌───────┴───────┐
      │               │
   SHALLOW           DEEP
      │               │
      ▼               ▼
VectorStore      HybridIndexer
.search_         .search_
resumes()        resumes()
(FLOW 3)         (FLOW 4)
      │               │
      │               ▼
      │         llm_rerank(results, query)
      │               │
      │         LLM prompt:
      │         "Reorder these candidates
      │          by fit for: <query>"
      │         returns "3,1,2,4,5"
      │               │
      │               ▼
      │         reorder results list
      │
      └───────┬───────┘
              ▼
  {
    results: List[Dict],
    search_type: "shallow_vector"
              or "deep_hybrid_reranked",
    query: str
  }
```

---

## FLOW 6 — Parsing (LLM Structured Extraction)
**File:** `core/parsing.py`

```
WHERE PARSING IS USED:
  ┌─────────────────────────────────────────────────────────────────┐
  │  Streamlit → handle_resume_upload()  [app.py:320]              │
  │  main.py   → test_ai_evaluation()   [main.py:250]              │
  └─────────────────────────────────────────────────────────────────┘

ResumeParser.parse_resume(text, candidate_id)
      │
      ▼
clean_text(text) + truncate_text(8000 chars)
      │
      ▼
PromptTemplate:
  "You are an expert resume parser.
   Given this resume text, extract structured info.
   {resume_text}
   {format_instructions}"      ← Pydantic schema injected
      │
      ▼
ChatGoogleGenerativeAI (Gemini)
      │
      ▼
PydanticOutputParser → validates JSON against Resume schema
      │
      ▼
Resume(
  candidate_id,
  name,
  email,
  phone,
  location,
  text,
  skills: List[str],
  experience: int
)
      │
      ▼
result = parsed_resume.model_dump()
result["parsing_method"] = "langchain_structured"

── JobParser.parse_job_description() works identically ──
   → JobDescription(jd_id, title, text,
                    required_skills, optional_skills,
                    min_experience, location)
```

> **Parsing is NOT called by the indexer.**
> The indexer uses raw `page_content` text.
> Parsing is called separately:
> - In **Streamlit upload** → extracts structured metadata after indexing
> - In **main.py test_ai_evaluation** → parses JD to build typed object for ReRanker

---

## FLOW 7 — Re-ranking / AI Evaluation
**File:** `core/re_ranker.py`

```
WHERE RERANKER IS USED:
  ┌──────────────────────────────────────────────────────────────────┐
  │  Streamlit → display_ai_evaluation()  [app.py:416]              │
  │  main.py   → test_ai_evaluation()    [main.py:254]              │
  └──────────────────────────────────────────────────────────────────┘

List[Dict] candidates  (from FLOW 4 or FLOW 5)
+
JobDescription object
      │
      ▼
ReRanker.re_rank_candidates(candidates, jd)
      │
      ▼
  for each candidate dict:
    Resume(
      candidate_id = candidate["candidate_id"],
      text         = candidate["page_content"] or candidate["text"],
      skills       = candidate["skills"],
      experience   = candidate["experience"]
    )
      │
      ▼
  ReRanker.evaluate_candidate(resume, jd)
      │
      ├── if LLM available (Gemini):
      │       prompt:
      │       "Analyze this candidate for the job:
      │        JOB: {jd.text}
      │        CANDIDATE: {resume.text}
      │        Give me:
      │        1. 3 key strengths
      │        2. 3 areas for improvement
      │        3. Any risks
      │        4. A brief summary"
      │            │
      │            ▼
      │       llm.invoke(prompt) → eval_text (raw LLM response)
      │            │
      │            ▼
      │       extract_section(eval_text, "strengths", 3)
      │       extract_section(eval_text, "gaps", 3)
      │       extract_section(eval_text, "risks", 5)
      │       extract_summary(eval_text)
      │            │
      │            ▼
      │       fit_score = 50 + len(strengths)*15 - len(gaps)*10
      │
      └── else (no LLM — rule-based fallback):
              simple_evaluation():
                check resume.experience >= jd.min_experience
                check resume.skills ∩ jd.required_skills
                fit_score = 50 + strengths*20 - gaps*15
      │
      ▼
  CandidateEvaluation(
    candidate_id,
    fit_score: int (0-100),
    strengths: List[str],
    gaps: List[str],
    risks: List[str],
    summary: str
  )
      │
      ▼
sorted by fit_score (desc)
→ List[CandidateEvaluation]
```

---

## FLOW 8 — Memory RAG
**File:** `core/memory_rag.py`

```
WHERE MEMORY RAG IS USED:
  ┌──────────────────────────────────────────────────────────────────┐
  │  Streamlit handle_search()        [app.py:360,367,375]          │
  │  Streamlit render_status_sidebar()[app.py:162]                  │
  │  Streamlit render_memory_eval()   [app.py:183]                  │
  │  main.py   test_search_modes()    [main.py:220]                 │
  │  main.py   test_memory_system()   [main.py:307]                 │
  └──────────────────────────────────────────────────────────────────┘

MemoryRAG wraps LangChain ConversationBufferMemory:
  memory_key = "chat_history"
  stores HumanMessage + AIMessage pairs in RAM

WRITE paths:
  record_search(query, results_count)
    → HumanMessage("Search: <query>")
    → AIMessage("Found N results")

  record_candidate_view(candidate_name)
    → HumanMessage("Viewed candidate: <name>")
    → AIMessage("Candidate interaction recorded")

READ paths:
  get_search_history()
    → filter HumanMessages starting with "Search:"
    → return last 5 queries as List[str]

  get_memory_stats()
    → count total_messages
    → count search_count  (HumanMessages with "Search:")
    → count candidate_views (HumanMessages with "candidate")
    → return { total_messages, search_count, candidate_views }

Streamlit sidebar shows stats in real-time.
Memory/Eval page shows full message history.

LIFECYCLE:
  Initialized once in SystemManager.initialize()
  Lives in session scope (NOT persisted to disk)
  Cleared when Streamlit app restarts
```

---

## FLOW 9 — RAG Quality Evaluation (RAGAS)
**File:** `core/evaluator.py`

```
WHERE EVALUATOR IS USED:
  ┌──────────────────────────────────────────────────────────────────┐
  │  Streamlit run_evaluation()       [app.py:236]                  │
  │  main.py   test_quality_metrics() [main.py:267]                 │
  └──────────────────────────────────────────────────────────────────┘

RAGEvaluator.evaluate_search_quality(
  query, expected_skills, search_mode, top_k
)
      │
      ▼
SearchRouter().search(query, top_k, search_mode)
  ↳ runs FLOW 5 internally
      │
      ▼
candidates: List[Dict]
      │
      ▼
prepare_ragas_data(query, candidates, expected_skills)
      │
      ▼
for each candidate:
  context = "Name: X | Skills: A,B | Experience: N years"
  ground_truth = create_ground_truth(candidate_skills, expected_skills)
    → "Excellent match: 4/5 skills"  (if ≥ 80% overlap)
    → "Good match: 3/5 skills"       (if ≥ 60%)
    → "Moderate match: 2/5 skills"   (if ≥ 40%)
    → "Poor match: 1/5 skills"       (otherwise)
  answer = "Jane Smith with skills in Python, SQL, Excel"

DataFrame([{question, contexts, ground_truth, answer}])
      │
      ▼
ragas.evaluate(df, metrics=[
  answer_relevancy,    ← is the answer relevant to the question?
  context_precision,   ← is retrieved context accurate?
  faithfulness,        ← is answer consistent with context?
  answer_correctness   ← overall correctness
])
      │
      ▼
RAGEvaluationMetrics(
  answer_relevancy: float,
  context_precision: float,
  faithfulness: float,
  answer_correctness: float,
  overall_score: 0.30*AR + 0.30*CP + 0.20*F + 0.20*AC
)
      │
      ▼
stored in self.evaluation_history
shown in Streamlit metrics panel
```

---

## FLOW 10 — Streamlit Upload Flow
**File:** `streamlit/app.py`

```
User uploads PDF(s) via st.file_uploader
      │
      ▼
handle_resume_upload(resume_files)
      │
      ▼
for each uploaded file:
  save to data/resumes/<filename>.pdf  (disk)
       │
       ▼
  DocumentProcessor.load_pdf(path)      ← core/ingestion.py
  → raw text (str)
       │
       ├──── PARSING PATH ─────────────────────────────────────────┐
       │                                                            │
       │  ResumeParser.parse_resume(text, candidate_id)            │
       │  [FLOW 6]                                                  │
       │  → structured Resume dict                                  │
       │  (result currently not stored / used after this call)      │
       │                                                            │
       └──── INDEXING PATH ─────────────────────────────────────────┘
                 │
                 ▼
         Document(page_content=text, metadata={...})
                 │
                 ▼
         HybridIndexer.index_resumes([resume_doc])
         [FLOW 2]
           → BM25 index updated
           → Pinecone upsert
                 │
                 ▼
         st.success("<filename> - Indexed successfully")

st.rerun() → sidebar updates resume count
```

---

## FLOW 11 — Streamlit Search Flow
**File:** `streamlit/app.py`

```
User fills form: job_title + job_description + required_skills
      │
      ▼
handle_search(job_title, job_description, required_skills, top_k)
      │
      ▼
search_query = f"{job_title} {skills} {job_description}"
      │
      ▼
MemoryRAG.record_search(search_query, 0)      ← FLOW 8 WRITE
      │
      ▼
HybridIndexer.search_resumes(search_query, top_k)
[FLOW 4]
      │
      ▼
candidates_data: List[Dict]
      │
      ▼
MemoryRAG.record_search(search_query, len(candidates_data))  ← update
MemoryRAG.record_candidate_view(name) for top 3             ← FLOW 8 WRITE
      │
      ▼
display_search_results(candidates_data, job_title, job_description, reranker)
      │
      ▼
for each candidate:
  show name, combined_score, skills, experience, text preview
       │
       └── if i < 3 (top 3 only):
               display_ai_evaluation(candidate, job_title, job_description, reranker)
                    │
                    ▼
               Build Resume + JobDescription objects
                    │
                    ▼
               ReRanker.evaluate_candidate(resume, jd)
               [FLOW 7]
                    │
                    ▼
               show AI Score, Strengths, Gaps, Summary
```

---

## FLOW 12 — Full System Map (All Flows Connected)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         DATA SOURCES                                    │
│    data/resumes/*.pdf           data/jds/*.pdf                         │
└────────────┬────────────────────────────┬───────────────────────────────┘
             │                            │
             ▼                            ▼
       ┌─────────────────────────────────────────┐
       │          FLOW 1: INGESTION              │
       │   load_resumes() / load_job_descs()     │
       │   core/ingestion.py                     │
       │   Output: List[Document]                │
       └──────────────────┬──────────────────────┘
                          │
                          ▼
       ┌─────────────────────────────────────────┐
       │          FLOW 2: INDEXING               │
       │        HybridIndexer                    │
       │        core/hybrid_indexer.py           │
       │                                         │
       │  ┌──────────────┐  ┌─────────────────┐  │
       │  │  BM25 Index  │  │  VectorStore    │  │
       │  │  (in memory) │  │  (Pinecone)     │  │
       │  │  bm25_resumes│  │  core/           │  │
       │  │  resume_texts│  │  vector_store.py│  │
       │  └──────────────┘  └────────┬────────┘  │
       └─────────────────────────────┼────────────┘
                          ┌──────────┘
                          │
             ┌────────────┼──────────────────────────┐
             │            │                           │
             ▼            ▼                           ▼
    ┌────────────┐ ┌─────────────┐         ┌───────────────────┐
    │  FLOW 3    │ │   FLOW 4    │         │    FLOW 6         │
    │  Vector    │ │   Hybrid    │         │    PARSING        │
    │  Search    │ │   Search    │         │  core/parsing.py  │
    │ VectorStore│ │BM25+Vector  │         │ ResumeParser      │
    └─────┬──────┘ └──────┬──────┘         │ JobParser         │
          │               │                └────────┬──────────┘
          └───────┬────────┘                        │
                  │                   used in:      │
                  ▼                   ┌─────────────┘
       ┌─────────────────────────────────────────────┐
       │          FLOW 5: SEARCH ROUTING             │
       │       SearchRouter (RunnableBranch)          │
       │       core/search_router.py                 │
       │                                             │
       │  LLM decides: "shallow" or "deep"           │
       │  → calls FLOW 3 or FLOW 4                   │
       │  → optional LLM rerank                      │
       └──────────────────┬──────────────────────────┘
                          │
             ┌────────────┼───────────────────┐
             │            │                   │
             ▼            ▼                   ▼
    ┌───────────────┐ ┌──────────┐   ┌──────────────┐
    │   FLOW 7      │ │ FLOW 8   │   │   FLOW 9     │
    │   RE-RANKER   │ │ MEMORY   │   │   RAGAS      │
    │  core/        │ │   RAG    │   │  EVALUATOR   │
    │  re_ranker.py │ │core/     │   │core/         │
    │               │ │memory_   │   │evaluator.py  │
    │ LLM evaluates │ │rag.py    │   │              │
    │ candidate fit │ │          │   │ 4 RAGAS      │
    │ → fit_score   │ │ tracks   │   │ metrics      │
    │ → strengths   │ │ queries  │   │ overall_score│
    │ → gaps        │ │ views    │   │              │
    │ → summary     │ │ history  │   │              │
    └───────┬───────┘ └────┬─────┘   └──────┬───────┘
            │              │                │
            └──────────────┼────────────────┘
                           │
                           ▼
       ┌─────────────────────────────────────────────┐
       │       STREAMLIT UI  /  main.py CLI          │
       │       streamlit/app.py                      │
       │                                             │
       │  Upload tab:  FLOW 1 → FLOW 6 → FLOW 2     │
       │  Search tab:  FLOW 5 → FLOW 7 → display     │
       │  Memory page: FLOW 8 stats + history        │
       │  Eval page:   FLOW 9 RAGAS metrics          │
       │  Sidebar:     FLOW 8 live stats             │
       └─────────────────────────────────────────────┘
```

---

## Quick Reference — Where Each Module Is Called

| Module | Called From | Purpose |
|--------|-------------|---------|
| `ingestion.py` | `main.py:146`, `app.py:71`, `app.py:304` | Load PDFs → Documents |
| `hybrid_indexer.py` | `main.py:155`, `app.py:73`, `app.py:364` | Index + search BM25+Vector |
| `vector_store.py` | Inside `HybridIndexer.__init__` | Pinecone embed + search |
| `parsing.py` (ResumeParser) | `app.py:320`, `main.py:121` | LLM → structured Resume |
| `parsing.py` (JobParser) | `main.py:121`, `main.py:250` | LLM → structured JobDesc |
| `search_router.py` | `main.py:214`, `evaluator.py:57` | Route shallow vs deep |
| `re_ranker.py` | `app.py:438`, `main.py:254` | LLM candidate evaluation |
| `memory_rag.py` | `app.py:360,367,375,162,183` | Track queries + views |
| `evaluator.py` | `app.py:248`, `main.py:282` | RAGAS quality scoring |
