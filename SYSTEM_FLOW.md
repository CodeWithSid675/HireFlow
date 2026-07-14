# HireFlow — Complete System Flow with Examples

---

## PHASE 1 — Building the Databases

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│  STARTUP: python main.py                                                        │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  Nothing (startup call)                                               ║
║  FUNC   →  main()                                              [main.py:401]    ║
║  OUTPUT →  HireFlowDemo instance created                                        ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  HireFlowDemo instance                                                ║
║  FUNC   →  demo.check_prerequisites()                          [main.py:59]     ║
║  OUTPUT →  True / False                                                         ║
║                                                                                 ║
║  Example checks:                                                                ║
║    GOOGLE_API_KEY  = "AIzaSy..."   ✓                                            ║
║    PINECONE_API_KEY = "pcsk_..."   ✓                                            ║
║    data/resumes/   = 5 PDF files   ✓                                            ║
║    data/jds/       = 3 PDF files   ✓                                            ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  True (prerequisites passed)                                          ║
║  FUNC   →  demo.initialize_system()                            [main.py:93]     ║
║  OUTPUT →  All components ready (stored in self.components dict)                ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                │
                │  Calls these in sequence:
                │
                ├──────────────────────────────────────────────────────────────┐
                │                                                              │
                ▼                                                              │
   ┌────────────────────────────────────────────────────────────┐             │
   │ INPUT  → PINECONE_API_KEY = "pcsk_abc123..."               │             │
   │ FUNC   → VectorStore.__init__()           [vector_store:23] │             │
   │ OUTPUT → client=None, index=None, _ready=False             │             │
   └────────────────────────────────────────────────────────────┘             │
                │                                                              │
                ▼                                                              │
   ┌────────────────────────────────────────────────────────────┐             │
   │ INPUT  → VectorStore instance (not yet ready)              │             │
   │ FUNC   → VectorStore.initialize()         [vector_store:30] │             │
   │ OUTPUT → _ready = True                                     │             │
   │                                                            │             │
   │  internally calls:                                         │             │
   │    Pinecone(api_key) ────────────────► Pinecone client     │             │
   │    ensure_index()   [vector_store:64] ► creates/verifies   │             │
   │         │                               Pinecone index     │             │
   │         ├─ client.list_indexes()                           │             │
   │         │     → ["hireflow-index"]                         │             │
   │         └─ index already exists? → skip create            │             │
   │    get_embeddings() [utils/utils:81] ─► GoogleGenerative   │             │
   │                                         EmbeddingModel     │             │
   └────────────────────────────────────────────────────────────┘             │
                │                                                              │
                ▼                                                              │
   ┌────────────────────────────────────────────────────────────┐             │
   │ INPUT  → (nothing, uses config values)                     │             │
   │ FUNC   → HybridIndexer.__init__()        [hybrid_indexer:17]│             │
   │ OUTPUT → bm25_resumes=None, bm25_jds=None                 │             │
   │          resume_texts=[], jd_texts=[]                      │             │
   │          (also creates its own VectorStore inside)         │             │
   └────────────────────────────────────────────────────────────┘             │
                │                                                              │
                ▼                                                              │
   ┌────────────────────────────────────────────────────────────┐             │
   │ INPUT  → hybrid_indexer (already indexed, from main.py)    │             │
   │ FUNC   → SearchRouter.__init__(hybrid_indexer)[search_router:20]│          │
   │ OUTPUT → llm=GeminiModel, search_chain=RunnableBranch      │             │
   │                                                            │             │
   │  KEY: reuses hybrid_indexer passed in from main.py so BM25 │             │
   │       data is shared — does NOT create a fresh indexer     │             │
   │       also reuses hybrid_indexer.vector_store (connected)  │             │
   │                                                            │             │
   │  internally calls:                                         │             │
   │    build_search_chain() [search_router:37]                 │             │
   │      → defines shallow_search(), deep_search(),            │             │
   │        route_search() as inner functions                   │             │
   │      → wraps in RunnableBranch(                           │             │
   │            (route=="shallow", shallow_search),             │             │
   │            (route=="deep",    deep_search),                │             │
   │            deep_search  ← default                          │             │
   │          )                                                 │             │
   └────────────────────────────────────────────────────────────┘             │
                │                                                              │
                └──────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  All components initialized                                           ║
║  FUNC   →  demo.load_and_index_documents()                     [main.py:139]    ║
║  OUTPUT →  Both BM25 indexes built + Pinecone populated                         ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                │
                │
                ├── STEP A: Load PDFs ──────────────────────────────────────────┐
                │                                                               │
                ▼                                                               │
   ┌────────────────────────────────────────────────────────────┐              │
   │ INPUT  → "data/resumes/"  (directory path)                 │              │
   │ FUNC   → load_resumes()                   [ingestion.py:13] │              │
   │ OUTPUT → List[Document]  (5 documents)                     │              │
   │                                                            │              │
   │  for each PDF inside, calls:                               │              │
   │    load_pdf("data/resumes/john_doe.pdf") [utils/utils:42]  │              │
   │      INPUT  → file path string                             │              │
   │      OUTPUT → "John Doe\nPython Developer\n5 years exp..." │              │
   │                                                            │              │
   │    Document(                                               │              │
   │      page_content = "John Doe\nPython Developer...",       │              │
   │      metadata = {                                          │              │
   │        "candidate_id": "c_john_doe",                       │              │
   │        "name": "John Doe",                                 │              │
   │        "source": "data/resumes/john_doe.pdf"               │              │
   │      }                                                     │              │
   │    )                                                       │              │
   └────────────────────────────────────────────────────────────┘              │
                │                                                               │
                ▼                                                               │
   ┌────────────────────────────────────────────────────────────┐              │
   │ INPUT  → "data/jds/"  (directory path)                     │              │
   │ FUNC   → load_job_descriptions()          [ingestion.py:40] │              │
   │ OUTPUT → List[Document]  (3 documents)                     │              │
   │                                                            │              │
   │  Example output document:                                  │              │
   │    Document(                                               │              │
   │      page_content = "Senior Accountant\nRequires CPA...",  │              │
   │      metadata = {                                          │              │
   │        "jd_id": "jd_senior_accountant",                    │              │
   │        "title": "Senior Accountant",                       │              │
   │        "source": "data/jds/senior_accountant.pdf"          │              │
   │      }                                                     │              │
   │    )                                                       │              │
   └────────────────────────────────────────────────────────────┘              │
                │                                                               │
                └───────────────────────────────────────────────────────────────┘
                │
                ├── STEP B: Build BM25 Index (in RAM) ─────────────────────────┐
                │                                                               │
                ▼                                                               │
   ┌────────────────────────────────────────────────────────────┐              │
   │ INPUT  → List[Document]  (5 resume Documents)              │              │
   │ FUNC   → hybrid_indexer.index_resumes()  [hybrid_indexer:26]│              │
   │ OUTPUT → True  (bm25_resumes model built in memory)        │              │
   │                                                            │              │
   │  Step 1 — collect texts:                                   │              │
   │    resume_texts = [                                        │              │
   │      "john doe python developer 5 years...",               │              │
   │      "jane smith data scientist tensorflow...",            │              │
   │      "bob lee senior backend golang aws...",               │              │
   │      ...                                                   │              │
   │    ]                                                       │              │
   │                                                            │              │
   │  Step 2 — tokenize:                                        │              │
   │    tokenized = [                                           │              │
   │      ["john","doe","python","developer","5","years",...],  │              │
   │      ["jane","smith","data","scientist","tensorflow",...],  │              │
   │      ...                                                   │              │
   │    ]                                                       │              │
   │                                                            │              │
   │  Step 3 — build model:                                     │              │
   │    self.bm25_resumes = BM25Okapi(tokenized)                │              │
   │    ← keyword frequency index stored IN RAM                 │              │
   └────────────────────────────────────────────────────────────┘              │
                │                                                               │
                ▼                                                               │
   ┌────────────────────────────────────────────────────────────┐              │
   │ INPUT  → List[Document]  (5 resume Documents)              │              │
   │ FUNC   → vector_store.add_resumes()       [vector_store:112]│              │
   │ OUTPUT → True  (vectors upserted to Pinecone)              │              │
   │                                                            │              │
   │  for each Document:                                        │              │
   │    embeddings.embed_documents(["John Doe Python..."])      │              │
   │      → [0.12, -0.34, 0.87, ..., 0.05]  ← 768 floats      │              │
   │                                                            │              │
   │    index.upsert([{                                         │              │
   │      "id": "resume_0_c_john_doe",                          │              │
   │      "values": [0.12, -0.34, 0.87, ...],                  │              │
   │      "metadata": {                                         │              │
   │        "candidate_id": "c_john_doe",                       │              │
   │        "name": "John Doe",                                 │              │
   │        "type": "resume",                                   │              │
   │        "page_content": "John Doe Python Developer..."      │              │
   │      }                                                     │              │
   │    }])   ← sent to Pinecone CLOUD                          │              │
   └────────────────────────────────────────────────────────────┘              │
                │                                                               │
                │  (same two steps repeated for JDs via                        │
                │   index_job_descriptions() + add_job_descriptions())         │
                └───────────────────────────────────────────────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 DATABASES ARE NOW READY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

 ┌──────────────────────────────┐       ┌───────────────────────────────────────┐
 │   BM25  (in RAM)             │       │   Pinecone  (cloud)                   │
 │                              │       │                                       │
 │  bm25_resumes = BM25Okapi    │       │  ID: resume_0_c_john_doe              │
 │    vocab: {python:5, aws:3}  │       │  vector: [0.12, -0.34, 0.87, ...]    │
 │    idf  : {python:0.3, ...}  │       │  meta: {type:resume, name:John Doe}  │
 │                              │       │                                       │
 │  bm25_jds = BM25Okapi        │       │  ID: jd_0_jd_senior_accountant        │
 │    vocab: {cpa:4, excel:6}   │       │  vector: [0.45, 0.21, -0.66, ...]    │
 │                              │       │  meta: {type:job_description, ...}   │
 └──────────────────────────────┘       └───────────────────────────────────────┘
```

---

## PHASE 2 — Query Execution

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│  USER QUERY: "senior python developer with AWS experience"                      │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  query      = "senior python developer with AWS experience"           ║
║            top_k      = 3                                                       ║
║            search_mode = "auto"                                                 ║
║            jd_context = "Backend role at fintech startup"                       ║
║  FUNC   →  SearchRouter.search()                           [search_router:236]  ║
║  OUTPUT →  packages inputs into dict, calls search_chain.invoke(inputs)        ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  inputs = {                                                           ║
║              "query": "senior python developer with AWS experience",            ║
║              "top_k": 3,  "search_mode": "auto",  "filters": None              ║
║            }                                                                    ║
║  FUNC   →  RunnableBranch.invoke(inputs)            [search_router:162]         ║
║  OUTPUT →  evaluates each branch condition in order                             ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  query = "senior python developer with AWS experience"                ║
║            search_mode = "auto"                                                 ║
║  FUNC   →  route_search()                           [search_router:121]         ║
║  OUTPUT →  "deep"                                                               ║
║                                                                                 ║
║  Decision logic:                                                                ║
║    search_mode == "auto"  → ask LLM                                             ║
║    Gemini prompt:                                                               ║
║      "senior python developer with AWS experience"                              ║
║      → complex query  →  returns "deep"                                         ║
║    (fallback if no LLM: 6 words > 3  →  "deep")                                ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                                        │
                              route == "deep"
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  inputs dict (same as above)                                          ║
║  FUNC   →  deep_search()                            [search_router:77]          ║
║  OUTPUT →  formatted results dict                                               ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                │
                │  calls:
                │
                ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  query = "senior python developer with AWS experience"                ║
║            top_k = 3                                                            ║
║  FUNC   →  hybrid_indexer.search_resumes()         [hybrid_indexer:82]          ║
║  OUTPUT →  List[Dict]  (ranked candidates)                                      ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                │
                │  runs two searches in parallel:
                │
        ┌───────┴──────────────────────────────────┐
        │                                          │
        ▼                                          ▼
┌───────────────────────────┐    ┌──────────────────────────────────────────┐
│  BM25 KEYWORD SEARCH      │    │  VECTOR SEMANTIC SEARCH                  │
│                           │    │                                          │
│ INPUT  → query tokens     │    │ INPUT  → query string                    │
│  ["senior","python",      │    │  "senior python developer with AWS"      │
│   "developer","with",     │    │                                          │
│   "aws","experience"]     │    │ FUNC → vector_store.search_resumes()     │
│                           │    │        [vector_store:170]                │
│ FUNC → bm25_resumes       │    │                                          │
│        .get_scores(tokens)│    │  Step 1 — embed the query:               │
│                           │    │    embeddings.embed_documents(query)      │
│ OUTPUT → score per resume │    │    → [0.23, -0.11, 0.78, ...]  768 floats│
│  [8.4, 2.1, 0.3, 1.7, 0.9]    │                                          │
│   john  jane  bob  ...    │    │  Step 2 — search Pinecone:               │
│                           │    │    index.query(                          │
│  (higher = better keyword │    │      vector=[0.23,-0.11,...],            │
│   match for "python","aws")    │      top_k=6,                           │
│                           │    │      filter={"type":"resume"}            │
│                           │    │    )                                     │
│                           │    │    → top 6 closest vectors               │
│                           │    │                                          │
│                           │    │ OUTPUT → List[Dict]                      │
│                           │    │  [                                       │
│                           │    │   {page_content:"John Doe Python...",    │
│                           │    │    score: 0.91,                          │
│                           │    │    metadata:{name:"John Doe",...}},      │
│                           │    │   {page_content:"Bob Lee AWS...",        │
│                           │    │    score: 0.87, ...},                    │
│                           │    │   ...                                    │
│                           │    │  ]                                       │
└───────────────────────────┘    └──────────────────────────────────────────┘
        │                                          │
        └───────────────────┬──────────────────────┘
                            │
                            ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  bm25_scores    = [8.4, 2.1, 0.3, 1.7, 0.9]                         ║
║            vector_results = [{name:John,score:0.91}, {name:Bob,score:0.87}...] ║
║            top_k          = 3                                                   ║
║            is_jd          = False                                               ║
║  FUNC   →  combine_results()                        [hybrid_indexer:131]        ║
║  OUTPUT →  merged + sorted list of top 3 candidates                             ║
║                                                                                 ║
║  Step 1 — format BM25 results:                                                  ║
║    [{candidate_id:"c_0", name:"john doe",                                       ║
║      combined_score:8.4,  bm25_score:8.4,  vector_score:0.0, source:"bm25"},   ║
║     {candidate_id:"c_1", name:"jane smith",                                     ║
║      combined_score:2.1,  bm25_score:2.1,  vector_score:0.0, source:"bm25"},   ║
║     ...]                                                                        ║
║                                                                                 ║
║  Step 2 — format vector results:                                                ║
║    [{candidate_id:"c_john_doe", name:"John Doe",                                ║
║      combined_score:0.91, bm25_score:0.0,  vector_score:0.91, source:"vector"},║
║     ...]                                                                        ║
║                                                                                 ║
║  Step 3 — merge + sort by combined_score DESC:                                  ║
║    john doe (bm25)  → 8.40  ← rank 1                                           ║
║    John Doe (vector)→ 0.91  ← rank 2                                           ║
║    Bob Lee  (vector)→ 0.87  ← rank 3                                           ║
║    jane smith(bm25) → 2.10  ← rank 4  (cut off, top_k=3)                      ║
║                                                                                 ║
║  Step 4 — return top 3, strip source field                                      ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  results = [                                                          ║
║              {name:"john doe",  combined_score:8.40},                           ║
║              {name:"John Doe",  combined_score:0.91},                           ║
║              {name:"Bob Lee",   combined_score:0.87}                            ║
║            ]                                                                    ║
║            query      = "senior python developer with AWS experience"           ║
║            jd_context = "Backend role at fintech startup"                       ║
║            top_k      = 3                                                       ║
║  FUNC   →  SearchRouter.llm_rerank()                [search_router:170]         ║
║  OUTPUT →  reordered results with llm_reranked=True flag                        ║
║                                                                                 ║
║  Gemini receives:                                                               ║
║    "1. john doe  – Score:8.40, Skills:Python,AWS, Experience:5yrs              ║
║     2. John Doe  – Score:0.91, Skills:Python,Django                            ║
║     3. Bob Lee   – Score:0.87, Skills:Python,Docker, Experience:7yrs           ║
║     Reranked order:"                                                            ║
║                                                                                 ║
║  Gemini returns: "3,1,2"  (Bob Lee is best fit for AWS fintech backend)        ║
║                                                                                 ║
║  OUTPUT →  [                                                                    ║
║              {name:"Bob Lee",  llm_reranked:True, llm_rank:1},                  ║
║              {name:"john doe", llm_reranked:True, llm_rank:2},                  ║
║              {name:"John Doe", llm_reranked:True, llm_rank:3}                   ║
║            ]                                                                    ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  FINAL OUTPUT returned by SearchRouter.search():                                ║
║                                                                                 ║
║  {                                                                              ║
║    "results": [                                                                 ║
║      {                                                                          ║
║        "candidate_id":  "c_bob_lee",                                           ║
║        "name":          "Bob Lee",                                              ║
║        "score":         0.87,                                                   ║
║        "search_type":   "deep_hybrid_reranked",                                 ║
║        "source_query":  "senior python developer with AWS experience",          ║
║        "llm_reranked":  True                                                    ║
║      },                                                                         ║
║      { "name": "john doe", ... },                                               ║
║      { "name": "John Doe", ... }                                                ║
║    ],                                                                           ║
║    "search_type": "deep_hybrid_reranked",                                       ║
║    "query":       "senior python developer with AWS experience",                ║
║    "top_k":       3                                                             ║
║  }                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════════╝
```

---

## PHASE 3 — AI Evaluation of a Candidate

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│  After search returns candidates, main.py runs AI evaluation on top result      │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  sample JD file path from data/jds/                                   ║
║  FUNC   →  load_pdf(sample_jd_path)                          [utils/utils.py:42] ║
║  OUTPUT →  raw JD text string                                                   ║
║                                                                                 ║
║  Example: "Senior Accountant\nTechFlow Solutions Inc.\nRequires CPA..."         ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  jd_text = "Senior Accountant\nTechFlow Solutions..."                 ║
║            jd_id   = "demo_jd"                                                  ║
║  FUNC   →  JobParser.parse_job_description()                  [parsing.py:93]   ║
║  OUTPUT →  Dict with structured JD fields                                       ║
║                                                                                 ║
║  internally: prompt | Gemini LLM | PydanticOutputParser                         ║
║  returns: {                                                                     ║
║    "jd_id": "demo_jd",                                                          ║
║    "title": "Senior Accountant",                                                ║
║    "text": "TechFlow Solutions Inc. requires...",                               ║
║    "required_skills": ["CPA", "Excel", "QuickBooks", "GAAP"],                   ║
║    "min_experience": 3,                                                         ║
║    "location": "Remote"                                                         ║
║  }                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════════╝
                                        │
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════════╗
║  INPUT  →  candidate = top result dict from search_router.search()              ║
║            jd_dict   = JobDescription(**parsed_jd).model_dump()                 ║
║  FUNC   →  ReRanker.evaluate_candidate_fit()                [re_ranker.py:177]  ║
║  OUTPUT →  CandidateEvaluation object                                           ║
║                                                                                 ║
║  Step 1 — adapter converts dicts to typed objects:                              ║
║    Resume(candidate_id, name, text, skills, experience)                         ║
║    JobDescription(**jd_dict)                                                    ║
║                                                                                 ║
║  Step 2 — calls evaluate_candidate(resume, jd)              [re_ranker.py:32]   ║
║    prompt → Gemini LLM                                                          ║
║    LLM response parsed for: strengths, gaps, risks, summary                    ║
║                                                                                 ║
║  OUTPUT →  CandidateEvaluation(                                                 ║
║    candidate_id = "c_kevin_torres",                                             ║
║    fit_score    = 65,                                                           ║
║    strengths    = ["comprehensive technical expertise...", ...],                 ║
║    gaps         = ["advanced financial modeling...", ...],                      ║
║    risks        = [],                                                           ║
║    summary      = "The Senior Accountant role demands..."                       ║
║  )                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════════╝
```

---

## Quick Reference: Shallow vs Deep Path

```
SHALLOW PATH (query: "accountant")                DEEP PATH (query: "senior CPA with QuickBooks")
────────────────────────────────────────          ────────────────────────────────────────────────

search_router.search()                            search_router.search()
  │                                                 │
  ▼                                                 ▼
route_search() → "shallow"                        route_search() → "deep"
  (≤3 words, or LLM says simple)                   (>3 words, or LLM says complex)
  │                                                 │
  ▼                                                 ▼
shallow_search()                                  deep_search()
  │                                                 │
  ▼                                                 ├──► BM25.get_scores()
vector_store.search_resumes()                     │       → keyword scores
  │                                                 ├──► vector_store.search_resumes()
  ├─ embed query → float[]                        │       → semantic matches
  └─ Pinecone.query() → top matches               │
                                                  └──► combine_results()
No LLM reranking                                        │
                                                        ▼
~1 API call (fast)                                  llm_rerank()
                                                    → Gemini reorders
                                                    ~3+ API calls (thorough)
```

---

## Function Reference Map

### Phase 1 — Initialization

| Function | File |
|---|---|
| `HireFlowDemo.__init__()` | [main.py:36](main.py#L36) |
| `demo.check_prerequisites()` | [main.py:59](main.py#L59) |
| `demo.initialize_system()` | [main.py:93](main.py#L93) |
| `VectorStore.__init__()` | [core/vector_store.py:23](core/vector_store.py#L23) |
| `VectorStore.initialize()` | [core/vector_store.py:30](core/vector_store.py#L30) |
| `VectorStore.ensure_index()` | [core/vector_store.py:64](core/vector_store.py#L64) |
| `get_embeddings()` | [utils/utils.py:81](utils/utils.py#L81) |
| `HybridIndexer.__init__()` | [core/hybrid_indexer.py:17](core/hybrid_indexer.py#L17) |
| `SearchRouter.__init__()` | [core/search_router.py:20](core/search_router.py#L20) |
| `SearchRouter.build_search_chain()` | [core/search_router.py:37](core/search_router.py#L37) |
| `ReRanker.__init__()` | [core/re_ranker.py:17](core/re_ranker.py#L17) |
| `ResumeParser.__init__()` | [core/parsing.py:19](core/parsing.py#L19) |
| `JobParser.__init__()` | [core/parsing.py:68](core/parsing.py#L68) |
| `RAGEvaluator.__init__()` | [core/evaluator.py:43](core/evaluator.py#L43) |
| `MemoryRAG.__init__()` | [core/memory_rag.py:15](core/memory_rag.py#L15) |

### Phase 1 — Document Loading & Indexing

| Function | File |
|---|---|
| `demo.load_and_index_documents()` | [main.py:139](main.py#L139) |
| `load_resumes()` | [core/ingestion.py:13](core/ingestion.py#L13) |
| `load_job_descriptions()` | [core/ingestion.py:40](core/ingestion.py#L40) |
| `load_pdf()` | [utils/utils.py:42](utils/utils.py#L42) |
| `HybridIndexer.index_resumes()` | [core/hybrid_indexer.py:26](core/hybrid_indexer.py#L26) |
| `HybridIndexer.index_job_descriptions()` | [core/hybrid_indexer.py:54](core/hybrid_indexer.py#L54) |
| `VectorStore.add_resumes()` | [core/vector_store.py:112](core/vector_store.py#L112) |
| `VectorStore.add_job_descriptions()` | [core/vector_store.py:141](core/vector_store.py#L141) |

### Phase 2 — Query & Search

| Function | File |
|---|---|
| `SearchRouter.search()` | [core/search_router.py:236](core/search_router.py#L236) |
| `route_search()` *(inside build_search_chain)* | [core/search_router.py:121](core/search_router.py#L121) |
| `shallow_search()` *(inside build_search_chain)* | [core/search_router.py:40](core/search_router.py#L40) |
| `deep_search()` *(inside build_search_chain)* | [core/search_router.py:77](core/search_router.py#L77) |
| `HybridIndexer.search_resumes()` | [core/hybrid_indexer.py:82](core/hybrid_indexer.py#L82) |
| `HybridIndexer.search_job_descriptions()` | [core/hybrid_indexer.py:107](core/hybrid_indexer.py#L107) |
| `HybridIndexer.combine_results()` | [core/hybrid_indexer.py:131](core/hybrid_indexer.py#L131) |
| `VectorStore.search_resumes()` | [core/vector_store.py:170](core/vector_store.py#L170) |
| `VectorStore.search_job_descriptions()` | [core/vector_store.py:215](core/vector_store.py#L215) |
| `VectorStore.convert_filters_to_pinecone()` | [core/vector_store.py:277](core/vector_store.py#L277) |
| `SearchRouter.llm_rerank()` | [core/search_router.py:170](core/search_router.py#L170) |

### Phase 3 — AI Evaluation

| Function | File |
|---|---|
| `demo.test_ai_evaluation()` | [main.py:220](main.py#L220) |
| `load_pdf()` | [utils/utils.py:42](utils/utils.py#L42) |
| `JobParser.parse_job_description()` | [core/parsing.py:93](core/parsing.py#L93) |
| `ReRanker.evaluate_candidate_fit()` | [core/re_ranker.py:177](core/re_ranker.py#L177) |
| `ReRanker.evaluate_candidate()` | [core/re_ranker.py:32](core/re_ranker.py#L32) |
| `ReRanker.simple_evaluation()` *(fallback if no LLM)* | [core/re_ranker.py:115](core/re_ranker.py#L115) |
| `ReRanker.re_rank_candidates()` | [core/re_ranker.py:147](core/re_ranker.py#L147) |
| `ResumeParser.parse_resume()` | [core/parsing.py:45](core/parsing.py#L45) |
| `RAGEvaluator.evaluate_search_quality()` | [core/evaluator.py:50](core/evaluator.py#L50) |
| `MemoryRAG.record_search()` | [core/memory_rag.py:22](core/memory_rag.py#L22) |
| `MemoryRAG.get_search_history()` | [core/memory_rag.py:32](core/memory_rag.py#L32) |
| `MemoryRAG.get_memory_stats()` | [core/memory_rag.py:40](core/memory_rag.py#L40) |
| `VectorStore.get_stats()` | [core/vector_store.py:260](core/vector_store.py#L260) |
| `HybridIndexer.get_index_stats()` | [core/hybrid_indexer.py:216](core/hybrid_indexer.py#L216) |
