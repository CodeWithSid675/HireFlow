"""
RAGAS-based evaluation system for measuring search quality.
Evaluates retrieval and answer generation performance using standard metrics.
"""

from typing import Dict, Any, List, Optional
import pandas as pd
from dataclasses import dataclass
from core.search_router import SearchRouter
from utils.utils import get_logger
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy, context_precision, faithfulness, answer_correctness
)

logger = get_logger(__name__)


# Stores all RAG evaluation metrics in a single object and provides
# a convenient method to export them as a dictionary for logging, APIs, or dashboards.
@dataclass
class RAGEvaluationMetrics:
    """Container for RAGAS evaluation metrics with scoring"""
    answer_relevancy: float     # How relevant the answer is to the question
    context_precision: float    # Precision of retrieved context
    faithfulness: float         # Factual consistency with context
    answer_correctness: float   # Overall answer quality
    overall_score: float        # Weighted average of all metrics

    def to_dict(self) -> Dict[str, float]:
        """Convert metrics to dictionary format.

        Example output:
            {
                "answer_relevancy":   0.82,
                "context_precision":  0.76,
                "faithfulness":       0.91,
                "answer_correctness": 0.78,
                "overall_score":      0.81
            }
        """
        return {
            'answer_relevancy': self.answer_relevancy,
            'context_precision': self.context_precision,
            'faithfulness': self.faithfulness,
            'answer_correctness': self.answer_correctness,
            'overall_score': self.overall_score
        }

class RAGEvaluator:
    """RAGAS-powered search quality evaluator with history tracking"""

    def __init__(self):
        """Initialize RAGAS metrics and evaluation tracking"""
        self.ragas_metrics = [
            answer_relevancy, context_precision, faithfulness, answer_correctness
        ]
        self.evaluation_history = []  # Track all evaluations

    def evaluate_search_quality(self, query: str, expected_skills: List[str],
                              search_mode: str = "deep", top_k: int = 5) -> RAGEvaluationMetrics:
        """Run search and evaluate results using RAGAS quality metrics.

        Example input:
            query           = "senior accountant with CPA and QuickBooks"
            expected_skills = ["CPA", "QuickBooks", "Excel", "Tax"]
            search_mode     = "deep"
            top_k           = 5

        Internally calls SearchRouter.search() → gets candidates → runs RAGAS.

        Example output:
            RAGEvaluationMetrics(
                answer_relevancy   = 0.82,
                context_precision  = 0.76,
                faithfulness       = 0.91,
                answer_correctness = 0.78,
                overall_score      = 0.81
            )

        On failure (no results or exception), returns all-zero metrics:
            RAGEvaluationMetrics(0.0, 0.0, 0.0, 0.0, 0.0)
        """

        try:
            # Create search router instance
            search_router = SearchRouter()
            search_result = search_router.search(query, top_k, search_mode=search_mode)

            if not search_result.get('results'):
                return self.create_default_metrics()

            candidates = search_result['results']
            return self.evaluate_with_ragas(query, candidates, expected_skills)

        except Exception as e:
            logger.error(f"Search quality evaluation failed: {e}")
            return self.create_default_metrics()

    def create_default_metrics(self) -> RAGEvaluationMetrics:
        """Return zero metrics when search fails or returns no results.

        Example output:
            RAGEvaluationMetrics(
                answer_relevancy   = 0.0,
                context_precision  = 0.0,
                faithfulness       = 0.0,
                answer_correctness = 0.0,
                overall_score      = 0.0
            )
        """
        return RAGEvaluationMetrics(
            answer_relevancy=0.0,
            context_precision=0.0,
            faithfulness=0.0,
            answer_correctness=0.0,
            overall_score=0.0
        )

    def evaluate_with_ragas(self, query: str, candidates: List[Dict],
                            expected_skills: List[str]) -> RAGEvaluationMetrics:
        """Run RAGAS evaluation on search results and calculate final metrics.

        Example input:
            query           = "senior accountant with CPA"
            candidates      = [
                { "metadata": { "name": "Jane Smith", "skills": ["CPA", "Excel"], "experience": 6 } },
                { "metadata": { "name": "Bob Jones",  "skills": ["QuickBooks"],   "experience": 3 } },
            ]
            expected_skills = ["CPA", "QuickBooks", "Excel"]

        Internally calls prepare_ragas_data() → ragas.evaluate() → calculate_overall_score().

        Example output:
            RAGEvaluationMetrics(
                answer_relevancy   = 0.82,
                context_precision  = 0.76,
                faithfulness       = 0.91,
                answer_correctness = 0.78,
                overall_score      = 0.81
            )
        """

        evaluation_data = self.prepare_ragas_data(query, candidates, expected_skills)
        results = evaluate(evaluation_data, metrics=self.ragas_metrics)

        metrics = RAGEvaluationMetrics(
            answer_relevancy=float(results['answer_relevancy']),
            context_precision=float(results['context_precision']),
            faithfulness=float(results['faithfulness']),
            answer_correctness=float(results['answer_correctness']),
            overall_score=0.0
        )

        metrics.overall_score = self.calculate_overall_score(metrics)
        self.store_evaluation(query, metrics)

        return metrics

    def prepare_ragas_data(self, query: str, candidates: List[Dict],
                           expected_skills: List[str]) -> pd.DataFrame:
        """Convert search results to RAGAS-compatible DataFrame format.

        Example input:
            query           = "senior accountant with CPA"
            candidates      = [
                {
                    "metadata": {
                        "name": "Jane Smith",
                        "skills": ["CPA", "Excel", "Tax"],
                        "experience": 6
                    }
                },
                {
                    "metadata": {
                        "name": "Bob Jones",
                        "skills": ["QuickBooks"],
                        "experience": 3
                    }
                }
            ]
            expected_skills = ["CPA", "QuickBooks", "Excel"]

        Example output (DataFrame):
            | question                      | contexts                                          | ground_truth                    | answer                                     |
            |-------------------------------|---------------------------------------------------|---------------------------------|--------------------------------------------|
            | senior accountant with CPA    | Name: Jane Smith | Skills: CPA, Excel, Tax | ...   | Good match: 2/3 skills                  | Jane Smith with skills in CPA, Excel, Tax  |
            | senior accountant with CPA    | Name: Bob Jones | Skills: QuickBooks | ...       | Poor match: 1/3 skills                  | Bob Jones with skills in QuickBooks        |
        """

        data = []
        for candidate in candidates:
            metadata = candidate.get('metadata', {})

            # Create context from candidate metadata
            context_parts = []
            if 'name' in metadata:
                context_parts.append(f"Name: {metadata['name']}")
            if 'skills' in metadata:
                context_parts.append(f"Skills: {', '.join(metadata['skills'][:5])}")
            if 'experience' in metadata:
                context_parts.append(f"Experience: {metadata['experience']} years")

            context = " | ".join(context_parts) if context_parts else "No metadata"

            # Create ground truth and generated answer
            ground_truth = self.create_ground_truth(metadata.get('skills', []), expected_skills)
            generated_answer = f"{metadata.get('name', 'Candidate')} with skills in {', '.join(metadata.get('skills', [])[:3])}"

            data.append({
                'question': query,
                'contexts': [context],
                'ground_truth': ground_truth,
                'answer': generated_answer
            })

        return pd.DataFrame(data)

    def create_ground_truth(self, candidate_skills: List[str], expected_skills: List[str]) -> str:
        """Generate ground truth labels based on skill matching percentage.

        Example input:
            candidate_skills = ["CPA", "Excel", "Tax"]
            expected_skills  = ["CPA", "QuickBooks", "Excel", "Tax", "GAAP"]

        Matched: ["CPA", "Excel", "Tax"] → 3/5 = 60%

        Example outputs by threshold:
            ≥ 80% match  → "Excellent match: 4/5 skills"
            ≥ 60% match  → "Good match: 3/5 skills"       ← this case
            ≥ 40% match  → "Moderate match: 2/5 skills"
            < 40% match  → "Poor match: 1/5 skills"
        """
        if not expected_skills:
            return "No skills specified"

        matched_skills = [skill for skill in expected_skills
                         if skill.lower() in [s.lower() for s in candidate_skills]]
        match_percentage = len(matched_skills) / len(expected_skills)

        if match_percentage >= 0.8:
            return f"Excellent match: {len(matched_skills)}/{len(expected_skills)} skills"
        elif match_percentage >= 0.6:
            return f"Good match: {len(matched_skills)}/{len(expected_skills)} skills"
        elif match_percentage >= 0.4:
            return f"Moderate match: {len(matched_skills)}/{len(expected_skills)} skills"
        else:
            return f"Poor match: {len(matched_skills)}/{len(expected_skills)} skills"

    def calculate_overall_score(self, metrics: RAGEvaluationMetrics) -> float:
        """Compute weighted average of all RAGAS metrics.

        Weights:
            answer_relevancy   → 30%
            context_precision  → 30%
            faithfulness       → 20%
            answer_correctness → 20%

        Example input:
            metrics = RAGEvaluationMetrics(
                answer_relevancy   = 0.82,
                context_precision  = 0.76,
                faithfulness       = 0.91,
                answer_correctness = 0.78,
                overall_score      = 0.0   (not yet set)
            )

        Example output:
            0.82*0.30 + 0.76*0.30 + 0.91*0.20 + 0.78*0.20
            = 0.246 + 0.228 + 0.182 + 0.156
            = 0.812
        """
        weights = {
            'answer_relevancy': 0.30,
            'context_precision': 0.30,
            'faithfulness': 0.20,
            'answer_correctness': 0.20
        }

        overall_score = (
            metrics.answer_relevancy * weights['answer_relevancy'] +
            metrics.context_precision * weights['context_precision'] +
            metrics.faithfulness * weights['faithfulness'] +
            metrics.answer_correctness * weights['answer_correctness']
        )

        return overall_score

    def store_evaluation(self, query: str, metrics: RAGEvaluationMetrics):
        """Save evaluation results to history for later analysis.

        Example input:
            query   = "senior accountant with CPA"
            metrics = RAGEvaluationMetrics(0.82, 0.76, 0.91, 0.78, 0.81)

        Appends to self.evaluation_history:
            {
                "query":     "senior accountant with CPA",
                "timestamp": Timestamp("2026-07-05 10:32:00"),
                "metrics": {
                    "answer_relevancy":   0.82,
                    "context_precision":  0.76,
                    "faithfulness":       0.91,
                    "answer_correctness": 0.78,
                    "overall_score":      0.81
                }
            }
        """
        evaluation_record = {
            'query': query,
            'timestamp': pd.Timestamp.now(),
            'metrics': metrics.to_dict()
        }

        self.evaluation_history.append(evaluation_record)

    def get_evaluation_summary(self) -> Dict[str, Any]:
        """Get summary statistics of all evaluations performed.

        Example output (after 3 evaluations):
            {
                "total_evaluations": 3,
                "average_metrics": {
                    "avg_answer_relevancy":   0.79,
                    "avg_context_precision":  0.73,
                    "avg_faithfulness":       0.88,
                    "avg_answer_correctness": 0.75,
                    "avg_overall_score":      0.78
                },
                "recent_evaluations": [
                    { "query": "senior accountant", "timestamp": ..., "metrics": {...} },
                    ...
                ]
            }

        If no evaluations have been run yet:
            { "message": "No evaluations performed yet" }
        """
        if not self.evaluation_history:
            return {"message": "No evaluations performed yet"}

        # Calculate averages
        avg_metrics = {}
        for metric in ['answer_relevancy', 'context_precision', 'faithfulness',
                      'answer_correctness', 'overall_score']:
            values = [record['metrics'][metric] for record in self.evaluation_history]
            avg_metrics[f'avg_{metric}'] = sum(values) / len(values)

        return {
            'total_evaluations': len(self.evaluation_history),
            'average_metrics': avg_metrics,
            'recent_evaluations': self.evaluation_history[-5:]
        }

    def export_evaluations(self, filename: str = "rag_evaluations.csv") -> bool:
        """Export all evaluation history to CSV file for analysis.

        Example input:
            filename = "rag_evaluations.csv"

        Writes CSV with columns:
            evaluation_id | query | timestamp | answer_relevancy | context_precision | faithfulness | answer_correctness | overall_score

        Example row:
            1 | senior accountant with CPA | 2026-07-05 10:32:00 | 0.82 | 0.76 | 0.91 | 0.78 | 0.81

        Example output:
            True   ← file written successfully
            False  ← no evaluations to export, or write failed
        """
        if not self.evaluation_history:
            return False

        try:
            export_data = []
            for i, record in enumerate(self.evaluation_history):
                row = {
                    'evaluation_id': i + 1,
                    'query': record['query'],
                    'timestamp': record['timestamp'],
                    **record['metrics']
                }
                export_data.append(row)

            df = pd.DataFrame(export_data)
            df.to_csv(filename, index=False)
            return True

        except Exception as e:
            logger.error(f"Failed to export evaluations: {e}")
            return False
