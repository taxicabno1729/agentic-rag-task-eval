"""RAGAS evaluation integration for the agentic RAG harness.

This module provides RAGAS-style metrics evaluation on the existing
AML/on-chain corpus using the project's mock retriever and LLM.

RAGAS Metrics (v0.4+):
- Faithfulness: Does every claim in the answer appear in retrieved context?
- Answer Relevancy: Does the answer address the question?
- Context Precision: Are retrieved chunks relevant and ranked by relevance?
- Context Recall: Did retriever fetch all necessary info (needs ground truth)?

Note: RAGAS requires an LLM judge (OpenAI by default). This module provides
a mock judge for offline evaluation and a real judge path for when API keys
are available.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from src.data.sample_documents import ALL_CHUNKS
from src.main import MockEmbeddings, MockLLM, build_retriever
from src.retriever import GroundedRetrieval, RetrievalResult

try:
    from ragas import EvaluationDataset, SingleTurnSample
    from ragas.metrics import (
        Faithfulness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
    )
    from ragas.llms import LangchainLLMWrapper
    from langchain_openai import ChatOpenAI
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False


@dataclass
class RAGASRecord:
    """Single evaluation record in RAGAS format."""
    question: str
    answer: str
    contexts: list[str]
    ground_truth: Optional[str] = None


class MockRagasJudge:
    """Mock LLM judge for offline RAGAS evaluation.

    Uses simple heuristics instead of actual LLM calls.
    """

    @staticmethod
    def check_claim_supported(claim: str, context: str) -> bool:
        """Simple overlap check: claim words in context."""
        claim_words = set(re.findall(r"\w+", claim.lower()))
        if not claim_words:
            return True
        context_words = set(re.findall(r"\w+", context.lower()))
        overlap = claim_words & context_words
        return len(overlap) / len(claim_words) > 0.4

    @staticmethod
    def extract_claims(answer: str) -> list[str]:
        """Split answer into atomic claims (sentences)."""
        sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    @staticmethod
    def generate_hypothetical_questions(answer: str) -> list[str]:
        """Generate hypothetical questions the answer could address."""
        # Simple heuristic: if answer contains "X is Y", question could be "What is X?"
        questions = []
        words = answer.split()
        for i, w in enumerate(words):
            if w.lower() in {"is", "was", "achieves", "achieved", "has", "have"} and i > 0:
                subject = " ".join(words[max(0, i-3):i])
                questions.append(f"What is {subject}?")
        return questions[:3] if questions else [f"Question about {answer[:30]}..."]

    def faithfulness(self, answer: str, contexts: list[str]) -> float:
        """Mock faithfulness: fraction of claims supported by context."""
        if not answer:
            return 0.0
        claims = self.extract_claims(answer)
        if not claims:
            return 1.0
        context = " ".join(contexts)
        supported = sum(1 for c in claims if self.check_claim_supported(c, context))
        return supported / len(claims)

    def answer_relevancy(self, question: str, answer: str) -> float:
        """Mock answer relevancy: topic overlap between Q and hypothetical Qs."""
        if not answer:
            return 0.0
        q_words = set(re.findall(r"\w+", question.lower()))
        hyp_questions = self.generate_hypothetical_questions(answer)
        if not hyp_questions:
            return 0.0
        max_overlap = 0.0
        for hq in hyp_questions:
            hq_words = set(re.findall(r"\w+", hq.lower()))
            if q_words and hq_words:
                overlap = len(q_words & hq_words) / len(q_words | hq_words)
                max_overlap = max(max_overlap, overlap)
        return min(max_overlap * 2, 1.0)  # scale up

    def context_precision(self, question: str, contexts: list[str]) -> float:
        """Mock context precision: relevance of retrieved chunks, weighted by rank."""
        if not contexts:
            return 0.0
        q_words = set(re.findall(r"\w+", question.lower()))
        total = 0.0
        for i, ctx in enumerate(contexts):
            ctx_words = set(re.findall(r"\w+", ctx.lower()))
            if not q_words or not ctx_words:
                relevance = 0.0
            else:
                relevance = len(q_words & ctx_words) / len(q_words | ctx_words)
            # Weight by rank (higher rank = more weight)
            weight = 1.0 / (i + 1)
            total += relevance * weight
        # Normalize by sum of weights
        weight_sum = sum(1.0 / (i + 1) for i in range(len(contexts)))
        return total / weight_sum if weight_sum > 0 else 0.0

    def context_recall(self, ground_truth: str, contexts: list[str]) -> float:
        """Mock context recall: fraction of ground truth statements found in context."""
        if not ground_truth or not contexts:
            return 0.0
        gt_claims = self.extract_claims(ground_truth)
        if not gt_claims:
            return 1.0
        context = " ".join(contexts)
        found = sum(1 for c in gt_claims if self.check_claim_supported(c, context))
        return found / len(gt_claims)


class RAGASEvaluator:
    """RAGAS evaluation wrapper for the agentic RAG harness."""

    def __init__(self, use_real_llm: bool = False, openai_api_key: Optional[str] = None):
        self.use_real_llm = use_real_llm and RAGAS_AVAILABLE
        self.mock_judge = MockRagasJudge()
        self.ragas_metrics = {}
        self.real_llm = None
        self.retriever_meta: dict[str, Any] = {}

        if self.use_real_llm and openai_api_key:
            self.real_llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0,
                api_key=openai_api_key,
            )

    def _build_ragas_dataset(self, questions: list[str], ground_truths: Optional[list[str]] = None) -> list[RAGASRecord]:
        """Run the RAG pipeline and collect data for RAGAS evaluation."""
        retriever = build_retriever()
        hybrid = getattr(retriever, "retriever", None)
        reranker = getattr(hybrid, "reranker", None)
        self.retriever_meta = {
            "reranker_requested": reranker is not None,
            "reranker_model": getattr(reranker, "model_name", None) if reranker is not None else None,
            "reranker_available": bool(
                reranker is not None and getattr(reranker, "is_available", lambda: False)()
            ),
            "reranker_error": getattr(reranker, "load_error", None) if reranker is not None else None,
        }
        llm = MockLLM()

        records = []
        for i, q in enumerate(questions):
            results = retriever.retrieve(q, top_k=5)
            context_strs = [r.chunk.text for r in results]
            answer = llm(q, retriever.context_string(results)) or ""
            gt = ground_truths[i] if ground_truths and i < len(ground_truths) else None
            records.append(RAGASRecord(
                question=q,
                answer=answer,
                contexts=context_strs,
                ground_truth=gt,
            ))
        return records

    def evaluate_with_mock(self, questions: list[str], ground_truths: Optional[list[str]] = None) -> dict[str, Any]:
        """Run RAGAS evaluation using mock judge (no API key needed)."""
        records = self._build_ragas_dataset(questions, ground_truths)

        results = {
            "faithfulness": [],
            "answer_relevancy": [],
            "context_precision": [],
            "context_recall": [],
            "per_question": [],
        }

        for r in records:
            faith = self.mock_judge.faithfulness(r.answer, r.contexts)
            ans_rel = self.mock_judge.answer_relevancy(r.question, r.answer)
            ctx_prec = self.mock_judge.context_precision(r.question, r.contexts)
            ctx_rec = self.mock_judge.context_recall(r.ground_truth, r.contexts) if r.ground_truth else None

            results["faithfulness"].append(faith)
            results["answer_relevancy"].append(ans_rel)
            results["context_precision"].append(ctx_prec)
            if ctx_rec is not None:
                results["context_recall"].append(ctx_rec)

            results["per_question"].append({
                "question": r.question,
                "answer": r.answer[:200] + "..." if len(r.answer) > 200 else r.answer,
                "faithfulness": faith,
                "answer_relevancy": ans_rel,
                "context_precision": ctx_prec,
                "context_recall": ctx_rec,
                "num_contexts": len(r.contexts),
            })

        # Aggregate
        agg = {
            "faithfulness": sum(results["faithfulness"]) / len(results["faithfulness"]) if results["faithfulness"] else 0,
            "answer_relevancy": sum(results["answer_relevancy"]) / len(results["answer_relevancy"]) if results["answer_relevancy"] else 0,
            "context_precision": sum(results["context_precision"]) / len(results["context_precision"]) if results["context_precision"] else 0,
            "context_recall": sum(results["context_recall"]) / len(results["context_recall"]) if results["context_recall"] else None,
            "ragas_score": None,
        }

        # RAGAS score = harmonic mean of the 4 metrics
        metrics_for_score = [v for k, v in agg.items() if k != "ragas_score" and v is not None]
        if metrics_for_score:
            agg["ragas_score"] = len(metrics_for_score) / sum(1/v for v in metrics_for_score)

        results["aggregate"] = agg
        return results

    def evaluate_with_ragas(self, questions: list[str], ground_truths: Optional[list[str]] = None) -> dict[str, Any]:
        """Run RAGAS evaluation using real RAGAS library (requires OpenAI API key)."""
        if not RAGAS_AVAILABLE or not self.real_llm:
            raise RuntimeError("RAGAS library or OpenAI client not available. Install ragas and set OPENAI_API_KEY.")

        records = self._build_ragas_dataset(questions, ground_truths)

        # Convert to RAGAS format
        samples = []
        for r in records:
            sample = SingleTurnSample(
                user_input=r.question,
                response=r.answer,
                retrieved_contexts=r.contexts,
                reference=r.ground_truth or "",
            )
            samples.append(sample)

        eval_dataset = EvaluationDataset(samples=samples)

        # Initialize metrics with LLM wrapper
        evaluator_llm = LangchainLLMWrapper(self.real_llm)
        metrics = [
            Faithfulness(llm=evaluator_llm),
            AnswerRelevancy(llm=evaluator_llm),
            ContextPrecision(llm=evaluator_llm),
        ]
        if ground_truths:
            metrics.append(ContextRecall(llm=evaluator_llm))

        # Run evaluation
        result = eval_dataset.evaluate(metrics=metrics)

        return {
            "aggregate": result.scores[0] if result.scores else {},
            "per_question": [
                {
                    "question": r.question,
                    "faithfulness": float(s.faithfulness) if hasattr(s, "faithfulness") else None,
                    "answer_relevancy": float(s.answer_relevancy) if hasattr(s, "answer_relevancy") else None,
                    "context_precision": float(s.context_precision) if hasattr(s, "context_precision") else None,
                    "context_recall": float(s.context_recall) if hasattr(s, "context_recall") else None,
                }
                for r, s in zip(records, result.scores)
            ] if result.scores else [],
        }

    def evaluate(self, questions: list[str], ground_truths: Optional[list[str]] = None) -> dict[str, Any]:
        """Main evaluation entry point."""
        if self.use_real_llm:
            return self.evaluate_with_ragas(questions, ground_truths)
        return self.evaluate_with_mock(questions, ground_truths)


def run_ragas_benchmark() -> dict[str, Any]:
    """Run RAGAS benchmark on the built-in QA dataset."""
    # Answerable questions with ground truth
    answerable = [
        "What recall rate does the entity resolution system achieve?",
        "How much manual effort was reduced by LLM automation?",
        "Which bridge protocols are monitored for cross-chain fund tracing?",
        "What is the latency for real-time risk scoring?",
        "How many high-risk wallets have been detected?",
        "What A/B testing results were observed for alert prioritization?",
        "How long does it take to onboard a new blockchain?",
        "What entity resolution accuracy was achieved on UTXO chains?",
        "Which tokenomics metrics are modeled across token contracts?",
        "What governance dashboard features are provided?",
    ]

    ground_truths = [
        "The entity resolution system achieves 95% recall in risk detection.",
        "LLM automation reduced manual effort by 70%.",
        "Wormhole, Stargate, Hop Protocol, and Circle CCTP are monitored for cross-chain fund tracing.",
        "Real-time risk scoring has <1s latency.",
        "Over 100M+ high-risk wallets have been detected across 20+ blockchains.",
        "A/B testing resulted in 35% reduction in false positive alerts and 20% faster case resolution.",
        "Onboarding time for new blockchain support reduced from three months to two weeks.",
        "Entity resolution accuracy of 92%+ on labeled datasets has been achieved on UTXO chains.",
        "Supply schedules, emission curves, and vesting contracts are modeled across 50+ token contracts.",
        "Governance dashboard provides real-time TVL, active addresses, and fee-rate visualizations across 20+ blockchain networks.",
    ]

    # Unanswerable questions (no ground truth)
    unanswerable = [
        "What is the current price of Bitcoin?",
        "How many employees does Binance have?",
        "What is the weather in Singapore today?",
        "Who won the 2024 US election?",
        "What is the capital of France?",
    ]

    evaluator = RAGASEvaluator(use_real_llm=False)

    print("Running RAGAS evaluation on answerable questions...")
    answerable_results = evaluator.evaluate(answerable, ground_truths)

    print("Running RAGAS evaluation on unanswerable questions...")
    unanswerable_results = evaluator.evaluate(unanswerable, None)

    return {
        "answerable": answerable_results,
        "unanswerable": unanswerable_results,
        "summary": {
            "faithfulness": answerable_results["aggregate"]["faithfulness"],
            "answer_relevancy": answerable_results["aggregate"]["answer_relevancy"],
            "context_precision": answerable_results["aggregate"]["context_precision"],
            "context_recall": answerable_results["aggregate"]["context_recall"],
            "ragas_score": answerable_results["aggregate"]["ragas_score"],
        },
    }


if __name__ == "__main__":
    results = run_ragas_benchmark()
    print(json.dumps(results, indent=2, default=str))