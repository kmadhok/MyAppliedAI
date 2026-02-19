"""
Evaluation Framework for Auto-Join Copilot.

Provides utilities to benchmark and evaluate join discovery performance
on datasets with known ground-truth join relationships.
"""

import logging
import json
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional, Any
from dataclasses import dataclass, field, asdict
from collections import defaultdict

from sqlalchemy import create_engine
from sqlalchemy import text as sql_text

from .schema_extractor import SchemaExtractor
from .feature_extraction import FeatureExtractor
from .similarity_model import SimilarityScorer, JoinCandidateGenerator
from .join_validator import JoinValidator, JoinResult

logger = logging.getLogger(__name__)


@dataclass
class GroundTruthJoin:
    """A ground-truth join relationship."""
    table1: str
    column1: str
    table2: str
    column2: str
    join_type: str = 'inner'
    
    def __hash__(self):
        return hash((self.table1, self.column1, self.table2, self.column2))
    
    def __eq__(self, other):
        if not isinstance(other, GroundTruthJoin):
            return False
        # Joins are symmetric, so check both directions
        return ((self.table1 == other.table1 and self.column1 == other.column1 and
                 self.table2 == other.table2 and self.column2 == other.column2) or
                (self.table1 == other.table2 and self.column1 == other.column2 and
                 self.table2 == other.table1 and self.column2 == other.column1))
    
    def to_dict(self):
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class EvaluationResult:
    """Evaluation metrics for a dataset."""
    name: str
    total_ground_truth: int
    predicted_joins: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    threshold: float
    details: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self):
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class JoinPrediction:
    """A predicted join with its score."""
    table1: str
    column1: str
    table2: str
    column2: str
    score: float
    
    def to_ground_truth(self) -> GroundTruthJoin:
        """Convert to GroundTruthJoin."""
        return GroundTruthJoin(
            table1=self.table1,
            column1=self.column1,
            table2=self.table2,
            column2=self.column2
        )
    
    def __hash__(self):
        return hash((self.table1, self.column1, self.table2, self.column2))
    
    def __eq__(self, other):
        if not isinstance(other, (JoinPrediction, GroundTruthJoin)):
            return False
        # Joins are symmetric
        return self.to_ground_truth() == other


class EvaluationDataset:
    """A dataset with ground-truth joins for evaluation."""
    
    def __init__(
        self,
        name: str,
        db_path: str,
        ground_truth: List[GroundTruthJoin],
        description: str = ""
    ):
        """
        Initialize evaluation dataset.
        
        Args:
            name: Dataset name
            db_path: Path to SQLite database file
            ground_truth: List of true join relationships
            description: Dataset description
        """
        self.name = name
        self.db_path = db_path
        self.ground_truth = ground_truth
        self.description = description
    
    def __repr__(self):
        return f"EvaluationDataset(name='{self.name}', joins={len(self.ground_truth)})"
    
    def __hash__(self):
        return hash(self.name)
    
    def __eq__(self, other):
        return self.name == other.name


class Evaluator:
    """
    Evaluate Auto-Join Copilot performance on ground-truth datasets.
    
    Computes standard metrics:
    - Precision: TP / (TP + FP)
    - Recall: TP / (TP + FN)
    - F1 Score: 2 * (Precision * Recall) / (Precision + Recall)
    """
    
    def __init__(
        self,
        name_weight: float = 0.4,
        type_weight: float = 0.3,
        feature_weight: float = 0.3,
        min_similarity: float = 0.5,
        validate_joins: bool = True
    ):
        """
        Initialize the evaluator.
        
        Args:
            name_weight: Weight for name-based similarity
            type_weight: Weight for type compatibility
            feature_weight: Weight for feature-based similarity
            min_similarity: Minimum similarity score to consider
            validate_joins: Whether to validate joins (slower but more accurate)
        """
        self.name_weight = name_weight
        self.type_weight = type_weight
        self.feature_weight = feature_weight
        self.min_similarity = min_similarity
        self.validate_joins = validate_joins
        self.scorer = SimilarityScorer(name_weight, type_weight, feature_weight)
    
    def evaluate(
        self,
        dataset: EvaluationDataset,
        top_k: Optional[int] = None,
    ) -> EvaluationResult:
        """
        Evaluate Auto-Join Copilot on a dataset.
        
        Args:
            dataset: EvaluationDataset with ground truth
            top_k: Max number of joins to predict (None = no limit)
        
        Returns:
            EvaluationResult with metrics
        """
        logger.info(f"Evaluating on dataset: {dataset.name}")
        logger.info(f"  Database: {dataset.db_path}")
        logger.info(f"  Ground truth joins: {len(dataset.ground_truth)}")
        
        # Connect to database
        engine = create_engine(f'sqlite:///{dataset.db_path}')
        
        # Extract schema and features
        logger.info("Extracting schema and features...")
        schema_extractor = SchemaExtractor(engine)
        feature_extractor = FeatureExtractor(schema_extractor)
        features_map = feature_extractor.extract_all_features()
        
        # Compute similarity scores
        logger.info("Computing similarity scores...")
        similarity_scores = self.scorer.compute_all_similarities(
            features_map,
            min_score=self.min_similarity,
            top_k=100
        )
        
        # Generate candidates
        logger.info("Generating join candidates...")
        candidate_generator = JoinCandidateGenerator(
            min_similarity=self.min_similarity,
            max_candidates=100
        )
        candidates = candidate_generator.generate_candidates(similarity_scores)
        
        # Optionally validate joins
        predicted_joins: Set[JoinPrediction] = set()
        
        if self.validate_joins:
            logger.info("Validating join candidates...")
            join_validator = JoinValidator(engine, similarity_threshold=self.min_similarity)
            
            for candidate in candidates[:top_k] if top_k else candidates:
                try:
                    result = join_validator.validate_join(candidate)
                    # Use overall validity score as the final score
                    score = result.overall_validity_score
                    if score >= self.min_similarity:
                        prediction = JoinPrediction(
                            table1=candidate.table1,
                            column1=candidate.column1,
                            table2=candidate.table2,
                            column2=candidate.column2,
                            score=score
                        )
                        predicted_joins.add(prediction)
                except Exception as e:
                    logger.warning(f"Failed to validate {candidate.table1}.{candidate.column1}: {e}")
        else:
            # Use similarity scores directly
            for candidate in candidates[:top_k] if top_k else candidates:
                prediction = JoinPrediction(
                    table1=candidate.table1,
                    column1=candidate.column1,
                    table2=candidate.table2,
                    column2=candidate.column2,
                    score=candidate.similarity_score
                )
                predicted_joins.add(prediction)
        
        # Convert ground truth to set of JoinPrediction for comparison
        ground_truth_set: Set[GroundTruthJoin] = set(dataset.ground_truth)
        
        # Compute metrics
        tp, fp, fn = self.compute_metrics(predicted_joins, ground_truth_set)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        logger.info(f"Results: TP={tp}, FP={fp}, FN={fn}")
        logger.info(f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")
        
        # Details
        details = {
            'all_predictions': len(predicted_joins),
            'correct_predictions': tp,
            'incorrect_predictions': fp,
            'missed_joins': fn,
        }
        
        return EvaluationResult(
            name=dataset.name,
            total_ground_truth=len(ground_truth_set),
            predicted_joins=len(predicted_joins),
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            precision=precision,
            recall=recall,
            f1_score=f1,
            threshold=self.min_similarity,
            details=details
        )
    
    def compute_metrics(
        self,
        predicted: Set[JoinPrediction],
        ground_truth: Set[GroundTruthJoin]
    ) -> Tuple[int, int, int]:
        """
        Compute TP, FP, FN metrics.
        
        Args:
            predicted: Set of predicted joins
            ground_truth: Set of true joins
        
        Returns:
            Tuple of (true_positives, false_positives, false_negatives)
        """
        # True positives: predicted joins that match ground truth
        true_positives = len(predicted & ground_truth)
        
        # False positives: predicted joins NOT in ground truth
        false_positives = len(predicted - ground_truth)
        
        # False negatives: ground truth joins NOT predicted
        false_negatives = len(ground_truth - predicted)
        
        return true_positives, false_positives, false_negatives
    
    def evaluate_thresholds(
        self,
        dataset: EvaluationDataset,
        thresholds: List[float]
    ) -> List[EvaluationResult]:
        """
        Evaluate at multiple similarity thresholds.
        
        Args:
            dataset: EvaluationDataset with ground truth
            thresholds: List of similarity thresholds to try
        
        Returns:
            List of EvaluationResult for each threshold
        """
        results = []
        
        for threshold in thresholds:
            logger.info(f"\nEvaluating with threshold: {threshold:.2f}")
            
            # Save current threshold
            original_threshold = self.min_similarity
            self.min_similarity = threshold
            
            # Evaluate
            result = self.evaluate(dataset)
            results.append(result)
            
            # Restore threshold
            self.min_similarity = original_threshold
        
        return results
    
    @staticmethod
    def find_optimal_threshold(
        results: List[EvaluationResult]
    ) -> Tuple[float, EvaluationResult]:
        """
        Find the threshold with the best F1 score.
        
        Args:
            results: List of EvaluationResult for different thresholds
        
        Returns:
            Tuple of (optimal_threshold, best_result)
        """
        best_result = max(results, key=lambda r: r.f1_score)
        optimal_threshold = best_result.threshold
        
        return optimal_threshold, best_result


class ReportGenerator:
    """Generate evaluation reports."""
    
    @staticmethod
    def print_summary(results: List[EvaluationResult], title: str = "Evaluation Summary"):
        """Print a summary of evaluation results."""
        print("\n" + "=" * 80)
        print(title)
        print("=" * 80 + "\n")
        
        # Table header
        print(f"{'Dataset':<30} {'Precision':<12} {'Recall':<10} {'F1':<8} {'TP':<6} {'FP':<6} {'FN':<6}")
        print("-" * 80)
        
        # Results
        for result in results:
            print(f"{result.name:<30} "
                  f"{result.precision:<12.3f} "
                  f"{result.recall:<10.3f} "
                  f"{result.f1_score:<8.3f} "
                  f"{result.true_positives:<6} "
                  f"{result.false_positives:<6} "
                  f"{result.false_negatives:<6}")
        
        print("-" * 80)
        
        # Overall averages
        avg_precision = sum(r.precision for r in results) / len(results)
        avg_recall = sum(r.recall for r in results) / len(results)
        avg_f1 = sum(r.f1_score for r in results) / len(results)
        total_tp = sum(r.true_positives for r in results)
        total_fp = sum(r.false_positives for r in results)
        total_fn = sum(r.false_negatives for r in results)
        
        print(f"{'AVERAGE':<30} {avg_precision:<12.3f} {avg_recall:<10.3f} {avg_f1:<8.3f} {total_tp:<6} {total_fp:<6} {total_fn:<6}")
        print("=" * 80 + "\n")
    
    @staticmethod
    def save_json(results: List[EvaluationResult], output_path: str):
        """Save evaluation results to JSON file."""
        data = [r.to_dict() for r in results]
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Evaluation results saved to: {output_path}")


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Sample evaluation dataset would be loaded from files
    # This is just a placeholder structure
    
    evaluator = Evaluator(
        name_weight=0.4,
        type_weight=0.3,
        feature_weight=0.3,
        min_similarity=0.5,
        validate_joins=True
    )
    
    # In practice, you'd load real datasets
    # dataset = EvaluationDataset(...)
    # result = evaluator.evaluate(dataset)
    # print(f"F1 Score: {result.f1_score:.3f}")
