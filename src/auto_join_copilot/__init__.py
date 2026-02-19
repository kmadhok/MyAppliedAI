"""
Auto-Join Copilot: Automatically identify and validate joins between database tables.

This module analyzes database schemas and uses NLP/feature analysis to discover
potential join relationships between tables.
"""

__version__ = "0.1.0"
__author__ = "OpenClaw Builder Agent"

# Sub-modules
from . import schema_extractor
from . import feature_extraction
from . import similarity_model
from . import join_validator
from . import evaluation
from . import cli

# Main exports from join_validator (Phase 3)
from .join_validator import (
    JoinCandidate,
    JoinResult,
    SQLQueryRunner,
    JoinValidator,
    JoinCandidateGenerator,
)

# Main exports from evaluation (Phase 4)
from .evaluation import (
    GroundTruthJoin,
    EvaluationResult,
    JoinPrediction,
    EvaluationDataset,
    Evaluator,
    ReportGenerator,
)

__all__ = [
    # Modules
    'schema_extractor',
    'feature_extraction',
    'similarity_model',
    'join_validator',
    'evaluation',
    'cli',
    
    # From join_validator
    'JoinCandidate',
    'JoinResult',
    'SQLQueryRunner',
    'JoinValidator',
    'JoinCandidateGenerator',
    
    # From evaluation
    'GroundTruthJoin',
    'EvaluationResult',
    'JoinPrediction',
    'EvaluationDataset',
    'Evaluator',
    'ReportGenerator',
]
