"""Pipeline stages.

Every stage follows one contract: Conversation in, Conversation out. See
`base.Stage`.

Built:
    EmbeddingStage   - wraps artifacts/embeddings.py          (Ravi,   PR #17)
    ClusteringStage  - wraps artifacts/clustering.py          (Tiffany, PR #26)
    DiscourseStage   - wraps artifacts/discourse_transformer  (Jay,    PR #21)
    QualityStage     - wraps artifacts/quality_scorer         (PR #31, #35)
    HealthStage      - wraps artifacts/derailment_risk        (PR #41)

Components frozen in issue #36: reports/pipeline-components.md.

    SynthesisStage   - wraps artifacts/synthesis.py           (issue #39; needs API access)
    RetrievalStage   - wraps artifacts/retrieval.py           (issue #38; runs after synthesis)
"""

from .base import Stage, StageError, StageNotImplementedError, StageUnavailableError
from .clustering import ClusteringStage
from .discourse import DiscourseStage
from .embedding import EmbeddingStage
from .health import HealthStage
from .quality import QualityStage
from .retrieval import RetrievalStage
from .synthesis import SynthesisStage

__all__ = [
    "Stage",
    "StageError",
    "StageNotImplementedError",
    "StageUnavailableError",
    "ClusteringStage",
    "DiscourseStage",
    "EmbeddingStage",
    "HealthStage",
    "QualityStage",
    "RetrievalStage",
    "SynthesisStage",
]
