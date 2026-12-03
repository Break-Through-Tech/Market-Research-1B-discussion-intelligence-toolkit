"""Pipeline stages.

Every stage follows one contract: Conversation in, Conversation out. See
`base.Stage`.

Built:
    EmbeddingStage   - wraps artifacts/embeddings.py          (Ravi,   PR #17)
    ClusteringStage  - wraps artifacts/clustering.py          (Tiffany, PR #26)
    DiscourseStage   - wraps artifacts/discourse_transformer  (Jay,    PR #21)
    QualityStage     - wraps artifacts/conversation_quality   (Norah,  PR #18)

Slots, not yet built:
    RetrievalStage   - Task #6 (Thomas)
    SynthesisStage   - Task #7 (Daniel)
"""

from .base import Stage, StageError, StageNotImplementedError
from .clustering import ClusteringStage
from .discourse import DiscourseStage
from .embedding import EmbeddingStage
from .quality import QualityStage
from .retrieval import RetrievalStage
from .synthesis import SynthesisStage

__all__ = [
    "Stage",
    "StageError",
    "StageNotImplementedError",
    "ClusteringStage",
    "DiscourseStage",
    "EmbeddingStage",
    "QualityStage",
    "RetrievalStage",
    "SynthesisStage",
]
