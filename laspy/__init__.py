__version__ = "2.7.0"

import logging

from . import errors, file, vlrs
from .copc import Bounds, CopcReader
from .copc_batch import (
    AreaReview,
    BatchCopcReviewer,
    BatchReviewResult,
    CopcBatchError,
    CopcFileRejected,
    MissingSource,
    ReviewArea,
    batch_review,
)
from .review_workspace import (
    CommitInfo,
    CompactionInfo,
    Conflict,
    ConflictError,
    Correction,
    InvalidSource,
    PointValues,
    ReadTransaction,
    ReviewWorkspace,
    ReviewWorkspaceError,
    Snapshot,
    SnapshotExists,
    SnapshotInfo,
    SourceChanged,
    WorkspaceClosed,
    WorkspaceCorrupted,
    WorkspaceExists,
    WorkspaceNotFound,
    create_review_workspace,
    open_review_workspace,
)
from .errors import LaspyException
from .header import LasHeader
from .lasdata import LasData
from .lasreader import LasReader
from .laswriter import LasWriter
from .lib import DecompressionSelection, LazBackend, convert
from .lib import create_las as create
from .lib import mmap_las as mmap
from .lib import open_las as open
from .lib import read_las as read
from .point import DimensionInfo, DimensionKind, ExtraBytesParams, PointFormat
from .point.dims import supported_point_formats, supported_versions
from .point.format import lost_dimensions
from .point.record import PackedPointRecord, ScaleAwarePointRecord
from .vlrs import VLR
from .waveform.mode import WaveformMode

logging.getLogger(__name__).addHandler(logging.NullHandler())
