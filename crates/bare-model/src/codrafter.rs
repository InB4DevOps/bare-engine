//! Grace-CPU co-drafter core: multi-source suffix index, zero-backprop session
//! calibration (Mechanism B), `.dadp` (`BAREDAD1`) sidecar persistence, and the
//! wide-tree slot allocator for Phase 2 CUDA `Step` verification.
//!
//! Everything in this module is pure CPU, deterministic, and lock-free on the hot query
//! path. The GPU target, its verification kernels, and the lossless acceptance path are
//! untouched: co-drafter proposals only add nodes to the verification tree.

mod calib;
mod dadp;
mod suffix;
mod tree;

pub use calib::{CalibCandidate, CalibSnapshot, SessionCalibrator};
pub use dadp::{
    load_dadp_verified, sidecar_path_for_bssd, write_dadp_atomic, DadpAdamMoments, DadpFile,
    DadpGateStats, DadpHeader, DadpIdentity, DadpLoraPayload, DadpRejectReason,
};
pub use suffix::{
    MultiSourceSuffix, SessionSuffixIndex, SuffixCandidate, SuffixConfig, SuffixQueryScratch,
    SuffixSource, WorkspaceSuffixIndex,
};
pub use tree::{
    build_draft_tree, DraftTreeLayout, DraftTreeNode, TreeBuilderConfig, TreeCandidate,
    TreeProposalSource,
};
