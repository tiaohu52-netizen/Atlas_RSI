//! 通用耦合求解器：`atlas.coupling_problem/1 → atlas.coupling_solution/1`。
//!
//! 求解的是「大塔 tap 到小塔层」的线性算子，
//! 位置剖面是解出来的，不是搜索出来的。

pub mod linalg;
pub mod route;
pub mod solve;
pub mod types;

#[cfg(test)]
mod tests;

pub use route::{
    route as solve_route, CouplingRoute, Exchange, RejectedSite, RouteCertificate,
    validate_route_params, CouplingRouteRequest, RouteCertificateKind, RouteContext,
    RouteFamily, RouteLayer, RoutePlan, RouteSegment, SCHEMA_COUPLING_ROUTE,
    SCHEMA_COUPLING_ROUTE_REQUEST,
};
pub use solve::{solve, solve_all, SolveContext};
pub use types::{
    BlockSpec, Certificate, CertificateKind, ConstraintSpec, ConstraintStats, CouplingAssumptions,
    CouplingCorpus, CouplingModel, CouplingProblem, CouplingSolution, DirectionSpec, LayerProfile,
    NullSpec, ObjectiveStats, PathReport, RankSpec, RegionProfile, RidgeSpec, SiteBlock, SiteKey,
    SiteProblem, SiteSolution, SiteStatus, TapProfile, SCHEMA_COUPLING_MAPS,
    SCHEMA_COUPLING_PROBLEM, SCHEMA_COUPLING_SOLUTION,
};
pub use types::{CouplingMaps, SiteMap};
