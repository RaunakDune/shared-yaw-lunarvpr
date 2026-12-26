"""Run each numerical evaluation in its experiment directory."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
for folder, scripts in {
    "HorizonStudy": ["verify.py"],
    "ApolloStudy": ["evaluate.py", "diagnostics.py"],
    "TerrainPose": ["inference.py", "audit.py", "check.py"],
    "apollo17": ["evaluate.py"],
    "apollo16": ["score.py", "relief.py", "fusion.py"],
    "transfer": ["score.py", "projection.py"],
    "perspective": ["attitude.py", "evaluate.py", "diagnostic.py"],
    "uncertainty": ["analysis.py", "check.py", "diagnostics.py", "selective.py"],
    "correlated": ["metrics.py", "check.py", "paired.py"],
    "terrain_covariance": ["metrics.py", "check.py", "geometry.py", "robustness.py"],
    "probabilistic_dem": ["report.py", "diagnostics.py", "check.py", "diagram.py"],
    "dense": ["evaluate.py", "checks.py"],
    "joint": ["analysis_joint.py", "audit_joint.py"],
    "multiscale": ["ms_eval.py", "ms_check.py", "summary.py"],
    "panorama": ["sequence.py", "checks.py"],
    "spectral": ["study.py", "checks.py", "profiles.py", "diagnostic.py"],
    "adjustment": ["bias.py", "pivot.py", "verify_adjustment.py", "experiment.py", "residuals.py"],
    "pivot_ba": ["check.py", "infer.py", "summary.py"],
    "surface_ba": ["checks.py", "study_surface.py", "diagnostics.py"],
    "multibase": ["checks.py", "experiment.py", "audit.py"],
    "metric": ["checks.py", "study.py", "audit.py"],
    "geograph": ["checks.py", "evaluate_graph.py", "audit.py", "validation.py"],
    "continuous": ["checks.py", "study_fit.py", "audit_fit.py", "labels_check.py"],
    "association": ["checks.py", "experiment.py", "audit.py", "synthetic_audit.py"],
    "discovery": ["checks.py", "research.py", "audit_discovery.py"],
    "appearance": ["checks.py", "trial.py", "audit_images.py", "film_check.py"],
    "semantic": ["checks.py", "study_sun.py", "audit_sun.py", "stability.py", "boundary_control.py"],
    "marginal": ["checks.py", "recheck.py", "audit_chain.py", "support.py", "replay_bundle.py"],
    "geoval": ["validation_geo.py", "audit_geo.py", "edge_audit.py"],
    "distant": ["replay.py", "audit_far.py", "diagnose.py"],
    "inverse": ["score.py", "audit.py"],
    "discriminate": ["experiment.py", "audit.py", "geography.py", "spacing_audit.py"],
    "neighborhoods": ["fit.py", "audit.py", "diagnose.py"],
    "crossview": ["score_cv.py", "audit.py", "agreement.py"],
    "threeway": ["select_cv.py", "audit.py", "rivals.py"],
    "counterfactual": ["counter.py", "audit.py", "diagnostic.py"],
    "observability": ["evaluate.py", "audit.py", "residuals.py"],
    "active": ["evaluate.py", "audit.py"],
    "robust_active": ["study.py", "audit.py", "budget.py"],
    "horizon_design": ["study.py", "audit.py"],
    "decoder_design": ["design.py", "audit.py", "diagnose.py"],
    "contrast": ["replay.py", "audit.py"],
    "dense_learning": ["study.py", "audit.py"],
    "metric_reprojection": ["study.py", "audit.py"],
    "range_learning": ["study.py", "audit.py"],
    "dual": ["study.py", "audit.py"],
    "coverage": ["study.py", "audit.py"],
    "structure": ["replay.py"],
    "ground_gp": ["replay.py"],
    "joint_gp": ["replay.py"],
    "relief_limits": ["replay.py"],
    "robust_evidence": ["replay.py"],
    "morph_ot": ["study.py", "audit.py", "diagnostic.py"],
    "cast_shadow": ["study.py", "audit.py", "diagnostic.py"],
    "orientation": ["horizons.py", "study.py", "audit.py", "diagnose.py", "control.py", "paired_light.py"],
    "visibility": ["evaluate.py", "audit.py", "support.py", "lighting.py", "plot.py"],
    "confirm": ["evaluate.py", "audit.py", "angles.py", "diagnostic.py", "forecast_check.py"],
    "verify": ["evaluate.py", "audit.py", "diagnostic.py"],
    "persistent": ["study.py", "audit.py", "diagnostic.py"],
    "trajectory": ["evaluate.py", "audit.py", "transfer.py"],
}.items():
    for script in scripts:
        print(f"Running {folder}/{script}", flush=True)
        subprocess.run([sys.executable, "-B", script], cwd=root / folder, check=True)



