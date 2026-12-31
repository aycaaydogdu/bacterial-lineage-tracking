"""Inference and evaluation utilities exported from notebooks 04 and 05.

Core feature extraction, assignment, division decoding, and evaluation
functions are preserved from the supplied notebooks. Importing this module
does not train models, read microscopy data, or load checkpoints.
Always supply an explicit scorer for learned decoding.
"""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.measure import regionprops_table

MAX_DISTANCE = 20.0

FEATURE_COLUMNS = ['dx_normalized', 'dy_normalized', 'distance_normalized', 'iou', 'source_overlap_fraction', 'target_overlap_fraction', 'log_area_ratio']

def score_candidate_pairs(*args, **kwargs):
    raise ValueError("Supply the scorer returned by load_selected_pipeline().")

class AssociationMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)

def cell_properties(mask):
    return pd.DataFrame(
        regionprops_table(
            mask,
            properties=("label", "area", "centroid"),
        )
    ).rename(columns={
        "label": "object_id",
        "centroid-0": "y",
        "centroid-1": "x",
    })

def candidate_features(source_mask, target_mask,
                       max_distance=MAX_DISTANCE):
    if source_mask.shape != target_mask.shape:
        raise ValueError("Source and target mask shapes differ.")

    source = cell_properties(source_mask)
    target = cell_properties(target_mask)

    columns = ["source_id", "target_id"] + FEATURE_COLUMNS

    if source.empty or target.empty:
        return pd.DataFrame(columns=columns)

    # Count intersections using compact label indices.
    source_labels, source_inverse = np.unique(
        source_mask, return_inverse=True
    )
    target_labels, target_inverse = np.unique(
        target_mask, return_inverse=True
    )

    intersections = np.bincount(
        source_inverse.ravel() * len(target_labels)
        + target_inverse.ravel(),
        minlength=len(source_labels) * len(target_labels),
    ).reshape(len(source_labels), len(target_labels))

    source_lookup = {
        int(label): index
        for index, label in enumerate(source_labels)
    }
    target_lookup = {
        int(label): index
        for index, label in enumerate(target_labels)
    }

    target_tree = cKDTree(target[["x", "y"]].to_numpy())
    neighborhoods = target_tree.query_ball_point(
        source[["x", "y"]].to_numpy(),
        r=max_distance,
    )

    records = []

    for i, neighbors in enumerate(neighborhoods):
        a = source.iloc[i]

        for j in sorted(neighbors):
            b = target.iloc[j]

            source_id = int(a["object_id"])
            target_id = int(b["object_id"])

            dx = float(b["x"] - a["x"])
            dy = float(b["y"] - a["y"])
            distance = float(np.hypot(dx, dy))

            intersection = int(intersections[
                source_lookup[source_id],
                target_lookup[target_id],
            ])
            source_area = float(a["area"])
            target_area = float(b["area"])
            union = source_area + target_area - intersection

            records.append({
                "source_id": source_id,
                "target_id": target_id,
                "dx_normalized": dx / max_distance,
                "dy_normalized": dy / max_distance,
                "distance_normalized": distance / max_distance,
                "iou": intersection / union,
                "source_overlap_fraction": intersection / source_area,
                "target_overlap_fraction": intersection / target_area,
                "log_area_ratio": np.log(target_area / source_area),
            })

    return pd.DataFrame(records, columns=columns)

def reference_link_events(source_mask, target_mask,
                          source_frame, lineage):
    source_ids = set(np.unique(source_mask)) - {0}
    target_ids = set(np.unique(target_mask)) - {0}

    events = {
        (int(cell_id), int(cell_id)): "continuation"
        for cell_id in source_ids & target_ids
    }

    end_frames = lineage.set_index("track_id")["end_frame"]

    for track in lineage.itertuples(index=False):
        parent = int(track.parent_id)
        daughter = int(track.track_id)

        if (
            parent != 0
            and parent in source_ids
            and daughter in target_ids
            and int(track.start_frame) == source_frame + 1
            and end_frames.get(parent) == source_frame
        ):
            events[(parent, daughter)] = "division"

    return events

def assign_one_to_one(
    source_mask,
    target_mask,
    cost_mode="geometric",
    max_distance=MAX_DISTANCE,
    scorer=None,
):
    if cost_mode not in {"geometric", "learned"}:
        raise ValueError(f"Unknown cost mode: {cost_mode}")

    source_ids = np.unique(source_mask)
    source_ids = source_ids[source_ids != 0]

    target_ids = np.unique(target_mask)
    target_ids = target_ids[target_ids != 0]

    columns = ["source_id", "target_id", "event"]
    n, m = len(source_ids), len(target_ids)

    candidates = candidate_features(
        source_mask, target_mask, max_distance=max_distance
    )

    if n == 0 or m == 0 or candidates.empty:
        return pd.DataFrame(columns=columns), candidates

    if cost_mode == "geometric":
        real_costs = (
            0.5 * candidates["distance_normalized"].to_numpy()
            + 0.5 * (1 - candidates["iou"].to_numpy())
        )
    else:
        scoring_function = (
            score_candidate_pairs if scorer is None else scorer
        )
        probabilities = scoring_function(candidates)
        real_costs = 1.0 - probabilities.astype(np.float64)

    assert np.isfinite(real_costs).all()

    # Real objects plus dummy unmatched-object assignments.
    impossible_cost = 1e6
    unmatched_cost = 0.5

    cost_matrix = np.full(
        (n + m, n + m),
        impossible_cost,
        dtype=np.float64,
    )

    source_indices = np.searchsorted(
        source_ids, candidates["source_id"].to_numpy(dtype=int)
    )
    target_indices = np.searchsorted(
        target_ids, candidates["target_id"].to_numpy(dtype=int)
    )

    cost_matrix[source_indices, target_indices] = real_costs

    # Each source may disappear and each target may appear.
    cost_matrix[np.arange(n), m + np.arange(n)] = unmatched_cost
    cost_matrix[n + np.arange(m), np.arange(m)] = unmatched_cost
    cost_matrix[n:, m:] = 0.0

    assigned_rows, assigned_cols = linear_sum_assignment(cost_matrix)

    records = []

    for i, j in zip(assigned_rows, assigned_cols):
        if i < n and j < m and cost_matrix[i, j] < impossible_cost:
            records.append({
                "source_id": int(source_ids[i]),
                "target_id": int(target_ids[j]),
                "event": "continuation",
            })

    links = pd.DataFrame(records, columns=columns)

    # Structural checks—not checks against reference identities.
    assert links["source_id"].is_unique
    assert links["target_id"].is_unique

    return links, candidates

def decode_with_divisions(
    source_mask,
    target_mask,
    cost_mode="geometric",
    protect_continuations=True,
    max_distance=MAX_DISTANCE,
    scorer=None,
    division_min_probability=None,
):
    baseline, candidates = assign_one_to_one(
        source_mask,
        target_mask,
        cost_mode=cost_mode,
        max_distance=max_distance,
        scorer=scorer,
    )

    protected = baseline.iloc[:0].copy()

    if protect_continuations and not baseline.empty:
        assigned_features = baseline.merge(
            candidates,
            on=["source_id", "target_id"],
            how="left",
            validate="one_to_one",
        )

        area_ratios = np.exp(assigned_features["log_area_ratio"])

        reliable = (
            (assigned_features["iou"] >= 0.7)
            & (area_ratios >= 0.8)
            & (area_ratios <= 1.2)
        )

        protected = assigned_features.loc[
            reliable,
            ["source_id", "target_id", "event"],
        ].copy()

    if not protected.empty:
        remaining_source = source_mask.copy()
        remaining_target = target_mask.copy()

        remaining_source[
            np.isin(source_mask, protected["source_id"])
        ] = 0

        remaining_target[
            np.isin(target_mask, protected["target_id"])
        ] = 0

        remaining_links, remaining_candidates = assign_one_to_one(
            remaining_source,
            remaining_target,
            cost_mode=cost_mode,
            max_distance=max_distance,
            scorer=scorer,
        )
    else:
        remaining_links = baseline.copy()
        remaining_candidates = candidates

    source_areas = cell_properties(source_mask).set_index(
        "object_id"
    )["area"]

    target_areas = cell_properties(target_mask).set_index(
        "object_id"
    )["area"]

    # Gate division candidates before they can replace existing links.
    # Baseline continuation assignments are not filtered here.
    if division_min_probability is not None:
        if not 0 <= division_min_probability <= 1:
            raise ValueError(
                "Division threshold must be between 0 and 1."
            )

        scoring_function = (
            score_candidate_pairs if scorer is None else scorer
        )

        remaining_candidates = remaining_candidates.copy()
        probabilities = np.asarray(
            scoring_function(remaining_candidates),
            dtype=float,
        )

        if probabilities.shape != (len(remaining_candidates),):
            raise ValueError("Expected one score per candidate.")

        if (
            not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
        ):
            raise ValueError("Candidate probabilities must be in [0, 1].")

        remaining_candidates["division_probability"] = probabilities

        remaining_candidates = remaining_candidates.loc[
            remaining_candidates["division_probability"]
            >= division_min_probability
        ].copy()

    # Generate geometrically valid two-daughter proposals.
    proposals = []

    for parent, group in remaining_candidates.groupby("source_id"):
        parent = int(parent)
        parent_area = float(source_areas.loc[parent])

        daughter_ids = sorted(group["target_id"].astype(int))

        for daughter_a, daughter_b in combinations(daughter_ids, 2):
            area_a = float(target_areas.loc[daughter_a])
            area_b = float(target_areas.loc[daughter_b])
            combined_ratio = (area_a + area_b) / parent_area

            if (
                area_a < 0.85 * parent_area
                and area_b < 0.85 * parent_area
                and 0.7 <= combined_ratio <= 1.3
            ):
                proposals.append((
                    abs(combined_ratio - 1.0),
                    parent,
                    daughter_a,
                    daughter_b,
                ))

    # Select nonconflicting divisions using area-based ranking.
    used_parents = set()
    used_daughters = set()
    division_records = []

    for _, parent, daughter_a, daughter_b in sorted(proposals):
        if (
            parent in used_parents
            or daughter_a in used_daughters
            or daughter_b in used_daughters
        ):
            continue

        used_parents.add(parent)
        used_daughters.update([daughter_a, daughter_b])

        for daughter in [daughter_a, daughter_b]:
            division_records.append({
                "source_id": parent,
                "target_id": daughter,
                "event": "division",
            })

    # Only accepted divisions replace conflicting assignments.
    retained = remaining_links.loc[
        ~remaining_links["source_id"].isin(used_parents)
        & ~remaining_links["target_id"].isin(used_daughters)
    ]

    division_links = pd.DataFrame(
        division_records,
        columns=["source_id", "target_id", "event"],
    )

    result = pd.concat(
        [protected, retained, division_links],
        ignore_index=True,
    )

    # Every target has at most one parent.
    assert result["target_id"].is_unique

    # Each source has one continuation or two division edges.
    for _, group in result.groupby("source_id"):
        assert group["event"].nunique() == 1

        expected_count = (
            2 if group["event"].iloc[0] == "division" else 1
        )
        assert len(group) == expected_count

    return result

def division_events_from_links(links):
    division_rows = links.loc[links["event"] == "division"]

    return {
        (
            int(parent),
            tuple(sorted(group["target_id"].astype(int))),
        )
        for parent, group in division_rows.groupby("source_id")
        if group["target_id"].nunique() == 2
    }

def set_metrics(predicted, reference, prefix):
    tp = len(predicted & reference)
    fp = len(predicted - reference)
    fn = len(reference - predicted)

    return {
        f"{prefix}_TP": tp,
        f"{prefix}_FP": fp,
        f"{prefix}_FN": fn,
        f"{prefix}_Precision": (
            tp / (tp + fp) if tp + fp else np.nan
        ),
        f"{prefix}_Recall": (
            tp / (tp + fn) if tp + fn else np.nan
        ),
        f"{prefix}_F1": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else np.nan
        ),
    }

def evaluate_decoding(links, reference_events):
    predicted_edges = set(
        links[["source_id", "target_id"]].itertuples(
            index=False, name=None
        )
    )
    reference_edges = set(reference_events)

    reference_table = pd.DataFrame(
        [
            {
                "source_id": source,
                "target_id": target,
                "event": event,
            }
            for (source, target), event in reference_events.items()
        ],
        columns=["source_id", "target_id", "event"],
    )

    predicted_divisions = division_events_from_links(links)
    reference_divisions = division_events_from_links(reference_table)

    return {
        **set_metrics(predicted_edges, reference_edges, "Link"),
        **set_metrics(
            predicted_divisions, reference_divisions, "Division"
        ),
        "Reference_links": len(reference_edges),
        "Reference_divisions": len(reference_divisions),
        "Predicted_divisions": len(predicted_divisions),
        "Division_count_error": (
            len(predicted_divisions) - len(reference_divisions)
        ),
    }

def evaluate_instances(reference, predicted, iou_threshold=0.5):
    reference = np.asarray(reference)
    predicted = np.asarray(predicted)

    if reference.shape != predicted.shape:
        raise ValueError("Reference and prediction shapes differ.")

    # Compact labels allow efficient overlap calculation even when
    # instance IDs are not consecutive.
    ref_labels, ref_inverse = np.unique(
        reference, return_inverse=True
    )
    pred_labels, pred_inverse = np.unique(
        predicted, return_inverse=True
    )

    intersections = np.bincount(
        ref_inverse.ravel() * len(pred_labels)
        + pred_inverse.ravel(),
        minlength=len(ref_labels) * len(pred_labels),
    ).reshape(len(ref_labels), len(pred_labels))

    ref_areas = intersections.sum(axis=1)
    pred_areas = intersections.sum(axis=0)

    # Label zero is background and must not count as an instance.
    ref_indices = np.flatnonzero(ref_labels != 0)
    pred_indices = np.flatnonzero(pred_labels != 0)

    overlap = intersections[np.ix_(ref_indices, pred_indices)]
    union = (
        ref_areas[ref_indices, None]
        + pred_areas[None, pred_indices]
        - overlap
    )

    iou = np.divide(
        overlap,
        union,
        out=np.zeros_like(overlap, dtype=float),
        where=union > 0,
    )

    matched_records = []

    if iou.size:
        bonus = min(iou.shape) + 1
        scores = (iou >= iou_threshold) * bonus + iou
        rows, cols = linear_sum_assignment(-scores)

        for i, j in zip(rows, cols):
            if iou[i, j] >= iou_threshold:
                matched_records.append({
                    "gt_id": int(ref_labels[ref_indices[i]]),
                    "pred_id": int(pred_labels[pred_indices[j]]),
                    "iou": float(iou[i, j]),
                })

    matches = pd.DataFrame(
        matched_records, columns=["gt_id", "pred_id", "iou"]
    )

    tp = len(matches)
    fp = len(pred_indices) - tp
    fn = len(ref_indices) - tp

    metrics = {
        "GT_instances": len(ref_indices),
        "Predicted_instances": len(pred_indices),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": tp / (tp + fp) if tp + fp else np.nan,
        "Recall": tp / (tp + fn) if tp + fn else np.nan,
        "F1": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else np.nan
        ),
    }

    return metrics, matches

def validate_label_mask(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Expected a nonempty 2D label mask.")
    if not np.issubdtype(mask.dtype, np.integer) or np.any(mask < 0):
        raise ValueError("Masks must contain nonnegative integer labels.")
    return mask


def filter_small_objects(mask, min_area=150):
    mask = validate_label_mask(mask)
    if min_area < 0:
        raise ValueError("min_area must be nonnegative.")
    labels, sizes = np.unique(mask, return_counts=True)
    removed = labels[(labels != 0) & (sizes < min_area)]
    result = mask.copy()
    result[np.isin(mask, removed)] = 0
    return result


class AssociationScorer:
    """Callable scorer containing its own model and normalization."""
    def __init__(self, model, checkpoint, device="cpu"):
        if checkpoint["feature_columns"] != FEATURE_COLUMNS:
            raise ValueError("Checkpoint feature order differs from the module.")
        self.model = model
        self.device = torch.device(device)
        self.max_distance = float(checkpoint["max_distance"])
        self.mean = checkpoint["feature_mean"].cpu().numpy()
        self.std = checkpoint["feature_std"].cpu().numpy()
        if self.mean.shape != (len(FEATURE_COLUMNS),) or self.std.shape != self.mean.shape:
            raise ValueError("Invalid normalization dimensions.")
        if not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std <= 0):
            raise ValueError("Invalid checkpoint normalization.")

    @torch.no_grad()
    def __call__(self, pair_table, batch_size=4096):
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        self.model.eval()
        if pair_table.empty:
            return np.empty(0, dtype=np.float32)
        raw = pair_table[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        normalized = ((raw - self.mean) / self.std).astype(np.float32)
        if not np.isfinite(normalized).all():
            raise ValueError("Nonfinite association features.")
        outputs = []
        for start in range(0, len(normalized), batch_size):
            batch = torch.from_numpy(normalized[start:start + batch_size]).to(self.device)
            outputs.append(torch.sigmoid(self.model(batch)).cpu().numpy())
        probabilities = np.concatenate(outputs)
        if not np.isfinite(probabilities).all():
            raise ValueError("Nonfinite model probabilities.")
        return probabilities


def load_selected_pipeline(project_root, device="cpu"):
    """Restore the frozen selected model; never run training."""
    root = Path(project_root).resolve()
    config_path = root / "results/learned_association/selected_pipeline.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Selection file missing: {config_path}. Run notebook 05's final configuration cell.")
    config = json.loads(config_path.read_text())
    # Existing decoder constants are fixed in the exported implementation.
    supported = {
        "candidate_radius": 30.0,
        "assignment_cost": "1 - MLP probability",
        "unmatched_cost_per_object": 0.5,
        "continuation_protection": True,
        "protection_min_iou": 0.7,
        "protection_area_ratio": [0.8, 1.2],
        "division_max_individual_area_ratio": 0.85,
        "division_combined_area_ratio": [0.7, 1.3],
        "division_min_probability": 0.5,
        "division_score_gating": "before proposal generation",
        "division_ranking": "combined-area conservation",
        "segmentation_model": "bact_phase_omni",
        "segmentation_min_area": 150,
        "evaluation_iou_threshold": 0.5,
    }
    for key, expected in supported.items():
        if config.get(key) != expected:
            raise ValueError(f"Selection setting {key!r} differs from this exported pipeline.")
    checkpoint_path = (root / config["checkpoint"]).resolve()
    if not checkpoint_path.is_relative_to(root):
        raise ValueError("Checkpoint path must be within the project.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {checkpoint_path}")
    actual_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if actual_hash != config["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash differs from the frozen selection.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if float(checkpoint["max_distance"]) != float(config["candidate_radius"]):
        raise ValueError("Checkpoint and selected radii differ.")
    if checkpoint["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("Checkpoint feature order differs.")
    model = AssociationMLP(len(FEATURE_COLUMNS)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    scorer = AssociationScorer(model, checkpoint, device=device)
    return model, scorer, config, checkpoint


def run_selected_tracker(source_mask, target_mask, config, scorer):
    source_mask = validate_label_mask(source_mask)
    target_mask = validate_label_mask(target_mask)
    if source_mask.shape != target_mask.shape:
        raise ValueError("Source and target shapes differ.")
    if scorer.max_distance != float(config["candidate_radius"]):
        raise ValueError("Scorer and candidate radii differ.")
    return decode_with_divisions(
        source_mask, target_mask,
        cost_mode="learned",
        protect_continuations=config["continuation_protection"],
        max_distance=config["candidate_radius"],
        scorer=scorer,
        division_min_probability=config["division_min_probability"],
    )


def map_predictions_to_reference(prediction, reference, threshold=0.5):
    """For evaluation only; do not map identities before tracking."""
    _, matches = evaluate_instances(reference, prediction, iou_threshold=threshold)
    return dict(zip(matches["pred_id"].astype(int), matches["gt_id"].astype(int)))


def map_links_for_evaluation(links, source_mapping, target_mapping):
    """Preserve unmatched predicted endpoints as negative sentinel IDs.

    Positive GT IDs cannot match a negative sentinel, so unmatched
    prediction links count as FP instead of disappearing from evaluation.
    """
    mapped = links.copy()
    for column, mapping in [("source_id", source_mapping), ("target_id", target_mapping)]:
        mapped[column] = [
            int(mapping.get(int(value), -int(value) - 1))
            for value in mapped[column]
        ]
    return mapped
