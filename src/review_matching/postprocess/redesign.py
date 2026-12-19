"""Fixed-score, single-snapshot boundary decisions for Recall@10."""

from dataclasses import dataclass

import numpy as np

from ..analysis.qq_postprocess import protect_bare
from ..analysis.root_category_top10_dev import ballot, rebuild
from .column_norm import column_penalty


@dataclass
class Snapshot:
    # Column positions in the original [queries, candidates] matrices.
    order: np.ndarray
    score_order: np.ndarray


@dataclass
class Scores:
    global_score: np.ndarray
    qq_bonus: np.ndarray
    core: Snapshot
    recomputed: Snapshot
    single_column: Snapshot
    local_score: np.ndarray | None = None
    column_strength: float | None = None


def snapshot(score_order, top):
    """Keep the submitted ten slots and refill the tail by its frozen score order."""
    excluded = (score_order[:, :, None] == top[:, None, :]).any(2)
    keep = ~excluded & (np.cumsum(~excluded, axis=1) <= score_order.shape[1]-10)
    depth = score_order.shape[1]-10
    if not (keep.sum(1) == depth).all():
        raise ValueError("The score ordering cannot fill the requested boundary depth")
    return Snapshot(np.column_stack((top, score_order[keep].reshape(len(top), depth))), score_order)


def prepare_scores(items, local, qq_delta, linked, size, strength, bonus_weight, depth):
    """Construct the two archived QQ parents and the one-pass competition alternative."""
    if not (items.shape == local.shape == qq_delta.shape == linked.shape):
        raise ValueError("Local scores, residuals and reference masks must align with candidates")
    if not 10 < depth <= items.shape[1] or bonus_weight < 1:
        raise ValueError("Invalid boundary depth or QQ strength")
    if not np.isfinite(local).all() or not np.isfinite(qq_delta).all():
        raise ValueError("Nonfinite local scores")
    if np.any(qq_delta[~linked] != 0):
        raise ValueError("QQ residual assigned to a candidate without a reference")
    logits, penalty, _ = column_penalty(items, local, size, 1.)
    base = logits-strength*penalty
    bonus = (bonus_weight-1.)*np.maximum(qq_delta, 0.)
    extra = local+bonus
    logits, penalty, _ = column_penalty(items, extra, size, 1.)
    recomputed = logits-strength*penalty
    direct = base+bonus
    positions = np.broadcast_to(np.arange(items.shape[1], dtype=np.int32), items.shape)

    # Stable ordering follows original candidate columns, including for exact ties.
    def ordered(values):
        return np.argsort(-values, axis=1, kind="stable")[:, :depth].copy()

    core_order = ordered(base)
    core = Snapshot(core_order, core_order)
    revised = snapshot(ordered(recomputed), protect_bare(positions, base, recomputed, linked))
    single = snapshot(ordered(direct), protect_bare(positions, base, direct, linked))
    return Scores(base, bonus, core, revised, single, local, strength)


def same_leaf_terms(state, scores, linked, observed, correction, new_logits):
    """Pairwise evidence for the scored bare rank-10 incumbent and tail challengers."""
    order = state.order
    base, ref, cached, delta, adapted = (np.take_along_axis(x, order, 1) for x in
                                        (scores, linked, observed, correction, new_logits))
    comparable = ~ref[:, 9:10] & ~ref[:, 10:] & cached[:, 9:10] & cached[:, 10:]
    gap = base[:, 10:]-base[:, 9:10]
    if (gap[comparable] > 1e-10).any():
        raise ValueError("The bare incumbent is below an eligible bare challenger in the base score")
    return gap, delta[:, 10:], delta[:, 9:10], comparable, adapted[:, 10:] > adapted[:, 9:10]


def same_leaf_proposal(state, scores, linked, observed, correction, new_logits, strength, *, pairwise=False,
                       require_positive_challenger=True, require_adapted_confirmation=True):
    """A scored bare challenger can compete with the scored bare incumbent at rank 10."""
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("Same-leaf strength must be finite and nonnegative")
    order = state.order
    gap, challenger, incumbent, comparable, confirmed = same_leaf_terms(
        state, scores, linked, observed, correction, new_logits)
    allowed = comparable.copy()
    if require_positive_challenger:
        allowed &= challenger > 0
    if require_adapted_confirmation:
        allowed &= confirmed
    change = challenger-incumbent if pairwise else challenger
    margins = np.where(allowed, gap+strength*change, -np.inf)
    # Match the archived rank-10 tie policy.
    chosen = np.lexsort((order[:, 10:], -margins), axis=1)[:, 0]
    q = np.arange(len(order))
    margin = margins[q, chosen]
    active = margin > 0
    top = order[:, :10].copy()
    top[active, 9] = order[q[active], chosen[active]+10]
    return top, margin


def root_proposal(state, roots, root_count, vote_share, first_slot):
    evidence = np.take_along_axis(roots, state.order, 1)
    mode, share, unique = ballot(evidence[:, :10], root_count)
    result, _, _ = rebuild(state.order, evidence, mode, unique & (share >= vote_share),
                           state.order.shape[1], first_slot=first_slot)
    return result


def qq_proposal(state, scores, bonus, linked):
    """Compare adjusted scores of both endpoints within the reference-only slots."""
    order = state.order
    values = np.take_along_axis(scores+bonus, order, 1)
    ref = np.take_along_axis(linked, order, 1)
    top_values = np.where(ref[:, :10], values[:, :10], np.inf)
    # For a tied incumbent evict the lowest-ranked one.
    old = 9-np.argmin(top_values[:, ::-1], axis=1)
    tail_values = np.where(ref[:, 10:], values[:, 10:], -np.inf)
    new = np.argmax(tail_values, axis=1)
    q = np.arange(len(order))
    margin = tail_values[q, new]-top_values[q, old]
    active = margin > 0
    top = order[:, :10].copy()
    top[q[active], old[active]] = order[q[active], new[active]+10]
    return top, margin


def coverage(state, linked, observed):
    ref = np.take_along_axis(linked, state.order, 1)
    cached = np.take_along_axis(observed, state.order, 1)
    missing = ~ref & ~cached
    target_bare = ~ref[:, 9]
    evaluable = target_bare & cached[:, 9] & (~ref[:, 10:] & cached[:, 10:]).any(1)
    complete = ~target_bare | (~missing[:, 9] & ~missing[:, 10:].any(1))
    return complete, {
        "bare_pairs": int((~ref).sum()), "missing_bare_pairs": int(missing.sum()),
        "queries_with_missing_bare_pairs": int(missing.any(1).sum()),
        "bare_rank10": int(target_bare.sum()), "missing_bare_rank10": int(missing[:, 9].sum()),
        "queries_with_missing_bare_tail": int((target_bare & missing[:, 10:].any(1)).sum()),
        "queries_with_evaluable_bare_swap": int(evaluable.sum()),
        "queries_with_complete_bare_swap_scope": int(complete.sum()),
    }


def decide(state, leaf, root, qq=None, *, root_first=False):
    """Choose once using the frozen parent. Root is the fallback for score-based proposals."""
    original = state.order[:, :10]
    leaf_top, leaf_margin = leaf
    leaf_active = leaf_margin > 0
    root_active = (root != original).any(1)
    if qq is None:
        qq_top = original
        qq_margin = np.full(len(original), -np.inf)
    else:
        qq_top, qq_margin = qq
    qq_active = qq_margin > 0
    # Both score margins use the frozen fusion scale. Prefer same-leaf on an exact tie.
    choose_qq = qq_active & (qq_margin > leaf_margin)
    choose_leaf = leaf_active & ~choose_qq
    choose_root = root_active & ~(choose_leaf | choose_qq)
    if root_first:
        choose_root = root_active
        choose_leaf &= ~choose_root
        choose_qq &= ~choose_root
    result = original.copy()
    for use, proposal in ((choose_leaf, leaf_top), (choose_qq, qq_top), (choose_root, root)):
        result[use] = proposal[use]
    if ((result != original).sum(1) > 1).any():
        raise ValueError("Multiple changes to a frozen Top-10")
    return result, {"same_leaf_proposals": int(leaf_active.sum()), "qq_proposals": int(qq_active.sum()),
                    "root_proposals": int(root_active.sum()), "same_leaf_chosen": int(choose_leaf.sum()),
                    "qq_chosen": int(choose_qq.sum()), "root_chosen": int(choose_root.sum()),
                    "multiple_proposals": int((leaf_active.astype(int)+qq_active+root_active > 1).sum())}


def ablate(scores, linked, roots, observed, correction, new_logits, root_count, config):
    """Each arm changes one structural operation, with fixed QQ and same-leaf strengths."""
    results, details, complete = {}, {}, {}

    def leaf(state, pairwise=False):
        return same_leaf_proposal(state, scores.global_score, linked, observed, correction,
                                  new_logits, config["same_leaf_strength"], pairwise=pairwise)

    def root(state):
        return root_proposal(state, roots, root_count, config["root_vote_share"], config["root_first_slot"])

    original = scores.recomputed
    old_leaf = leaf(original)
    sequential = snapshot(original.score_order, old_leaf[0])
    results["00_incumbent"] = root(sequential)
    results["01_shared_leaf_priority"], details["01_shared_leaf_priority"] = decide(
        original, old_leaf, root(original))
    results["01b_shared_root_priority"], details["01b_shared_root_priority"] = decide(
        original, old_leaf, root(original), root_first=True)
    state = scores.single_column
    results["02_single_column"], details["02_single_column"] = decide(state, leaf(state), root(state))
    state = scores.core
    qq = qq_proposal(state, scores.global_score, scores.qq_bonus, linked)
    results["03_unified_boundary"], details["03_unified_boundary"] = decide(state, leaf(state), root(state), qq)
    results["04_pairwise_residual"], details["04_pairwise_residual"] = decide(
        state, leaf(state, pairwise=True), root(state), qq)
    for name, state in (("00_incumbent", original), ("01_shared_leaf_priority", original),
                        ("01b_shared_root_priority", original), ("02_single_column", scores.single_column),
                        ("03_unified_boundary", scores.core), ("04_pairwise_residual", scores.core)):
        complete[name], diagnostic = coverage(state, linked, observed)
        details.setdefault(name, {})["coverage"] = diagnostic
    return results, details, complete, old_leaf[0]
