"""Select disjoint bare-product exchanges from one frozen candidate boundary."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .column_norm import column_penalty
from .redesign import snapshot


@dataclass
class BoundaryPairs:
    order: np.ndarray
    reference: np.ndarray
    cached: np.ndarray
    base_score: np.ndarray
    previous_changed: np.ndarray
    allowed: np.ndarray
    ce_gate: np.ndarray
    margin: np.ndarray
    utility: np.ndarray | None = None


def earlier_boundary_pairs(items, current, linked, scores, observed, correction, new_logits,
                           q_year, p_year, leaf_strength, era_weight):
    """Build [Q, 10, depth-10] pair margins on the accepted single-swap parent."""
    order = snapshot(scores.core.score_order, current).order
    reference, cached, delta, adapted, value = (np.take_along_axis(x, order, axis=1) for x in
        (linked, observed, correction, new_logits, scores.global_score))
    years = np.abs(q_year[:, None]-p_year[np.take_along_axis(items, order, axis=1)])
    gap = value[:, None, 10:]-value[:, :10, None]
    ce_gate = (cached[:, :10, None] & cached[:, None, 10:] & (delta[:, None, 10:] > 0)
               & (adapted[:, None, 10:] > adapted[:, :10, None]))
    bare = ~reference[:, :10, None] & ~reference[:, None, 10:]
    previous_changed = current != scores.core.order[:, :10]
    allowed = bare & ~previous_changed[:, :, None]
    margin = (gap + np.where(ce_gate, leaf_strength*(delta[:, None, 10:]-delta[:, :10, None]), 0.)
              + era_weight*(years[:, :10, None]-years[:, None, 10:]))
    if not np.isfinite(margin).all():
        raise ValueError("Nonfinite pair comparison")
    utility = value+leaf_strength*delta-era_weight*years
    return BoundaryPairs(order, reference, cached, value, previous_changed, allowed, ce_gate, margin, utility)


def select_exchanges(current, pairs, max_swaps=1, min_margin=0., *, objective="margin"):
    """Maximize summed positive CE-confirmed exchange margins with a cardinality cap.

    Rows of each matching are incumbent slots; real columns are distinct tail
    candidates. Dummy columns retain incumbents. A per-exchange cost controls
    how much evidence is required; the cap limits simultaneous exchanges.
    """
    if not 1 <= max_swaps <= 9 or not np.isfinite(min_margin) or min_margin < 0 or objective not in ("margin", "mass"):
        raise ValueError("Invalid exchange cap or margin threshold")
    allowed = pairs.allowed & pairs.ce_gate & (np.arange(10)[None,:,None] < 9)
    legal = allowed & (pairs.margin > min_margin)
    # The mass objective uses a common per-query normalization, which cancels in
    # comparing feasible sets. Utility is a score-based posterior surrogate.
    if objective == "mass":
        if pairs.utility is None:
            raise ValueError("Missing scalar candidate utility for mass selection")
        bare = ~pairs.reference & pairs.cached
        maximum = np.where(bare,pairs.utility,-np.inf).max(1,keepdims=True)
        maximum = np.where(np.isfinite(maximum),maximum,0.)
        mass = np.exp(np.where(bare, pairs.utility-maximum, -np.inf))
        utility = mass[:,None,10:]-mass[:,:10,None]
    else:
        utility = pairs.margin-min_margin
    values = np.where(legal & (utility > 0), utility, -np.inf)
    result = current.copy()
    n, slots, tail = values.shape
    if max_swaps == 1:
        # Keep the exact tie policy of the accepted one-exchange rule.
        flat = values.reshape(n, -1)
        best = flat.argmax(1)
        q = np.arange(n)
        anchor, candidate = np.divmod(best, tail)
        active = flat[q,best] > 0
        result[q[active],anchor[active]] = pairs.order[q[active],candidate[active]+10]
    else:
        for q in np.flatnonzero(np.isfinite(values).any((1,2))):
            matrix = values[q]
            # Force at least slots-cap incumbents to remain by assigning high-value
            # dummy columns. Optional zero-value dummies allow fewer exchanges.
            max_edge = np.max(matrix[np.isfinite(matrix)])
            dummies = np.zeros((slots, slots), dtype=np.float64)
            dummies[:, :slots-max_swaps] = (slots+1)*max_edge+1.
            anchor, candidate = linear_sum_assignment(np.concatenate((matrix,dummies),axis=1), maximize=True)
            use = candidate < tail
            result[q,anchor[use]] = pairs.order[q,candidate[use]+10]
    changed = result != current
    if (changed.sum(1) > max_swaps).any() or changed[:,9].any() or (changed & pairs.reference[:,:10]).any():
        raise ValueError("Exchange violated the protected slots or cardinality")
    if (np.diff(np.sort(result,axis=1),axis=1) == 0).any():
        raise ValueError("Exchange reused a challenger")
    return result


def select_joint_zones(parent, pairs, rank10_open):
    """Optimize at most one rank-10 and one earlier exchange jointly.

    The rank-10 era rule and earlier CE confirmation share the same frozen
    tail. The best earlier alternative is recomputed when its challenger
    conflicts with a rank-10 choice. No challenger may occupy both slots.
    """
    q = np.arange(len(parent))
    n, _, tail = pairs.margin.shape
    early = np.where(pairs.allowed[:,:9] & pairs.ce_gate[:,:9] & (pairs.margin[:,:9] > 0),
                     pairs.margin[:,:9], -np.inf)
    anchors = early.argmax(1)
    values = early.max(1)
    candidate_order = np.lexsort((np.broadcast_to(np.arange(tail),values.shape),anchors,-values),axis=1)
    best = candidate_order[:,0]
    second = candidate_order[:,1]
    best_value = np.maximum(values[q,best],0.)
    second_value = np.maximum(values[q,second],0.)

    rank10 = np.where(rank10_open[:,None] & pairs.allowed[:,9] & (pairs.margin[:,9] > 0),
                      pairs.margin[:,9], -np.inf)
    earlier_after_rank10 = np.where(np.arange(tail)[None,:] == best[:,None], second_value[:,None], best_value[:,None])
    joint = np.column_stack((rank10+earlier_after_rank10,best_value))
    selected = joint.argmax(1)
    use_rank10 = selected < tail
    result = parent.copy()
    result[q[use_rank10],9] = pairs.order[q[use_rank10],selected[use_rank10]+10]
    earlier = np.where(use_rank10 & (selected == best),second,best)
    active = values[q,earlier] > 0
    result[q[active],anchors[q[active],earlier[active]]] = pairs.order[q[active],earlier[active]+10]
    changed = result != parent
    if ((changed[:,:9].sum(1) > 1).any() or (changed[:,9] & ~rank10_open).any()
            or (changed & pairs.reference[:,:10]).any()
            or (np.diff(np.sort(result,axis=1),axis=1) == 0).any()):
        raise ValueError("Joint exchange violated the zone or membership constraints")
    return result


def competition_delta(items, pairs, scores, correction, q_year, p_year, leaf_strength, era_weight, catalog_size):
    """Replace the old competition term after adding centered bare evidence to local logits.

    Centering over comparable bare candidates avoids imposing a new across-role offset.
    The pairwise calibrated score gap is unchanged apart from the new leave-one-out mass.
    """
    local, strength = scores.local_score, scores.column_strength
    _, old, old_mass = column_penalty(items, local, catalog_size, 1.)
    if not np.array_equal(local-strength*old, scores.global_score):
        raise ValueError("Could not reproduce the existing competition term")
    visible = ~pairs.reference & pairs.cached
    evidence = (leaf_strength*np.take_along_axis(correction,pairs.order,axis=1)
                - era_weight*np.abs(q_year[:,None]-p_year[np.take_along_axis(items,pairs.order,axis=1)]))
    count = visible.sum(1)
    center = np.divide(np.where(visible,evidence,0.).sum(1), count,
                       out=np.zeros(len(count)), where=count > 0)
    updated = local.copy()
    np.put_along_axis(updated, pairs.order, np.take_along_axis(local,pairs.order,axis=1)+np.where(visible,evidence-center[:,None],0.), axis=1)
    _, new, new_mass = column_penalty(items,updated,catalog_size,1.)
    delta = strength*np.take_along_axis(new-old,pairs.order,axis=1)
    # Difference-in-differences replaces the old penalty; it does not penalize twice.
    adjustment = -(delta[:,None,10:]-delta[:,:10,None])
    return adjustment, -delta, {"old_mass_max": float(old_mass.max()), "new_mass_max": float(new_mass.max()),
                        "mass_l1_change": float(np.abs(old_mass-new_mass).sum()),
                        "cached_bare_pairs": int(visible.sum()),
                        "penalty_abs_quantiles": np.percentile(np.abs(delta), [50,90,99]).tolist()}

