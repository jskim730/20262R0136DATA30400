"""Shared bare-candidate era scoring and reference-preserving boundary policy."""

import numpy as np

from ..analysis.postprocess_redesign import gather, membership
from .redesign import decide, qq_proposal, root_proposal, same_leaf_proposal, same_leaf_terms


def boundary_inputs(state, scores, linked, observed, correction, new_logits, year_gap, leaf_strength):
    """Return [Q, depth-10] margins and year-gap improvements for bare/bare pairs.

    The old CE residual contributes only where its original gates pass. A second
    arm allows independent era evidence for bare pairs without those gates.
    """
    gap, challenger, incumbent, comparable, confirmed = same_leaf_terms(
        state, scores, linked, observed, correction, new_logits)
    ref = gather(linked, state.order)
    bare = ~ref[:, 9:10] & ~ref[:, 10:]
    gate = comparable & (challenger > 0) & confirmed
    margin = gap + np.where(gate, leaf_strength * (challenger-incumbent), 0.)
    improvement = year_gap[:, 9:10] - year_gap[:, 10:]
    if not np.isfinite(improvement).all() or np.any(gap[bare] > 1e-10):
        raise ValueError("Invalid era gaps or frozen bare boundary")
    return margin, improvement, bare, gate


def era_proposal(state, terms, weight, gated):
    """One bare rank-10 replacement, using the existing frozen tie policy."""
    margin, improvement, bare, gate = terms
    allowed = gate if gated else bare
    values = np.where(allowed, margin + weight * improvement, -np.inf)
    chosen = np.lexsort((state.order[:, 10:], -values), axis=1)[:, 0]
    q = np.arange(len(state.order))
    best = values[q, chosen]
    top = state.order[:, :10].copy()
    active = best > 0
    top[active, 9] = state.order[q[active], chosen[active]+10]
    return top, best


def compare_era_policies(items, linked, scores, observed, correction, new_logits, roots, root_count,
            query_years, product_years, strengths, leaf_strength, redesign, *, frozen_control_strength=None):
    """Compare era policies; optionally lock the pre-era arbitration during a strength sweep."""
    state = scores.core
    years = product_years[gather(items, state.order)]
    terms = boundary_inputs(state, scores.global_score, linked, observed, correction, new_logits,
                            np.abs(query_years[:, None]-years), leaf_strength)
    qq = qq_proposal(state, scores.global_score, scores.qq_bonus, linked)
    root = root_proposal(state, roots, root_count, redesign["root_vote_share"], redesign["root_first_slot"])
    control_strength = leaf_strength if frozen_control_strength is None else frozen_control_strength
    old_leaf = same_leaf_proposal(state, scores.global_score, linked, observed, correction, new_logits,
                                  control_strength, pairwise=True)
    control, control_counts = decide(state, old_leaf, root, qq)
    # Existing QQ/root decisions are locked in the reference-preserving arm.
    # Where the original policy chose a bare/bare swap or made no change, only
    # the rank-10 bare decision may be reconsidered.
    original = state.order[:, :10]
    old_leaf_chosen = (old_leaf[1] > 0) & (control == old_leaf[0]).all(1)
    open_boundary = old_leaf_chosen | (control == original).all(1)
    results = {}
    for family, weights in strengths.items():
        gated = family == "gated"
        for w in weights:
            leaf = era_proposal(state, terms, w, gated)
            result, counts = decide(state, leaf, root, qq)
            if family == "frozen_refs":
                result = control.copy()
                result[open_boundary] = leaf[0][open_boundary]
                counts = {"locked_qq_or_root_queries": int((~open_boundary).sum()),
                          "open_boundary_queries": int(open_boundary.sum())}
                changes = membership(control, result, linked)
                if changes["removed_reference"] or changes["added_reference"]:
                    raise ValueError("Reference-preserving era policy changed a linked candidate")
                if ((result != original).sum(1) > 1).any():
                    raise ValueError("Reference-preserving era policy exceeded one swap")
            if w == 0. and leaf_strength == control_strength and not np.array_equal(control, result):
                raise ValueError("Zero strength failed to reproduce the incumbent")
            if w == 0. and leaf_strength == control_strength and family != "frozen_refs" and control_counts != counts:
                raise ValueError("Zero strength changed the incumbent decision counts")
            if not (result[:, :, None] == state.order[:, None, :]).any(2).all():
                raise ValueError("Candidate outside the frozen Top-30")
            selected = (leaf[1] > 0) & (result == leaf[0]).all(1)
            if family == "frozen_refs":
                selected &= open_boundary
            new = leaf[0][:, 9:10]
            old = state.order[:, 9:10]
            if (selected & (gather(linked, new)[:, 0] | gather(linked, old)[:, 0])).any():
                raise ValueError("Era proposal changed a reference-bearing endpoint")
            gated_choice = ((state.order[:, 10:] == new) & terms[3]).any(1)
            counts["era_or_leaf_chosen_outside_ce_gate"] = int((selected & ~gated_choice).sum())
            results[(family, w)] = (result, counts)
    return control, control_counts, results


