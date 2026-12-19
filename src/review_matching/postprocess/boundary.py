"""Top-10 boundary decisions on a frozen candidate snapshot.

Step 1 (one change per query, chosen once from the frozen parent):
  * same-leaf: a CE-confirmed bare challenger replaces the bare rank-10 incumbent;
  * QQ: the best reference-bearing tail candidate replaces the weakest reference-bearing slot;
  * root category: a clear majority root category replaces an outsider.
  QQ and root decisions stay locked; where same-leaf chose or nothing changed, the rank-10 bare
  slot is decided again with the product-era term.
Step 2: one exchange between a bare slot and a bare tail candidate, with an updated column
  competition term.
"""

from dataclasses import dataclass, replace

import numpy as np

from .column_norm import column_penalty
from .test_scores import gather, snapshot


def membership(before, after, linked):
    removed = ~(before[:, :, None] == after[:, None, :]).any(2)
    added = ~(after[:, :, None] == before[:, None, :]).any(2)
    return {"changed_queries": int(removed.any(1).sum()),
            "removed_reference": int((removed & gather(linked, before)).sum()),
            "added_reference": int((added & gather(linked, after)).sum())}


def selected_items(items, columns):
    if (columns.shape != (len(items), 10) or (columns < 0).any() or (columns >= items.shape[1]).any()
            or (np.diff(np.sort(columns, axis=1), axis=1) == 0).any()):
        raise ValueError("Invalid or duplicate candidate columns")
    products = gather(items, columns)
    if (np.diff(np.sort(products, axis=1), axis=1) == 0).any():
        raise ValueError("Duplicate product IDs in a submission")
    return products


def same_leaf_terms(state, scores, linked, observed, correction, new_logits):
    """Pairwise evidence for the scored bare rank-10 incumbent and the tail challengers."""
    order = state.order
    base, ref, cached, delta, adapted = (gather(x, order) for x in
                                        (scores, linked, observed, correction, new_logits))
    comparable = ~ref[:, 9:10] & ~ref[:, 10:] & cached[:, 9:10] & cached[:, 10:]
    gap = base[:, 10:]-base[:, 9:10]
    if (gap[comparable] > 1e-10).any():
        raise ValueError("The bare incumbent is below an eligible bare challenger in the base score")
    return gap, delta[:, 10:], delta[:, 9:10], comparable, adapted[:, 10:] > adapted[:, 9:10]


def same_leaf_proposal(state, scores, linked, observed, correction, new_logits, strength):
    gap, challenger, incumbent, comparable, confirmed = same_leaf_terms(
        state, scores, linked, observed, correction, new_logits)
    allowed = comparable & (challenger > 0) & confirmed
    margins = np.where(allowed, gap+strength*(challenger-incumbent), -np.inf)
    order = state.order
    chosen = np.lexsort((order[:, 10:], -margins), axis=1)[:, 0]
    q = np.arange(len(order))
    margin = margins[q, chosen]
    active = margin > 0
    top = order[:, :10].copy()
    top[active, 9] = order[q[active], chosen[active]+10]
    return top, margin


def qq_proposal(state, scores, bonus, linked):
    """Compare QQ-adjusted scores of both endpoints within the reference-bearing slots."""
    order = state.order
    values = gather(scores+bonus, order)
    ref = gather(linked, order)
    top_values = np.where(ref[:, :10], values[:, :10], np.inf)
    old = 9-np.argmin(top_values[:, ::-1], axis=1)   # evict the lowest-ranked of tied incumbents
    tail_values = np.where(ref[:, 10:], values[:, 10:], -np.inf)
    new = np.argmax(tail_values, axis=1)
    q = np.arange(len(order))
    margin = tail_values[q, new]-top_values[q, old]
    active = margin > 0
    top = order[:, :10].copy()
    top[q[active], old[active]] = order[q[active], new[active]+10]
    return top, margin


def ballot(categories, n_categories):
    """Winning category per row, its vote share and whether it is unique."""
    rows, width = categories.shape
    count = np.zeros((rows, n_categories))
    row, col = np.where(categories >= 0)
    np.add.at(count, (row, categories[row, col]), np.ones(width)[col])
    mode = count.argmax(1)
    maximum = count[np.arange(rows), mode]
    unique = (count == maximum[:, None]).sum(1) == 1
    return mode, maximum / width, unique


def root_proposal(state, roots, root_count, vote_share, first_slot):
    """Replace the lowest outsider from first_slot on with the best tail candidate of the majority root."""
    order = state.order
    labels = gather(roots, order)
    winner, share, unique = ballot(labels[:, :10], root_count)
    active = unique & (share >= vote_share)
    top, tail = order[:, :10], order[:, 10:]
    top_label, tail_label = labels[:, :10], labels[:, 10:]
    removable = (top_label != winner[:, None]) & (np.arange(10) >= first_slot) & (top_label >= 0)
    replacements = tail_label == winner[:, None]
    want = np.where(active, np.minimum(np.minimum(removable.sum(1), replacements.sum(1)), 1), 0)
    remove = removable & (np.cumsum(removable[:, ::-1], axis=1)[:, ::-1] <= want[:, None])
    take = replacements & (np.cumsum(replacements, axis=1) <= want[:, None])
    result = top.copy()
    result[remove] = tail[take]
    return result


def decide(state, leaf, root, qq):
    """QQ wins over same-leaf only with a larger margin; root is the fallback."""
    original = state.order[:, :10]
    (leaf_top, leaf_margin), (qq_top, qq_margin) = leaf, qq
    choose_qq = (qq_margin > 0) & (qq_margin > leaf_margin)
    choose_leaf = (leaf_margin > 0) & ~choose_qq
    choose_root = (root != original).any(1) & ~(choose_leaf | choose_qq)
    result = original.copy()
    for use, proposal in ((choose_leaf, leaf_top), (choose_qq, qq_top), (choose_root, root)):
        result[use] = proposal[use]
    if ((result != original).sum(1) > 1).any():
        raise ValueError("Multiple changes to a frozen Top-10")
    return result


def era_swap(data, roots, root_count, q_year, p_year, cfg):
    """Step 1. Returns [queries, 10] candidate columns."""
    state, scores, linked = data.scores.core, data.scores, data.linked
    evidence = (scores.global_score, linked, data.observed, data.correction, data.new_logits)
    qq = qq_proposal(state, scores.global_score, scores.qq_bonus, linked)
    root = root_proposal(state, roots, root_count, cfg["root_vote_share"], cfg["root_first_slot"])
    old_leaf = same_leaf_proposal(state, *evidence, cfg["locked_leaf_strength"])
    control = decide(state, old_leaf, root, qq)
    original = state.order[:, :10]
    open_boundary = ((old_leaf[1] > 0) & (control == old_leaf[0]).all(1)) | (control == original).all(1)

    # Rank-10 bare/bare replacement with the era term, using the same tie policy.
    gap, challenger, incumbent, comparable, confirmed = same_leaf_terms(state, *evidence)
    ref = gather(linked, state.order)
    bare = ~ref[:, 9:10] & ~ref[:, 10:]
    gate = comparable & (challenger > 0) & confirmed
    year_gap = np.abs(q_year[:, None]-p_year[gather(data.items, state.order)])
    improvement = year_gap[:, 9:10] - year_gap[:, 10:]
    margin = gap + np.where(gate, cfg["leaf_strength"]*(challenger-incumbent), 0.)
    if not np.isfinite(improvement).all() or np.any(gap[bare] > 1e-10):
        raise ValueError("Invalid era gaps or frozen bare boundary")
    values = np.where(bare, margin + cfg["era_weight"]*improvement, -np.inf)
    chosen = np.lexsort((state.order[:, 10:], -values), axis=1)[:, 0]
    q = np.arange(len(state.order))
    active = values[q, chosen] > 0
    era_top = original.copy()
    era_top[active, 9] = state.order[q[active], chosen[active]+10]

    result = control.copy()
    result[open_boundary] = era_top[open_boundary]
    changes = membership(control, result, linked)
    if changes["removed_reference"] or changes["added_reference"] or ((result != original).sum(1) > 1).any():
        raise ValueError("The era step changed a reference-bearing candidate or more than one slot")
    return result


@dataclass
class BoundaryPairs:
    order: np.ndarray            # [queries, depth] current ten slots, then the frozen tail
    reference: np.ndarray
    cached: np.ndarray
    allowed: np.ndarray          # [queries, 10, depth-10] bare/bare pairs on untouched slots
    ce_gate: np.ndarray
    margin: np.ndarray
    utility: np.ndarray          # [queries, depth] per-candidate score with same-leaf and era terms


def boundary_pairs(data, current, q_year, p_year, leaf_strength, era_weight):
    scores = data.scores
    order = snapshot(scores.core.score_order, current).order
    reference, cached, delta, adapted, value = (gather(x, order) for x in
        (data.linked, data.observed, data.correction, data.new_logits, scores.global_score))
    years = np.abs(q_year[:, None]-p_year[gather(data.items, order)])
    gap = value[:, None, 10:]-value[:, :10, None]
    ce_gate = (cached[:, :10, None] & cached[:, None, 10:] & (delta[:, None, 10:] > 0)
               & (adapted[:, None, 10:] > adapted[:, :10, None]))
    bare = ~reference[:, :10, None] & ~reference[:, None, 10:]
    allowed = bare & ~(current != scores.core.order[:, :10])[:, :, None]
    margin = (gap + np.where(ce_gate, leaf_strength*(delta[:, None, 10:]-delta[:, :10, None]), 0.)
              + era_weight*(years[:, :10, None]-years[:, None, 10:]))
    if not np.isfinite(margin).all():
        raise ValueError("Nonfinite pair comparison")
    utility = value+leaf_strength*delta-era_weight*years
    return BoundaryPairs(order, reference, cached, allowed, ce_gate, margin, utility)


def competition_delta(data, pairs, q_year, p_year, leaf_strength, era_weight, catalog_size):
    """Pair-margin and per-candidate changes after adding the centred bare evidence to the local
    scores and recomputing the leave-one-out column competition."""
    items, scores = data.items, data.scores
    local, strength = scores.local_score, scores.column_strength
    _, old, _ = column_penalty(items, local, catalog_size, 1.)
    if not np.array_equal(local-strength*old, scores.global_score):
        raise ValueError("Could not reproduce the existing competition term")
    visible = ~pairs.reference & pairs.cached
    evidence = (leaf_strength*gather(data.correction, pairs.order)
                - era_weight*np.abs(q_year[:, None]-p_year[gather(items, pairs.order)]))
    count = visible.sum(1)
    center = np.divide(np.where(visible, evidence, 0.).sum(1), count, out=np.zeros(len(count)), where=count > 0)
    updated = local.copy()
    np.put_along_axis(updated, pairs.order, gather(local, pairs.order)+np.where(visible, evidence-center[:, None], 0.),
                      axis=1)
    _, new, _ = column_penalty(items, updated, catalog_size, 1.)
    delta = strength*gather(new-old, pairs.order)
    return -(delta[:, None, 10:]-delta[:, :10, None]), -delta


def select_exchange(current, pairs):
    """At most one positive-margin CE-confirmed bare exchange per query (slots 1-9)."""
    allowed = pairs.allowed & pairs.ce_gate & (np.arange(10)[None, :, None] < 9)
    values = np.where(allowed & (pairs.margin > 0.), pairs.margin, -np.inf)
    n, _, tail = values.shape
    flat = values.reshape(n, -1)
    best = flat.argmax(1)
    q = np.arange(n)
    anchor, candidate = np.divmod(best, tail)
    active = flat[q, best] > 0
    result = current.copy()
    result[q[active], anchor[active]] = pairs.order[q[active], candidate[active]+10]
    changed = result != current
    if (changed.sum(1) > 1).any() or changed[:, 9].any() or (changed & pairs.reference[:, :10]).any():
        raise ValueError("Exchange violated the protected slots")
    return result


def bare_exchange(data, current, q_year, p_year, cfg, catalog_size):
    """Step 2. Returns the new columns, the pairs and the per-candidate competition change."""
    leaf, era = cfg["leaf_strength"], cfg["era_weight"]
    pairs = boundary_pairs(data, current, q_year, p_year, leaf, era)
    margin_delta, utility_delta = competition_delta(data, pairs, q_year, p_year, leaf, era, catalog_size)
    pairs = replace(pairs, margin=pairs.margin+margin_delta, utility=pairs.utility+utility_delta)
    return select_exchange(current, pairs), pairs, utility_delta
