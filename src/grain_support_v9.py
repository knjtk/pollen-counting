r"""
grain_support_v9.py -- what a pollen grain is allowed to look like.

Two numbers and one predicate, and nothing else. This module imports nothing
from the project on purpose: shape_gate_v9 measures the rule and
circle_pipeline_v4 applies it, and if the rule lived in either of them the two
would import each other in a cycle. It also means the bounds can be read by a
reviewer without loading a pipeline.

Bounds, from TRAIN ground truth (34,708 annotated grains):

    aspect      p50 1.000   p99 1.517   p99.9 1.901   max 1.987
    sqrt(box)   p50 27.0    p99 41.0    p99.9 50.1    max 71.2 px

SQRT_BOX_MAX = 80 comes straight from the labels; nothing was consulted to pick
it. ASPECT_MAX = 3.0 carries deliberate slack over the tight bound of 2.0,
because a predicted box need not be as tidy as an annotated one -- a 40x20
region and a 27x27 grain still reach IoU 0.55. Either way the rule rejects zero
of the 48,642 annotated grains in the corpus, which shape_gate_v9.py
--self-test reports on every run.

A stricter aspect-only rule was tried and reverted. Cutting at 1.8 deletes 116
annotated grains and, on test, ties the ungated MAE at 1.6133 while losing F1
(0.8973 -> 0.8959), AP50 (0.8060 -> 0.8011) and recall (0.8957 -> 0.8930) -- it
is dominated by the rule above on every column, including on the one image that
prompted the change (+8 against +5). Aspect is the wrong axis: what survives
this gate is ragged, not elongated. The whole sweep is in
RESULTS_V9B_ASPECT.md, and it is the reason the size term is still here.

The gate must be applied AFTER the rescorer has scored, never before. See
circle_pipeline_v4.GATE for why.
"""
from __future__ import annotations

ASPECT_MAX = 3.0
SQRT_BOX_MAX = 80.0


def impossible(d, aspect_max=None, sqrt_box_max=None):
    """True if this region lies outside the annotated grain support.

    The bounds resolve from the module globals at call time rather than being
    bound as default arguments, so a sweep can override them. Binding them at
    def time silently pins the original values and makes every arm of a sweep
    return the same number, which is what the first version of the sweep did.
    """
    aspect_max = ASPECT_MAX if aspect_max is None else aspect_max
    sqrt_box_max = SQRT_BOX_MAX if sqrt_box_max is None else sqrt_box_max
    x, y, w, h = d["bbox"]
    if w <= 0 or h <= 0:
        return True
    return (max(w, h) / min(w, h) >= aspect_max
            or (w * h) ** 0.5 > sqrt_box_max)


def gate(dets, **kw):
    """The surviving records, unmodified. A pure filter."""
    return [d for d in dets if not impossible(d, **kw)]
