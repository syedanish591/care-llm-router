"""CARE router core (v4): calibrated, risk-controlled escalation from a local small model to a large API model.

    from care_router import CareRouter
    router = CareRouter.load()                             # model + thresholds trained by care_router.train
    result = router.route("What is 17 * 23?", target=0.15)

Python 3.8 compatible. The small-model calls reuse the exact prompts, decoding settings and parsers that
produced the training data (care_collect: common, perm, selfcons, optscore), so features at serving
time are computed the same way as during calibration -- the guarantee depends on that.
"""
from .router import CareRouter, RouteResult  # noqa: F401
__version__ = "4.0.0"
