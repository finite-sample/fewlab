"""Check public annotations used by runtime inspection."""

from typing import get_type_hints

from fewlab.covariate import estimate_share_effect
from fewlab.influence import Influence


def test_share_effect_types():
    """Resolve the declared influence argument for the covariate estimator."""
    assert get_type_hints(estimate_share_effect)["infl"] is Influence
