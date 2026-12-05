"""The named undetermined direction state must not become a fitted split threshold.

A row whose direction carries the named undetermined state has no measured angle.
The fit therefore has to leave that row out of the direction column's split sample
instead of ordering it against the measured readings.
"""
import numpy as np

from atlas_runtime.state_observations import DIRECTION_FEATURE,DIRECTION_UNDETERMINED
from atlas_runtime.state_policy_evaluation import Bank
from atlas_runtime.state_policy_fit import prune,train_tree


OTHER="hidden.test"
READINGS=(.2,.3,.4,.5,.6,.7)
DEPTH=1
MIN_ROWS=2
MIN_DOCS=2
PENALTY=0.
OBJECTIVE="risk"


def _bank(rows):
    """A measured response bank: one row per document, so no document spans two readings."""
    names=[OTHER,DIRECTION_FEATURE]
    x=np.zeros((len(rows),2),dtype=np.float64)
    losses=np.zeros((len(rows),2),dtype=np.float64)
    for index,(other,direction,change) in enumerate(rows):
        x[index,0]=other
        x[index,1]=direction
        losses[index,0]=1.
        losses[index,1]=1.+change
    return Bank(x,losses,np.arange(len(rows)+1),[str(index) for index in range(len(rows))],
                names,[0.,1.])


def _mixed_bank():
    """Four rows carry the named state; six carry real direction readings."""
    rows=[(0.,DIRECTION_UNDETERMINED,-1.) for _ in range(4)]
    rows+= [(0.,direction,2.) for direction in (.2,.3,.4)]
    rows+= [(1.,direction,-1.) for direction in (.5,.6,.7)]
    return _bank(rows)


def _resolved_bank():
    """The same bank without the rows that carry the named state."""
    return _bank([(0.,.2,2.),(0.,.3,2.),(0.,.4,2.),(1.,.5,-1.),(1.,.6,-1.),(1.,.7,-1.)])


def _nodes(node):
    """Every split node of a fitted tree."""
    if "feature" not in node:
        return []
    return [node]+_nodes(node["low"])+_nodes(node["high"])


def test_the_direction_column_never_fits_a_threshold_inside_the_named_state():
    bank=_mixed_bank()
    tree=prune(train_tree(bank,[DIRECTION_FEATURE],DEPTH,MIN_ROWS,MIN_DOCS,PENALTY,OBJECTIVE),
               DEPTH)
    for node in _nodes(tree):
        if node["feature"]!=DIRECTION_FEATURE:
            continue
        assert not DIRECTION_UNDETERMINED<node["threshold"]<min(READINGS), (
            "the named state must not be split against a measured reading")
    # The direction column still splits on measured readings.
    thresholds=[node["threshold"] for node in _nodes(tree) if node["feature"]==DIRECTION_FEATURE]
    assert thresholds and all(threshold>=min(READINGS) for threshold in thresholds)
    # The fitted direction tree is the tree of the same bank without the named state.
    assert tree==prune(train_tree(_resolved_bank(),[DIRECTION_FEATURE],DEPTH,MIN_ROWS,MIN_DOCS,
                                  PENALTY,OBJECTIVE),DEPTH)


def test_the_other_columns_are_fitted_exactly_as_before():
    bank=_mixed_bank()
    assert prune(train_tree(bank,[OTHER],DEPTH,MIN_ROWS,MIN_DOCS,PENALTY,OBJECTIVE),DEPTH)==prune(
        train_tree(_resolved_bank(),[OTHER],DEPTH,MIN_ROWS,MIN_DOCS,PENALTY,OBJECTIVE),DEPTH)


def test_a_direction_column_without_enough_measured_rows_fits_no_threshold():
    rows=[(0.,DIRECTION_UNDETERMINED,-1.) for _ in range(4)]
    rows+=[(0.,.5,2.)]
    bank=_bank(rows)
    tree=prune(train_tree(bank,[DIRECTION_FEATURE],DEPTH,MIN_ROWS,MIN_DOCS,PENALTY,OBJECTIVE),
               DEPTH)
    assert "feature" not in tree
