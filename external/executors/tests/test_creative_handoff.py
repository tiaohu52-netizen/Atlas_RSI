import pytest

from external.executors.creative_handoff import RESUME, UPDATE, handoff_messages


def test_independent_call_has_only_supplied_note_evidence_and_confirmed_plan():
    written = handoff_messages('上次实际输出', ['本次原文甲', '本次原文乙'], '更新交接', update=True)
    assert [m['role'] for m in written] == ['system', 'user']
    assert written[0]['content'] == UPDATE
    assert written[1]['content'] == '上次交接\n上次实际输出\n\n已写正文摘录\n本次原文甲\n\n本次原文乙\n\n更新交接'
    fresh = handoff_messages('更新后的记录', [], '现在接手', update=False, accepted='作者本次的决定')
    assert fresh[0]['content'] == RESUME
    assert fresh[1]['content'] == '上次交接\n更新后的记录\n\n作者已采纳的安排\n作者本次的决定\n\n现在接手'
    assert handoff_messages('', ['当前原文'], '接写', update=False)[1]['content'] == '已写正文摘录\n当前原文\n\n接写'


@pytest.mark.parametrize('bad', ['一串字', [''], [None]])
def test_invalid_source_shape_is_not_silently_joined(bad):
    with pytest.raises(ValueError, match='source excerpts'):
        handoff_messages('', bad, '交接', update=True)
