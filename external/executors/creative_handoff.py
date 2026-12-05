"""Construct independent SFT or inference calls that pass a novel's last editorial note."""
from collections.abc import Sequence


UPDATE = '给接手这本小说的人留一段短记。以已写正文为准，保留以后还用得上的事实、决定和缘由，把仍未兑现的安排说清楚。'
RESUME = '你和作者一起写这部小说。根据上次交接和当前正文，回答作者这一次的请求。'


def handoff_messages(previous_note: str, passages: Sequence[str], request: str, *,
                     update: bool, accepted: str = '') -> list[dict[str, str]]:
    """Build a fresh conversation. Only the supplied note, sources and confirmed plan carry over.

    ``accepted`` is the author's decision to be implemented. A model's own
    suggestion should be passed here only after the caller has adopted it.
    ``passages`` contain prose already written at this call's cutoff.
    """
    if not isinstance(previous_note, str) or not isinstance(accepted, str):
        raise ValueError('previous_note and accepted must be text')
    if (not isinstance(passages, Sequence) or isinstance(passages, str)
            or not all(isinstance(p, str) and p.strip() for p in passages)):
        raise ValueError('passages must be a sequence of nonempty source excerpts')
    if not isinstance(request, str) or not request.strip():
        raise ValueError('the current request must be nonempty')
    sections = []
    if previous_note.strip():
        sections.append('上次交接\n' + previous_note)
    if passages:
        sections.append('已写正文摘录\n' + '\n\n'.join(passages))
    if accepted.strip():
        sections.append('作者已采纳的安排\n' + accepted)
    sections.append(request)
    return [{'role': 'system', 'content': UPDATE if update else RESUME},
            {'role': 'user', 'content': '\n\n'.join(sections)}]
