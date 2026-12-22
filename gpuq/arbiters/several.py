"""
Several arbiters at once, for a card that more than one program holds: a job
starts once every one of them lets it. The config lists them in order, and the
card shows each one's view.
"""

from gpuq.arbiters import FREE, HELD, Arbiter, Card, Hold, Reading

TONES = ("", "ok", "info", "warning", "error")  # least to most pressing


class SeveralHolds:
    """One hold made of each arbiter's own, all asked for at once."""

    def __init__(self, parts: list[Hold], main: int):
        self.parts = parts
        # The reserving arbiter's id, when there is one: it is what
        # GPU_RESERVATION_ID and a stopped daemon's status carry.
        self.id = parts[main].id

    @property
    def lost(self) -> bool:
        return any(part.lost for part in self.parts)

    def open(self) -> None:
        for part in self.parts:
            part.open()

    def relabel(self, label: str) -> None:
        for part in self.parts:
            part.relabel(label)

    def release(self) -> None:
        for part in self.parts:
            part.release()


class Several:
    def __init__(self, parts: list[Arbiter]):
        self.parts = parts
        # Whose hold id stands for the whole hold: the reserving arbiter's.
        self.main = next((i for i, part in enumerate(parts) if part.reserves), 0)
        self.name = " + ".join(part.name for part in parts)
        self.reserves = any(part.reserves for part in parts)
        # The hold gpuq has, to find each arbiter's own part of it by its id.
        self._hold: SeveralHolds | None = None

    def _part_ids(self, hold_id: str | None) -> list[str | None]:
        if hold_id is None or self._hold is None or self._hold.id != hold_id:
            return [None] * len(self.parts)
        return [part.id for part in self._hold.parts]

    def read(self, *, hold_id: str | None, own_job_running: bool) -> Reading:
        readings = [
            part.read(hold_id=part_id, own_job_running=own_job_running)
            for part, part_id in zip(self.parts, self._part_ids(hold_id))
        ]
        grants = [reading.grant for reading in readings]
        if None in grants:
            grant = None
        else:
            # Held by any: worth keeping for a job that follows, which still
            # waits until every arbiter lets it start.
            grant = HELD if HELD in grants else FREE
        waiting = [reading.wait_reason for reading in readings if reading.grant is None]
        ahead = [reading.ahead for reading in readings if reading.ahead]
        return Reading(
            others_busy=any(reading.others_busy for reading in readings),
            grant=grant,
            wait_reason="; ".join(waiting),
            card=self._card([reading.card for reading in readings]),
            ahead="; ".join(ahead) or None,
            raw={part.name: reading.raw for part, reading in zip(self.parts, readings)},
        )

    @staticmethod
    def _card(cards: list[Card]) -> Card:
        """Each arbiter's view on one line, in the config's order."""
        notes = "; ".join(card.note for card in cards if card.note) or None
        own = [card for card in cards if card.own]
        if own:
            return Card(own[0].tone, own[0].text, own=True, note=notes)
        tone = max((card.tone for card in cards), key=lambda tone: TONES.index(tone) if tone in TONES else 0)
        views = []
        for card in cards:
            detail = card.detail or (f"since {card.since.astimezone():%H:%M}" if card.since else "")
            views.append(f"{card.text} ({detail})" if detail else card.text)
        return Card(tone, "; ".join(views), note=notes)

    def hold(self, label: str) -> Hold:
        self._hold = SeveralHolds([part.hold(label) for part in self.parts], self.main)
        return self._hold

    def prepare(self, command: list[str], hold_id: str) -> list[str]:
        for part, part_id in zip(self.parts, self._part_ids(hold_id)):
            command = part.prepare(command, part_id or hold_id)
        return command

    def forget(self, hold_id: str) -> bool:
        # Only the reserving arbiter's hold outlives the daemon, under this id.
        return all(part.forget(hold_id) for part in self.parts)
