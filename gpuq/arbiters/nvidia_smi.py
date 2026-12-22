"""The nvidia-smi arbiter: the card is free while its memory used is under a threshold."""

import subprocess
from typing import Callable

from gpuq.arbiters import FREE, Card, Hold, PlainHold, Reading

FREE_BELOW_MIB = 4096


def gpu_memory_used_mib() -> int | None:
    """Card 0's memory used, or None when nvidia-smi is missing or says nothing readable."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
        return int(output.split()[0])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def gib(mib: int) -> str:
    return f"{mib / 1024:.1f} GiB"


class NvidiaSmi:
    """Nothing is reserved and nobody is asked: gpuq starts a job when the
    card's memory says nobody is using it. While gpuq's own job runs, the
    memory is its own, so others count as idle."""

    name = "nvidia-smi"
    reserves = False

    def __init__(self, *, free_below_mib: int = FREE_BELOW_MIB,
                 used_mib: Callable[[], int | None] | None = None):
        self.free_below_mib = free_below_mib
        self.used_mib = used_mib or gpu_memory_used_mib

    def look(self) -> tuple[int | None, bool]:
        """(MiB used, free). A card it cannot read counts as free."""
        used = self.used_mib()
        return used, used is None or used < self.free_below_mib

    def card(self, used: int | None, free: bool, own_job_running: bool) -> Card:
        if used is None:
            return Card("warning", "No reading from nvidia-smi", "the card counts as free")
        if own_job_running:
            return Card("info", "gpuq", own=True)
        if free:
            return Card("ok", "Free", f"{gib(used)} used, under {gib(self.free_below_mib)}")
        return Card("info", "In use", f"{gib(used)} used")

    def read(self, *, hold_id: str | None, own_job_running: bool) -> Reading:
        used, free = self.look()
        return Reading(
            others_busy=not own_job_running and not free,
            grant=FREE if free else None,
            wait_reason=f"waiting for the card's memory to free ({used} MiB used)",
            card=self.card(used, free, own_job_running),
            raw={"memoryUsedMib": used, "freeBelowMib": self.free_below_mib},
        )

    def hold(self, label: str) -> Hold:
        return PlainHold(label)

    def prepare(self, command: list[str], hold_id: str) -> list[str]:
        return command

    def forget(self, hold_id: str) -> bool:
        return True
