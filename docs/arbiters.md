# Arbiters

An arbiter is how gpuq learns who else uses the card. The daemon asks it once
per tick (every 2 s) for a reading, and asks it for a hold before each job.
The code is in `gpuq/arbiters/`.

## The interface

```python
class Arbiter(Protocol):
    name: str
    reserves: bool                 # its holds are reservations others see

    def read(self, *, hold_id, own_job_running) -> Reading: ...
    def hold(self, label) -> Hold: ...
    def prepare(self, command, hold_id) -> list[str]: ...
    def forget(self, hold_id) -> bool: ...
```

A `Reading` says:

- **`others_busy`**: anyone but gpuq needs the card. This is what `--when
  idle:` counts from. gpuq's own job is not "others": `own_job_running` says
  when one is running.
- **`grant`**: whether a job may start now. `"held"` means the arbiter granted
  gpuq's hold, and the hold stays gpuq's until released, so gpuq keeps it for a
  job that follows straight on. That job still starts only on a reading that
  grants it. `"free"` means nothing is held but the card is free now, so gpuq
  lets the hold go and asks again before the next job. `None` means wait, and
  `wait_reason` says why.
- **`ahead`**: work the arbiter runs before gpuq's, e.g. "2 platform jobs
  queued first", or `None`. A job added with `--now` doesn't wait for it.
- **`card`**: who has the card, for people: a tone, a text, a detail, and a
  second line. `gpuq status` and the UI show it as it is.

A `Hold` has an `id` (every job gets it as `GPU_RESERVATION_ID`), `lost`, and
`open()`, `relabel()` and `release()`. `prepare()` can change the command, as
`image-studio` labels a `docker run`. `forget()` gives back a hold that a
stopped daemon left behind, for `gpuq uninstall`.

## `image-studio`: the companion's reservations

The Image Studio companion runs image jobs and trainings on this card for the
Image Studio platform. Another program reserves the card from it through files
in its data folder, `%APPDATA%\image-studio-companion\gpu`, or
`IMAGE_STUDIO_GPU_DIR`. There is no port.

- **Ask.** gpuq writes `reservations/<id>.json` with `version: 1`, the id, a
  label (shown in the companion), `requestedAt` and `heartbeatAt`, and
  rewrites it with a fresh `heartbeatAt` every 10 s. One that goes 60 s
  without a heartbeat expires, and the companion deletes it. Every write is
  atomic: a temp file, then a rename.
- **Wait.** The companion queues reservations first come, first served, in
  one queue with its own training and caption runs. At a reservation's turn it
  pauses image jobs, stops its inference container, waits for the card's
  memory to free, and marks the reservation granted.
- **Run.** Containers started under the grant carry the label
  `image-studio.gpu-reservation=<id>`. Without it, the companion counts them
  as another program on the card.
- **Release.** gpuq deletes the file. The card goes to the next request, or
  back to image generation.

The companion writes `state.json` every 5 s, and on every change. gpuq reads:

| Field | |
| --- | --- |
| `version`, `running`, `writtenAt` | Version 1, running, and written in the last 15 s, or the companion counts as not running. |
| `usedBy` | Who has the card: `generation`, `training`, `caption`, `otherProgram` or `reservation`. |
| `reservationId` | Whose reservation, when `usedBy` is `reservation`. |
| `idleSince` | When the card last went fully unused; null while anything uses it, gpuq's reservation included. |
| `queue` | The requests waiting for the card, in order. |
| `reservations` | Each reservation's id and `status`: `waiting` or `granted`. |
| `platformWaiting` | How many jobs Image Studio has queued for this machine, by kind. |
| `otherGpuContainers` | The GPU containers the companion did not start. |

How gpuq reads them:

- **Others are busy** when `usedBy` is training, caption or another program,
  someone else's reservation, or generation with an image job running
  (`idleSince` null), or when platform jobs or anything but gpuq's own
  reservation are queued. The companion's `idleSince` can't stand in for
  this, because gpuq's own reservation makes it null.
- **Granted** when `reservations` lists gpuq's hold as granted.
- **Ahead**: the sum of `platformWaiting`.
- **No companion** (no `state.json`, or a stale one): the card's memory
  decides, as with `nvidia-smi`. The reservation file is written anyway, so a
  companion that starts meanwhile sees it before starting its inference
  container.

The companion never stops reserved work. Quitting it leaves gpuq's job
running, and it does not take back a granted card.

## `comfyui`: a ComfyUI server

gpuq reads two endpoints each tick and calls a third:

- **`GET /queue`**: `queue_running` and `queue_pending`. Any prompt there
  means ComfyUI is busy, and others count as busy for `--when idle`.
- **`GET /system_stats`**: `torch_vram_total` on each device, the memory torch
  has reserved in ComfyUI. Over 512 MiB counts as models loaded.
- **`POST /free`** with `{"unload_models": true, "free_memory": true}`: sent
  while gpuq holds a request for the card and ComfyUI is idle, once before
  each job and again after any prompt ComfyUI runs, then at most every 15 s
  while torch still shows models.

`torch_vram_total` can't be trusted to show loaded models. ComfyUI since
0.3x may keep its weights outside torch's pool (the comfy-aimdo allocator):
ComfyUI Desktop 0.41 reports 32 MiB with 19.5 GB loaded. So gpuq asks an idle
ComfyUI to unload before every job, whatever it reports. That costs ComfyUI a
reload on its next prompt, which it needed anyway to share the card.

The grant is `"free"` once ComfyUI is idle, was asked to unload at least 1 s
ago (it unloads within a second) and torch shows nothing loaded, or once it
isn't running. Without a job waiting, an idle ComfyUI is `"free"` unless torch
shows models. Nothing answering at the address counts as not running, and gpuq
looks for it again every 10 s. An address that answers, but not as ComfyUI
does (an error, or a login), counts as not running too, and the card says so.

ComfyUI has no way to be paused. A prompt queued there while gpuq's job runs
loads its models beside the job, and one of them may run out of memory.

## Several arbiters

`"arbiter": ["image-studio", "comfyui"]` makes one arbiter of several, in
`gpuq/arbiters/several.py`:

- **`others_busy`** if any says so; **`ahead`** joins theirs.
- **`grant`** is none while any says wait. Otherwise it is `"held"` if any
  holds something, so gpuq keeps that between jobs, and `"free"` if none does.
- **The hold** asks every arbiter at once. Its id is the reserving arbiter's
  (`image-studio`'s reservation id), so `GPU_RESERVATION_ID`, the
  `docker run` label and `gpuq uninstall` all use that one.
- **The card** puts each arbiter's view on one line, in the config's order.
