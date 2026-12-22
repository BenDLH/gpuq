# gpuq

https://github.com/user-attachments/assets/550a9767-a2ee-4e3c-a6c8-23a78266b0f1

**A GPU queue for coding agents. Start new work while your GPU is busy.**

gpuq lets your coding agents share the one NVIDIA card in your Windows PC.
Without a queue, an agent that finds the card busy sits waiting for it, or
starts a second run and risks crashing both. With gpuq, it queues the job, tells
you when it can start, and moves on to something else. The job starts by itself
when the card is free.

```
gpuq add --label "eval sweep" --estimate 20m -- python eval.py --sweep
```

- **Made for agents.** [Paste one block](#quick-start) into your agent, and it
  installs gpuq, tests it, and queues its GPU work from then on.
- **You and your scripts use the same queue.** Add a job from any terminal, and
  watch them all on one page.
- **One job at a time.** No more two runs loading models at once and both
  running out of memory.
- **It watches the card, not just its own jobs.** If ComfyUI, a game or a
  script you started by hand is using the GPU, the queue waits for it.
- **It starts with Windows and runs in the system tray.** The icon shows whether
  a job is running, and a click opens the queue.
- **Plain Python, no dependencies.** Everything stays on your machine.

I built gpuq for my own PC and use it every day. If something breaks for you,
[open an issue](https://github.com/BenDLH/gpuq/issues).

## Requirements

- **Windows.** Linux and macOS are not supported.
- **An NVIDIA card** with its driver installed: `nvidia-smi` should list it. gpuq
  runs one job at a time on one card, also on a PC with
  [several](#running-jobs).
- **One Windows user.** The queue is yours alone, on this PC.
- **Python 3.10 or newer:** `py --version` says which you have.
- **[pipx](https://pipx.pypa.io)**, to install gpuq with. If you don't have it:

  ```
  py -m pip install --user pipx
  py -m pipx ensurepath
  ```

  Then open a new terminal, or write `py -m pipx` for `pipx` in this one.

**Using the Claude desktop app?** Run every `pipx` command here in a PowerShell
window of your own, not through Claude. Windows gives the app a private copy of
`AppData`, and pipx installs there: `pipx` would then not work in your terminal,
and gpuq would be lost with the app. Claude can do all the rest.

## Quick start

Paste this into Claude Code, Codex or another agent that can run commands on
your PC:

```
Set up gpuq on this PC. It is a queue for GPU jobs, so that you, other agents and I can share one GPU.

Read https://raw.githubusercontent.com/BenDLH/gpuq/main/README.md and follow the sections named here:

1. Check "Requirements", and whether its note on the Claude desktop app applies to you. Install pipx if only that is missing. If anything else is, stop and tell me.
2. Ask me whether I use ComfyUI, or keep a local model loaded (Ollama, LM Studio, llama.cpp). If I do, set gpuq up for it as "Arbiters" says.
3. Follow "Install by hand", with its test job. Before `gpuq install`, tell me what it does and wait for my OK. If anything goes wrong, see "Troubleshooting".
4. Add the "Rules for agents" to your own instructions, word for word, as it says there. Show me the change first.
5. Tell me what you set up, and how I open the queue.
```

### Install by hand

```
pipx install gpuq-cli
```

The package is `gpuq-cli`, as the name `gpuq` was taken on PyPI. Next, start gpuq
in the background (its daemon), now and at every logon, with an icon added to the
system tray. This registers a Windows logon task, which `gpuq uninstall` removes
([more](#what-gpuq-install-does)):

```
gpuq install
```

To test it, give it a first job:

```
gpuq add --label hello --estimate 1m -- nvidia-smi
```

It prints the job's id. A few seconds later `gpuq list --all` shows how it
went, and `gpuq log <id>` what it printed:

```
ID        STATE        STARTS WHEN               LABEL                                       TIME  NOTE
114d9e3b  succeeded    free                      hello                                          -  exit 0; ended 2026-12-21 21:19 after 2s
```

Click the icon, or run `gpuq ui`, to open the queue in your browser. You can
also [open it on your phone](#open-it-from-other-devices).

Something not working? See [Troubleshooting](#troubleshooting).

### Rules for agents

An agent needs these rules in the instructions it reads in every project:
`~/.claude/CLAUDE.md` for Claude Code, `~/.codex/AGENTS.md` for Codex. Add them
below what is already there, or in place of an older section on gpuq, and create
the file if there is none. If you run gpuq as `py -m gpuq`, write that in them too.

```markdown
# GPU work

Never run GPU work directly. Queue it with gpuq, always with an estimate:
`gpuq add --label "…" --estimate 20m -- <command>`.

- It prints the job's id on stdout, and its place in the queue and earliest
  start on stderr. Pass those on to the user, then carry on with other work.
- `gpuq wait <id>` blocks until the job ends and exits with its exit code. Run it
  in the background if you need the result. `gpuq log <id>` shows the output.
- Estimates look like `1h30m`, `90s`, or a bare number of minutes. Others plan by
  them, so base them on past runs (`gpuq list --all`) or the size of the work, and
  use the same label for the same kind of run. Fix a wrong one with
  `gpuq estimate <id> <duration>`.
- A job runs in the current folder with the active Python environment, but does
  not see other variables you set in the shell. Pass each one with `--env NAME`,
  before the `--`. Never put a key or token in the command.
```

![The gpuq page: one job running, seven waiting in line, each saying what it waits for and when it can start](https://raw.githubusercontent.com/BenDLH/gpuq/main/docs/gpuq.png)

## The UI

Click the tray icon or run `gpuq ui` to open the queue in your browser:

- **GPU:** the running job with its live log and time left, and a Stop button. With
  none running, what else is using the card.
- **Queue:** the waiting jobs in order, each with what it waits for and its
  earliest start. A job's **⋯** menu moves, pauses, reschedules or cancels it, and
  a switch above the queue sets the [order](#queue-order-and-estimates).
- **Finished:** the latest jobs, with their logs and how long they took.

Jobs are added with `gpuq add`, not on the page. Its address is
`http://127.0.0.1:47823/`, if you want to bookmark it. If that port is taken,
gpuq uses another one, and `gpuq ui` finds it. If the daemon isn't running,
`gpuq ui` opens the page anyway, and you can start the daemon there.

On this PC the page needs no login, and another Windows account on the PC can
open it too. Nothing on the network can reach it, and other web pages can't use
it. You can still [open it from your other devices](#open-it-from-other-devices), once
each is paired.

## Commands

| | |
| --- | --- |
| `gpuq add [--label] [--when …] [--after id] [--now] [--estimate 20m] [--env NAME] [--cwd dir] -- command…` | Queues a job, and prints its id. |
| `gpuq list [--all]` | Queued, paused and running jobs, each with its condition, estimate, why it is waiting and its earliest start. `--all` adds finished jobs. |
| `gpuq estimate <id> <duration>` | Gives a job that has not ended an estimate. With order `shortest`, one that has not started takes its place again by it. |
| `gpuq order [added\|shortest]` | Says which waiting job goes first, or switches it ([below](#queue-order-and-estimates)). |
| `gpuq show <id>` / `gpuq log <id> [-f]` | One job in full, and its output. |
| `gpuq wait <id>` | Blocks until the job ends, and exits with its exit code. A cancelled job gives 3, an interrupted one 4. |
| `gpuq cancel <id> [--kill]` | Removes a job that has not started. With `--kill`, stops a running one too. |
| `gpuq reschedule <id> --when …` | Changes when a job that has not started may start. |
| `gpuq pause <id>` / `resume <id>` | Holds a queued job in its place, and lets it go again. |
| `gpuq move <id> up\|down` | Moves a job that has not started one place in the queue. |
| `gpuq ui` | Opens the queue in the browser ([above](#the-ui)). |
| `gpuq pair` | Prints a one-time code that pairs another device with the page. |
| `gpuq devices [--revoke <id>]` | Lists the paired devices, or revokes one. |
| `gpuq status` | The daemon, since when others have left the card idle, the queue, and what the arbiter says about the card. |
| `gpuq prune` | Forgets finished jobs and deletes their logs. Estimates still know how long they took. |
| `gpuq serve` | Runs the daemon in the foreground. |
| `gpuq install` / `uninstall` | Registers the logon task and starts the daemon; removes the task and stops the background daemon. |

Ids can be shortened to any unique prefix.

gpuq's own options go before the `--`, and everything after it is the job's
command.

### `gpu_run`: without the queue

```
gpu_run -- python eval.py
```

`gpu_run` waits for the card, runs one command right there in your console, and
exits with its exit code. It has no place in the queue: it takes the next moment
the card is free, ahead of jobs that are still waiting. It never runs beside one
of gpuq's jobs, though, nor one of them beside it. Its own messages go to stderr.

## How it runs in the background

### What `gpuq install` does

> **This runs a background process.** `gpuq install` registers a Windows
> scheduled task named `gpuq` that starts `pythonw -m gpuq serve` at every
> logon. It has no window, but it does have an icon in the system tray. While it
> runs, it starts queued jobs on its own whenever the card is free.
> `gpuq uninstall` removes the task and stops the process, along with its
> status and lock files and any reservation it held between jobs. A `gpuq
> serve` you started yourself in a console is left for you to stop with
> Ctrl+C. A job the daemon started keeps running either way, and the next
> daemon takes it over. The queue and logs in `%USERPROFILE%\.gpuq` stay.

The icon is grey while nothing runs, violet while a job does, and amber when
gpuq's config is wrong. Point at it to see what is running, click it to open the
queue, and right-click it to quit gpuq until your next logon or `gpuq install`.
Windows may put it behind the `^` arrow: drag it onto the taskbar to keep it in
view. To do without it, put `"tray": false` in
[`config.json`](#arbiters) and restart the daemon.

The task runs the Python that `gpuq install` ran from. After `pipx upgrade
gpuq-cli`, restart the daemon (`gpuq uninstall`, then `gpuq install`) so it
runs the new code. A job that is running at that moment carries on, and
nothing starts beside it. Before `pipx uninstall gpuq-cli`, run `gpuq uninstall`, or
the task is left pointing at a Python that is gone.

Everything gpuq keeps (the queue, job logs, the daemon's own log) is in
`%USERPROFILE%\.gpuq`, or `GPUQ_HOME` if that is set.

### Where the queue lives

`%USERPROFILE%\.gpuq` is deliberately not under `%APPDATA%`. Windows gives a
Store-packaged app, such as the Claude desktop app and every shell its
sessions run, a private copy of any `%APPDATA%` folder the app creates. A
`gpuq add` from there would then write to a queue the daemon never sees.

## When a job starts

A job starts when every condition it sets holds:

| | |
| --- | --- |
| `--when free` | Default: as soon as the card is free. |
| `--when idle:20m` | Once nobody but gpuq has needed the card for 20 minutes. |
| `--when at:02:00` | Not before that local time (its next occurrence), or `at:2026-10-26T02:00`. |
| `--after <id>` | Once that job succeeded. If it fails or is cancelled, this one is cancelled. |
| `--now` | Without waiting for work the arbiter puts first (see below). |

`idle` and `at` combine: `--when at:01:00 --when idle:15m`.

A job that has not started can be changed:

- **`gpuq reschedule <id> --when …`** replaces its `idle` and `at` conditions,
  with the same `--when` values as `gpuq add`. `--when free` clears them. Its
  id, command, label, folder, place in the queue, `--after` and `--now` stay,
  so a `gpuq wait` already blocking on it keeps working.
- **`gpuq pause <id>`** keeps its place, and the daemon will not start it
  until `gpuq resume <id>`. Jobs behind it can still start. A job `--after` it
  keeps waiting, since its parent has not succeeded. If the job's own `--after`
  parent fails, it is cancelled like any other. An `at` time that passes during
  a pause cancels nothing: once resumed, it starts as soon as its conditions
  hold. Rescheduling a paused job leaves it paused.

All of this works only until the job starts. After that, `gpuq reschedule`,
`pause` and `cancel` change nothing: they say that the job has started and exit
with code 1, and it keeps running. To stop it, use
[`gpuq cancel --kill`](#stopping-a-running-job).

Some rules hold for every job:

- **The arbiter's own work goes first.** A job does not ask for the card while
  the arbiter has work of its own queued (with `image-studio`: platform jobs).
  Between two of gpuq's own jobs it lets the card go if such work is waiting,
  unless the job was added with `--now`.
- **Idle means nobody else needs the card.** The card counts as needed while
  the arbiter says anything other than gpuq has it. gpuq's own jobs running
  back to back do not count.
- **One job at a time, in queue order.** `gpu_run` counts too: gpuq never starts
  a job beside it. A job that is not ready does not
  hold up the ones behind it. When the next job is ready the moment one
  ends, and the arbiter granted gpuq a reservation, gpuq keeps it, so the
  program that gave up the card doesn't start up again in between. The next job
  still waits until the arbiter lets it start.
- **Nothing is killed unless you say so.** `gpuq cancel`, `pause` and
  `reschedule` only change a job that has not started. Only `gpuq cancel --kill`
  or the UI's Stop button stops a running one ([below](#stopping-a-running-job)).
  A failed job is not retried.

## Queue order and estimates

Jobs start one at a time, in queue order. Which job goes first is up to you:

| | |
| --- | --- |
| `added` | Default. First added, first run. |
| `shortest` | Shortest estimate first, so quick runs are not stuck behind long ones. Jobs without an estimate go to the back. |

`gpuq order` says which is in use, and `gpuq order shortest` or `gpuq order
added` switches. So does the switch above the queue on the page. The choice is
kept in `config.json` as `"order"`, and needs no restart. Switching puts the
waiting jobs in the new order, as if each had been added under it, which undoes
any moves made by hand. A job never goes ahead of a waiting job it runs
`--after`, in either order.

Each job can carry an estimate of how long it runs. In either order it gives
every job behind it a start time; with `shortest` it also decides the order.

- **Where an estimate comes from.** `gpuq add --estimate 20m` gives one (`1h30m`,
  `90s`, or a bare number of minutes). Without it, gpuq takes the median of the
  last 5 runs that succeeded with the same label, or failing that the same
  command. Failed runs are left out, since they often stopped early. With
  neither, the job has no estimate.
- **Where a new job goes.** With `added`, to the back. With `shortest`, ahead
  of the first job that has not started and has a longer estimate or none, so
  behind every job whose estimate is the same or shorter; one with no estimate
  goes to the back. Never ahead of a waiting job it runs `--after`, or of one
  that has started. `gpuq add` prints only the id on stdout and says where the
  job went on stderr, e.g. `gpuq: 2 of 4 in the queue, estimate 6m (median of
  5 past runs), earliest 10:52`.
- **The order shown is the order jobs start.** The daemon starts the first
  ready job in the queue at the moment the card frees up, so with `shortest` a
  short job added while the card is busy still goes first.
  `gpuq move` can still put a job anywhere. `gpuq estimate <id> <duration>`
  sets a new estimate. With `shortest`, a job that has not started takes its
  place again by it, even if it was moved by hand. On a running job it only
  changes the time shown as left.
- **Earliest starts.** For each queued job, gpuq works out the earliest time it
  could start. It goes through the queue as the daemon does, one job at a time
  with each job taking its estimate, and counts `at` and `idle` conditions and
  `--after` parents. Other programs using the card can only make a start later, so
  this is the earliest start, not a prediction. It is unknown when it depends on
  a job with no estimate, the running job included, or on a paused job.

`gpuq list`, `show` and `status` show each job's estimate, a running job's time
left, and each queued job's earliest start. The UI shows them too.

## Arbiters

An arbiter is how gpuq knows whether the card is free, who else needs it, and
what goes ahead of its own jobs. There are four:

| | |
| --- | --- |
| `nvidia-smi` | Default. The card is free while its memory used is under 4 GiB (`free_below_mib`). Nothing is reserved and nobody is asked, so gpuq looks again before every job. It reads card 0. If nvidia-smi gives no reading, the card counts as free, and the UI says so. |
| `comfyui` | A [ComfyUI](https://github.com/comfyanonymous/ComfyUI) server, by its HTTP API. gpuq waits while it runs prompts, and once it is idle asks it to unload its models (`POST /free`) before every job, then starts the job when they are gone. Newer ComfyUI doesn't report models it keeps outside torch, so gpuq asks every time. ComfyUI can't be paused, so a prompt queued there while gpuq's job runs loads its models beside the job. When ComfyUI isn't running, it counts as free. |
| `image-studio` | For the companion app of Image Studio, my own image generation platform, which can hand the card over when asked. You only need it if you run that app, but it shows how a program can [make room for gpuq](https://github.com/BenDLH/gpuq/blob/main/docs/arbiters.md). gpuq asks the companion for the card, which pauses its image jobs and stops its inference container before granting it. Its queued platform jobs go first. With no companion running, the card's memory decides, as with `nvidia-smi`. |
| `none` | The card always counts as free: the queue, conditions and estimates without watching the GPU. |

To change it, create the file `%USERPROFILE%\.gpuq\config.json`, and its folder
if you haven't run gpuq yet. `gpuq status` says whether it works. **For ComfyUI**,
together with anything else that uses the card:

```json
{"arbiter": ["comfyui", "nvidia-smi"]}
```

A job starts once every arbiter in the list lets it, and the card shows what
each one says. Each sees only its own program: `comfyui` alone doesn't notice
anything else on the card, which is why `nvidia-smi` is in the list too. gpuq
looks for ComfyUI at `http://127.0.0.1:8188`. ComfyUI Desktop listens on 8000,
so give it the address:

```json
{"arbiter": ["comfyui", "nvidia-smi"], "comfyui": {"url": "http://127.0.0.1:8000"}}
```

**If you keep a local model loaded** (Ollama, LM Studio, llama.cpp), set how much
memory may be in use to more than the model holds, if your jobs fit beside it.
`nvidia-smi` shows what it holds:

```json
{"free_below_mib": 6000}
```

Every setting is optional. The daemon reads the file when it starts, so
restart it after a change (`gpuq uninstall`, then `gpuq install`), except for
`order`, which `gpuq order` and the page change for you. `gpuq add`
and the rest read it each time. The environment variable `GPUQ_ARBITER` overrides
the arbiter for one process, for trying one out with `gpuq serve` in a console
(PowerShell: `$env:GPUQ_ARBITER = "comfyui,nvidia-smi"; gpuq serve`). A file gpuq cannot
use (bad JSON, an unknown arbiter or setting) does not stop the daemon: it
starts no job, and each queued job, `gpuq status` and the UI say what is
wrong.

`gpuq status`, `gpu_run --status` and the UI show which arbiter is in use, and
what it says about the card.

## Running jobs

- **Several cards.** gpuq watches card 0, as `nvidia-smi` numbers them, and never
  runs jobs side by side on different cards. A job sees every card, so keep it to
  one with `--env CUDA_VISIBLE_DEVICES=0`, or set that for your Windows user.
- **Where and how.** A job runs in the folder it was added from (or
  `--cwd`), with `GPU_RESERVATION_ID` and `GPUQ_JOB_ID` set. Its output goes to
  its own log.
- **Labelling containers** (`image-studio`). A `docker run` job gets the
  reservation's label. A script that starts containers itself should label
  them `--label image-studio.gpu-reservation=$GPU_RESERVATION_ID`, so the
  companion does not also count them as another program. Run containers
  attached (no `-d`): the card is released when the command returns.
- **Python environments.** A job uses the venv or conda environment that was
  active in the shell you added it from, so `python` means the same as it did
  there. `gpuq show <id>` says which.
- **Your shell's other variables** don't reach the job unless you pass them, as
  they may hold secrets. The rest of its environment is the daemon's: your
  Windows user's variables, as they were when it started. So a job doesn't see
  an `HF_HOME` or `WANDB_API_KEY` you set only in the shell. Pass each with
  `--env`, before the `--`:

  ```
  gpuq add --env WANDB_API_KEY --env CUDA_LAUNCH_BLOCKING=1 -- python train.py
  ```

  `gpuq show` lists the names, and nothing in gpuq shows the values. They stand
  unencrypted in the queue file in your user folder until the job ends, and are
  then erased. Don't put a key in the command itself: commands are kept, logged
  and shown on the page. The same goes for `--env NAME=VALUE` in a terminal that
  keeps its history.
- **Bash scripts.** For a bash script, use Git's launcher `C:\Program Files\Git\bin\bash.exe`,
  which puts Git's tools on `PATH` itself. `Git\usr\bin\bash.exe` run
  directly finds no `date`, `rm` or `cat`, unless it runs as a login shell
  (`-l`).
- **If the daemon stops,** a running job keeps going. The next daemon takes it
  over: nothing starts beside it, and its end and exit code are recorded as
  usual. Only a job that ended while no daemon ran is marked `interrupted`,
  as nobody saw how it ended. It is not started again. With `image-studio`, the
  old reservation expires 60 s after the daemon stopped, and the companion
  treats a container started under it as another program.

## Stopping a running job

`gpuq cancel --kill <id>` asks the daemon to stop a running job, waits up to
30 s for it to end, and prints `<id> stopped`. The UI's Stop button on the
running job does the same. The daemon owns the process, so it does the
stopping, within a couple of seconds:

- **Containers first.** It kills every container labelled `gpuq.job=<id>`.
  A job's own `docker run` gets that label from gpuq. A script that starts
  containers itself should add `--label gpuq.job=$GPUQ_JOB_ID`: killing an
  attached `docker run` only ends the client, and the container would keep the
  card.
- **Then the process tree.** `taskkill /T /F` ends the job's process and
  every process it started that is still attached to it.
- **It is recorded `cancelled`**, with its exit code and `stopped: …` as the
  reason, and a `stopping:` line in its log. `gpuq wait` exits 3 for it, and
  jobs `--after` it are cancelled. A job that ends on its own before the kill
  keeps its own end.

Without `--kill`, `gpuq cancel` leaves a running job alone and says so. With no
daemon running, nothing can stop it, and `gpuq cancel --kill` says that too.
The kill is immediate: a job that should save a checkpoint first needs to do
that on its own schedule.

## Open it from other devices

### With Tailscale

[Tailscale](https://tailscale.com) puts your own devices on a private network.
Its Serve feature gives the page an HTTPS address that only devices on that
network can open, while gpuq itself stays on `127.0.0.1`.

1. **Install Tailscale** on this PC and on the other device, and sign in to
   the same account on both.
2. **Give the page an address.** On this PC, in PowerShell:

   ```powershell
   & "C:\Program Files\Tailscale\tailscale.exe" serve --bg --https=8443 http://127.0.0.1:47823
   ```

   It prints the address, such as `https://my-pc.tail1234.ts.net:8443`. The
   first time, it may give you a link to turn on HTTPS for your network. The
   address stays across restarts.
3. **Tell gpuq to answer there,** with your own address:

   ```powershell
   Add-Content "$env:USERPROFILE\.gpuq\ui_hosts" "my-pc.tail1234.ts.net:8443"
   ```

4. **Pair the device.** Run `gpuq pair` on this PC, or press **Devices → Add a
   device** on the page. On the other device, open the address and enter the
   code. It works once, for two minutes, and five wrong tries end it.

The device keeps its key, so from then on you only open the address. To take
the address down again:

```powershell
& "C:\Program Files\Tailscale\tailscale.exe" serve --https=8443 off
```

**Devices** on the page, or `gpuq devices`, lists the paired devices and can
revoke any of them.

### With another proxy

Any other HTTP proxy works the same way: point it at `http://127.0.0.1:47823`,
add its address to `~\.gpuq\ui_hosts` (one per line, as the address bar shows
it), and pair.

- **It must add an `X-Forwarded-For` header.** That is how gpuq knows that a
  request came from another device and needs a key. nginx only does it when told
  to.
- **Never forward the bare TCP port** (`tailscale serve --tcp`, `netsh
  portproxy`). Requests then look local, and anyone who reaches the port can use
  the page without a key.

## Troubleshooting

- **Still waiting?** The job's note in `gpuq list` says for what. By default the
  card counts as free when less than 4 GiB of its memory is in use.
- **You use ComfyUI?** It keeps its models loaded, so the card never looks free.
  Tell gpuq to ask it to unload them: see [Arbiters](#arbiters).
- **You keep a local model loaded?** An LLM server such as Ollama, LM Studio or
  llama.cpp holding more than 4 GiB has the same effect. Either unload it, or
  raise `free_below_mib` ([Arbiters](#arbiters)) above what it holds, if your
  jobs fit in the memory that is left beside it.
- **`gpuq` or `pipx` is not found?** The terminal, or the agent's app, was open
  before pipx put its folder on `PATH`. Restart it, or until then use
  `py -m pipx` and `%USERPROFILE%\.local\bin\gpuq.exe`.
- **"An Application Control policy has blocked this file"?** That is Windows'
  Smart App Control, which blocks the small `gpuq.exe` that pip makes. Install
  with `py -m pip install gpuq-cli` and write `py -m gpuq` instead of `gpuq`, and
  `py -m gpuq.gpu_run` instead of `gpu_run`.
- **Only trying it out?** Skip `gpuq install`. Run `gpuq serve` in a console of
  its own, and stop it with Ctrl+C.

## Tests

```
python -m unittest discover -s tests
```

## License

MIT, see [LICENSE](https://github.com/BenDLH/gpuq/blob/main/LICENSE).
