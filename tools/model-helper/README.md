# Continuo model helper

The model helper loads model files of Continuo's source list (`workflows/model-sources.json`) into a ComfyUI models
folder on the computer where ComfyUI runs, for a Continuo on another computer. Continuo asks for a file by its key and
says which sha256 and size it expects. The helper takes the address, the folder, the name, the size and the sha256 only
from its own copy of the source list, loads the file with `generation/model_fetch.py` from the same checkout, checks it
and puts it in place without replacing a file that is there.

It is one Python file with the standard library only. Nothing installs or starts it: the person who runs the ComfyUI
computer (the operator) starts it by hand and ends it with Ctrl+C.

## Start

Run it from a checkout of this repository, with the Python that runs ComfyUI:

```
python tools/model-helper/continuo_model_helper.py serve --models /home/artist/ComfyUI/models
```

- `--models` is ComfyUI's models folder. The helper does not start when it holds none of ComfyUI's model folders.
- `--port` is the port on 127.0.0.1 (default 8190). When another program has it, `serve` says so and does not start. The
  helper listens on 127.0.0.1 only; there is no option for another address.
- `--max-bytes` is the most this run writes (default `100GB`, 100 000 000 000 bytes). Every byte written to a part
  counts, a retry and a restart from zero too. A start books the whole file and is refused with `limit` when the booking
  does not fit. The count starts at zero with each run.
- `--state` is the folder for pairings and keys. The default is `%LOCALAPPDATA%\continuo-model-helper` on Windows,
  `~/Library/Application Support/continuo-model-helper` on macOS and `$XDG_STATE_HOME/continuo-model-helper` (else
  `~/.local/state/continuo-model-helper`) elsewhere. Its files have mode 600; a folder the helper makes has mode 700 (on
  Windows the inherited permissions of its parent, for the default folder the user's profile). A folder that is there
  keeps its mode; `serve`, `pair` and `revoke` refuse it when it belongs to another account or when group or others can
  write to it, as someone else could then put a pairing of their own in it. The message names the folder and what to do.
  On Linux and macOS a file in it is not used when it belongs to another account, when group or others can write to it, or
  when it is a link, a second name of another file or no plain file: one put there while the folder was open to others is
  still there when its mode is mended. The command that needs it names the file to remove.
  Permissions on Windows, access lists on macOS and the folders above it are not checked: choose a folder that only your
  account can write to, in one that only you or the system can write to. Anything that runs as your account can read the
  keys. One state folder has one `serve` at a time.

At start the console shows the helper id, the models folder, the address, the source list and how many of its files are
offered (pinned, not gated, `.safetensors`), the limit and the paired clients. Then it prints one line for each call it
reads whole: time, client, call, file key and answer code. It never prints a key, a session key, a signature or a request
body. The console is written by a thread of its own, so a paused console (text selected in a Windows console) holds no
request or transfer; while it is paused, at most 10 000 lines wait and later ones are dropped. With the output in a file,
a character that its encoding does not have is written as its code: on Windows with a Western code page, `Ł` in a path
is `\u0141`.

## Pairing

Pair each Continuo once:

```
$ python tools/model-helper/continuo_model_helper.py pair --name workstation
Pairing key for "workstation" (shown once, valid until revoked):
  7QK4-M2ZD-9TXA-HV3P-W6RN-B8YC
Helper id: 4f1c9a2e
```

The key is 24 characters of Crockford base32 (120 random bits; dashes, spaces and case do not matter). It is shown once
and kept only in the state folder. Hand it to the person in a way you trust; they enter it in Continuo's Download dialog
and compare the helper id with the one shown here. The Continuo side, with this field in the Download dialog, is not there
yet; it comes with the second pull request.

The first session of a pairing binds it to the engine Continuo names (ComfyUI's address there) and to the models folder of
this `serve`. A session for another engine, or under a `serve` with another `--models`, is refused with `engine_changed`;
pair again to bind anew. A new `pair --name workstation` makes a new pairing and ends the old one.

- `clients` lists the pairings and their bindings (never a key).
- `revoke workstation` removes the pairing. A running `serve` reads the pairing file on every call and once a second: the
  sessions of that pairing end, its transfer stops at its next block (on a stalled connection after at most about 60 s),
  the part stays, and the transfer keeps its booking until it has really stopped.
- `parts --models <folder>` lists the parts of offered files that interrupted loads left in the models folder, with their
  size. Nothing removes them: the next start of that file goes on from its part, and the whole file is checked again.

## Tunnel

Continuo reaches the helper only through a tunnel the person sets up; the helper and Continuo never start one. With SSH,
on the computer that runs Continuo:

```
ssh -N -L 127.0.0.1:18190:127.0.0.1:8190 artist@comfyui-computer
```

Continuo's helper address is then `127.0.0.1:18190`. Plain HTTP stays on 127.0.0.1 at both ends. The tunnel protects the
way between the two computers; the signed calls tell Continuo that it talks to the paired helper and not to another
program that took the local port first.

## What the helper never does

- Take an address, a folder, a name or a path from a caller. A file is named by its key in the source list, which is
  never split, joined or used as a path.
- Listen on another address than 127.0.0.1.
- Fetch from anywhere but Hugging Face at the pinned address, or fetch a gated file (it holds no token).
- Offer a file type that can carry code when ComfyUI loads it: only `.safetensors`.
- Replace a file under the final name. A file that is there before a start is left as it is, also when its size is
  another, and the helper does not hash it.
- Remove a name it did not just see to hold the file it wrote. Two things are taken over as `generation/model_fetch.py`
  does for a local download: a part that is there from before is the part to go on from (and is removed when the whole
  file fails its sha256), and a lock file left by a process that ended is used again. A file that another program puts
  under the part name during a load can end up under the final name; the load then ends with `changed` and leaves it.
- Start a load when a link or junction is below the folder of a kind where a subfolder of the file would be (`loras`
  and the like may themselves be links you set up). A link another program makes there after that look is followed when
  the subfolder is made, as it is for a local download.
- Install anything, change ComfyUI, its settings or its folders, or change its own source list over the network.
- Print or log a key, a session key or a signature.

## Protocol (`continuo-model-helper/1`)

Bodies are JSON, at most 4 KB, with exactly the named fields. HMAC is HMAC-SHA256 in hex; `key` is the pairing key as 24
upper-case characters.

One request per connection. `serve` takes up to 512 connections at a time, and no more than a quarter of the files it may
open (it raises its own limit toward 2 048 where the system allows; the console shows the number at start). At that cap
a new connection ends the oldest one that is still sending its request, never one that is being answered. A request's
head and body must arrive within 10 s, however slowly they come, and hold at most 16 KB; otherwise the connection ends
with no answer and no console line.
When the system cannot read the pairing file for a moment (no free file handle and the like), no session ends: calls
get the unsigned `503 try_again` and use no `seq` (a start that meets it under its lock gets it signed). A pairing file
whose content cannot be read, that the helper may not read, or that it does not use (see `--state`), ends every session
and stops every transfer as a revoke does: at its next block, with the part kept. Nothing starts until the file can be
read. A job stopped so keeps its record, so its client finds it `stopped` then.

1. `GET /v1/hello`: `{"protocol", "challenge", "expires_in": 60}`. A challenge counts once.
2. `POST /v1/session` with `X-CMH-Signature: HMAC(key, "POST /v1/session\n" + body)` and the body `{"client", "challenge",
   "client_nonce", "catalog_sha256", "engine"}` plus an optional `"replaces": "s_..."` (the session this one replaces).
   The answer `{"helper", "session", "next_seq", "expires_in", "client_nonce", "catalog"}` is signed with
   `HMAC(key, status + "\n" + body)`; so is `409 engine_changed`, which carries the request's `client_nonce`. An unknown
   client, a revoked pairing and a wrong signature all get the same unsigned `401 not_paired`; more than five wrong ones
   within a minute get `429`, a correctly signed one never does.
   A pairing has at most 8 sessions; the oldest ends when a ninth starts. A session ends after 15 minutes without a call.
3. Every later call carries `X-CMH-Session`, `X-CMH-Seq` (the next number of that session) and
   `X-CMH-Signature: HMAC(session_key, method + " " + path + "\n" + seq + "\n" + body)`, with
   `session_key = HMAC(key, "session\n" + challenge + "\n" + client_nonce)` as raw bytes. Each answer is signed with
   `HMAC(session_key, status + "\n" + seq + "\n" + body)`. A call with an unknown session, another seq or a wrong
   signature gets the fixed, unsigned `401 no_session`. An unsigned answer is no answer.

Calls of a session:

- `POST /v1/check` `{"files": [{"file", "sha256", "bytes"}, ...]}`: per file the first that applies of the codes
  `unknown_file`, `catalog_mismatch` (with the helper's `sha256` and `bytes`), `not_offered` (with `reason`: `no_source`,
  `gated`, `no_check`, `name`, `suffix`), `no_folder`, `link`, then the states `running` (with `job`, a transfer of this
  pairing), `busy` (a transfer of another pairing), `present` (with `bytes` and `expected_bytes`), `partial` (with
  `part_bytes`), `can`.
- `POST /v1/downloads` `{"file", "sha256", "bytes", "start_id"}` starts a file. `start_id` is 22 base64url characters that
  Continuo makes for each start and keeps until it has the end of the job. In this order, under one lock: the pairing is
  read again from the pairing file; a `start_id` of this pairing that this run confirmed answers `200` with that job and
  `"recovered": true` (another file under it: `409 start_id_reused`); then `404 unknown_file`, `409 catalog_mismatch`,
  `409 not_offered`, `409 no_folder` or `link`, `409 exists` (with `bytes` and `expected_bytes`), `409 busy` (one transfer
  at a time; with `job` only when it is this pairing's), `409 limit` (with `max_bytes`, `written_bytes`, `reserved_bytes`,
  `need_bytes`), `507 disk_space`; else the file is booked and `202` answers the new job with `"recovered": false`
  (`503 no_thread` when no thread can be started for it; then nothing stays booked).
- `GET /v1/downloads/<job>`: `{"job", "start_id", "file", "state", "bytes", "done_bytes"}`; the state is `running`
  (with `checking_bytes` while the file is read back), `done` (with `"checked": "sha256"` and `sha256`), `failed` (with
  the `code` of `model_fetch.py`, or `limit` or `internal` of the helper) or `stopped`. Only the pairing that started a
  job reads it; for any other it is `404 unknown_job`, the answer for an id that does not exist.
- `POST /v1/downloads/<job>/stop`: the job's state once it has ended, or `stopping` when it has not within 5 s.

**Finding a job again.** A start whose answer was lost (the tunnel dropped) is found again in the same run: the same
pairing sends the same start with the same `start_id`, from a new session, and gets `200`, `"recovered": true` and that
job, with no second check, booking or transfer. A held-up request of the replaced session is refused. The helper knows a
`start_id` only in the run that confirmed it, and only for the last 100 finished jobs of a pairing. After a restart of
`serve`, or once a finished job's record is gone, the same `start_id` is not recognized: the start is a new start
(`"recovered": false`). It goes on from the part, or it is refused with `exists` when the file is already in place. A file
under the final name is never replaced, in either case.
