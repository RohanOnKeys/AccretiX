<!-- Copyright (c) 2026 TheHPXProject

     SPDX-License-Identifier: BSL-1.0
     Distributed under the Boost Software License, Version 1.0. (See accompanying
     file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt) -->

# The KV store

The design of AccretiX's KV store (2026-12-24), the component behind the KV backup of `PLAN.md`, section 5.3. It joins two needs:

- caches of more conversations than the engine has sequences for (see [model-sessions.md](model-sessions.md)), and
- a backup of the model's KV cache for when the model's locality is lost.

## Who does what

- **The KV store** is a component on the host. It holds the parts of **every conversation from its first turn**, and like every component of AccretiX it is migratable (`named_target(where, find_root_locality())`). It is both where a cache goes when it loses its sequence, and the backup when the model's locality is lost.
- **The engine only produces parts.** After each step it exports what the step added: the copy out of the cache runs on the engine's task, and building and sending the part runs on another HPX task. The export is InferX's `export_range`, [RohanOnKeys/llama.cpp#1](https://github.com/RohanOnKeys/llama.cpp/pull/1). For each session the engine remembers how far it has exported.
- **The model component restores.** The engine reports each eviction, and whether the store has the whole conversation (`evict_sink`); without it, the conversation is prefilled again. On the next request of an evicted conversation, the model component:
  1. fetches the conversation's parts from the store;
  2. imports them (`import_parts`, which checks all parts first and then loads them in one step);
  3. submits the request.
- **A restored cache is the same byte for byte** (InferX: 120 of 120 rebuilt states), so the answers are those of a kept cache. Prefilling again after an eviction would change the batch shape and, with Q4_K weights, the logits.

## Import or compute again

Importing a conversation isn't always the faster way: on the Tensix cores prompts are fast, and the link between the card and the host can be slow. With `--model-kv-restore=fastest`, the default, the model chooses for each conversation, after an eviction as well as after the loss of the model before it:

- **What it measures:** the time of its imports for each token, from the request to the store until the cache is there, and the time of the engine's steps for each token of a prompt. Older measurements count less and less (`kv_costs`). Both contain what else goes on at the time.
- **What it compares:** the import of all tokens of the prompt with the computation of those that it doesn't have. With `--model-shared-prefixes` it has the beginning that the prompt shares with the last one of the same kind of agent.
- **As long as one of the times is unknown, it imports.** Until the first import is measured, only one runs at a time, so that the choice is there for the second one, also if a new model needs all conversations at once.
- **The next model starts with these times.** The model sends them to the store with each part, and the store gives them to the model that claims it next.
- **It tries again:** while conversations are computed again, no import is measured. With each of them the model takes imports for 5 % faster than before, until it tries one. If that takes twice as long as computing, it is tried again after 14 conversations.

A conversation that is computed again is also sent to the store again, from its beginning. That goes on in the background and isn't part of the comparison.

Computing a conversation again can change its next answers, see above. For runs that have to give the same tokens each time, `--model-kv-restore=import` always imports; `compute` never does, to compare the two.

## Trims

Reusing the longest common prefix trims what the engine kept past `matched`, but leaves the cache of `[0, matched)` unchanged, so the store's parts of that range stay right. Each part carries `from` and a hash of the session's tokens before `from`. On an append whose hash matches, the store cuts the session back to `from` first. The engine's next part then starts at the kept prefix ([llama.cpp#9](https://github.com/TheHPXProject/llama.cpp/pull/9), [AccretiX#17](https://github.com/TheHPXProject/AccretiX/pull/17)).

## Rows and tiles

llama.cpp's cache has a row of numbers for each token. The Tensix cores keep theirs in tiles of 32 x 32 numbers, so a part with rows has to be converted twice, once on its way to the store and once on its way back, by the cores of the card's node. A part can therefore also have the tiles as they are (`session_kv_layout::tile`):

- **The store keeps the parts as they come.** Appending, cutting back and checkpoints work the same way with both.
- **It converts only when a model asks for the other layout** (`parts(session_id, layout)`), for instance if the model goes on without the card. The conversion runs on the host, outside the store's lock: about 0.5 s for 1056 tokens of Qwen3-4B on one core. It rounds, as the rows have F16 and the tiles BF16 numbers; without it a restored cache is the same byte for byte.
- **A part with tiles has whole rows of tiles, 32 tokens each,** also if it begins or ends inside one. Two parts can therefore share a row of tiles; the later part's counts. `from` and `to` stay exact.
- **All parts of a conversation have the same layout.** The store refuses a part with another one, and the engine then sends the conversation from its beginning.

## Order and stale writers

- HPX doesn't order the actions sent to one component. So the engine sends a session's next part only after the previous one has arrived (a chain of futures per session, [llama.cpp#8](https://github.com/TheHPXProject/llama.cpp/pull/8)); the model's `part_sink` returns the future of `add_part`. Parts of different sessions go in parallel.
- InferX's owner epochs carry over ([AccretiX#33](https://github.com/TheHPXProject/AccretiX/pull/33)): each model instance claims the store and gets a higher epoch, and the store takes parts and erases only from the current one. A model locality that was replaced but is still running can't overwrite the new owner's parts. An erase fences the conversation until the next claim, so a part that arrives after the final answer is refused.

## After a lost hub

The model knows a conversation by its kind, its number and its question. A hub that replaces a lost one is asked the questions without an answer again; each keeps its number (its index), so the new hub's model finds their parts in the store, imports them before their first request, and erases them on their answers ([AccretiX#33](https://github.com/TheHPXProject/AccretiX/pull/33)).

## On the state locality

With `--state-locality` ([AccretiX#20](https://github.com/TheHPXProject/AccretiX/issues/20)), the store lives on a locality of its own on the host, the state locality, so that a failure in it can't take down locality 0. Locality 0 starts that locality (one without agents), creates the store there and watches it (`state_locality`). Once it is gone, locality 0 creates a new store on a new locality, from the last [checkpoint](#checkpoints) if there is one, otherwise empty, and gives it to the model (`model::use_kv_store`), which claims it and sends its parts there from then on; it reads the current store at each send, import and erasure. If the new store lacks something of a session before the next part, it refuses that part, and the engine sends the session from its beginning with the part after it. A conversation the new store can't import yet is prefilled, which can change its next answers (see above: prefill changes the batch shape and, with Q4_K weights, the logits); what is lost besides is the time of the imports. Until the loss is noticed, the parts of a session wait behind its failed send, without holding up a step; an import or an erasure that was under way waits as long. A model created later gets the current store. `--kill-after=state:<n>` kills the state locality for tests, with `--model-locality` or `--hub-locality`. With `--hub-locality`, the conversation store lives on the same locality (see the README), and the hub gets a new one in the same way. `--checkpoint-dir` applies to both.

## Checkpoints

With `--checkpoint-dir` ([AccretiX#69](https://github.com/TheHPXProject/AccretiX/issues/69)), the state locality writes the store to that directory from time to time (`--checkpoint-every`). It uses HPX's checkpoints of a component, `save_checkpoint_to_file` and `restore_checkpoint_from_file` with the store's client.

- **Each part is written once.** The conversations have some 100 MB each, so a checkpoint has only the list of their parts. The parts are files of their own in `kv-parts`, named by their checksums. A checkpoint writes those that aren't there yet: with each step of a conversation, the part of that step.
- **The model doesn't wait for the files.** The parts in the store don't change, so a checkpoint takes references to them under the store's lock, and writes them without it.
- **A checkpoint is always complete.** A part is written under another name and then renamed, and so is the list, after its parts. Files of parts that the new list doesn't have are deleted after that.
- **Restoring checks each part** as if the model had sent it. A conversation ends before the first part that is missing or damaged; the model computes the rest again.
- The restored store keeps the owner epoch, so the next claim gets a higher one than any before the checkpoint.

If the state locality is lost, the next store is created from the last checkpoint of the run:

- **What has happened since** is missing in it. The engine sends a session again if a part is missing, see above, and prefills what it can't import.
- **What has ended since** is still in it. The model that got the store tells it to forget those conversations. If the model is lost as well, they stay until the program ends; that costs memory only.
- **A session can be longer than its conversation** in the checkpoint, for instance if the hub goes on from an earlier step. The engine then keeps what both have in common, and prefills the rest.
- If the checkpoint can't be read, the next store is empty.

This helps if the model is lost together with the state locality, or soon after it. In two runs each with Qwen3-4B on the CPU and 12 questions, both killed after 5 or 7 answers, the new model imported 1 to 3 conversations (759 to 2441 tokens) with a checkpoint every second, and none without checkpoints. All answers were right. The whole runs took 254 to 261 s with and 253 to 277 s without checkpoints, so what the import saves is hardly more than the runs differ anyway.

A new run doesn't start from the checkpoints yet.

Measured with synthetic parts of Qwen3-4B's size (147456 bytes a token) on one node of a cluster, medians of 7 but for the first and the last line, which are single runs:

| | local disk | NFS |
|---|---|---|
| the first checkpoint, 4 conversations of 700 tokens, 413 MB | 282 ms | 545 ms |
| one turn of 80 tokens more, 11.8 MB | 8.1 ms | 20.3 ms |
| nothing new | 0.25 ms | 1.54 ms |
| the model adds a turn: alone, during a checkpoint | 15.2 ms, 15.2 ms | 15.2 ms, 15.2 ms |
| restoring 743 MB | 1.26 s | 1.84 s |

## Memory

- With Qwen3-4B a token takes 144 KiB of cache. A conversation of 750 to 1300 tokens is therefore 105 to 183 MiB, and 30 of them are 3.1 to 5.4 GiB.
- A migration of the store moves all of it through serialization. What that costs is still to be measured.

## The link between the model and the store

These numbers are computed, not measured.

- With the model and the store both on the host, the parts stay on one machine.
- With the model on a node of the card, appends go from the node to the host and restores come back. Over TCP, at 368 Mbit/s from a node to the host:
  - a turn of 12 MB takes 0.26 s, in the background;
  - a restore of 750 to 1300 tokens takes 2.4 to 4.2 s, during which the request waits.
- That restore time is the case for the parcelport between the host and the card over PCIe, without the TCP stack ([hpx-blackhole-modules#40](https://github.com/TheHPXProject/hpx-blackhole-modules/pull/40)).

## What is done, and what is open

Done:

1. InferX's range export on `hpx-engine`, tested with the CPU and with the emulated Tensix backend.
2. The engine: an export after each step in two stages, how far each session is exported, and a hook for each part ([llama.cpp#7](https://github.com/TheHPXProject/llama.cpp/pull/7) to [#9](https://github.com/TheHPXProject/llama.cpp/pull/9)).
3. The parts: the cut on append when the hash matches.
4. AccretiX:
   - the KV store component ([AccretiX#17](https://github.com/TheHPXProject/AccretiX/pull/17));
   - the model using it: parts to the store, owner epochs, the import of conversations it doesn't know ([AccretiX#33](https://github.com/TheHPXProject/AccretiX/pull/33));
   - evictions from one shared cache to the store and imports back at the next turn ([llama.cpp#12](https://github.com/TheHPXProject/llama.cpp/pull/12), [AccretiX#38](https://github.com/TheHPXProject/AccretiX/pull/38)); `heat.txt` with 8192 cells, more conversations than fit at once, 30 of 30;
   - the store on the state locality ([AccretiX#52](https://github.com/TheHPXProject/AccretiX/pull/52)).

Open: runs of `mixed.txt` with more conversations than fit, and a migration of the store during a run.
