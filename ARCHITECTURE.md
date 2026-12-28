# Architecture: OCR Pipeline Orchestrator

> Measured with 50 PDFs of 20 pages at once, in Docker on an Apple M4 Pro. Details: `README.md`.

The pipeline turns PDFs and image sets into structured pages: text, blocks with boxes, reading order, tables, key-value pairs and block hierarchy. The unit of work is the page.

## 1. Overview

```mermaid
flowchart LR
  C([Client])
  subgraph API["api"]
    U[Upload]
    S[SSE stream]
  end
  F[/"File system<br/>uploaded PDFs and images"/]
  DB[("SQLite<br/>jobs, pages<br/>results<br/>events")]
  subgraph W["worker"]
    L["1. Layout stage"]
    V["2. VLM stage"]
  end
  subgraph MM["mock-models"]
    ML["Layout model<br/>50 ms, 100 req/s"]
    MV["VLM<br/>1.5-3 s, 10 req/s"]
  end
  C -->|PDF or images| U
  S -->|final pages| C
  U -->|file| F
  U -->|new job| DB
  DB -->|events| S
  F -->|"pages, one at a time"| W
  DB <-->|"page states, blocks, text"| W
  L -->|blocks| V
  L <--> ML
  V <--> MV
```

The API is async: an upload returns a job ID, and the client opens that job's SSE stream to get its pages.

Every page goes through layout, then one VLM call that takes the full page image and layout blocks and returns text per block. The VLM is the bottleneck at 9.5 calls/s: 1,000 pages took 120 s.

**Against the brief's targets:**

- **Peak memory:** 327 to 342 MB for `api` and `worker`, without the mock (target 500 MB).
- **Failed jobs during 429s:** none, because a 429 never counts as a failed attempt.
- **50-node tree comparison:** 9 ms through `/evaluate`, or 31 ms for the slowest shape we found (target 100 ms).
- **First event on the stream:** 38 to 77 ms after the job is saved (target 200 ms), 281 ms on a busy machine, and once 287 ms, unexplained. It carries the page count, as the VLM needs 1.5 to 3 s.

## 2. Queue and state machine

```mermaid
stateDiagram-v2
  direction LR
  [*] --> waiting_layout
  waiting_layout --> waiting_vlm: layout ok
  waiting_layout --> failed: 8 failed attempts, or page refused
  waiting_vlm --> done: VLM ok
  waiting_vlm --> degraded: 3 failed attempts, page refused, or VLM down over 2 min
```

A new job first waits for the worker to count its pages, which creates one row per page. A queue is the set of page rows in one state, so the backlog sits on disk. `degraded` pages keep their layout result without text and get a lable of low confidence. `failed` pages carry an error, and the rest of the job continues. If the file itself cannot be read, the client gets a `job_failed` event.

- **One transaction per state change.** It saves the result, the new state and the event together, and only if the page is still in the expected state. Late or duplicate responses are dropped.
- **No "running" state.** After a SIGKILL, interrupted pages are still queued and finished pages are never redone. A file lock stops a second worker from processing the same pages.
- **Retries do not hold a slot.** The page returns to its queue with a "not before" time.
- **No first come, first serve** The queue is ordered by page number, then job age, so all first pages run before all second pages. In a simulation, a 1-page job uploaded behind 1,000 pages took 2 s instead of 88 s with first come, first served. The cost: a 100-page job during a 2-minute stream of 1-page jobs took 127 s instead of 14 s.

## 3. Backpressure

```mermaid
flowchart LR
  Q[("Queue<br/>on disk")] --> SL["Free slot?<br/>VLM: 30"]
  SL --> R[Render<br/>one page]
  R --> T["Token bucket<br/>VLM: 9.5/s"]
  T --> M[Model API]
  M -->|ok| OK[Save result]
  M -->|"429 or slow"| H["Halve the rate,<br/>then +5% per second"]
  H -.-> T
  M -->|error or timeout| B["Back off,<br/>use up an attempt"]
  B -.-> Q
```

Layout and the VLM have separate controls, so a struggling VLM does not slow layout. When one slows down, its backlog grows on disk. With 200 unfinished jobs, new uploads get a 429.

- **Layout:** 95/s with a burst of 5. 20 calls in flight.
- **VLM:** 9.5/s with a burst of 1. 30 calls in flight, because 9.5/s × 3 s is about 29.
- **Slow** means the last 20 calls since a rate cut took over 150 ms (layout) or 4.5 s (VLM) on average.
- **The rate is halved** at most once per second for 429s and once every 5 s for slow calls. After a 429, sending also pauses for the API's `Retry-After`, up to 60 s.
- **A 429 does not use up an attempt.** Errors and timeouts do, after a growing delay. Any other 4xx ends the page: `failed` in layout, `degraded` in VLM.
- **The token is taken right before sending,** because rendering time varies and would bunch calls up.

**Circuit breaker (VLM only):** it opens when half of the last 10 to 20 calls failed, not counting refused pages (400, 413, 422). Then it tests one page every 10 s. Pages wait, and become `degraded` after 2 minutes.

**An outage does not use up the waiting pages' attempts.** They stay in the queue as they are, and a test call that fails because the VLM is down costs its page nothing. The test page is picked at random from the first 20, so one bad page cannot keep the breaker open. Only calls made before it opens count as failed attempts, so a short outage can still cost a few pages their text.

## 4. Memory limits

- **Rendering:** 2 processes, one page each. Measured per page: 16 MB for an A4 PDF page, 77 MB for a 600 DPI scan in a PDF, and up to 192 MB for an image file. Images over 64 MB as pixels are refused (JPEGs are decoded smaller if possible), but converting and resizing need further copies.
- **Known gap:** two large images at once, such as A4 colour PNGs at 400 DPI, can exceed the `worker`'s limit. Linux then kills a render process. The page is retried, but can end `degraded` or `failed`.
- **Model calls:** 20 layout and 30 VLM slots, each holding one JPEG of at most 2 MB.
- **Queue and streams:** page numbers in the queue, one small batch per stream.
- **`/evaluate`:** at most 25,000 pages, blocks and key-value pairs per request, and 60 MB to score it.

Hard limits: `api` 200 MB, `worker` 300 MB. Unsynced file data counts, so uploads sync every 1 MB.

## 5. Streaming and crash recovery

**Streaming.** Each page is sent over SSE as soon as its final result is saved, so pages arrive out of order.

- **Putting pages in order:** the first event is the "stream header", with the page count and the buffer window: `in_order_through` (all pages up to here are final) and `highest_finished`. Every page event carries both again, plus `seq`, a counter without gaps. The client shows pages up to `in_order_through` and holds only finished pages after it. `degraded` and `failed` pages count as final, so they never hold up the rest.
- **Reconnecting:** the client sends its last `seq` as `Last-Event-ID` and gets every event after it. Events are stored with the results, so a new client can also replay a whole job.
- **Slow clients block nobody.** A stream reads its next 10 events only when the client has taken the last ones. One database query every 20 ms serves all open streams.

**Crash recovery.** All state is on disk, so a restart needs no special recovery step for pages.

- **The worker dies:** streams stay open in the `api` and go quiet. The new worker reads the same queues and continues with the unfinished pages.
- **The `api` dies:** the worker keeps processing. Clients reconnect and miss nothing. Uploads that were not complete are deleted and must be sent again.
- **Tested with SIGKILL** on a 60-page job with 31 pages finished: none of the 31 was called again. The 22 VLM calls in progress were sent once more with the same key, and the mock did the work only once. The client got every page exactly once.
- **Limit:** a power cut, unlike a SIGKILL, could lose the last few saves. We chose this because syncing every save took 3.9 ms instead of 0.02 ms.

**Observability:** JSON logs carry a trace ID from upload to model call. `/metrics` shows queue depth, worker lag, rate-limit retries and memory.

## 6. Evaluation and tree edit distance

```mermaid
flowchart TD
  subgraph P["Predicted: total weight 9, distance 1"]
    p2["page (1)"] --> h2["heading (1)"]
    h2 --> t2["paragraph (1)"]
    h2 --> b2["table (1)"]
    b2 --> g2["grid: rows of 1 and 2 cells (5)"]
  end
  subgraph T["True: total weight 10"]
    p1["page (1)"] --> h1["heading (1)"]
    h1 --> t1["paragraph (1)"]
    h1 --> b1["table (1)"]
    b1 --> g1["grid: 2 rows of 2 cells (6)"]
  end
```

`POST /evaluate` compares output with ground truth and returns CER, WER, IoU and tree edit distance (Zhang-Shasha): the distance and a score, `1 - distance / (w₁ + w₂)`, with `w₁` and `w₂` the total weights.

### Key idea: a table is one weighted grid node

Big tables are what usually makes a page's tree explode: with a node per row and cell, one table can add thousands of nodes to an `O(n · m)` algorithm. We give every table exactly two nodes, the table and its grid, **however big it is**. Measured on a page with one table and 10 other nodes, with a row missing:

| Table | Nodes: per row and cell | Nodes: grid | Fewer nodes | Time: per row and cell | Time: grid |
|---|---|---|---|---|---|
| 10 × 5 | 71 | **12** | 83% | 6 ms | 0.13 ms |
| 40 × 10 | 451 | **12** | 97% | 366 ms | 0.12 ms |
| 100 × 10 | 1,111 | **12** | 99% | 2.4 s | 0.13 ms |
| 1,000 × 20 | 21,011 | **12** | 99.9% | not run, over 3.5 GB (calculated) | 0.14 ms |

Only a page with hundreds of separate blocks can still grow a large tree. Our 1,000 benchmark pages have at most 16 nodes each. With row and cell nodes, 326 of them would pass 50.

- **Errors keep their cost.** The grid weighs as much as its rows and cells, and two grids differ by the rows and cells that differ. Regular tables need only a formula, uneven ones an edit distance over row lengths.
- **Same score in the usual cases.** The distances above are equal wherever both ran, and a prototype matched on every test page where a row, column, cell or whole table was missing, or a table was read as another block. The score is lower when a table is split or read with a very different shape.
- **Shape only.** CER and WER cover the cell text. Nested tables are scored too, as blocks under the outer table.

### Complexity

- **Time,** for trees of `n` and `m` nodes: `O(n · m · min(depth, leaves)₁ · min(depth, leaves)₂)`, plus `O(rows₁ · rows₂)` for two uneven grids. No time limit: the slowest shape we found took 36 ms for 51 nodes, but 2.4 s for 151.
- **Memory:** `O(n · m)`. We compare page by page, with at most 500 nodes per side (under 20 MB). Above that, we compare flat node lists, with `O(n + m)` memory and `O(n · m)` time. We log a warning and mark that score approximate.
- **The approximate distance is a guaranteed lower bound.** Any edit of the tree also edits its flat list at the same cost, so the list distance can never exceed the true one. We compute it for two orders, parents first and children first, and take the larger. The score can therefore be too high, but never too low. Our tests check this on 3,000 random pairs of trees.

## 7. Trade-offs and scale-out

- **SQLite and one worker:** simple recovery and rate limiting, but one machine only.
- **Python:** best PDF and text libraries, but CPU work needs extra processes.
- **Waiting during VLM outages:** few pages lose their text in a short outage, but results come late, and after 2 minutes waiting pages become `degraded`. Layout has no fallback: 10 s without it cost 3 to 8 of 1,000 pages. A long outage fails them all.
- **Final results only:** clients never see a page change, but wait longer for the first one.
- **No tenants yet:** all jobs share one queue, one VLM rate and the 200-job limit, so one busy tenant can hold up everyone.

**Left for later:** letting simple pages skip the VLM, using the PDF's own text on `degraded` pages; duplicate-upload checks; deleting old results; tables that span pages; and detecting nested tables and merged cells.

The VLM's rate limit caps throughput, not Python or the single worker. **To scale out** once VLM capacity grows: Redis for queues and shared token buckets, Postgres for jobs, results and events, and object storage for files. Timed page claims replace the file lock. Page states and events stay the same.
