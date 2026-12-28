# OCR Pipeline Orchestrator

Turns PDFs and image sets into structured pages: text, blocks with boxes, reading order, tables, key-value pairs and block hierarchy. Every page goes through a fast layout model and a slow vision model (VLM). Both are mocked. Pages are streamed to the client as they finish, and a killed worker continues where it stopped.

```mermaid
flowchart LR
  C([Client]) -->|"PDF or images"| A[api]
  A -->|"page results, SSE"| C
  A <--> D[("shared volume<br/>SQLite: queue, results, events<br/>uploaded files")]
  D <--> W[worker]
  W -->|"100 calls/s, 50 ms"| L[layout mock]
  W -->|"10 calls/s, 1.5-3 s"| V[VLM mock]
```

[ARCHITECTURE.md](ARCHITECTURE.md) explains the design in 3 pages. Start there.

## Quick start

You need Docker with Compose. Ports 8000, 8001 and 9000 must be free.

```bash
docker compose up --build -d --wait
```

| Address | Service |
|---|---|
| http://localhost:8000/docs | `api`: uploads, streams, `/evaluate`, `/metrics` |
| http://localhost:8001/metrics | `worker`: metrics only |
| http://localhost:9000/docs | `mock-models`: both models, `/control`, `/stats` |

Stop with `docker compose down`. Add `-v` to delete the stored results too.

### Process a document

Upload a PDF, or repeat `-F` for several images. Then read the stream with the job ID from the answer:

```bash
curl -F files=@document.pdf http://localhost:8000/v1/jobs
```

```bash
curl -N http://localhost:8000/v1/jobs/JOB_ID/events
```

| Event | Meaning |
|---|---|
| `stream_started` | page count and how far the job is, first on every connection |
| `page_completed` | one page is final: `done`, `degraded` (layout only, no text) or `failed` |
| `job_completed` | last event, with the number of pages per status |
| `job_failed` | the file cannot be processed, with the reason |

Pages arrive out of order. `in_order_through` says up to which page everything is there, and `PageAssembler` in [client.py](src/ocr_pipeline/client.py) puts them in order. After a lost connection, send the last `id` as the header `Last-Event-ID` to get only what you missed.

> **The text is made up unless the file is one of our test documents.** The mock models cannot read. They recognise generated documents by file name (such as `testdoc-s1-20p.pdf`) and answer with their known content plus a few deliberate mistakes. For any other file they invent plausible blocks and text.

To make test documents with their ground truth (needs [uv](https://docs.astral.sh/uv/)):

```bash
uv run --extra tools python -m ocr_pipeline.testdocs --out data/docs --count 2 --pages 20
```

`POST /evaluate` takes `{"output": {"pages": [...]}, "ground_truth": {"pages": [...]}}`. The pages have the format of `result` in the stream. The answer has CER, WER, IoU and tree edit distance, per page and for the whole document.

## Benchmark and tests

The benchmark needs only Docker. It uploads 50 PDFs of 20 pages at once, lowers the VLM's limit to 4 calls/s for 15 s on the way, and exits with 1 if a target is missed. It takes a bit over 2 minutes. The first command gives a clean memory reading.

```bash
docker compose up --build -d --wait --force-recreate
docker compose run --rm benchmark
```

Options go at the end, for example `--no-spike` or `--jobs 5 --pages 10`. `--help` lists them all.

These run on the host with uv:

```bash
uv run --extra tools python scripts/crash_test.py    # SIGKILL in the middle of a job, 15 s
uv run --extra tools python scripts/memory_test.py   # large files, 50 uploads at once, hostile /evaluate requests, 1 min
uv run --extra tools pytest                          # all tests, without Docker
uv run --extra tools pytest -m e2e                   # only the end-to-end tests
```

The first two restart containers of this stack, so run nothing else on it at the same time.

## Results

Measured on an Apple M4 Pro with Docker Desktop (Linux arm64, 12 CPUs, 8 GB for Docker), 50 PDFs of 20 pages, each run on a freshly started stack.

| | Target | Normal run | With the 429 spike |
|---|---|---|---|
| Peak memory, `api` + `worker` | < 500 MB | 329 MB (143 + 186) | 327 MB (139 + 188) |
| Unhandled failed jobs | 0 | 0 of 50 | 0 of 50 |
| 50-node tree, slowest of 20 | < 100 ms | 8 ms | 6 ms |
| First stream event after the job is accepted, slowest of 50 | < 200 ms | 46 ms | 43 ms |
| Throughput | | 8.4 pages/s, 1,000 pages in 120 s | 7.7 pages/s, 131 s |
| Page latency p50 / p95 / p99 | | 59 / 110 / 114 s | 74 / 125 / 129 s |
| First finished page of a job, p50 | | 4.8 s | 5.4 s |
| Degraded / failed pages | | 0 / 0 | 0 / 0 |

Other full runs gave similar numbers: 329 to 342 MB, a first event after 38 to 75 ms at the slowest, and 0 to 2 degraded pages. **On a busy machine the first event can take longer than 200 ms.** With 12 other busy processes on the same Mac, the slowest took 171 to 281 ms, against 40 to 45 ms without them. One early benchmark run also missed the target, with 287 ms, and we did not find out why.

| Other checks | Result |
|---|---|
| Crash test: 60 pages, SIGKILL after 31 | all checks pass: 0 finished pages called again, the 22 VLM calls in progress repeated once with the same key |
| Memory test: 10 pages (10 MB) against 100 pages (99 MB) | 319 MB against 345 MB |
| 50 uploads of 20 MB at the same moment | all accepted, nothing killed or restarted |
| 10 rounds of `/evaluate` requests just under 10 MB, made to use up memory | all refused, nothing killed, and a normal 8 MB request was scored after each round |
| Layout down for 10 s with 1,000 pages waiting, 3 runs | 3, 6 and 8 pages failed |
| Two 99 MB scans of 100 pages at once | all 200 pages done, `worker` peak 225 MB of its 300 MB |
| Memory of the containers in the normal run, without file cache | `api` 95 MB, `worker` 137 MB |

At most 9.5 pages/s are possible: that is our rate for the VLM, just under its limit of 10. Failed calls (5%) and their retries take some of it.

### How to read the numbers

- **The first event is the stream header (`stream_started`), not a page.** The VLM alone takes 1.5 to 3 s, so no finished page can arrive within 200 ms.
- **Memory** is `ocr_rss_peak_bytes` of `api` plus `worker`, each with its child processes. The mock models stand in for an outside service and are **not included**. It adds up the RSS of every process, so memory that processes share counts more than once. The real use is lower, see the container row.
- **Each peak counts from the start of its service** and the two may come from different moments, so the sum is an upper limit.
- **Page latency is mostly waiting.** All 1,000 pages arrive at once and the VLM takes 10 per second. Waiting and processing time are not measured separately.
- **The tree time** is a whole `/evaluate` request, with HTTP and the other metrics.
- **CER, WER, IoU and TED** show the mistakes that the mock makes on purpose. They say nothing about a real model.

## Configuration

Every setting is in [config.py](src/ocr_pipeline/config.py) with its default. Change one with an environment variable, using the prefix `OCR_` and `__` between group and field, for example in `docker-compose.yml`:

```yaml
OCR_VLM__RATE_PER_S: "4"             # calls per second to the VLM
OCR_LIMITS__MAX_UNFINISHED_JOBS: "50" # more uploads than this get a 429
```

Change the mock while it runs, for example to make the VLM fail half of its calls, and set it back:

```bash
curl -X POST localhost:9000/control -H 'Content-Type: application/json' -d '{"vlm": {"failure_rate": 0.5}}'
```

```bash
curl -X POST localhost:9000/control/reset
```

## Where things are

Everything is under `src/ocr_pipeline/`.

| Topic | Files |
|---|---|
| Queue, page states, events | `store.py` |
| Rate limits, slowing down, circuit breaker | `throttle.py`, `breaker.py`, `model_client.py` |
| Page work: slots, retries, fallback | `worker/stages.py`, `worker/intake.py` |
| Rendering in separate processes, page results | `documents/` |
| Uploads, streams | `api/uploads.py`, `api/streams.py` |
| CER, WER, IoU, tree edit distance | `evaluation/`, with the tree part in `ted.py` |
| Mock models, test documents | `mock_models/`, `testdocs/` |
| Logs, traces, memory | `telemetry.py` |

## Known limits

- **One worker on one machine.** SQLite and the rate limits in memory are made for that. The VLM's limit is the bottleneck, not the worker. `ARCHITECTURE.md` describes how to scale out.
- **Layout has no fallback.** During an outage of 10 s only a few pages fail, but in a long one all of them do, after 8 attempts.
- **`/evaluate` has limits:** 10 MB, and 25,000 pages, blocks and key-value pairs for both documents together. That is about 120 blocks per page for two documents of 100 pages. The scoring process may use 60 MB more than when idle. A request that needs more gets a 422 or a 500, and the `api` goes on. A page with 8,000 blocks takes 12 s to score, and other requests wait for it.
- **Results are kept forever**, uploaded files only until their job ends.
- **There is no login.** Compose opens the ports on this machine only.
