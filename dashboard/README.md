# Chirayu fleet console

A React dashboard for the Chirayu predictive-maintenance system, connected to its FastAPI service.

## Run it

Two terminals, from this folder:

```powershell
.\start-backend.ps1          # the Chirayu API on http://127.0.0.1:8000 (after a pipeline run: python run_all.py --data data/CMAPSSData.zip; uses .venv if present, else python on PATH)
npm install                  # once
npm run dev                  # the dashboard on http://localhost:5173, with /api passed to the service
```

`npm run build` then `npx vite preview --port 4317` serves the built site with the same `/api` proxy.
Set `CHIRAYU_API` to point the proxy at another address.

## What is live and what is replayed

| Tab | Source |
|---|---|
| 00 Welcome, 01 Fleet overview, 02 Engine X-ray, 04 Self-healing MLOps | The pipeline's exported results (`src/data`), replayed cycle by cycle. Works without the API. |
| 03 Technician console | With the API up, acknowledge and close act on the service's pipeline orders (`SNAP-` prefix). Without it, they change the page only. |
| 05 Live service | The running API: real NASA test readings (`public/live_readings.json`, 12 FD001 engines) are streamed one cycle at a time; levels, orders, the review queue, events, approvals and closures are the service's own answers. |

The API keeps its orders, acknowledgements and streamed readings in `.service\` (set by `start-backend.ps1`).
Delete that folder, with the API stopped, to start the live demo afresh.

## Data

`src/data` is written by `python dashboard/export_data.py` from the reference artifacts (the numbers in the deck):
FD001 per-cycle replay, its work orders, the headline results and the served-model MLOps loop. The same command writes
`public/fleets/FD00x.json` (every test engine of each fleet, cycle by cycle, with its orders) for the fleet drop-down;
`--fleets-only` writes just those. `public/live_readings.json` holds 12 FD001 test engines from NASA's
`test_FD001.txt`, which the Live service tab streams to the API.
