# Azzurro Hotels Autonomous Operations Agent

An autonomous Python operations agent that manages a 20-room, 4-floor hotel from `06:00` to `22:00` through a legacy REST API. It coordinates guest check-ins, room-constraint matching, housekeeping turnovers, maintenance dispatch, multilingual guest support, and mid-day operational emergencies with a live human-in-the-loop CLI.

## What It Does

* **Constraint-Aware Room Assignment:** Seats arriving guests into clean, free, suitable rooms (`single`, `double`, `family`) while enforcing Floor 1 `step_free` accessibility and extracting free-text requests from booking comments and pre-arrival messages (wheelchair access, bigger bed/extra guest upgrades, quiet upper floors, companion proximity). Protects scarce Floor 1 and family rooms from unnecessary consumption and verifies every assignment against `GET /rooms` to prevent 30-minute walkouts.
* **Priority Housekeeping Queue:** Schedules two cleaners (30 minutes per room) without ever entering occupied rooms, prioritizing notice-locked rooms, waiting guests, approaching 4-hour cleaning SLAs, and scarce room tiers.
* **Maintenance Dispatch:** Queues the single repair technician (45 minutes per job) with urgent safety prioritization, busy-window awareness, and timeout-safe deduplication.
* **Multilingual Guest Messaging & Guardrails:** Classifies incoming messages across all supported topics (including non-English and multi-topic messages), replies within SLA, and enforces strict policy boundaries—setting `escalate: true` only for refund requests or safety hazards, never promising refunds, and blocking prompt-injection attempts.
* **Mid-Day Incident Handling & Live CLI:** Automatically parses urgent notices into room holds, guest relocations, priority cleaning, and timed releases, while exposing a live terminal CLI for instant operator overrides.

## Tech Stack & Engineering Decisions

| Component | Choice | Why |
|---|---|---|
| **Runtime & Concurrency** | Python 3.10+, `requests`, `threading` | Runs locally with zero hosting overhead while keeping the interactive operator CLI responsive alongside the main polling loop. |
| **API Resilience** | Thread-safe rate limiter (`<= 4 req/s`) + retry/idempotency layer | Protects a legacy 5 req/s API with intermittent `503`/`504` errors; handles `504 -> 409` idempotency so timed-out replies, cleans, and repairs are not duplicated. |
| **State Synchronization** | Event-sourced state + full `/bookings` pagination | Fetches all pages (`page 1..N`) of `/bookings`, deduplicates replayed `event_id`s, and merges hourly snapshots with live `GET /events` and `GET /rooms` reads so stale data never overwrites active state. |
| **NLP & Guardrails** | Optional Gemini / Groq LLM + deterministic multilingual rules | Pairs fast LLM parsing (3.5s timeout + circuit breaker) with deterministic multilingual rules so check-ins never stall on AI latency or rate limits, and prompt-injection refund traps are strictly blocked. |

## Real Business Problem Solved

Small and mid-sized hotels often rely on lean front-desk teams juggling check-ins, housekeeping, repairs, and guest messages on top of aging Property Management Systems with delayed reports and unreliable endpoints. This agent provides a resilient automation layer that prevents guest walkouts, meets cleaning and maintenance SLAs, delivers consistent Tier-1 multilingual support, and enforces non-negotiable financial and safety escalation boundaries while keeping human staff in control of rare emergencies.

## Setup & Usage

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

Never hardcode or commit API keys. Export your hotel API key (and optionally a Gemini or Groq key for LLM-assisted parsing):

**Windows (PowerShell):**
```powershell
$env:HOTEL_API_KEY="YOUR_HOTEL_API_KEY"
# Optional:
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
# Or:
$env:GROQ_API_KEY="YOUR_GROQ_API_KEY"
```

**macOS / Linux:**
```bash
export HOTEL_API_KEY="YOUR_HOTEL_API_KEY"
# Optional:
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

### 3. Run the Agent

Start the script before or immediately after starting a hotel day—it waits cleanly on HTTP `410` until a session becomes active:

```bash
python hotel_agent.py
```

Detailed execution traces are written locally to `run_debug.log` and `notices.log` (excluded from Git via `.gitignore`).

## Live Operator CLI Commands

While the agent is running, type any of these commands into the terminal:

| Command | Action |
|---|---|
| `status` | Print current hotel time, active cleaners/repairs, held rooms, and all 20 room states |
| `pause` / `resume` | Freeze or resume automatic arrival room assignments |
| `hold <r1> <r2> ...` | Lock rooms, relocate occupants, and priority-clean them |
| `release <room>` | Release a held/blocked room back into normal inventory |
| `assign <booking_id> <room>` | Manually assign or relocate a booking |
| `clean <room>` | Manually dispatch housekeeping to a room |
| `repair <room>` | Manually dispatch maintenance to a room |

## Post-Run Iteration Note

Iterative log analysis during practice runs surfaced multi-page `/bookings` pagination, replayed legacy events, `504 -> 409` duplicate repair risks, and non-English/prompt-injection messages, bringing practice performance from `37/100` to `99/100`. After the final run introduced an unseen water-leak notice affecting a vertical column of rooms, spatial stack expansion (`R ± 100`) was added to `parse_notice()` so notices mentioning rooms above or below a hazard automatically lock and evacuate the full vertical stack.