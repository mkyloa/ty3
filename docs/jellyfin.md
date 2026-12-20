# ty3 + Jellyfin

`ty3-jellyfin` is a small service that runs next to Jellyfin. When a movie or
episode has English text subtitles but no Ukrainian ones, it queues a
translation, runs the ty3 pipeline, writes `<video name>.uk.srt` beside the
video, and asks Jellyfin to re-read the item. The Ukrainian track then shows up
in the player's subtitle menu.

```
Jellyfin ──webhook (ItemAdded)──▶ ty3-jellyfin ──▶ SQLite queue ──▶ worker
   ▲          + scan every 6 h          │                              │ ty3 pipeline
   │                                    │                              ▼
   └──── /Library/Media/Updated + /Items/{id}/Refresh ◀── Movie.uk.srt beside the video
```

## Why a sidecar, not a Jellyfin plugin

Both approaches were considered. The sidecar wins on every point that matters here:

| | Native plugin (C#) | Sidecar (this) |
|---|---|---|
| Runs ty3 | Would have to shell out to Python inside the Jellyfin container. The official image has no Python, so you'd maintain a custom image. | Same process as ty3, in its own image with Python and ffmpeg. |
| Job length | A film takes 10–60 min and dozens of model calls. `ISubtitleProvider` is a synchronous search/download API built for OpenSubtitles-style lookups, not long generation. A scheduled task works, but it blocks inside the Jellyfin server process. | Its own worker with a persistent queue. It survives restarts and resumes from the ty3 response cache. |
| Upgrades | Plugins are compiled against a specific Jellyfin ABI and .NET version (10.10 → 10.11 broke many plugins). | Uses only the stable REST API. Jellyfin upgrades don't touch it. |
| Failure isolation | A crash or memory spike in the plugin affects the media server. | Restarting it never affects playback. |
| Triggers | Library events in-process. | The official **Webhook** plugin, plus a periodic scan as a safety net for missed events. |
| Credentials | Model keys live in Jellyfin's plugin config. | Model keys live in the sidecar's env/secrets only. |

What a plugin would add is a nicer UI inside the Jellyfin dashboard. That can be
layered on later as a thin plugin that calls the sidecar's HTTP API.

## What it does exactly

- **Picks items**: `Movie` and `Episode` items in the libraries you list (by
  default, all movie and TV libraries) that have a non-forced **text** English
  subtitle (external `.srt/.ass/.vtt` or embedded SRT/ASS/mov_text), no
  non-forced Ukrainian subtitle, and no `<name>.uk.srt` on disk yet.
  Bitmap-only subtitles (PGS/VobSub) are skipped with a reason, because they
  need OCR.
- **Chooses the source**: external English `.srt` is preferred (no
  extraction), then other external text formats (converted with ffmpeg), then
  the embedded track (ty3 extracts it).
- **Context for free**: Jellyfin's TMDB/TVDB metadata (synopsis, genres,
  *actor → character* cast) is passed to ty3's research pass. That is exactly
  the information ty3 needs for character gender and name spellings.
- **Series**: the dossier from the first translated episode is reused for the
  rest of the series. That skips the web-search research step, which is the
  most expensive single call.
- **Installs safely**: the file is written atomically and never overwrites an
  existing one. The item is re-checked just before the run, in case someone
  added Ukrainian subtitles in the meantime.
- **Refreshes Jellyfin**: it calls `/Library/Media/Updated` for the new file
  and then refreshes the item. If the Ukrainian track isn't visible after
  ~90 s, it runs a full refresh (ffprobe). The job notes whether the track was
  verified.
- **Costs**: each job records its cost. `daily_budget_usd` stops new jobs for
  the rest of the UTC day. A missing or invalid key or an exhausted quota
  **pauses** the worker for an hour rather than failing the whole queue.

## Install (Docker Compose)

1. **Jellyfin API key**: Dashboard → API Keys → `+` → name it `ty3`.
2. **Get the files** onto the server:
   ```bash
   git clone -b claude/jellyfin-integration https://github.com/mkyloa/ty3.git
   cd ty3/deploy
   cp sidecar.example.toml sidecar.toml
   cp .env.example .env    # fill in TY3_JELLYFIN_API_KEY and one model key
   ```
3. **Edit `docker-compose.yml`**:
   - `volumes`: mount your media **read-write** at the **same path** Jellyfin
     uses (e.g. `/srv/media:/media` if Jellyfin has `/srv/media:/media`). If
     the paths differ, set `[jellyfin.path_map]` in `sidecar.toml`.
   - `user`: the same UID:GID as Jellyfin (`id jellyfin`, or the `PUID/PGID`
     of a linuxserver image).
   - Network: put the sidecar on Jellyfin's compose network and use
     `url = "http://jellyfin:8096"`. If Jellyfin runs on the host, use
     `http://host.docker.internal:8096`.
4. **Edit `sidecar.toml`**: `libraries`, `backend`, `model`, `daily_budget_usd`.
5. **Check, then dry-run with no model spend**:
   ```bash
   docker compose build
   docker compose run --rm ty3-jellyfin check          # connectivity, libraries, write access
   docker compose run --rm ty3-jellyfin scan --dry-run  # what it would translate
   ```
6. **(Optional) try one item first**. Take the item id from the Jellyfin URL
   (`…/details?id=<ID>`):
   ```bash
   docker compose run --rm ty3-jellyfin translate <ID>
   ```
7. **Start it**: `docker compose up -d`, then `docker compose logs -f`.
8. **Instant triggers (optional but recommended)**: install the **Webhook**
   plugin (Dashboard → Plugins → Catalog), then add a *Generic Destination*:
   - Webhook URL: `http://ty3-jellyfin:8099/webhook?token=<TY3_WEBHOOK_TOKEN>`
     (or `http://<host>:8099/...`)
   - Notification type: **Item Added**; item types: Movies, Episodes
   - Template: `{"ItemId":"{{ItemId}}","NotificationType":"{{NotificationType}}"}`

   Without the webhook, new items are picked up by the periodic scan
   (`scan_interval_min`, default 6 h). The sidecar waits 60 s after a webhook,
   because Jellyfin sends *ItemAdded* before it has probed the streams.

### Status and control

```bash
curl -s localhost:8099/ | jq            # counts, spend today, pause reason, last scan
curl -s 'localhost:8099/jobs?status=failed' | jq
curl -X POST 'localhost:8099/scan?token=…'
curl -X POST 'localhost:8099/jobs/<ID>/retry?token=…'
docker compose run --rm ty3-jellyfin jobs
```

Per-item work files (dossier, bible, QA report, model response cache) are in
`deploy/data/work/<ItemId>/`. A failed run resumes from that cache, so it
doesn't pay twice for calls that already succeeded.

### Without Docker

```bash
pip install '.[gemini]'      # needs Python 3.11+ and ffmpeg on PATH
ty3-jellyfin -c sidecar.toml check
ty3-jellyfin -c sidecar.toml serve
```

## Backends

| `backend` | Credential (in `.env`) | Notes |
|---|---|---|
| `anthropic` | `ANTHROPIC_API_KEY` | Recommended for a server: pay-per-use, prompt caching, exact cost per job. |
| `gemini` | `GEMINI_API_KEY` | Cheapest paid option. Free tier rate limits are low (a film is ~55–70 calls). |
| `claude-cli` | `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`) | Uses your Claude subscription limits. Build with `INSTALL_CLAUDE_CLI=1`. |
| `stub` | none | Install check only. Writes placeholder text ("Репліка 12."), **not** a translation. |

## Cost per title

Estimated from the ty3 call structure, measured on a synthetic 1,488-cue film
(54k English characters, 53 calls). Main uncertainty: how many thinking tokens
the model spends at `effort = "high"`. The range covers thinking ≈ 0.3×–2× of
the visible output. The real figure for each job is in `run.log`,
`qa-report.md` and the sidecar's `/jobs`.

| Backend / model | Feature film (~1,500 cues) | TV episode (~45 min, dossier reused) |
|---|---|---|
| `anthropic` / `claude-opus-5-5` | **≈ $6–11** (typical ~$8) | ≈ $2.5–5 |
| `anthropic` / `claude-opus-5` (current ty3 default) | ≈ $7–14 (~$10) | ≈ $3–6 |
| `anthropic` / `claude-sonnet-5-5` | ≈ $3–6 (~$4) | ≈ $1.3–2.5 |
| `gemini` / `gemini-2.5-pro` | ≈ $3–6 (~$4), or $0 within free-tier limits | ≈ $1.3–2.5 |
| `gemini` / Gemini 3 Pro | ≈ $4–8; check current pricing | ≈ $2–3.5 |
| `claude-cli` | $0 extra on a subscription, but uses a large share of plan limits (`run.log` shows the API-equivalent cost) | — |
| `stub` | $0 | $0 |

Where the money goes: about two thirds is **output** tokens, from translation
(once per chunk) and speaker attribution (one JSON record per cue). The large
repeated prompt prefix (rules + dossier + bible, ~13k tokens × 31 chunks) costs
little on `anthropic` because of 1-hour prompt caching. Anthropic web search
adds ~$0.05 per film.
