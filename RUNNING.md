# How to run the A2A pipeline (Windows / PowerShell)

Three pieces: the **writer server** (your laptop, port 9002), the **researcher server**
(researcher group, via ngrok or port 9999) and the **orchestrator** that connects them.
How it works: see `A2A.md`.

---

## Every time

### Terminal 1: writer server (leave it open)

```powershell
cd C:\ahp-researcher-writer
writer\.venv\Scripts\Activate.ps1
$env:OTEL_INSTRUMENTATION_A2A_SDK_ENABLED="false"
cd writer
python a2a_server.py
```
Ready when you see `Uvicorn running on http://127.0.0.1:9002`.

### Terminal 2: run a job

```powershell
cd C:\ahp-researcher-writer
writer\.venv\Scripts\Activate.ps1
$env:OTEL_INSTRUMENTATION_A2A_SDK_ENABLED="false"
```

**Writer only** (no researcher needed, uses an existing research file):
```powershell
python pipeline\run_a2a.py --query "Write a 400-word explainer on what MCP is, for CS students." --brief writer\sample_data\research_brief.json
```

**Full chain** (the researcher server must be online, so first check that
https://rake-ongoing-overpower.ngrok-free.dev/.well-known/agent-card.json opens):
```powershell
python pipeline\run_a2a.py --query "Write a 600-word neutral overview of the main branches of Islam for students."
```
- Research can take several minutes.
- If the researcher asks a question (`Researcher asks: ...`), type your answer and press Enter.

### Results

| What | Where |
| --- | --- |
| The article (markdown) | `pipeline\outputs\<title>.md` |
| The run log (for scoring) | `writer\eval\runs.jsonl` |

### Score the runs (when you're done)

```powershell
cd writer
python -m eval.evaluate_writer eval/runs.jsonl
cd ..
```
Scores print per protocol, and the details are saved to `writer\eval\results.csv`.

### Stop

Press `Ctrl + C` in terminal 1.

---

## One-time setup (new laptop or new teammate)

1. **Environment and packages** (from `C:\ahp-researcher-writer`):
   ```powershell
   python -m venv writer\.venv
   writer\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt -r writer\requirements.txt
   python -m pip install "ragas>=0.4.4,<0.5" openai
   ```
   If activation is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

2. **`writer\.env`**: copy `writer\.env.example` and set:
   - `OPENAI_API_KEY=` your OpenAI key
   - `WRITER_A2A_API_KEY=` a random password (see the next step)

3. **`pipeline\.env`**: generate the writer password and write both files. Paste **one line at a time**:
   ```powershell
   $k = python -c "import secrets; print(secrets.token_urlsafe(32))"
   (Get-Content writer\.env | Where-Object { $_ -notmatch '^WRITER_A2A_API_KEY=' }) + "WRITER_A2A_API_KEY=$k" | Set-Content writer\.env
   Set-Content pipeline\.env "RESEARCHER_A2A_URL=https://rake-ongoing-overpower.ngrok-free.dev","RESEARCHER_A2A_API_KEY=","WRITER_A2A_URL=http://127.0.0.1:9002","WRITER_A2A_API_KEY=$k"
   ```
   Then open it with `notepad pipeline\.env` and paste the researcher group's key after `RESEARCHER_A2A_API_KEY=`.

4. **Check the tests:** run `cd writer`, then `python -m pytest`. You should see `14 passed`.

Rules for `.env` files: one `KEY=value` per line, no quotes, no comments after the value,
and never commit them. Your OpenAI key goes **only** in `OPENAI_API_KEY`.

---

## Troubleshooting

| You see | Fix |
| --- | --- |
| `401` from `127.0.0.1:9002` / `localhost:9002` | Writer keys differ, or the server wasn't restarted after a change. Check with the command below, then restart terminal 1 |
| `401` from the ngrok address | `RESEARCHER_A2A_API_KEY` isn't the researcher group's key |
| `ERR_NGROK_3200` / ngrok offline | The researcher group's server or ngrok isn't running. Ask them to start both |
| `Connection refused` on 9002 | Terminal 1 isn't running |
| `Incorrect API key provided` (OpenAI) | `OPENAI_API_KEY` in `writer\.env` is wrong or revoked |
| `No module named ...` | The `.venv` isn't active. Run `writer\.venv\Scripts\Activate.ps1` |
| `No article.` + questions | The writer wanted more research and nobody could give it (normal with `--brief`) |

Check that the writer keys match (it should print `43 43 MATCH`):
```powershell
python -c "from dotenv import dotenv_values as d; w=d('writer/.env').get('WRITER_A2A_API_KEY') or ''; p=d('pipeline/.env').get('WRITER_A2A_API_KEY') or ''; print(len(w), len(p), 'MATCH' if w and w==p else 'DIFFERENT')"
```
