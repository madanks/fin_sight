# Deploying FinSight on AWS

FinSight is one container: the Streamlit app, which starts the MCP server as a child process
(no second service needed). The knowledge base is already indexed in Pinecone, so the container
builds nothing at start-up.

> **Status.** The `Dockerfile` has **not been built or run** (Docker was not available where it
> was written). What was tested is the same layout without Docker: a clean virtual environment
> made from `requirements.txt` only, no `.env` file, keys and the data folder given as
> environment variables. In that setup the app started, the health check returned 200, the
> preflight checks passed, questions were answered (including a price through the MCP server),
> and every file landed in the data folder. Build and run the image once before relying on it.

## What the image holds

| Item | Where |
|---|---|
| App code, `config.yaml`, `.streamlit/` theme | `/app` |
| Python dependencies | `/app/.venv` (the app's start-up check expects it there) |
| Profiles, portfolio, goals, caches, logs | `/data` (set by `FINSIGHT_DATA_DIR`; mount a volume here) |
| Keys | **not in the image**; passed as environment variables |

## Settings (environment variables)

| Variable | Needed | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | yes | answers, routing, embeddings |
| `PINECONE_API_KEY` | yes | the knowledge-base index (`finsight`, already built) |
| `ALPHA_VANTAGE_API_KEY` | optional | backup price provider (25 calls a day) |
| `LANGSMITH_API_KEY` | optional | tracing; tracing is on in `config.yaml`, so leave this unset to send no traces |
| `FINSIGHT_DATA_DIR` | set in the image | `/data` |

Put the keys in **AWS Secrets Manager** (or SSM Parameter Store) and inject them into the
container from there. Do not bake them into the image or commit them.

## Build and test locally

```bash
docker build -t finsight .
docker run --rm -p 8501:8501 -v finsight-data:/data \
  -e OPENAI_API_KEY -e PINECONE_API_KEY -e ALPHA_VANTAGE_API_KEY finsight
```

Open `http://localhost:8501`. The container's health check is
`GET /_stcore/health` (200 when the app is up). Logs go to stderr, so a log driver (CloudWatch)
picks them up; the same lines are also written under `/data/logs`.

## What to ask the company, and the AWS options

Which of these is provided decides the steps. All of them run the same image.

| Option | Fits when | Watch for |
|---|---|---|
| **ECS on Fargate** (task + service behind an Application Load Balancer) | a managed container service is allowed | Use an **EFS** volume mounted at `/data` if profiles and goals must survive a restart. Task size: start with 1 vCPU and 2 GB and watch memory (not measured). |
| **App Runner** | the simplest option is allowed | No persistent disk: profiles, portfolio and goals are **lost on every restart or deploy**. Fine for a demo with a fresh profile, not for saved data. Streamlit needs WebSocket support. |
| **EC2** with Docker | a plain server is provided | You manage the OS and restarts. Mount a host folder at `/data`. |
| **Elastic Beanstalk** (Docker platform) | the company uses it | Same persistence note as above. |

Common steps: create an **ECR** repository, push the image, give the task or service a role that
can read the secrets, set the health check path to `/_stcore/health`, open port 8501 (or put an
ALB in front on 443).

## Safety points for an internet-facing copy

- **There is no login.** Anyone who can open the page can use your OpenAI key and read the saved
  profiles. Restrict access: an ALB with authentication (Cognito or OIDC), a security group that
  allows only the company's addresses, or a VPN. Do not expose it openly.
- **Single instance.** Profiles, portfolio and goals are SQLite files, which suit one running
  copy. Do not run several copies against one volume.
- **Tracing sends metadata only** (ids, counts, timings; never questions or answers), and only
  if `LANGSMITH_API_KEY` is set.
- **Prices** come from Yahoo Finance (no key). The Alpha Vantage backup has a 25-calls-a-day
  limit; the app and its MCP server share one counter in `/data`.
- **If Pinecone is unreachable** the app falls back to a local NumPy index, which this image
  does not contain (run `python scripts/build_index.py` inside a container to create it).
  Normally Pinecone is used and nothing needs building.

## Checks after it is up

1. `GET /_stcore/health` returns 200.
2. Open the app, create a profile, ask "What is an ETF?" (a cited answer) and "What is VOO
   trading at?" (a Market answer with a data line).
3. In `/data/logs/mcp_server.log` there is a `mcp tool call tool=get_stock_quote ok=true` line
   for that question, under the same call id as the app's log. That confirms the price went
   through the MCP server.
4. Restart the task and check that the profile is still there (only with a persistent volume).
