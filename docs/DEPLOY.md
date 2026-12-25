# Put the demo online with Render

This puts DevPilot online in [demo mode](../README.md#demo-mode), for free. Everything risky is turned off there, and visitors need a key.

You do steps 1 to 5 once. It takes about 30 minutes, mostly waiting.

**What goes where**

| Part | Where | Why |
|---|---|---|
| The app | Render, free plan | Builds the Docker image from GitHub and gives you a web address |
| The database | Neon, free plan | Render deletes its own free databases after about 30 days. Neon's free plan has no end date. |

## Step 1: make the database

1. Create a free account on [neon.com](https://neon.com).
2. Make a project. Choose the region **AWS Singapore**, close to the app. Any Postgres version from 15 up is fine.
3. Click **Connect**, and turn **Connection pooling** off. DevPilot uses database locks that don't work through a pool.
4. Copy the address. It starts with `postgresql://`. **It contains a password**, so don't paste it in a file or a chat.

You don't have to create any tables. The app does that when it starts, and turns on `pgvector` too.

## Step 2: make a demo key

This is the key that you give to visitors. Run:

```powershell
docker compose exec api python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Keep it somewhere safe, such as a password manager.

## Step 3: create the app on Render

`render.yaml` must be on GitHub first, so push your commits.

1. Create a free account on [render.com](https://render.com) and connect your GitHub account.
2. Click **New**, then **Blueprint**, and choose the `devpilot` repo. Render reads `render.yaml`.
3. Render asks for these values. It only asks this first time. Later you change them on the app's **Environment** page.

| Name | What to fill in |
|---|---|
| `DATABASE_URL` | The address from step 1 |
| `DEMO_API_KEY` | The key from step 2 |
| `GROQ_API_KEY`, `GEMINI_API_KEY` | Best to make new keys just for the demo. Then you can delete them without breaking your own copy. They still share one free quota with your own keys. |
| `CHAT_MODEL`, `SUBAGENT_MODEL`, `EMBED_MODEL` | The same as in `.env.example` |
| `ASK_MODEL` | The same as `CHAT_MODEL` |
| `GITHUB_TOKEN` | A **read-only** token for public repos. `/triage` uses it to read issues. |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | Leave them empty, unless you want to save visitors' questions in Langfuse. Then tell your visitors. |

If Render doesn't accept an empty value, type `none`. Then delete that variable on the **Environment** page afterwards.

**Never add `GITHUB_WRITE_TOKEN`.** The demo must not be able to write to GitHub. The app drops it in demo mode, but a token that isn't there can't be stolen.

4. Start it. The first build takes several minutes. When the app is **Live**, copy its web address from the top of the app's page. **Don't guess it.** Render adds extra letters if a name is taken, and `devpilot-demo.onrender.com` already belongs to someone else.

## Step 4: add a repo

Visitors can't add repos, and Render's free plan has no command line. So you fill the online database from your own computer. This uses 2 Gemini calls for itsdangerous.

The first line asks for the address from step 1, so it doesn't end up in your command history:

```powershell
$env:DATABASE_URL = Read-Host "Paste the Neon address"
```

```powershell
docker compose exec -e DATABASE_URL api python /evals/ingest_repo.py https://github.com/pallets/itsdangerous
```

It prints the `repo_id`. The first one is 1. Then make this window forget the address:

```powershell
Remove-Item Env:DATABASE_URL
```

## Step 5: check it

Use the web address from step 3. Check it twice, because these commands send your demo key there:

```powershell
$url = Read-Host "Paste your own web address from Render, without a / at the end"
```

```powershell
$key = Read-Host "Paste the demo key"
```

**1. Is it running?** You should see `"database":"reachable"`:

```powershell
curl.exe "$url/health"
```

**2. Does it answer?** Open your web address in the browser. Click **Add demo key**, paste the key, and ask one of the example questions. This uses 1 Groq call, and usually 1 Gemini call.

**3. Are the risky parts off?** Try `/actions` on the same page. It must say "This is turned off in the demo".

**4. Does the limit work?** This sends 11 questions about a repo that doesn't exist, so it uses no quota. Each one pretends to come from another address:

```powershell
1..11 | ForEach-Object { $n = $_; '{"repo_id": 999, "question": "test"}' | curl.exe -s -o NUL -w "%{http_code}\n" "$url/ask" -H "X-API-Key: $key" -H "X-Forwarded-For: 9.9.9.$n" -H "Content-Type: application/json" -d "@-" }
```

You should see `404` a few times and then `429`. It's 10 requests an hour, and your question from check 2 counts too. **If you never see `429`, don't share the demo yet.** The app then can't recognise visitors.

**5. Does each visitor have their own limit?** Straight after check 4, ask a question on your phone, with Wi-Fi off. It should work. If it says you've reached the limit, all visitors share one.

Render doesn't describe in its docs how it passes on visitors' addresses, so checks 4 and 5 are important. `VISITOR_IP_HEADER` in `render.yaml` sets which header the app uses.

## Step 6: share it

Give people the web address and the demo key. For example: "Click Add demo key, paste the key, and ask a question."

## Good to know

- **It falls asleep.** After 15 minutes without visitors, Render stops the app. The next visitor waits a minute or more until it's awake.
- **It's slow.** The free plan has a tenth of a processor and 512 MB of memory.
- **The daily cap** is 30 model calls for all visitors together. Change it with `DEMO_DAILY_CALLS`, and the visitor limit with `DEMO_HOURLY_REQUESTS`, on the **Environment** page.
- **Updates go online by themselves.** Each push to `master` builds a new version.
- **To give out a new key,** change `DEMO_API_KEY` on the **Environment** page. The old one then stops working.
- **To take it offline,** open the app's **Settings** page on Render and suspend it.

## If something goes wrong

Look at the **Logs** page on Render first.

| What you see | What to do |
|---|---|
| `DEMO_API_KEY must be set` | Fill it in on the **Environment** page |
| `Field required`, with a name such as `chat_model` | That variable is missing |
| The page says the key didn't work | It must be the same as `DEMO_API_KEY` on the **Environment** page. After a change there, choose the save option that also deploys. |
| `connection failed` or `password authentication failed` | Copy the address from Neon again |
| `/health` says `unreachable` | The database can't be reached. Check on Neon if the project still exists. |
| "The free AI service is busy or used up" | The reason is in the logs. Often the free quota is used up for now. |
| `/ask` says there is no repo with this id | Do step 4 again |
