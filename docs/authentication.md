# DeepShield accounts

DeepShield uses Clerk for account creation, verification, password recovery where enabled, and Google sign-in. Authentication is opt-in for existing local installations. The public website must run with authentication enabled on both services.

## Configure Clerk

In the Clerk Dashboard, create a development application and enable email and phone as sign-in and sign-up identifiers. Enable email and SMS verification, then enable Google under social connections. Check Clerk's allowed SMS destinations and quotas for the phone numbers you plan to use. For production, configure the production instance and Google credentials as required by Clerk, and use the actual HTTPS application origin.

Copy `frontend/.env.local.example` to `frontend/.env.local`. Set the publishable and secret keys from Clerk and set `DEEPSHIELD_AUTH_ORIGIN` to the exact frontend origin you use in your browser. Keep the secret key and proxy token in server-side environment variables.

## Start from Windows PowerShell

In the project root, run this once to generate a proxy token, then paste its output into `DEEPSHIELD_AUTH_PROXY_TOKEN` in `frontend/.env.local`.

```powershell
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
```

In the backend terminal, from the project root, run:

```powershell
$env:DEEPSHIELD_REQUIRE_AUTH = "1"
$env:DEEPSHIELD_AUTH_PROXY_TOKEN = ((Get-Content .\frontend\.env.local |
    Where-Object { $_ -match '^DEEPSHIELD_AUTH_PROXY_TOKEN=' }) -split '=', 2)[1]
$env:DEEPSHIELD_IMAGE_MODEL = "clip-binary"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8010
```

In the frontend terminal, start from the project root:

```powershell
cd frontend
npm ci
npm run dev -- --hostname localhost
```

Open `http://localhost:3000` using the hostname configured above. Sign in or create an account and open the account menu from the header. The provider configuration controls which identifiers and verification methods appear. Keep the backend private. For production, use the public Clerk publishable key when building Next.js and supply secrets to the running services through your deployment secret store.

The browser uses the Next.js gateway, which verifies the Clerk session and sends identity to FastAPI over a private server-to-server connection. Both services must receive the same proxy token. Session cookies and authorization headers are stripped from requests forwarded to FastAPI. The authenticated history database is separate for each account. Existing local history remains in its original database and is available in local mode.
