# DeepShield accounts

## Local accounts

Run `node scripts/start.mjs` and open `http://localhost:3000`. Choose **Sign up**, create an account, then **Sign in**. The launcher enables local accounts unless Clerk is configured. Account records and sessions live in the local SQLite database under `var/`. Passwords are hashed with scrypt. Existing local-mode analysis history stays in its original database, and each new account starts with private history.

Local accounts are for the loopback application. Use Clerk for hosted deployments, Google sign-in, phone verification, or email-based recovery. To explicitly choose local accounts on a machine that already has Clerk configured, set `DEEPSHIELD_AUTH_MODE=local` before starting the launcher.

## Configure Clerk

In the Clerk Dashboard, create a development application and enable email and phone as sign-in and sign-up identifiers. Enable email and SMS verification, then enable Google under social connections. Check Clerk's allowed SMS destinations and quotas for the phone numbers you plan to use. For production, configure the production instance and Google credentials as required by Clerk, and use the actual HTTPS application origin.

Copy `frontend/.env.local.example` to `frontend/.env.local`. Set the publishable and secret keys from Clerk and set `DEEPSHIELD_AUTH_ORIGIN` to the exact frontend origin you use in your browser. Keep the secret key and proxy token in server-side environment variables.

## Start from Windows PowerShell

In the project root, run this once to generate a proxy token, then paste its output into `DEEPSHIELD_AUTH_PROXY_TOKEN` in `frontend/.env.local`.

```powershell
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
```

Install frontend dependencies once with `npm --prefix frontend ci`. Then start both services from the project root:

```powershell
node scripts/start.mjs
```

The launcher reads the Next.js environment and passes the required account settings to the backend.

Open `http://localhost:3000` after the launcher reports that DeepShield is ready. Sign in or create an account and open the account menu from the header. The provider configuration controls which identifiers and verification methods appear. Keep the backend private. For production, use the public Clerk publishable key when building Next.js and supply secrets to the running services through your deployment secret store.

The browser uses the Next.js gateway, which verifies the Clerk session and sends identity to FastAPI over a private server-to-server connection. Both services must receive the same proxy token. Session cookies and authorization headers are stripped from requests forwarded to FastAPI. The authenticated history database is separate for each account. Existing local history remains in its original database and is available in local mode.
