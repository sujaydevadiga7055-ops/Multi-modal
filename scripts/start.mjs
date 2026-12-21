import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { createServer } from "node:net";
import { createRequire } from "node:module";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const frontend = join(root, "frontend");
const production = process.argv.includes("--production");
const host = production ? "0.0.0.0" : "localhost";
const port = production ? Number(process.env.PORT ?? 10000) : 3000;
const python = production ? "python" : process.platform === "win32"
  ? join(root, ".venv", "Scripts", "python.exe")
  : join(root, ".venv", "bin", "python");
const api = "http://127.0.0.1:8010";
const website = `http://${production ? "127.0.0.1" : host}:${port}`;
const children = [];
let stopping = false;

async function checkPort(host, port) {
  await new Promise((resolve, reject) => {
    const listener = createServer();
    listener.once("error", reject);
    listener.listen(port, host, () => listener.close(resolve));
  });
}

function start(command, args, cwd, env) {
  const child = spawn(command, args, { cwd, env, stdio: "inherit" });
  const done = new Promise((resolve) => {
    child.once("error", (error) => resolve({ error }));
    child.once("exit", (code, signal) => resolve({ code, signal }));
  });
  children.push({ child, done });
  return done;
}

function stop() {
  stopping = true;
  for (const { child } of children) {
    if (child.exitCode === null && child.signalCode === null) child.kill();
  }
}

async function waitFor(url, isReady) {
  for (let attempt = 0; attempt < 60; attempt++) {
    if (stopping) return;
    try {
      const response = await fetch(url, {
        redirect: "manual",
        signal: AbortSignal.timeout(1000),
      });
      await response.body?.cancel();
      if (isReady(response)) return;
    } catch {
      // The process may still be starting.
    }
    await delay(1000);
  }
  throw new Error(`Timed out waiting for ${url}. Check the server output above.`);
}

process.once("SIGINT", stop);
process.once("SIGTERM", stop);

try {
  if (!production && !existsSync(python)) {
    throw new Error("Python environment missing. Create .venv and install the backend dependencies first.");
  }

  const require = createRequire(join(frontend, "package.json"));
  let next;
  try {
    next = require.resolve("next/dist/bin/next");
  } catch {
    throw new Error("Frontend dependencies missing. Run npm ci in the frontend folder once.");
  }

  await Promise.all([checkPort("127.0.0.1", 8010), checkPort(host, port)]);

  const backendEnv = { ...process.env, OMP_NUM_THREADS: process.env.OMP_NUM_THREADS || "4" };
  require("@next/env").loadEnvConfig(frontend, !production);
  process.env.DEEPSHIELD_AUTH_ORIGIN ??= process.env.RENDER_EXTERNAL_URL;
  process.env.DEEPSHIELD_AUTH_MODE ??= process.env.DEEPSHIELD_REQUIRE_AUTH === "1" ? "clerk" : "local";
  for (const key of ["DEEPSHIELD_AUTH_MODE", "DEEPSHIELD_AUTH_ORIGIN", "DEEPSHIELD_REQUIRE_AUTH", "DEEPSHIELD_AUTH_PROXY_TOKEN"]) {
    if (process.env[key] !== undefined) backendEnv[key] = process.env[key];
  }

  if (!stopping) {
    const backend = start(python, [
      "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8010",
    ], root, backendEnv);
    const backendReady = await Promise.race([
      waitFor(`${api}/health`, (response) => response.ok).then(() => true),
      backend.then(() => false),
    ]);
    if (!backendReady && !stopping) throw new Error("Backend exited during startup. See the output above.");

    if (!stopping) {
      const web = start(process.execPath, [
        next, production ? "start" : "dev", "--hostname", host, "--port", String(port),
      ], frontend, {
        ...process.env,
        DEEPSHIELD_API: api,
      });
      const exited = Promise.race([backend, web]);
      const frontendReady = await Promise.race([
        waitFor(website, (response) => response.ok || [302, 303, 307, 308].includes(response.status))
          .then(() => true),
        exited.then(() => false),
      ]);
      if (frontendReady && !stopping) {
        console.log(`\nDeepShield is ready at ${website}. Press Ctrl+C to stop both services.\n`);
      }
      const result = await exited;
      if (!stopping) throw result.error ?? new Error(
        `A DeepShield service exited (${result.signal ?? result.code}). See the output above.`,
      );
    }
  }
} catch (error) {
  if (!stopping) {
    console.error(error.code === "EADDRINUSE"
      ? `Port ${port} or 8010 is already in use.`
      : error.message);
    process.exitCode = 1;
  }
} finally {
  stop();
  await Promise.all(children.map(({ done }) => done));
}
