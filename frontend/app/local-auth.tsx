"use client";

import { useState, type FormEvent } from "react";

export function LocalAuth({ signingIn }: { signingIn: boolean }) {
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setMessage("");
    const data = Object.fromEntries(new FormData(event.currentTarget));
    try {
      const response = await fetch(signingIn ? "/api/auth/login" : "/api/auth/signup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      });
      if (!response.ok) {
        const error = await response.json().catch(() => null);
        setMessage(typeof error?.detail === "string" ? error.detail : "Check your details and try again.");
        return;
      }
      window.location.replace(signingIn ? "/#dashboard" : "/sign-in?created=1");
    } catch {
      setMessage("DeepShield could not be reached. Check that both services are running.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="localAuthForm" onSubmit={submit}>
      <h2>{signingIn ? "Sign in" : "Create an account"}</h2>
      <p>{signingIn ? "Enter your email and password to open your workspace." : "Choose your sign-in details to get started."}</p>
      {!signingIn && (
        <label>Name
          <input name="name" autoComplete="name" maxLength={80} required />
        </label>
      )}
      <label>Email address
        <input name="email" type="email" autoComplete="email" maxLength={254} required />
      </label>
      <label>Password
        <input name="password" type="password" autoComplete={signingIn ? "current-password" : "new-password"}
          minLength={signingIn ? 1 : 12} maxLength={128} required />
      </label>
      {!signingIn && <small>Use at least 12 characters.</small>}
      {message && <p role="alert">{message}</p>}
      <button type="submit" disabled={busy}>{busy ? "Please wait…" : signingIn ? "Sign in" : "Create account"}</button>
      <p>{signingIn ? "New to DeepShield? " : "Already have an account? "}
        <a href={signingIn ? "/sign-up" : "/sign-in"}>{signingIn ? "Sign up" : "Sign in"}</a>
      </p>
    </form>
  );
}

export function LocalAccount({ name }: { name: string }) {
  const [message, setMessage] = useState("");
  async function signOut() {
    setMessage("");
    try {
      const response = await fetch("/api/auth/logout", { method: "POST" });
      if (response.ok || response.status === 401) {
        window.location.replace("/sign-in");
        return;
      }
    } catch {
      // Keep the current page available so the user can retry.
    }
    setMessage("Sign-out failed. Try again.");
  }

  return (
    <div className="localAccount">
      <span title={name}>{name}</span>
      <button className="secondary" onClick={() => void signOut()}>Sign out</button>
      {message && <small role="alert">{message}</small>}
    </div>
  );
}
