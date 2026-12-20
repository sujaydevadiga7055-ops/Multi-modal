import { SignIn, SignUp } from "@clerk/nextjs";
import { ShieldCheck } from "lucide-react";

export function AuthScreen({ mode }: { mode: "sign-in" | "sign-up" }) {
  const enabled = process.env.DEEPSHIELD_REQUIRE_AUTH === "1";
  const appearance = {
    variables: {
      colorPrimary: "#ac3328",
      colorBackground: "#fffdfa",
      colorForeground: "#261f23",
      borderRadius: "0.75rem",
    },
  };

  return (
    <main className="authScreen">
      <section className="authBrand">
        <div className="authWordmark"><ShieldCheck aria-hidden /> DeepShield AI</div>
        <h1>Media analysis workspace</h1>
        <p>Inspect images, audio, and video and revisit your results from your account.</p>
      </section>
      <section className="authForm" aria-label={mode === "sign-in" ? "Sign in" : "Create an account"}>
        {!enabled ? (
          <div>
            <h2>Accounts are off in local mode</h2>
            <a className="primary" href="/">Open workspace</a>
          </div>
        ) : mode === "sign-in" ? (
          <SignIn path="/sign-in" routing="path" signUpUrl="/sign-up"
            fallbackRedirectUrl="/#dashboard" appearance={appearance} />
        ) : (
          <SignUp path="/sign-up" routing="path" signInUrl="/sign-in"
            fallbackRedirectUrl="/#dashboard" appearance={appearance} />
        )}
      </section>
    </main>
  );
}
