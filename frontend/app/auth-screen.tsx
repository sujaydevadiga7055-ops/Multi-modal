import { LocalAuth } from "./local-auth";
import { SignIn, SignUp } from "@clerk/nextjs";
import { ArrowRight, Fingerprint, ShieldCheck } from "lucide-react";

const appearance = {
  variables: {
    colorPrimary: "#ac3328",
    colorBackground: "#fffdfa",
    colorForeground: "#261f23",
    colorInput: "#fcf7f3",
    colorInputForeground: "#261f23",
    borderRadius: "0.875rem",
  },
  elements: {
    rootBox: "authClerkRoot",
    cardBox: "authClerkCard",
    card: "authClerkBody",
  },
};

export function AuthScreen({ mode }: { mode: "sign-in" | "sign-up" }) {
  const enabled = process.env.DEEPSHIELD_REQUIRE_AUTH === "1";
  const signingIn = mode === "sign-in";
  const local = process.env.DEEPSHIELD_AUTH_MODE === "local";

  return (
    <main className="authScreen">
      <div className="authCard">
        <section className="authBrand">
          <Fingerprint className="authPrint" aria-hidden="true" strokeWidth={0.75} />
          <div className="authWordmark">
            <span><ShieldCheck size={24} aria-hidden="true" /></span>
            DeepShield AI
          </div>
          <h1>{signingIn ? "Welcome back." : "Create your workspace."}</h1>
          <p>
            {signingIn
              ? "Sign in to analyze media and revisit your saved reports."
              : "Create an account to keep your image, audio, and video analyses together."}
          </p>
          <a className="authSwitch" href={signingIn ? "/sign-up" : "/sign-in"}>
            {signingIn ? "Create an account" : "Sign in"} <ArrowRight size={17} aria-hidden="true" />
          </a>
        </section>
        <section className="authForm" aria-label={signingIn ? "Sign in" : "Create an account"}>
          {local ? <LocalAuth signingIn={signingIn} /> : !enabled ? (
            <div className="authSetup">
              <h2>{signingIn ? "Sign in" : "Create an account"}</h2>
              <p>Connect a Clerk project to enable Google, email, and phone sign-in.</p>
              <a className="authSetupButton" href="https://github.com/sujaydevadiga7055-ops/Multi-modal/blob/feature/deepshield-ai-v2/docs/authentication.md">
                Account setup guide <ArrowRight size={17} aria-hidden="true" />
              </a>
              <a className="authLocalLink" href="/#dashboard">Continue in local mode</a>
            </div>
          ) : signingIn ? (
            <SignIn path="/sign-in" routing="path" signUpUrl="/sign-up"
              forceRedirectUrl="/#dashboard" appearance={appearance} />
          ) : (
            <SignUp path="/sign-up" routing="path" signInUrl="/sign-in"
              forceRedirectUrl="/#dashboard" appearance={appearance} />
          )}
        </section>
      </div>
    </main>
  );
}
