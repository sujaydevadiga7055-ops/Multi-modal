import { ClerkProvider } from "@clerk/nextjs";
import type { Metadata } from "next";
import { connection } from "next/server";
import "./styles.css";

export const metadata: Metadata = {
  title: "DeepShield AI | Media Authenticity",
  description: "Inspect image, audio, and video with local forensic models.",
};

export default async function Layout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  await connection();
  const accountsEnabled = process.env.DEEPSHIELD_AUTH_MODE !== "local"
    && process.env.DEEPSHIELD_REQUIRE_AUTH === "1"
    && !!process.env.NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY;

  return (
    <html lang="en">
      <body>
        {accountsEnabled ? (
          <ClerkProvider signInUrl="/sign-in" signUpUrl="/sign-up" afterSignOutUrl="/sign-in">
            {children}
          </ClerkProvider>
        ) : children}
      </body>
    </html>
  );
}
