import { cookies } from "next/headers";
import { redirect } from "next/navigation";
import Workspace from "./workspace";

export default async function Home() {
  if (process.env.DEEPSHIELD_AUTH_MODE === "local") {
    const token = (await cookies()).get("deepshield_session")?.value;
    if (!token) redirect("/sign-in");

    const api = process.env.DEEPSHIELD_API ?? "http://127.0.0.1:8010";
    const session = await fetch(`${api}/api/auth/session`, {
      cache: "no-store",
      headers: { cookie: `deepshield_session=${encodeURIComponent(token)}` },
      signal: AbortSignal.timeout(5000),
    });
    if (session.status === 401) redirect("/sign-in");
    if (!session.ok) throw new Error("DeepShield could not verify the local session.");
    const { name } = await session.json() as { name: string };
    return <Workspace localAccount={name} />;
  }
  return <Workspace accountsEnabled={process.env.DEEPSHIELD_REQUIRE_AUTH === "1"} />;
}
