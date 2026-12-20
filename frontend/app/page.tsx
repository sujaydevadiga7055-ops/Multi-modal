import Workspace from "./workspace";

export default function Home() {
  return <Workspace accountsEnabled={process.env.DEEPSHIELD_REQUIRE_AUTH === "1"} />;
}
