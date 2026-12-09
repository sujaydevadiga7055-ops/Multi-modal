import type { Metadata } from "next";
import "./styles.css";

export const metadata: Metadata = {
  title: "DeepShield AI | Media Authenticity",
  description: "Inspect image, audio, and video with local forensic models.",
};

export default function Layout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
