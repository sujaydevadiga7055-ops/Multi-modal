import assert from "node:assert/strict";
import { chromium } from "playwright-core";

const app = process.env.DEEPSHIELD_E2E_URL || "http://127.0.0.1:3000";
const sample = process.env.DEEPSHIELD_E2E_AUDIO;
assert(
  sample,
  "Set DEEPSHIELD_E2E_AUDIO to a supported WAV containing speech.",
);
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || "/usr/bin/chromium",
  args: ["--no-sandbox"],
});
try {
  const page = await browser.newPage({
    viewport: { width: 1360, height: 900 },
    acceptDownloads: true,
  });
  await page.goto(app);
  await page.getByRole("heading", { name: "Examine the evidence." }).waitFor();
  assert.equal(await page.locator(".shell").getAttribute("data-theme"), "light");
  await page.getByRole("link", { name: "Open workspace" }).click();
  await page.getByRole("heading", { name: "Media forensics studio" }).waitFor();
  await page.getByRole("link", { name: "Audio analysis", exact: true }).click();
  await page.getByRole("heading", { name: "Upload media" }).waitFor();
  await page.locator("input[type=file]").setInputFiles(sample);
  const analysisResponse = page.waitForResponse(
    (response) => response.url().endsWith("/api/analyze/audio") && response.ok(),
  );
  await page.getByRole("button", { name: "Run analysis" }).click();
  const analysis = await (await analysisResponse).json();
  const verdict = page.locator(".audioVerdict");
  await verdict.waitFor({ timeout: 45_000 });
  assert.match(await verdict.textContent(), /^(Real|Fake|Inconclusive)$/);
  assert.equal(await page.locator(".result meter").count(), 0);
  const report = await page.request.get(new URL(`/api/reports/${analysis.id}`, app).toString());
  assert.match(report.headers()["content-disposition"], /attachment.*deepshield-.*\.json/);
  const data = await report.json();
  assert.equal(data.media, "audio");
  await page.getByRole("link", { name: "History", exact: true }).click();
  await page
    .getByRole("button", { name: /Audio analysis/ })
    .first()
    .click();
  await verdict.waitFor();
  await page.getByRole("button", { name: "Switch to dark theme" }).click();
  assert.equal(
    await page.locator(".shell").getAttribute("data-theme"),
    "dark",
  );

  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "Toggle navigation" }).click();
  await page.getByRole("link", { name: "Image analysis", exact: true }).click();
  await page.getByRole("heading", { name: "Image analysis" }).waitFor();
  await page.getByText("image_model_3class_v2.pth").waitFor();
  assert.equal(
    await page.getByRole("button", { name: "Run analysis" }).isDisabled(),
    true,
  );
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  console.log(
    "Desktop upload, real inference, history, report API, theme switching and mobile navigation passed.",
  );
} finally {
  await browser.close();
}
