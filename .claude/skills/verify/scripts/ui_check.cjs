// Drive the built UI in headless Chromium and save a screenshot of each step.
// Run from an Agentic-Search-UI checkout (it provides Playwright), after
// smoke.py has created the accounts:
//   node <backend>/.claude/skills/verify/scripts/ui_check.cjs
const fs = require("node:fs");
const path = require("node:path");
const { createRequire } = require("node:module");

const { chromium, expect } = createRequire(path.join(process.cwd(), "package.json"))(
  "@playwright/test",
);
const base = `http://127.0.0.1:${process.env.PORT || 7860}`;
const shots = path.join(process.env.VERIFY_DIR || "/tmp/agentic-search-verify", "screenshots");

(async () => {
  fs.rmSync(shots, { recursive: true, force: true });
  fs.mkdirSync(shots, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  page.on("pageerror", (error) => console.log(`page error: ${error.message}`));
  let count = 0;
  const step = async (label, run) => {
    const file = path.join(shots, `${++count}-${label.replaceAll(" ", "-")}.png`);
    try {
      await run();
      console.log(`PASS  ${label}`);
    } catch (error) {
      process.exitCode = 1;
      console.log(`FAIL  ${label} (at ${page.url()})\n      ${error.message}`);
    }
    await page.screenshot({ path: file });
    console.log(`      ${file}`);
  };
  const signIn = async (password) => {
    await page.fill('input[name="email"]', "admin@example.com");
    await page.fill('input[name="password"]', password);
    await page.click('button[type="submit"]');
  };

  await step("wrong password is refused", async () => {
    await page.goto(`${base}/auth/login`);
    await signIn("wrong");
    await expect(page.getByRole("alert")).toBeVisible();
  });
  await step("admin signs in", async () => {
    await signIn("verify-only-password");
    await page.waitForURL("**/space/apps/**");
  });
  await step("search finds the uploaded document", async () => {
    await page.goto(`${base}/space/apps/search`);
    await page.getByLabel("Search query").fill("zorblax beacons");
    await page.getByLabel("Search query").press("Enter");
    await expect(page.getByText("Zorblax Protocol").first()).toBeVisible();
  });
  await step("datasets page lists the corpus", async () => {
    await page.goto(`${base}/space/datasets`);
    await expect(page.getByText("ML Knowledge Base").first()).toBeVisible();
  });
  await browser.close();
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
