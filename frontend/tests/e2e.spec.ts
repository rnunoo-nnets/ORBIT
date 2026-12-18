import { test, expect } from "@playwright/test";

test("marketing page leads to the working demo @mobile", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Intelligence for every location");
  await expect(page.getByText("Research prototype.")).toBeVisible();
  await page.getByRole("link", { name: "Launch Demo" }).first().click();
  await expect(page).toHaveURL(/\/app$/);
  await expect(page.getByRole("tab", { name: "Overview" })).toBeVisible();
});

test("overview shows observed FDIC data and the map loads H3 layers", async ({ page }) => {
  const hexResp = page.waitForResponse((r) => r.url().includes("/api/h3/layers?layer=") && r.status() === 200);
  await page.goto("/app");
  await expect(page.getByText("Market deposits (SOD)")).toBeVisible();
  await expect(page.getByText(/June 30/).first()).toBeVisible();
  const r = await hexResp; const j = await r.json();
  expect(j.n).toBeGreaterThan(100);
  await expect(page.locator("canvas").first()).toBeVisible();
});

test("geo layer switch, cell drilldown and branch filter", async ({ page }) => {
  await page.goto("/app");
  await page.getByRole("tab", { name: "Geo" }).click();
  const resp = page.waitForResponse((r) => r.url().includes("layer=population"));
  await page.getByLabel("Map layer").selectOption("population");
  expect((await resp).status()).toBe(200);
  await page.getByRole("application", { name: /Interactive map/ }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await expect(page.getByRole("dialog")).toContainText("H3 res 9");
  const br = page.waitForResponse((r) => r.url().includes("/api/branches?") && r.url().includes("county=17043"));
  await page.getByLabel("Module panel").getByText("County").locator("select").selectOption("17043");
  const bj = await (await br).json();
  expect(bj.items.every((b: any) => b.county_fips === "17043")).toBeTruthy();
});

test("candidates table, incremental evaluation, optimization job and twin scenario", async ({ page }) => {
  await page.goto("/app");
  await page.getByRole("tab", { name: "Candidates" }).click();
  await expect(page.locator("table.tbl tbody tr").first()).toBeVisible({ timeout: 30_000 });
  await page.getByRole("button", { name: "compute" }).first().click();
  await expect(page.getByRole("button", { name: "compute" }).first()).toBeVisible();
  await page.getByRole("button", { name: "+ scenario" }).first().click();

  await page.getByRole("tab", { name: "Optimize" }).click();
  await page.getByRole("button", { name: "Run Optimization" }).click();
  await expect(page.getByText(/result (optimal|feasible|feasible_time_limited|infeasible)/)).toBeVisible({ timeout: 90_000 });
  await expect(page.getByText("Net incremental network deposits")).toBeVisible();

  await page.getByRole("tab", { name: "Twin" }).click();
  await expect(page.getByText("Interventions (1)")).toBeVisible();
  await page.getByRole("button", { name: "Save & simulate" }).click();
  await expect(page.getByText("Gross proposed-site deposits")).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText(/Monte Carlo \(\d+ draws/)).toBeVisible();
});

test("monitor shows real metrics and copilot answers from data", async ({ page }) => {
  await page.goto("/app");
  await page.getByRole("tab", { name: "Monitor" }).click();
  await expect(page.getByText("gnn_hetero").first()).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("naive_persistence").first()).toBeVisible();
  await page.getByRole("tab", { name: "Copilot" }).click();
  await page.getByLabel("Question").fill("Explain why 892664cdbdbffff is promising and how confident the forecast is");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByText(/80% interval/)).toBeVisible({ timeout: 30_000 });
});
