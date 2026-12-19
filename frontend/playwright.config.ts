import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "./tests", timeout: 120_000, retries: 0,
  use: { baseURL: process.env.NEXUS_URL || "http://localhost:3000", launchOptions: { executablePath: process.env.CHROME_PATH || undefined }, viewport: { width: 1440, height: 900 } },
  projects: [{ name: "desktop" }, { name: "mobile", use: { viewport: { width: 390, height: 844 } }, grep: /@mobile/ }],
});
