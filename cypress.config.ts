import { defineConfig } from "cypress";

export default defineConfig({
  projectId: "3p1ow3",
  e2e: {
    setupNodeEvents(on, config) {
      // implement node event listeners here
    },
    supportFile: "testing/support/e2e.ts",
    specPattern: "testing/e2e/**/*.cy.{js,jsx,ts,tsx}",
    chromeWebSecurity: false,
    baseUrl: 'http://localhost:3000',
    video: false
  },
});
