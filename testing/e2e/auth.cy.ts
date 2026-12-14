describe("GitHub authentication", () => {
  it("reaches the Mockatoo login page without credentials", () => {
    cy.visit("/api/auth/signin/github");
    cy.get('button[type="submit"]').click({ force: true });
    cy.origin("https://app.mockatoo.globalunderdog.com", () => {
      cy.get("#email").should("be.visible");
      cy.get("#password").should("be.visible");
    });
  });

  it("signs in with Mockatoo credentials", () => {
    const email = Cypress.env("MOCKATOO_TEST_EMAIL") as string | undefined;
    const password = Cypress.env("MOCKATOO_TEST_PASSWORD") as
      | string
      | undefined;
    if (!email || !password) {
      cy.log(
        "MOCKATOO_TEST_EMAIL and MOCKATOO_TEST_PASSWORD are not set; skipping"
      );
      return;
    }

    cy.loginWithMockGithub(email, password);
    cy.url().should("not.include", "/api/auth/signin");
  });
});
