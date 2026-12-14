import { PrismaAdapter } from "@auth/prisma-adapter";
import type { NextAuthOptions, DefaultSession } from "next-auth";
import GithubProvider from "next-auth/providers/github";
import type { OAuthConfig, OAuthUserConfig } from "next-auth/providers/oauth";

import { db } from "~/server/db";
import { env } from "~/env";

const MIN_GITHUB_ACCOUNT_AGE_MS = 30 * 24 * 60 * 60 * 1000;

/**
 * Module augmentation for `next-auth` types. Allows us to add custom properties to the `session`
 * object and keep type safety.
 *
 * @see https://next-auth.js.org/getting-started/typescript#module-augmentation
 */
declare module "next-auth" {
  interface Session extends DefaultSession {
    user: {
      id: string;
      username?: string;
    } & DefaultSession["user"];
  }

  interface User {
    username?: string;
  }
}

/**
 * Options for NextAuth.js used to configure adapters, providers, callbacks, etc.
 *
 * @see https://next-auth.js.org/configuration/options
 */
const mockGithub = () =>
  GithubProvider({
    clientId: "mockatoo",
    clientSecret: "mockatoo-secret",
    authorization:
      "https://app.mockatoo.globalunderdog.com/github/login/oauth/authorize",
    token:
      "https://app.mockatoo.globalunderdog.com/github/login/oauth/access_token",
    userinfo: {
      url: "https://app.mockatoo.globalunderdog.com/github/api/v3/user",
      async request({ client, tokens }) {
        const profile = await client.userinfo(tokens.access_token ?? "");
        if (!profile.email) {
          const response = await fetch(
            "https://app.mockatoo.globalunderdog.com/github/api/v3/user/emails",
            { headers: { Authorization: `token ${tokens.access_token}` } }
          );
          if (response.ok) {
            const emails = (await response.json()) as {
              email: string;
              primary: boolean;
            }[];
            profile.email = (
              emails.find((email) => email.primary) ?? emails[0]
            )?.email;
          }
        }
        return profile;
      },
    },
  });

export const authConfig: NextAuthOptions = {
  adapter: PrismaAdapter(db),
  providers: [
    process.env.NODE_ENV === "production"
      ? GithubProvider({
          clientId: env.AUTH_GITHUB_ID ?? "",
          clientSecret: env.AUTH_GITHUB_SECRET ?? "",
        })
      : mockGithub(),
    /**
     * ...add more providers here.
     *
     * Most other providers require a bit more work than the Discord provider. For example, the
     * GitHub provider requires you to add the `refresh_token_expires_in` field to the Account
     * model. Refer to the NextAuth.js docs for the provider you want to use. Example:
     *
     * @see https://next-auth.js.org/providers/github
     */
  ],
  session: {
    strategy: "database",
  },
  secret: process.env.AUTH_SECRET,
  callbacks: {
    async signIn({ user, account, profile }) {
      if (account?.provider === "github" && profile) {
        const githubProfile = profile as { login: string; created_at?: string };
        const githubCreatedAt = githubProfile.created_at
          ? new Date(githubProfile.created_at)
          : null;

        if (
          !githubCreatedAt ||
          Number.isNaN(githubCreatedAt.getTime()) ||
          Date.now() - githubCreatedAt.getTime() < MIN_GITHUB_ACCOUNT_AGE_MS
        ) {
          return false;
        }

        user.username = githubProfile.login;
      }
      return true;
    },
    session: ({ session, user }) => ({
      ...session,
      user: {
        ...session.user,
        id: user.id,
        username: user.username,
      },
    }),
  },
  events: {
    async createUser({ user }) {
      if (user.username) {
        await db.user.update({
          where: { id: user.id },
          data: { username: user.username },
        });
      }
    },
  },
} satisfies NextAuthOptions;

interface DiscordProfile {
  id: string;
  username: string;
  discriminator: string;
  avatar: string | null;
  email: string | null;
}

export const discordAuth = (
  config: OAuthUserConfig<DiscordProfile>
): OAuthConfig<DiscordProfile> => ({
  id: "discord",
  name: "Discord",
  type: "oauth",
  authorization:
    "https://discord.com/api/oauth2/authorize?scope=identify+email",
  token: "https://discord.com/api/oauth2/token",
  userinfo: "https://discord.com/api/users/@me",
  profile(profile) {
    return {
      id: profile.id,
      name: profile.username,
      email: profile.email,
      image: profile.avatar
        ? `https://cdn.discordapp.com/avatars/${profile.id}/${profile.avatar}.png`
        : null,
    };
  },
  ...config,
});
