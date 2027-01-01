// Throw-away test users for the admin page (front end: src/components/admin-test-users.tsx).
//
//   POST /functions/v1/test-users      (Verify JWT ON — signed-in admin)
//   Authorization: Bearer <user JWT>
//   { "action": "create" }                 -> 200 { user, link }
//   { "action": "link", "userId": uuid }   -> 200 { user, link }   a fresh link, same user
//   { "action": "list" }                   -> 200 { users }
//   { "action": "delete", "userId": uuid } -> 200 { deleted: uuid }
//
//   400 bad_json | bad_action | bad_user_id      401 unauthorized      403 forbidden
//   404 not_a_test_user      405 method_not_allowed      409 too_many
//   500 server_misconfigured | server_error
//
// Safety:
//   - The caller is resolved from the JWT only, and must have profiles.is_admin.
//   - "link" and "delete" refuse anyone who is not a test user, judged by BOTH app_metadata.test_user
//     (only settable with the service role key) and the test address. A real user's sign-in link or
//     data can never be reached from here, not even by an admin.
//   - Links are sign-in credentials: returned to the admin, never logged.
//   - No email is sent: generateLink only returns the link.
//
// A test user starts with profiles.archived_at set, which keeps them out of the admin statistics and
// the daily run. A first search they start themselves still works, since a single-user run ignores
// archived_at. email_on_match is off, so no digest goes to an address that does not exist.
import { createClient } from "npm:@supabase/supabase-js@2";

export const SITE_URL = "https://truenorthjobsearch.org";
export const TEST_DOMAIN = "test.truenorthjobsearch.org";
export const MAX_TEST_USERS = 20;
const MAX_BODY_BYTES = 1024;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/**
 * Tables with a user_id that do NOT cascade from auth.users or profiles (checked 1 Jan 2027).
 * Everything else goes when the auth user is deleted.
 */
export const TABLES_TO_CLEAR = [
  "matches_v2",
  "tier1_verdicts",
  "pipeline_run_users",
  "experience_achievements",
  "experiences",
  "user_education",
  "onboarding_events",
  "user_consents",
] as const;

export type AuthUser = {
  id: string;
  email?: string | null;
  created_at: string;
  last_sign_in_at?: string | null;
  app_metadata?: Record<string, unknown> | null;
};

export type TestUser = { id: string; name: string; created_at: string; last_sign_in_at: string | null };

export function isTestUser(user: AuthUser | null | undefined): user is AuthUser {
  return user?.app_metadata?.["test_user"] === true &&
    (user.email ?? "").toLowerCase().endsWith(`@${TEST_DOMAIN}`);
}

export function toTestUser(user: AuthUser): TestUser {
  return {
    id: user.id,
    name: (user.email ?? "").split("@")[0],
    created_at: user.created_at,
    last_sign_in_at: user.last_sign_in_at ?? null,
  };
}

// ---------------------------------------------------------------- CORS: the live site only

export const ALLOWED_ORIGINS = [SITE_URL, "https://www.truenorthjobsearch.org"];

export function corsHeaders(origin: string | null): Record<string, string> {
  const h: Record<string, string> = {
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "authorization, apikey, content-type, x-client-info",
    "Access-Control-Max-Age": "86400",
    "Vary": "Origin",
  };
  if (origin && ALLOWED_ORIGINS.includes(origin)) h["Access-Control-Allow-Origin"] = origin;
  return h;
}

// ---------------------------------------------------------------- handler

/** Everything that touches Supabase; each throws on failure. null = not configured. */
export interface Deps {
  getCallerId(req: Request): Promise<string | null>;
  isAdmin(userId: string): Promise<boolean>;
  listUsers(): Promise<AuthUser[]>;
  getUser(userId: string): Promise<AuthUser | null>;
  createUser(email: string, name: string): Promise<AuthUser>;
  /** archived, no digests. */
  hideProfile(userId: string): Promise<void>;
  signInLink(email: string): Promise<string>;
  clearRows(table: string, userId: string): Promise<void>;
  deleteUser(userId: string): Promise<void>;
}

export async function handle(req: Request, deps: Deps | null): Promise<Response> {
  const origin = req.headers.get("origin");
  const respond = (body: unknown, status = 200) =>
    new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json", "Cache-Control": "no-store", ...corsHeaders(origin) },
    });

  if (req.method === "OPTIONS") return new Response(null, { status: 204, headers: corsHeaders(origin) });
  if (req.method !== "POST") return respond({ error: "method_not_allowed" }, 405);
  if (!deps) {
    console.error("test-users: missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY");
    return respond({ error: "server_misconfigured" }, 500);
  }

  let step = "authorise";
  try {
    const callerId = await deps.getCallerId(req);
    if (!callerId) return respond({ error: "unauthorized" }, 401);
    if (!(await deps.isAdmin(callerId))) return respond({ error: "forbidden" }, 403);

    let body: Record<string, unknown>;
    try {
      const text = await req.text();
      if (text.length > MAX_BODY_BYTES) return respond({ error: "bad_json" }, 400);
      const parsed = JSON.parse(text);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return respond({ error: "bad_json" }, 400);
      }
      body = parsed;
    } catch {
      return respond({ error: "bad_json" }, 400);
    }

    step = String(body.action);
    if (body.action === "list") {
      const users = (await deps.listUsers()).filter(isTestUser).map(toTestUser);
      users.sort((a, b) => b.created_at.localeCompare(a.created_at));
      return respond({ users });
    }

    if (body.action === "create") {
      if ((await deps.listUsers()).filter(isTestUser).length >= MAX_TEST_USERS) {
        return respond({ error: "too_many" }, 409);
      }
      const name = `test-${crypto.randomUUID().slice(0, 8)}`;
      const user = await deps.createUser(`${name}@${TEST_DOMAIN}`, name);
      try {
        // Before the link exists, so a test user never counts in the statistics.
        await deps.hideProfile(user.id);
        return respond({ user: toTestUser(user), link: await deps.signInLink(user.email!) });
      } catch (error) {
        await deps.deleteUser(user.id).catch(() => {});
        throw error;
      }
    }

    if (body.action === "link" || body.action === "delete") {
      const userId = body.userId;
      if (typeof userId !== "string" || !UUID.test(userId)) return respond({ error: "bad_user_id" }, 400);
      const user = await deps.getUser(userId);
      if (!isTestUser(user)) return respond({ error: "not_a_test_user" }, 404);
      if (body.action === "link") {
        return respond({ user: toTestUser(user), link: await deps.signInLink(user.email!) });
      }
      // The account goes last: if a table fails, it is still listed and can be deleted again.
      for (const table of TABLES_TO_CLEAR) await deps.clearRows(table, user.id);
      await deps.deleteUser(user.id);
      return respond({ deleted: user.id });
    }

    return respond({ error: "bad_action" }, 400);
  } catch (error) {
    console.error(`test-users: ${step} failed:`, error instanceof Error ? error.message : String(error));
    return respond({ error: "server_error" }, 500);
  }
}

// ---------------------------------------------------------------- Supabase

function realDeps(): Deps | null {
  const url = Deno.env.get("SUPABASE_URL") ?? "";
  const key = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") ?? "";
  if (!url || !key) return null;
  const admin = createClient(url, key, { auth: { persistSession: false, autoRefreshToken: false } });
  const fail = (error: { message: string } | null) => {
    if (error) throw new Error(error.message);
  };
  return {
    async getCallerId(req) {
      const jwt = req.headers.get("authorization")?.match(/^Bearer\s+(.+)$/i)?.[1];
      if (!jwt) return null;
      const { data, error } = await admin.auth.getUser(jwt);
      return error ? null : data.user?.id ?? null;
    },
    async isAdmin(userId) {
      const { data, error } = await admin.from("profiles").select("is_admin").eq("user_id", userId).maybeSingle();
      fail(error);
      return data?.is_admin === true;
    },
    async listUsers() {
      const users: AuthUser[] = [];
      for (let page = 1;; page++) {
        const { data, error } = await admin.auth.admin.listUsers({ page, perPage: 1000 });
        fail(error);
        users.push(...data.users);
        if (data.users.length < 1000) return users;
      }
    },
    async getUser(userId) {
      const { data, error } = await admin.auth.admin.getUserById(userId);
      if (error?.status === 404) return null;
      fail(error);
      return data.user;
    },
    async createUser(email, name) {
      const { data, error } = await admin.auth.admin.createUser({
        email,
        email_confirm: true,
        user_metadata: { display_name: name },
        app_metadata: { test_user: true },
      });
      fail(error);
      return data.user!;
    },
    async hideProfile(userId) {
      const { data, error } = await admin.from("profiles")
        .update({ archived_at: new Date().toISOString(), email_on_match: false })
        .eq("user_id", userId).select("user_id");
      fail(error);
      if (data?.length !== 1) throw new Error("profile not found");
    },
    async signInLink(email) {
      const { data, error } = await admin.auth.admin.generateLink({
        type: "magiclink",
        email,
        options: { redirectTo: SITE_URL },
      });
      fail(error);
      return data.properties!.action_link;
    },
    async clearRows(table, userId) {
      const { error } = await admin.from(table).delete().eq("user_id", userId);
      fail(error);
    },
    async deleteUser(userId) {
      const { error } = await admin.auth.admin.deleteUser(userId);
      fail(error);
    },
  };
}

const deps = realDeps();
Deno.serve((req: Request) => handle(req, deps));
