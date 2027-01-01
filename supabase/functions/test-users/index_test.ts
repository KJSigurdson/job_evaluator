import { assert, assertEquals } from "jsr:@std/assert@1";
import { importFunction } from "../_test_support.ts";

const { handle, isTestUser, corsHeaders, MAX_TEST_USERS, TABLES_TO_CLEAR, TEST_DOMAIN } = await importFunction<
  typeof import("./index.ts")
>(new URL("./index.ts", import.meta.url).href);
type AuthUser = import("./index.ts").AuthUser;
type Deps = import("./index.ts").Deps;

const ID = "00000000-0000-4000-8000-00000000000";
const user = (n: number, over: Partial<AuthUser> = {}): AuthUser => ({
  id: ID + n,
  email: `test-${n}@${TEST_DOMAIN}`,
  created_at: `2027-01-0${n}T00:00:00Z`,
  app_metadata: { test_user: true },
  ...over,
});
const real = user(9, { email: "real@example.org", app_metadata: {} });

function setup(users: AuthUser[] = [], over: Partial<Deps> = {}) {
  const calls: string[] = [];
  const deps: Deps = {
    getCallerId: () => Promise.resolve("admin"),
    isAdmin: (id) => Promise.resolve(id === "admin"),
    listUsers: () => Promise.resolve(users),
    getUser: (id) => Promise.resolve(users.find((u) => u.id === id) ?? null),
    createUser: (email) => (calls.push("create"), Promise.resolve(user(1, { email }))),
    hideProfile: () => (calls.push("hide"), Promise.resolve()),
    signInLink: (email) => (calls.push("link"), Promise.resolve(`https://link/${email}`)),
    clearRows: (table) => (calls.push(table), Promise.resolve()),
    deleteUser: (id) => (calls.push(`delete ${id}`), Promise.resolve()),
    ...over,
  };
  const send = async (body: unknown) => {
    const res = await handle(
      new Request("https://f", { method: "POST", body: typeof body === "string" ? body : JSON.stringify(body) }),
      deps,
    );
    return { status: res.status, body: await res.json() };
  };
  return { calls, send };
}

Deno.test("only a signed-in admin gets through, whatever the action", async () => {
  for (const action of ["create", "list", "link", "delete"]) {
    const out = setup([user(1)], { getCallerId: () => Promise.resolve(null) });
    assertEquals((await out.send({ action, userId: ID + 1 })).status, 401);
    const other = setup([user(1)], { getCallerId: () => Promise.resolve("someone") });
    assertEquals((await other.send({ action, userId: ID + 1 })).status, 403);
    assertEquals([...out.calls, ...other.calls], []);
  }
});

Deno.test("create: hidden from the statistics before the link is made", async () => {
  const { calls, send } = setup();
  const res = await send({ action: "create" });
  assertEquals(res.status, 200);
  assert(res.body.link.includes(`@${TEST_DOMAIN}`));
  assertEquals(calls, ["create", "hide", "link"]);
});

Deno.test("create: leaves no half-made user behind, and stops at the limit", async () => {
  const broken = setup([], { hideProfile: () => Promise.reject(new Error("no")) });
  assertEquals((await broken.send({ action: "create" })).status, 500);
  assertEquals(broken.calls, ["create", `delete ${ID}1`]);

  const full = setup(Array.from({ length: MAX_TEST_USERS }, () => user(1)));
  assertEquals((await full.send({ action: "create" })).status, 409);
  assertEquals(full.calls, []);
});

Deno.test("link and delete never touch a real user", async () => {
  const flagOnly = user(7, { email: "real@example.org" });
  const addressOnly = user(8, { app_metadata: {} });
  for (const target of [real, flagOnly, addressOnly]) {
    for (const action of ["link", "delete"]) {
      const { calls, send } = setup([target]);
      assertEquals((await send({ action, userId: target.id })).status, 404);
      assertEquals(calls, []);
    }
  }
  assert(!isTestUser(user(1, { email: `x@${TEST_DOMAIN}.evil.com` })));
});

Deno.test("delete: clears the tables that don't cascade, the account last", async () => {
  const { calls, send } = setup([user(1)]);
  assertEquals((await send({ action: "delete", userId: ID + 1 })).body, { deleted: ID + 1 });
  assertEquals(calls, [...TABLES_TO_CLEAR, `delete ${ID}1`]);

  const stuck = setup([user(1)], { clearRows: () => Promise.reject(new Error("no")) });
  assertEquals((await stuck.send({ action: "delete", userId: ID + 1 })).status, 500);
  assertEquals(stuck.calls, []);
});

Deno.test("list: test users only, newest first", async () => {
  const { send } = setup([user(1), real, user(2)]);
  const { body } = await send({ action: "list" });
  assertEquals(body.users.map((u: { id: string }) => u.id), [ID + 2, ID + 1]);
});

Deno.test("bad requests", async () => {
  const { send } = setup([user(1)]);
  assertEquals((await send("{")).body.error, "bad_json");
  assertEquals((await send({ action: "nope" })).body.error, "bad_action");
  assertEquals((await send({ action: "delete", userId: "1" })).body.error, "bad_user_id");
  assertEquals((await handle(new Request("https://f"), null)).status, 405);
  assertEquals(corsHeaders("https://evil.com")["Access-Control-Allow-Origin"], undefined);
});
