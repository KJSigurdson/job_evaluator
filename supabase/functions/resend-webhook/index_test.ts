import { assertEquals } from "jsr:@std/assert@1";
import { Webhook } from "npm:svix@1";
import { importFunction } from "../_test_support.ts";

const SECRET = "whsec_" + btoa("0123456789abcdef0123456789abcdef");

const mod = await importFunction<typeof import("./index.ts")>(
  new URL("./index.ts", import.meta.url).href,
  { SUPABASE_URL: "http://localhost:54321", SUPABASE_SERVICE_ROLE_KEY: "test-key", RESEND_WEBHOOK_SECRET: SECRET },
);
const { linkPath, toRow, makeHandler, EVENT_TYPES } = mod;
type Row = import("./index.ts").EmailEventRow;

function clickEvent(tags: unknown = { category: "match_digest", audience: "user", arm: "full" }) {
  return {
    type: "email.clicked",
    created_at: "2026-12-02T10:00:00.000Z",
    data: {
      email_id: "em_123",
      from: "True North <digest@example.org>",
      to: ["someone@example.com"],
      subject: "3 new roles matched your profile",
      tags,
      click: {
        link: "https://proj.supabase.co/functions/v1/track-click?m=abc&t=deadbeef",
        userAgent: "Mozilla/5.0",
        ipAddress: "203.0.113.7",
        timestamp: "2026-12-02T10:00:00.000Z",
      },
    },
  };
}

function signedRequest(payload: unknown, { id = "msg_1", secret = SECRET } = {}) {
  const body = JSON.stringify(payload);
  const ts = new Date();
  const signature = new Webhook(secret).sign(id, ts, body);
  return new Request("http://localhost/resend-webhook", {
    method: "POST",
    body,
    headers: {
      "svix-id": id,
      "svix-timestamp": String(Math.floor(ts.getTime() / 1000)),
      "svix-signature": signature,
    },
  });
}

function recorder(error: { message: string } | null = null) {
  const rows: Row[] = [];
  const insert = (row: Row) => {
    rows.push(row);
    return Promise.resolve({ error });
  };
  return { rows, insert };
}

Deno.test("linkPath keeps host + path, drops query and fragment", () => {
  assertEquals(linkPath("https://a.example:8443/x/y?m=1&t=2#f"), "a.example:8443/x/y");
  assertEquals(linkPath("not a url"), null);
  assertEquals(linkPath(undefined), null);
});

Deno.test("toRow: click row has only allowed fields — no to/from/subject/IP/query", () => {
  const row = toRow("msg_1", clickEvent())!;
  assertEquals(row, {
    svix_id: "msg_1",
    email_id: "em_123",
    event_type: "email.clicked",
    category: "match_digest",
    audience: "user",
    arm: "full",
    occurred_at: "2026-12-02T10:00:00.000Z",
    link_path: "proj.supabase.co/functions/v1/track-click",
    user_agent: "Mozilla/5.0",
  });
  const serialized = JSON.stringify(row);
  for (const leak of ["someone@example.com", "digest@example.org", "new roles", "203.0.113.7", "deadbeef"]) {
    assertEquals(serialized.includes(leak), false, leak);
  }
});

Deno.test("toRow: non-click events get no link_path / user_agent", () => {
  const ev = { ...clickEvent(), type: "email.delivered" };
  const row = toRow("msg_2", ev)!;
  assertEquals([row.event_type, row.link_path, row.user_agent], ["email.delivered", null, null]);
});

Deno.test("toRow: ignores other categories, missing/array tags, unknown types", () => {
  assertEquals(toRow("m", clickEvent({ category: "confirm_email" })), null);
  assertEquals(toRow("m", clickEvent(null)), null);
  const noTags = clickEvent();
  delete (noTags.data as { tags?: unknown }).tags;
  assertEquals(toRow("m", noTags), null);
  assertEquals(toRow("m", clickEvent([{ name: "category", value: "match_digest" }])), null);
  assertEquals(toRow("m", { ...clickEvent(), type: "domain.created" }), null);
  assertEquals(toRow("m", { ...clickEvent(), type: "email.received" }), null);
});

Deno.test("toRow: skips events missing NOT NULL email_id / created_at", () => {
  const noEmailId = clickEvent();
  delete (noEmailId.data as { email_id?: string }).email_id;
  assertEquals(toRow("m", noEmailId), null);
  const noCreated: Record<string, unknown> = clickEvent();
  delete noCreated.created_at;
  assertEquals(toRow("m", noCreated), null);
});

Deno.test("EVENT_TYPES equals the email_events CHECK list in the migration", async () => {
  const sql = await Deno.readTextFile(new URL("../../migrations/20261202120000_email_events.sql", import.meta.url));
  const check = sql.match(/event_type\s+text not null check \(event_type in \(([^)]*)\)\)/)!;
  const fromSql = [...check[1].matchAll(/'([^']+)'/g)].map((m) => m[1]).sort();
  assertEquals([...EVENT_TYPES].sort(), fromSql);
});

Deno.test("handler: valid signature + digest event -> one insert, 200", async () => {
  const { rows, insert } = recorder();
  const resp = await makeHandler(SECRET, insert)(signedRequest(clickEvent()));
  assertEquals(resp.status, 200);
  assertEquals(rows.length, 1);
  assertEquals(rows[0].svix_id, "msg_1");
});

Deno.test("handler: bad signature -> 400, nothing written", async () => {
  const { rows, insert } = recorder();
  const other = "whsec_" + btoa("ffffffffffffffffffffffffffffffff");
  const resp = await makeHandler(SECRET, insert)(signedRequest(clickEvent(), { secret: other }));
  assertEquals(resp.status, 400);
  assertEquals(rows.length, 0);
});

Deno.test("handler: tampered body -> 400", async () => {
  const { rows, insert } = recorder();
  const good = signedRequest(clickEvent());
  const tampered = new Request(good.url, {
    method: "POST",
    headers: good.headers,
    body: JSON.stringify({ ...clickEvent(), type: "email.opened" }),
  });
  assertEquals((await makeHandler(SECRET, insert)(tampered)).status, 400);
  assertEquals(rows.length, 0);
});

Deno.test("handler: missing svix headers -> 400", async () => {
  const { rows, insert } = recorder();
  const req = new Request("http://localhost/", { method: "POST", body: "{}" });
  assertEquals((await makeHandler(SECRET, insert)(req)).status, 400);
  assertEquals(rows.length, 0);
});

Deno.test("handler: non-digest event -> 200 without writing", async () => {
  const { rows, insert } = recorder();
  const resp = await makeHandler(SECRET, insert)(signedRequest(clickEvent({ category: "other" })));
  assertEquals(resp.status, 200);
  assertEquals(rows.length, 0);
});

Deno.test("handler: DB error -> 500 so Resend retries", async () => {
  const { insert } = recorder({ message: "boom" });
  assertEquals((await makeHandler(SECRET, insert)(signedRequest(clickEvent()))).status, 500);
});

Deno.test("handler: non-POST -> 405", async () => {
  const { insert } = recorder();
  assertEquals((await makeHandler(SECRET, insert)(new Request("http://localhost/"))).status, 405);
});
