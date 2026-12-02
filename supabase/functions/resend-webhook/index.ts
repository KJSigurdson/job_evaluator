// supabase/functions/resend-webhook/index.ts
//
// Resend webhook receiver -> public.email_events, for match-digest email stats.
//
// Verify JWT is OFF for this function: Resend calls it with no Supabase
// session. Authentication is the Svix signature (RESEND_WEBHOOK_SECRET,
// the endpoint's "whsec_..." signing secret from the Resend dashboard),
// checked against the RAW request body before anything is parsed or stored.
//
// Only events tagged category=match_digest by send-match-digest are stored.
// Payload shape (Resend webhook docs, docs/webhooks/emails/*): top-level
// {type, created_at, data}; data.tags is an OBJECT of name -> value (the send
// API takes an ARRAY of {name, value} — the webhook flattens it);
// data.click = {link, userAgent, ipAddress, timestamp} on email.clicked only.
// email.opened carries no user-agent field.
//
// Never stored or logged: to, from, subject, IP address, the query string
// of a clicked link, or anything from a body that fails verification.
//
// Idempotent: svix-id is the same on every retry of one event, so a Resend
// retry hits on conflict (svix_id) do nothing. A database
// error returns 500 so Resend retries.

import { Webhook } from "npm:svix@1";
import { createClient } from "npm:@supabase/supabase-js@2";

// Must equal email_events' event_type CHECK list.
export const EVENT_TYPES = new Set([
  "email.sent",
  "email.delivered",
  "email.delivery_delayed",
  "email.bounced",
  "email.complained",
  "email.failed",
  "email.suppressed",
  "email.opened",
  "email.clicked",
]);

const CATEGORY = "match_digest";

export interface EmailEventRow {
  svix_id: string;
  email_id: string;
  event_type: string;
  category: string;
  audience: string | null;
  arm: string | null;
  occurred_at: string;
  link_path: string | null;
  user_agent: string | null;
}

// host + path of a clicked link — never the query string or fragment
// (tracked links carry match ids/HMAC tokens there).
export function linkPath(link: unknown): string | null {
  if (typeof link !== "string" || !link) return null;
  try {
    const u = new URL(link);
    return `${u.host}${u.pathname}`;
  } catch {
    return null;
  }
}

function str(v: unknown): string | null {
  return typeof v === "string" && v ? v : null;
}

// Verified event -> row, or null when it isn't ours to store.
// deno-lint-ignore no-explicit-any
export function toRow(svixId: string, event: any): EmailEventRow | null {
  const type = event?.type;
  if (typeof type !== "string" || !EVENT_TYPES.has(type)) return null;
  const data = event?.data ?? {};
  const tags = data.tags;
  if (!tags || typeof tags !== "object" || Array.isArray(tags)) return null;
  if (tags.category !== CATEGORY) return null;

  // email_id and occurred_at are NOT NULL in email_events: an event missing
  // either can never be stored, so skip it (200) rather than 500 into a
  // retry loop that can't succeed.
  const emailId = str(data.email_id);
  const occurredAt = str(event.created_at);
  if (!emailId || !occurredAt) {
    console.warn(`resend-webhook: ${type} missing email_id/created_at — skipped (svix_id=${svixId})`);
    return null;
  }

  const isClick = type === "email.clicked";
  return {
    svix_id: svixId,
    email_id: emailId,
    event_type: type,
    category: CATEGORY,
    audience: str(tags.audience),
    arm: str(tags.arm),
    occurred_at: occurredAt,
    link_path: isClick ? linkPath(data.click?.link) : null,
    user_agent: isClick ? str(data.click?.userAgent) : null,
  };
}

export type InsertFn = (row: EmailEventRow) => Promise<{ error: { message: string } | null }>;

export function makeHandler(secret: string, insert: InsertFn) {
  const wh = new Webhook(secret);
  return async (req: Request): Promise<Response> => {
    if (req.method !== "POST") return new Response("method_not_allowed", { status: 405 });

    const body = await req.text();
    const svixId = req.headers.get("svix-id");
    const svixTimestamp = req.headers.get("svix-timestamp");
    const svixSignature = req.headers.get("svix-signature");
    if (!svixId || !svixTimestamp || !svixSignature) {
      console.warn("resend-webhook: missing svix headers");
      return new Response("bad_request", { status: 400 });
    }

    // deno-lint-ignore no-explicit-any
    let event: any;
    try {
      event = wh.verify(body, {
        "svix-id": svixId,
        "svix-timestamp": svixTimestamp,
        "svix-signature": svixSignature,
      });
    } catch {
      console.warn("resend-webhook: signature verification failed");
      return new Response("invalid_signature", { status: 400 });
    }

    const row = toRow(svixId, event);
    if (!row) return new Response("ignored", { status: 200 });

    const { error } = await insert(row);
    if (error) {
      console.error(`resend-webhook: insert failed for svix_id=${svixId}: ${error.message}`);
      return new Response("db_error", { status: 500 });
    }
    return new Response("ok", { status: 200 });
  };
}

const SUPABASE_URL = Deno.env.get("SUPABASE_URL");
const SERVICE = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY");
const SECRET = Deno.env.get("RESEND_WEBHOOK_SECRET");

if (!SUPABASE_URL || !SERVICE || !SECRET) {
  console.error("resend-webhook: missing SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY / RESEND_WEBHOOK_SECRET");
  Deno.serve(() => new Response("server_misconfigured", { status: 500 }));
} else {
  const admin = createClient(SUPABASE_URL, SERVICE);
  Deno.serve(makeHandler(SECRET, async (row) => {
    const { error } = await admin
      .from("email_events")
      .upsert(row, { onConflict: "svix_id", ignoreDuplicates: true });
    return { error };
  }));
}
