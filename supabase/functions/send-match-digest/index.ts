// supabase/functions/send-match-digest/index.ts
//
// Called server-to-server BY THE PIPELINE at the end of a user's loop, when that
// user opted in and >=1 new match was inserted this run. Authenticated with a
// shared secret (PIPELINE_SHARED_SECRET), NOT a user JWT — there is no browser
// in this path. The caller passes only { user_id, matches[] }; this function
// looks up the opt-in flag and the recipient email itself and refuses to send
// if the user hasn't opted in, so a buggy/hostile caller can't email anyone.

import { createClient } from "https://esm.sh/@supabase/supabase-js@2";

interface DigestMatch {
  title: string;
  org: string | null;
  location: string | null;
  fit_score: number | null;
  // Still sent by the pipeline for the full arm, but no longer rendered
  // (2026-12-04: the run-on bullet block was unreadable in email).
  why_fits?: string | null;
  // jobs.enrichment.summary — neutral ~100-word role description, sent for
  // every arm. This is the text shown under each title.
  summary?: string | null;
  url: string | null;
  // Match-feedback links (src/feedback_token.py) — optional; absent when the
  // pipeline has no MATCH_FEEDBACK_SECRET. They open the /rate page, which
  // records nothing until the user's browser POSTs to match-feedback.
  rate_up_url?: string | null;
  rate_down_url?: string | null;
}

// "See all" link shown when the digest was capped (total_new > matches sent).
// Same UTM convention as the footer link. /matches confirmed live 2026-12-04.
export const MATCHES_PAGE_URL =
  "https://truenorthjobsearch.org/matches?utm_source=digest&utm_medium=email&utm_campaign=match_digest&utm_content=see_all_matches";

// Resend send tags — read back by resend-webhook (data.tags.category etc.)
// to attribute delivery/open/click events to this digest. Resend allows only
// ASCII letters, digits, _ and - in tag names and values (max 256 chars).
const APPLICATION_SUPPORT_EXPERIMENT = "application_support_v1";

export function tagValue(raw: string | null | undefined): string {
  const cleaned = (raw ?? "").replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 256);
  return cleaned || "none";
}

export function buildTags(isAdmin: boolean, arm: string | null | undefined) {
  return [
    { name: "category", value: "match_digest" },
    { name: "audience", value: isAdmin ? "admin" : "user" },
    { name: "arm", value: tagValue(arm) },
  ];
}

// Sender display name + reply-to. The address itself stays whatever the
// MATCH_EMAIL_FROM secret holds (bare "a@b" or "Name <a@b>"); only the
// display name is set here.
export const SENDER_NAME = "True North";
export const REPLY_TO = "kalle@truenorthjobsearch.org";

export function senderFrom(raw: string): string {
  const m = raw.match(/<([^<>]+)>\s*$/);
  return `${SENDER_NAME} <${(m ? m[1] : raw).trim()}>`;
}

Deno.serve(async (req) => {
  const reqId = crypto.randomUUID().slice(0, 8);
  if (req.method !== "POST") return json({ error: "method_not_allowed" }, 405);

  const SUPABASE_URL = Deno.env.get("SUPABASE_URL")!;
  const SERVICE = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!;
  const RESEND_API_KEY = Deno.env.get("RESEND_API_KEY")!;
  const FROM = Deno.env.get("MATCH_EMAIL_FROM")!;
  const SHARED = Deno.env.get("PIPELINE_SHARED_SECRET")!;

  const missing = Object.entries({ SUPABASE_URL, SERVICE, RESEND_API_KEY, FROM, SHARED })
    .filter(([, v]) => !v).map(([k]) => k);
  if (missing.length) {
    console.error(`[${reqId}] missing secrets: ${missing.join(", ")}`);
    return json({ error: "server_misconfigured", missing }, 500);
  }

  // 1. Authenticate the caller (the pipeline) via shared secret.
  if (req.headers.get("x-pipeline-secret") !== SHARED) {
    console.warn(`[${reqId}] bad or missing pipeline secret`);
    return json({ error: "unauthorized" }, 401);
  }

  // 2. Parse body.
  let body: { user_id?: string; matches?: DigestMatch[]; total_new?: number };
  try {
    body = await req.json();
  } catch {
    return json({ error: "bad_json" }, 400);
  }
  const userId = body.user_id;
  const matches = Array.isArray(body.matches) ? body.matches : [];
  if (!userId || matches.length === 0) {
    return json({ error: "user_id and non-empty matches required" }, 400);
  }

  const admin = createClient(SUPABASE_URL, SERVICE);

  // 3. Re-check opt-in server-side — never trust the caller on whether to send.
  const { data: profile, error: profErr } = await admin
    .from("profiles")
    .select("email_on_match, display_name, is_admin")
    .eq("user_id", userId)
    .maybeSingle();
  if (profErr) {
    console.error(`[${reqId}] profile lookup failed: ${profErr.message}`);
    return json({ error: "profile_lookup_failed" }, 500);
  }
  if (!profile?.email_on_match) {
    console.log(`[${reqId}] user ${userId} not opted in — skipping`);
    return json({ ok: true, skipped: "not_opted_in" }, 200);
  }

  // 4. Resolve the recipient's auth email server-side (admin API).
  const { data: userData, error: userErr } = await admin.auth.admin.getUserById(userId);
  const email = userData?.user?.email;
  if (userErr || !email) {
    console.error(`[${reqId}] could not resolve email for ${userId}: ${userErr?.message ?? "none"}`);
    return json({ error: "no_recipient_email" }, 422);
  }

  // 5. Render + send. Sort by fit_score desc so the strongest match leads.
  const sorted = [...matches].sort((a, b) => (b.fit_score ?? 0) - (a.fit_score ?? 0));
  // total_new: sendable matches queued before the pipeline's top-N cap.
  // Optional — absent/invalid means "no cap note", unchanged subject.
  const totalNew = Number.isInteger(body.total_new) ? body.total_new as number : null;
  const subject = buildSubject(sorted.length, totalNew);
  const html = renderHtml(sorted, profile.display_name ?? null, totalNew);

  // Experiment arm for the send tags only — never changes what is rendered.
  // No row (admins, pre-experiment users) -> 'none'. A failed lookup also
  // tags 'none' (logged) rather than blocking the email.
  const { data: assignment, error: armErr } = await admin
    .from("experiment_assignments")
    .select("arm")
    .eq("user_id", userId)
    .eq("experiment", APPLICATION_SUPPORT_EXPERIMENT)
    .maybeSingle();
  if (armErr) console.warn(`[${reqId}] arm lookup failed, tagging arm=none: ${armErr.message}`);
  const tags = buildTags(profile.is_admin === true, armErr ? null : assignment?.arm);

  const resp = await fetch("https://api.resend.com/emails", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${RESEND_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ from: senderFrom(FROM), reply_to: REPLY_TO, to: email, subject, html, tags }),
  });

  if (!resp.ok) {
    const detail = await resp.text();
    console.error(`[${reqId}] resend failed: status=${resp.status} detail=${detail}`);
    return json({ error: "send_failed", status: resp.status, detail }, 502);
  }

  console.log(`[${reqId}] digest sent to ${userId} (${sorted.length} match(es))`);
  return json({ ok: true, sent: sorted.length }, 200);
});

function esc(s: string | null | undefined): string {
  return (s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]!
  ));
}

export function renderRateLinks(m: DigestMatch): string {
  if (!m.rate_up_url || !m.rate_down_url) return "";
  const link = "color:#555;text-decoration:none;border:1px solid #ddd;border-radius:14px;padding:3px 10px;";
  return `<div style="font-size:13px;margin-top:8px;">
          <a href="${esc(m.rate_up_url)}" style="${link}">Good match 👍</a>
          &nbsp;<a href="${esc(m.rate_down_url)}" style="${link}">Not for me 👎</a>
        </div>`;
}

// Capped digest (total_new > sent): the subject counts every new match, not
// just the top N emailed. Otherwise unchanged, incl. the 1-match singular.
export function buildSubject(sent: number, totalNew: number | null): string {
  if (totalNew != null && Number.isInteger(totalNew) && totalNew > sent) {
    return `${totalNew} new roles matched your profile`;
  }
  return sent === 1 ? `1 new role matched your profile` : `${sent} new roles matched your profile`;
}

export function renderCapNote(sent: number, totalNew: number | null): string {
  if (totalNew == null || totalNew <= sent) return "";
  return `<p style="font-size:14px;color:#444;margin:0 0 8px;">Your top ${sent} of ${totalNew} new matches. ` +
    `<a href="${esc(MATCHES_PAGE_URL)}" style="color:#1a5fb4;text-decoration:none;font-weight:600;">See all in True North →</a></p>`;
}

export function renderHtml(matches: DigestMatch[], name: string | null, totalNew: number | null = null): string {
  const greeting = name ? `Hi ${esc(name)},` : "Hi,";
  const rows = matches.map((m) => {
    const pct = m.fit_score != null ? `${Math.round(m.fit_score * 100)}% fit` : "";
    const loc = m.location ? ` · ${esc(m.location)}` : "";
    const org = m.org ? esc(m.org) : "";
    const titleLine = m.url
      ? `<a href="${esc(m.url)}" style="color:#1a5fb4;text-decoration:none;font-weight:600;">${esc(m.title)}</a>`
      : `<span style="font-weight:600;">${esc(m.title)}</span>`;
    return `
      <tr><td style="padding:16px 0;border-bottom:1px solid #eee;">
        <div style="font-size:16px;margin-bottom:4px;">${titleLine}</div>
        <div style="font-size:13px;color:#666;margin-bottom:6px;">${org}${loc}${pct ? ` · <strong style="color:#2a7;">${pct}</strong>` : ""}</div>
        ${m.summary ? `<div style="font-size:14px;color:#333;line-height:1.5;margin-bottom:8px;">${esc(m.summary)}</div>` : ""}
        ${renderRateLinks(m)}
      </td></tr>`;
  }).join("");

  return `
  <div style="font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;max-width:560px;margin:0 auto;padding:24px;color:#222;">
    <p style="font-size:15px;">${greeting}</p>
    <p style="font-size:15px;">Here ${matches.length === 1 ? "is a new role" : "are new roles"} True North matched to your profile:</p>
    ${renderCapNote(matches.length, totalNew)}
    <table style="width:100%;border-collapse:collapse;">${rows}</table>
    <p style="font-size:12px;color:#999;margin-top:24px;">
      You're getting this because you signed up for True North match emails.
      <a href="https://truenorthjobsearch.org/preferences?utm_source=digest&utm_medium=email&utm_campaign=match_digest&utm_content=profile_unsubscribe">Manage match emails</a>.
    </p>
  </div>`;
}

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}
