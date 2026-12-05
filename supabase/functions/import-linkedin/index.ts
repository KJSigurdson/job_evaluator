// LinkedIn URL import for onboarding's CV step — lookup only, writes nothing
// to profile tables.
//
//   POST /functions/v1/import-linkedin      (Verify JWT ON — signed-in user)
//   Authorization: Bearer <user JWT>
//   { "linkedinUrl": "https://www.linkedin.com/in/<username>" }
//
// One Exa search (category "people") on the normalised profile URL, the same
// approach as ASTN (github.com/baisharg/astn, convex/extraction/linkedin.ts) —
// EXCEPT that ASTN takes results[0] blindly. Exa's people search is fuzzy: a
// request for /in/philippe-pépin came back as a namesake's
// /in/philippe-p%C3%A9pin-041a104b (tested 2026-12-04). So every returned
// result goes through slugsMatch() and only an exact identity match is used.
//
// Responses:
//   200 { found: true, preview, experience, education, skills, source_crawled_at }
//   200 { found: false, reason: "not_found" | "no_exact_match" }
//   400 bad_json | invalid_url        401 unauthorized       405 method_not_allowed
//   429 rate_limited                  500 server_misconfigured | server_error
//   502 lookup_failed
//
// The user is resolved from the JWT only — never from the body. The frontend
// shows the preview and saves to user_experience/user_education/profiles only
// after the user confirms. Each attempt (not invalid_url) appends one row to
// linkedin_import_attempts: slug + outcome + matched URL, never profile text.
// Profile text is never logged.
import { createClient } from "npm:@supabase/supabase-js@2";

export const DAILY_ATTEMPT_LIMIT = 5;
export const EXA_SEARCH_URL = "https://api.exa.ai/search";
const MAX_BODY_BYTES = 4 * 1024;
const DESCRIPTION_MAX = 1000;

// ---------------------------------------------------------------- URL + slug

export type NormalisedUrl = { slug: string; url: string };

/**
 * linkedin.com (any subdomain: www., br., ca. …) + /in/<username>. Query,
 * fragment, extra path segments (/en, /details/experience) and trailing slash
 * are dropped. The username is percent-decoded and lowercased. null = invalid.
 */
export function normaliseLinkedinUrl(raw: unknown): NormalisedUrl | null {
  if (typeof raw !== "string") return null;
  let s = raw.trim();
  if (!s || s.length > 2048) return null;
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(s)) s = `https://${s}`;
  let parsed: URL;
  try {
    parsed = new URL(s);
  } catch {
    return null;
  }
  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") return null;
  const host = parsed.hostname.toLowerCase();
  if (host !== "linkedin.com" && !host.endsWith(".linkedin.com")) return null;
  const segments = parsed.pathname.split("/").filter(Boolean);
  if (segments.length < 2 || segments[0].toLowerCase() !== "in") return null;
  let slug: string;
  try {
    slug = decodeURIComponent(segments[1]).toLowerCase();
  } catch {
    return null;
  }
  if (!slug || slug.length > 200 || /[\s/?#]/.test(slug)) return null;
  return { slug, url: `https://www.linkedin.com/in/${encodeURIComponent(slug)}` };
}

/** Comparison form: only [a-z0-9-], hyphens collapsed, no edge hyphens. */
export function guardSlug(slug: string): string {
  return slug.toLowerCase().replace(/[^a-z0-9-]/g, "").replace(/-+/g, "-").replace(/^-|-$/g, "");
}

// LinkedIn's de-duplication suffix, e.g. "-3133a23a": 6–12 hex chars with at
// least one digit (so a hex-only word like "facade" isn't taken for an ID).
const ID_SEGMENT = /^(?=[0-9a-f]*\d)[0-9a-f]{6,12}$/;

export function splitId(guarded: string): { base: string; id: string | null } {
  const i = guarded.lastIndexOf("-");
  if (i > 0 && ID_SEGMENT.test(guarded.slice(i + 1))) {
    return { base: guarded.slice(0, i), id: guarded.slice(i + 1) };
  }
  return { base: guarded, id: null };
}

/**
 * Identity guard. Same name part, and:
 *   - both carry an ID segment -> the IDs must match;
 *   - requested has none but the result does -> reject (a namesake);
 *   - requested has one but the result doesn't -> reject (not specified;
 *     conservative — it would be a different URL).
 */
export function slugsMatch(requested: string, candidate: string): boolean {
  const r = splitId(guardSlug(requested));
  const c = splitId(guardSlug(candidate));
  if (!r.base || r.base !== c.base) return false;
  if (r.id || c.id) return r.id === c.id;
  return true;
}

// ---------------------------------------------------------------- Exa shapes

export interface ExaPersonEntity {
  type: "person";
  properties?: {
    name?: string | null;
    location?: string | null;
    workHistory?: Array<{
      title?: string | null;
      location?: string | null;
      dates?: { from?: string | null; to?: string | null } | null;
      company?: { id?: string | null; name?: string | null } | null;
    }> | null;
    educationHistory?: Array<{
      degree?: string | null;
      dates?: { from?: string | null; to?: string | null } | null;
      institution?: { id?: string | null; name?: string | null } | null;
    }> | null;
  } | null;
}

export interface ExaResult {
  url?: string | null;
  title?: string | null;
  publishedDate?: string | null;
  text?: string | null;
  entities?: Array<{ type?: string }> | null;
}

/** First result whose URL is a linkedin /in/ profile passing slugsMatch(). */
export function pickResult(requestedSlug: string, results: ExaResult[]): ExaResult | null {
  for (const r of results) {
    const n = normaliseLinkedinUrl(r?.url);
    if (n && slugsMatch(requestedSlug, n.slug)) return r;
  }
  return null;
}

// ---------------------------------------------------------------- mapping

export interface ExperienceRow {
  title: string;
  organization: string;
  start_date: string | null; // "YYYY-MM" (or "YYYY"), like user_experience
  end_date: string | null; // null = current
  description: string | null;
}
export interface EducationRow {
  degree: string | null;
  field: string | null;
  institution: string;
  start_year: string | null; // "YYYY", like user_education (text column)
  end_year: string | null;
}
export interface ImportResult {
  found: true;
  preview: { name: string | null; headline: string | null; location: string | null; current_role: string | null };
  experience: ExperienceRow[];
  education: EducationRow[];
  skills: string | null;
  source_crawled_at: string | null;
}

const MONTHS: Record<string, string> = {
  jan: "01", feb: "02", mar: "03", apr: "04", may: "05", jun: "06",
  jul: "07", aug: "08", sep: "09", oct: "10", nov: "11", dec: "12",
};

function clean(s: string | null | undefined): string | null {
  const t = (s ?? "").trim();
  return t || null;
}

/** Exa entity date ("2021-02-01", "2021-02", "2021") -> "YYYY-MM" | "YYYY". */
function entityMonth(d: string | null | undefined): string | null {
  const m = (d ?? "").match(/^(\d{4})(?:-(\d{2}))?/);
  if (!m) return null;
  return m[2] ? `${m[1]}-${m[2]}` : m[1];
}
function entityYear(d: string | null | undefined): string | null {
  const m = (d ?? "").match(/^(\d{4})/);
  return m ? m[1] : null;
}

/** "Oct 2025" -> "2025-10", "2019" -> "2019", else null. */
function textMonth(s: string): string | null {
  const m = s.trim().match(/^(?:([A-Za-z]{3})[a-z]*\.?\s+)?(\d{4})$/);
  if (!m) return null;
  if (!m[1]) return m[2];
  const mm = MONTHS[m[1].toLowerCase()];
  return mm ? `${m[2]}-${mm}` : m[2];
}

// Date lines as Exa returns them (observed 2026-12-04):
//   "Feb 2026 - Present (9 months) in Stockholm, …", "Nov 2016 - Nov 2019 (3 years) in …",
//   "2000 - 2006 (6 years) in …"; ASTN's "Oct 2025 - Present • 3 months" also parses.
const DATE_RANGE = /^((?:[A-Za-z]{3,9}\.?\s+)?\d{4})\s*[-–—]\s*(Present|(?:[A-Za-z]{3,9}\.?\s+)?\d{4})\b/i;

function section(text: string, heading: string): string | null {
  const re = new RegExp(`(?:^|\\n)##\\s*${heading}\\s*\\n([\\s\\S]*?)(?=\\n##\\s[^#]|\\n#\\s|$)`, "i");
  const m = text.match(re);
  return m ? m[1] : null;
}

/** Split a section at every heading of the given levels ("###" or "###"+"####"). */
function headingBlocks(sectionText: string, levels: "3" | "3-4"): string[] {
  const re = levels === "3" ? /\n(?=###\s)/ : /\n(?=#{3,4}\s)/;
  const head = levels === "3" ? /^###\s/ : /^#{3,4}\s/;
  return ("\n" + sectionText).split(re).map((b) => b.trim()).filter((b) => head.test(b));
}

function escapeRe(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Exa appends its own blurb about the employer to each role, e.g. "Etraveli
 * Group is a Software Development company. … has 1,000-2,000 employees …
 * Headquartered in Stockholm …" (seen on every role in the 2026-12-05 live
 * fixture). That describes the company, not the user's role — drop it.
 */
export function isCompanyBlurb(line: string, organization: string | null): boolean {
  if (organization && new RegExp(`^${escapeRe(organization)}\\s*(\\([^)]*\\))?\\s+is\\s+an?\\s`, "i").test(line)) {
    return true;
  }
  return /\bhas [\d,]+(?:-[\d,]+)?\+? employees\b/i.test(line) && /\bHeadquartered in\b/.test(line);
}

/** Description lines of one heading block (ASTN's metadata filters + no company blurb). */
function blockDescription(block: string, organization: string | null): string | null {
  const out: string[] = [];
  for (const line of block.split("\n").slice(1)) {
    const t = line.trim();
    if (!t || t.startsWith("#")) continue;
    if (isCompanyBlurb(t, organization)) continue;
    if (DATE_RANGE.test(t)) continue;
    if (/^(Company|Department|Level):/.test(t)) continue;
    if (t.length < 50 && /^[A-Z][\w\s,]+$/.test(t) && !t.includes(".")) continue; // bare location
    out.push(t);
  }
  return out.length ? out.join("\n").slice(0, DESCRIPTION_MAX) : null;
}

function mdText(s: string): string {
  return s.replace(/\[([^\]]*)\]\([^)]*\)/g, "$1").trim();
}

function blockDates(block: string): { start: string | null; end: string | null } {
  const line = block.split("\n").map((l) => l.trim()).find((l) => DATE_RANGE.test(l));
  const d = line?.match(DATE_RANGE);
  if (!d) return { start: null, end: null };
  return { start: textMonth(d[1]), end: /^present$/i.test(d[2]) ? null : textMonth(d[2]) };
}

function stripCurrent(s: string): string {
  return s.replace(/\s*\(Current\)\s*$/i, "").trim();
}

const LINK_ONLY = /^\[([^\]]+)\]\([^)]*\)$/;
// Greedy title: splits at the LAST separator before the trailing company link.
const LINKED_ROLE = /^(.+)\s+(?:-|–|at)\s+\[([^\]]+)\]\([^)]*\)$/;
const PLAIN_ROLE_DASH = /^(.+)\s+[-–]\s+(.+)$/;
const PLAIN_ROLE_AT = /^(.+?)\s+at\s+(.+)$/;

/**
 * A "###" experience heading is either one role or a company group header:
 *   "<Title> - [<Company>](<url>) (Current)"   one role (Exa, observed)
 *   "<Title> at [<Company>](<url>)"            one role (ASTN's documented form)
 *   "[<Company>](<url>)" / bare "<Company>"    group header; its roles follow as "####"
 */
export function parseRoleHeading(raw: string): { title: string; organization: string } | { company: string } | null {
  const h = stripCurrent(raw);
  if (!h) return null;
  let m = h.match(LINK_ONLY);
  if (m) return { company: m[1].trim() };
  m = h.match(LINKED_ROLE);
  if (m) return { title: m[1].trim(), organization: m[2].trim() };
  const plain = mdText(h);
  m = plain.match(PLAIN_ROLE_DASH) ?? plain.match(PLAIN_ROLE_AT);
  if (m) return { title: m[1].trim(), organization: m[2].trim() };
  return { company: plain };
}

/** Text path: single "###" roles plus "###" company groups with "####" roles. */
export function experienceFromText(text: string): ExperienceRow[] {
  const rows: ExperienceRow[] = [];
  let company: string | null = null;
  for (const b of headingBlocks(section(text, "Experience") ?? "", "3-4")) {
    const first = b.split("\n")[0];
    if (first.startsWith("####")) {
      const title = stripCurrent(mdText(first.replace(/^####\s*/, "")));
      if (!company || !title) continue;
      const d = blockDates(b);
      rows.push({ title, organization: company, start_date: d.start, end_date: d.end, description: blockDescription(b, company) });
      continue;
    }
    const h = parseRoleHeading(first.replace(/^###\s*/, ""));
    if (!h) continue;
    if ("company" in h) {
      company = h.company || null;
      continue;
    }
    company = null;
    const d = blockDates(b);
    rows.push({ ...h, start_date: d.start, end_date: d.end, description: blockDescription(b, h.organization) });
  }
  return rows;
}

function key(s: string): string {
  return s.toLowerCase().replace(/\s+/g, " ").trim();
}

/** Entity roles; descriptions come from the matching text row (either layout). */
function experienceFromEntity(person: ExaPersonEntity, textRows: ExperienceRow[]): ExperienceRow[] {
  const rows: ExperienceRow[] = [];
  for (const w of person.properties?.workHistory ?? []) {
    const title = clean(w?.title);
    const organization = clean(w?.company?.name);
    if (!title || !organization) continue;
    const start_date = entityMonth(w?.dates?.from);
    const same = textRows.filter((t) => key(t.title) === key(title) && key(t.organization) === key(organization));
    const loose = same.length ? same : textRows.filter((t) =>
      key(t.title) === key(title) &&
      (key(t.organization).includes(key(organization)) || key(organization).includes(key(t.organization)))
    );
    const match = loose.find((t) => t.start_date === start_date) ?? loose[0];
    rows.push({
      title,
      organization,
      start_date,
      end_date: entityMonth(w?.dates?.to),
      description: match?.description ?? null,
    });
  }
  return rows;
}

function splitDegree(raw: string | null): { degree: string | null; field: string | null } {
  if (!raw) return { degree: null, field: null };
  const i = raw.lastIndexOf(",");
  return i > 0
    ? { degree: clean(raw.slice(0, i)), field: clean(raw.slice(i + 1)) }
    : { degree: raw, field: null };
}

function educationFromEntity(person: ExaPersonEntity): EducationRow[] {
  const rows: EducationRow[] = [];
  for (const e of person.properties?.educationHistory ?? []) {
    const institution = clean(e?.institution?.name);
    if (!institution) continue;
    rows.push({
      ...splitDegree(clean(e?.degree)),
      institution,
      start_year: entityYear(e?.dates?.from),
      end_year: entityYear(e?.dates?.to),
    });
  }
  return rows;
}

/**
 * Text path: "### [<Institution>](<url>)", then optional "#### <Degree>"
 * sub-blocks (one row each), each with a "2000 - 2006 (6 years) in …" line.
 * No "####" -> one row, degree null, dates from the "###" block.
 */
export function educationFromText(text: string): EducationRow[] {
  const rows: EducationRow[] = [];
  for (const b of headingBlocks(section(text, "Education") ?? "", "3")) {
    const parts = headingBlocks(b, "3-4");
    const institution = mdText(parts[0].split("\n")[0].replace(/^###\s*/, ""));
    if (!institution) continue;
    const subs = parts.slice(1);
    const year = (s: string | null) => (s ? s.slice(0, 4) : null);
    if (!subs.length) {
      const d = blockDates(parts[0]);
      rows.push({ degree: null, field: null, institution, start_year: year(d.start), end_year: year(d.end) });
      continue;
    }
    for (const s of subs) {
      const d = blockDates(s);
      rows.push({
        ...splitDegree(clean(mdText(s.split("\n")[0].replace(/^####\s*/, "")))),
        institution,
        start_year: year(d.start),
        end_year: year(d.end),
      });
    }
  }
  return rows;
}

/** ASTN's parseSkills: bullets, then ·/•/| separated, then commas/lines. */
export function parseSkills(text: string): string[] {
  const sec = section(text, "Skills");
  if (!sec) return [];
  let items: string[];
  const bullets = sec.match(/^[-*]\s+(.+)$/gm);
  if (bullets?.length) {
    items = bullets.map((b) => b.replace(/^[-*]\s+/, ""));
  } else if (/[·•|]/.test(sec)) {
    items = sec.split(/[·•|\n]/);
  } else {
    items = sec.split("\n").flatMap((l) => l.split(","));
  }
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of items) {
    const s = raw.trim();
    if (!s || s.startsWith("#") || seen.has(s.toLowerCase())) continue;
    seen.add(s.toLowerCase());
    out.push(s);
  }
  return out;
}

/** Result title is usually "Name - Headline" / "Name | Headline" (± "| LinkedIn"). */
function nameAndHeadline(title: string | null | undefined): { name: string | null; headline: string | null } {
  const t = (title ?? "").replace(/\s*[|\-–]\s*LinkedIn\s*$/i, "").trim();
  const m = t.match(/^(.+?)\s+[|\-–]\s+(.+)$/);
  return m ? { name: clean(m[1]), headline: clean(m[2]) } : { name: clean(t), headline: null };
}

/**
 * Exa's people text opens "# <Name>", then the LinkedIn headline line (live
 * fixture: no headline in the result title, only the name).
 */
function headlineFromText(text: string): string | null {
  const lines = text.split("\n");
  const i = lines.findIndex((l) => /^#\s/.test(l));
  if (i < 0) return null;
  for (const l of lines.slice(i + 1)) {
    const t = l.trim();
    if (!t) continue;
    return t.startsWith("#") ? null : t.slice(0, 300);
  }
  return null;
}

function validIso(d: string | null | undefined): string | null {
  if (!d) return null;
  const ms = Date.parse(d);
  return Number.isNaN(ms) ? null : new Date(ms).toISOString();
}

export function mapProfile(r: ExaResult): ImportResult {
  const text = r.text ?? "";
  const person = (r.entities ?? []).find((e) => e?.type === "person") as ExaPersonEntity | undefined;
  const fromTitle = nameAndHeadline(r.title);

  const textExp = experienceFromText(text);
  const entityExp = person ? experienceFromEntity(person, textExp) : [];
  const experience = entityExp.length ? entityExp : textExp;
  const entityEdu = person ? educationFromEntity(person) : [];
  const education = entityEdu.length ? entityEdu : educationFromText(text);
  const skills = parseSkills(text);

  const current = experience.find((e) => e.end_date === null && e.start_date !== null) ?? null;
  return {
    found: true,
    preview: {
      name: clean(person?.properties?.name) ?? fromTitle.name,
      headline: fromTitle.headline ?? headlineFromText(text),
      location: clean(person?.properties?.location),
      current_role: current ? `${current.title} — ${current.organization}` : null,
    },
    experience,
    education,
    skills: skills.length ? skills.join(", ") : null,
    source_crawled_at: validIso(r.publishedDate),
  };
}

// ---------------------------------------------------------------- HTTP

export const ALLOWED_ORIGINS = ["https://truenorthjobsearch.org", "https://www.truenorthjobsearch.org"];
// Lovable hosts for THIS project only: <id>.lovableproject.com and
// id-preview--<id>.lovable.app (first host label is the id, or ends "--<id>").
export const LOVABLE_PROJECT_ID = "2ffe5d10-a939-43fa-867a-41bf07ed4ef0";
const LOVABLE_SUFFIXES = [".lovable.app", ".lovableproject.com"];

export function isAllowedOrigin(origin: string | null): boolean {
  if (!origin) return false;
  if (ALLOWED_ORIGINS.includes(origin)) return true;
  let u: URL;
  try {
    u = new URL(origin);
  } catch {
    return false;
  }
  if (u.protocol !== "https:" || u.origin !== origin) return false;
  const suffix = LOVABLE_SUFFIXES.find((s) => u.hostname.endsWith(s));
  if (!suffix) return false;
  const label = u.hostname.slice(0, -suffix.length);
  return label === LOVABLE_PROJECT_ID || label.endsWith(`--${LOVABLE_PROJECT_ID}`);
}

export function corsHeaders(origin: string | null): Record<string, string> {
  const h: Record<string, string> = {
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "authorization, apikey, content-type, x-client-info",
    "Access-Control-Max-Age": "86400",
    "Vary": "Origin",
  };
  if (isAllowedOrigin(origin)) h["Access-Control-Allow-Origin"] = origin!;
  return h;
}

export type Outcome = "hit" | "not_found" | "no_exact_match" | "rate_limited" | "error";

export interface AttemptRow {
  user_id: string;
  requested_slug: string;
  outcome: Outcome;
  matched_url: string | null;
  source_crawled_at: string | null;
}

export interface Deps {
  exaApiKey: string;
  /** user id from the request's JWT, or null if absent/invalid. */
  getUserId(req: Request): Promise<string | null>;
  /** attempts logged for this user at/after sinceIso; throws on failure. */
  countAttemptsSince(userId: string, sinceIso: string): Promise<number>;
  /** append one attempt row; must not throw. */
  logAttempt(row: AttemptRow): Promise<void>;
  fetch: typeof fetch;
  now(): Date;
}

export function utcDayStart(now: Date): string {
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate())).toISOString();
}

export function exaRequestBody(url: string) {
  return { query: url, category: "people", numResults: 3, type: "auto", contents: { text: { verbosity: "full" } } };
}

export async function handle(req: Request, deps: Deps): Promise<Response> {
  const origin = req.headers.get("origin");
  const respond = (body: unknown, status: number) =>
    new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json", ...corsHeaders(origin) },
    });

  if (req.method === "OPTIONS") return new Response(null, { status: 204, headers: corsHeaders(origin) });
  if (req.method !== "POST") return respond({ error: "method_not_allowed" }, 405);
  if (!deps.exaApiKey) {
    console.error("import-linkedin: missing EXA_API_KEY, SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY");
    return respond({ error: "server_misconfigured" }, 500);
  }

  const userId = await deps.getUserId(req);
  if (!userId) return respond({ error: "unauthorized" }, 401);

  let body: Record<string, unknown>;
  try {
    const text = await req.text();
    if (text.length > MAX_BODY_BYTES) return respond({ error: "bad_json" }, 400);
    const parsed = JSON.parse(text);
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) throw new Error();
    body = parsed;
  } catch {
    return respond({ error: "bad_json" }, 400);
  }

  const norm = normaliseLinkedinUrl(body.linkedinUrl);
  if (!norm) return respond({ error: "invalid_url" }, 400);

  const log = (outcome: Outcome, matched: ExaResult | null = null, crawled: string | null = null) =>
    deps.logAttempt({
      user_id: userId,
      requested_slug: norm.slug,
      outcome,
      matched_url: matched?.url ?? null,
      source_crawled_at: crawled,
    });

  let used: number;
  try {
    used = await deps.countAttemptsSince(userId, utcDayStart(deps.now()));
  } catch (e) {
    console.error(`import-linkedin: attempt count failed: ${(e as Error).message}`);
    return respond({ error: "server_error" }, 500); // fail closed — Exa costs money
  }
  if (used >= DAILY_ATTEMPT_LIMIT) {
    await log("rate_limited");
    return respond({ error: "rate_limited" }, 429);
  }

  let results: ExaResult[];
  try {
    const resp = await deps.fetch(EXA_SEARCH_URL, {
      method: "POST",
      headers: { "x-api-key": deps.exaApiKey, "Content-Type": "application/json" },
      body: JSON.stringify(exaRequestBody(norm.url)),
    });
    if (!resp.ok) {
      await resp.body?.cancel();
      throw new Error(`exa status ${resp.status}`);
    }
    const data = await resp.json();
    results = Array.isArray(data?.results) ? data.results : [];
  } catch (e) {
    console.error(`import-linkedin: exa lookup failed: ${(e as Error).message}`);
    await log("error");
    return respond({ error: "lookup_failed" }, 502);
  }

  if (results.length === 0) {
    await log("not_found");
    return respond({ found: false, reason: "not_found" }, 200);
  }
  const hit = pickResult(norm.slug, results);
  if (!hit) {
    await log("no_exact_match");
    console.log(`import-linkedin: no_exact_match (${results.length} result(s) rejected)`);
    return respond({ found: false, reason: "no_exact_match" }, 200);
  }

  const mapped = mapProfile(hit);
  await log("hit", hit, mapped.source_crawled_at);
  console.log("import-linkedin: hit");
  return respond(mapped, 200);
}

// ---------------------------------------------------------------- wiring

function realDeps(): Deps {
  const url = Deno.env.get("SUPABASE_URL") ?? "";
  const key = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") ?? "";
  const admin = url && key ? createClient(url, key, { auth: { persistSession: false } }) : null;
  return {
    exaApiKey: admin ? Deno.env.get("EXA_API_KEY") ?? "" : "",
    async getUserId(req) {
      const jwt = req.headers.get("authorization")?.match(/^Bearer\s+(.+)$/i)?.[1];
      if (!jwt || !admin) return null;
      const { data, error } = await admin.auth.getUser(jwt);
      return error ? null : data.user?.id ?? null;
    },
    async countAttemptsSince(userId, sinceIso) {
      const { count, error } = await admin!
        .from("linkedin_import_attempts")
        .select("id", { count: "exact", head: true })
        .eq("user_id", userId)
        .gte("created_at", sinceIso);
      if (error) throw new Error(error.message);
      return count ?? 0;
    },
    async logAttempt(row) {
      const { error } = await admin!.from("linkedin_import_attempts").insert(row);
      if (error) console.error(`import-linkedin: attempt log insert failed: ${error.code}`);
    },
    fetch: (...args) => fetch(...args),
    now: () => new Date(),
  };
}

const DEPS = realDeps();
Deno.serve((req: Request) => handle(req, DEPS));
