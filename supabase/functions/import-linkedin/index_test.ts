import { assert, assertEquals } from "jsr:@std/assert@1";
import { importFunction } from "../_test_support.ts";

const mod = await importFunction<typeof import("./index.ts")>(new URL("./index.ts", import.meta.url).href);
const {
  normaliseLinkedinUrl, slugsMatch, pickResult, mapProfile, parseSkills, handle, corsHeaders,
  experienceFromText, educationFromText, parseRoleHeading, exaRequestBody, isCompanyBlurb,
} = mod;
type Deps = import("./index.ts").Deps;
type AttemptRow = import("./index.ts").AttemptRow;

const fixture = JSON.parse(
  await Deno.readTextFile(new URL("../../../tests/fixtures/exa_linkedin_synthetic.json", import.meta.url)),
);

// Live response (2026-12-05, owner consented), trimmed: real structure + layouts, placeholder
// name/headline/About/employer write-ups. results[1..2] are redacted namesakes.
const real = JSON.parse(
  await Deno.readTextFile(new URL("../../../tests/fixtures/exa_linkedin_kalle.json", import.meta.url)),
);

// ---------------------------------------------------------------- normalisation

Deno.test("normalise: strips query, extra path, trailing slash; lowercases", () => {
  for (const raw of [
    "https://www.linkedin.com/in/Ada-Example-1a2b3c4d/",
    "linkedin.com/in/ada-example-1a2b3c4d?trk=public_profile&utm_source=x",
    "https://www.linkedin.com/in/ada-example-1a2b3c4d/details/experience/",
    "  http://linkedin.com/in/ada-example-1a2b3c4d#about ",
    "https://br.linkedin.com/in/ada-example-1a2b3c4d/en",
  ]) {
    assertEquals(normaliseLinkedinUrl(raw), {
      slug: "ada-example-1a2b3c4d",
      url: "https://www.linkedin.com/in/ada-example-1a2b3c4d",
    }, raw);
  }
});

Deno.test("normalise: percent-decodes the username", () => {
  assertEquals(normaliseLinkedinUrl("https://www.linkedin.com/in/philippe-p%C3%A9pin")?.slug, "philippe-pépin");
  assertEquals(normaliseLinkedinUrl("https://www.linkedin.com/in/philippe-pépin")?.slug, "philippe-pépin");
  assertEquals(normaliseLinkedinUrl("https://www.linkedin.com/in/philippe-pépin")?.url,
    "https://www.linkedin.com/in/philippe-p%C3%A9pin");
});

Deno.test("normalise: invalid inputs -> null", () => {
  for (const raw of [
    undefined, 42, "", "   ", "not a url",
    "https://evil.com/in/ada", "https://linkedin.com.evil.com/in/ada", "https://notlinkedin.com/in/ada",
    "https://www.linkedin.com/company/example", "https://www.linkedin.com/in/", "https://www.linkedin.com/",
    "ftp://www.linkedin.com/in/ada", "https://www.linkedin.com/in/bad%E0%A4%A",
    "https://www.linkedin.com/pub/ada/1/2/3",
  ]) {
    assertEquals(normaliseLinkedinUrl(raw), null, String(raw));
  }
});

// ---------------------------------------------------------------- identity guard

Deno.test("guard: emoji in the result slug is ignored; IDs equal", () => {
  const n = normaliseLinkedinUrl("https://www.linkedin.com/in/karl-johan-sigurdson-%F0%9F%94%B8-3133a23a")!;
  assert(slugsMatch("karl-johan-sigurdson-3133a23a", n.slug));
});

Deno.test("guard: namesake with an ID suffix is rejected when none was requested", () => {
  const n = normaliseLinkedinUrl("https://www.linkedin.com/in/philippe-p%C3%A9pin-041a104b")!;
  assertEquals(slugsMatch("philippe-pépin", n.slug), false);
});

Deno.test("guard: country subdomain and /en are ignored", () => {
  const n = normaliseLinkedinUrl("https://br.linkedin.com/in/felipe-perez-gomes-da-silva/en")!;
  assert(slugsMatch("felipe-perez-gomes-da-silva", n.slug));
});

Deno.test("guard: different IDs, different names, missing ID", () => {
  assertEquals(slugsMatch("ada-example-1a2b3c4d", "ada-example-9f8e7d6c"), false);
  assertEquals(slugsMatch("ada-example", "ada-exemple"), false);
  assertEquals(slugsMatch("ada-example-1a2b3c4d", "ada-example"), false);
  assert(slugsMatch("ada-example", "ada-example"));
  assert(slugsMatch("philippe-pépin", "philippe-pépin"));
  // hex-only words aren't IDs
  assert(slugsMatch("cafe-facade", "cafe-facade"));
  assertEquals(slugsMatch("", "anything"), false);
});

Deno.test("pickResult: checks every result, takes the first that passes", () => {
  const results = [
    { url: "https://www.linkedin.com/in/philippe-p%C3%A9pin-041a104b" },
    { url: "https://www.linkedin.com/posts/philippe-pepin_activity-123" },
    { url: "https://fr.linkedin.com/in/philippe-p%C3%A9pin/" },
    { url: "https://www.linkedin.com/in/philippe-pépin" },
  ];
  assertEquals(pickResult("philippe-pépin", results)?.url, "https://fr.linkedin.com/in/philippe-p%C3%A9pin/");
  assertEquals(pickResult("philippe-pépin", results.slice(0, 2)), null);
  assertEquals(pickResult("x", [{ url: null }, {}]), null);
});

// ---------------------------------------------------------------- mapping

const SYNTH_EXPERIENCE = [
  {
    title: "Programme Lead",
    organization: "Example Foundation",
    start_date: "2024-02",
    end_date: null,
    description: "Lead a team of four running a $5M grant programme.\nBuilt the evaluation framework now used across the foundation.",
  },
  {
    title: "Senior Research Analyst",
    organization: "Policy Lab",
    start_date: "2022-06",
    end_date: "2024-01",
    description: "Led cost-effectiveness reviews of global health charities.",
  },
  {
    title: "Research Analyst",
    organization: "Policy Lab",
    start_date: "2020-03",
    end_date: "2022-06",
    description: "Wrote cost-effectiveness analyses for global health interventions.",
  },
  {
    title: "Co-founder - Student Group",
    organization: "Effective Giving Uppsala",
    start_date: "2016-11",
    end_date: "2019-11",
    description: null,
  },
];
const SYNTH_EDUCATION = [
  { degree: "MSc", field: "Economics", institution: "Stockholm University", start_year: "2018", end_year: "2020" },
  { degree: "BSc", field: "Economics", institution: "Stockholm University", start_year: "2015", end_year: "2018" },
  { degree: null, field: null, institution: "Katedralskolan", start_year: "2012", end_year: "2015" },
];

Deno.test("mapProfile: synthetic entity fixture -> our table shapes (grouped-role descriptions found)", () => {
  assertEquals(mapProfile(fixture.results[0]), {
    found: true,
    preview: {
      name: "Ada Example",
      headline: "Programme Lead at Example Foundation",
      location: "Stockholm, Sweden",
      current_role: "Programme Lead — Example Foundation",
    },
    experience: SYNTH_EXPERIENCE,
    education: SYNTH_EDUCATION,
    skills: "Grantmaking, Cost-effectiveness analysis, Stakeholder management",
    source_crawled_at: "2026-10-15T00:00:00.000Z",
  });
});

Deno.test("text path: single '-' role, grouped ###/#### roles, education with/without ####", () => {
  const text = fixture.results[0].text;
  assertEquals(experienceFromText(text), SYNTH_EXPERIENCE);
  assertEquals(educationFromText(text), SYNTH_EDUCATION);
});

Deno.test("mapProfile: no entities -> same rows from text", () => {
  const m = mapProfile({ ...fixture.results[0], entities: undefined, publishedDate: "garbage" });
  assertEquals(m.experience, SYNTH_EXPERIENCE);
  assertEquals(m.education, SYNTH_EDUCATION);
  assertEquals(m.preview.location, null);
  assertEquals(m.preview.current_role, "Programme Lead — Example Foundation");
  assertEquals(m.source_crawled_at, null);
});

Deno.test("parseRoleHeading: role vs company-group headings", () => {
  assertEquals(parseRoleHeading("Head of Ops - [Acme](https://x) (Current)"), { title: "Head of Ops", organization: "Acme" });
  assertEquals(parseRoleHeading("Head of Ops at [Acme](https://x)"), { title: "Head of Ops", organization: "Acme" });
  assertEquals(parseRoleHeading("Co-founder - Board - [Acme](https://x)"), { title: "Co-founder - Board", organization: "Acme" });
  assertEquals(parseRoleHeading("[Acme](https://x)"), { company: "Acme" });
  assertEquals(parseRoleHeading("Acme"), { company: "Acme" });
  assertEquals(parseRoleHeading("Analyst at Acme"), { title: "Analyst", organization: "Acme" });
});

Deno.test("text path: #### roles without a preceding company group are skipped", () => {
  assertEquals(experienceFromText("## Experience\n#### Orphan Role\nJan 2020 - Present (1 year)\n"), []);
});

Deno.test("Exa request body uses ASTN's full-text verbosity", () => {
  assertEquals(exaRequestBody("https://www.linkedin.com/in/x"), {
    query: "https://www.linkedin.com/in/x", category: "people", numResults: 3, type: "auto",
    contents: { text: { verbosity: "full" } },
  });
});

Deno.test("mapProfile: empty result -> empty shapes, never throws", () => {
  assertEquals(mapProfile({ url: "https://www.linkedin.com/in/x" }), {
    found: true,
    preview: { name: null, headline: null, location: null, current_role: null },
    experience: [], education: [], skills: null, source_crawled_at: null,
  });
});

Deno.test("parseSkills: bullets, separators, commas", () => {
  assertEquals(parseSkills("## Skills\n- A\n- B\n"), ["A", "B"]);
  assertEquals(parseSkills("## Skills\nA · B | C\n"), ["A", "B", "C"]);
  assertEquals(parseSkills("## Skills\nA, B\nC\n\n## Languages\nSwedish"), ["A", "B", "C"]);
  assertEquals(parseSkills("no skills section"), []);
});

// ---------------------------------------------------------------- real fixture

const REAL_EXPERIENCE: [string, string, string, string | null][] = [
  ["Associate Director Customer Data & Insights", "Etraveli Group", "2026-02", null],
  ["Co-founder", "Invisible Hand", "2020-05", null],
  ["Head of Data & Analytics Northern Europe", "IVC Evidensia", "2024-07", "2026-02"],
  ["Product Owner", "Evidensia Djursjukvård", "2021-02", "2024-07"],
  ["Head of Business Control IT & Digital", "SAS - Scandinavian Airlines", "2019-05", "2021-02"],
  ["Business Controller", "SAS - Scandinavian Airlines", "2018-04", "2019-05"],
  ["Business Analyst", "Reddal", "2016-08", "2018-03"],
  ["Data Analyst", "Big Heart Sweden AB", "2015-07", "2016-07"],
  ["Teacher Assistant", "Hanken School of Economics", "2013-09", "2016-03"],
];

Deno.test("real fixture: Exa returned a person entity on the emoji URL; guard picks it", () => {
  const r0 = real.results[0];
  assertEquals(r0.entities.map((e: { type: string }) => e.type), ["person"]);
  assertEquals(r0.url, "https://linkedin.com/in/karl-johan-sigurdson-%F0%9F%94%B8-3133a23a");
  assertEquals(pickResult("karl-johan-sigurdson-3133a23a", real.results), r0);
  assertEquals(pickResult("karl-johan-sigurdson", real.results), null); // no ID requested -> namesake rule
});

Deno.test("real fixture: maps to our table shapes", () => {
  const m = mapProfile(real.results[0]);
  assertEquals(m.preview, {
    name: "Placeholder Person",
    headline: "Placeholder headline.",
    location: "Sweden",
    current_role: "Associate Director Customer Data & Insights — Etraveli Group",
  });
  assertEquals(m.experience.map((e) => [e.title, e.organization, e.start_date, e.end_date]), REAL_EXPERIENCE);
  // Every role block holds only metadata + an employer write-up (placeholder, real shape) — no role text.
  assertEquals(m.experience.map((e) => e.description), REAL_EXPERIENCE.map(() => null));
  assertEquals(m.education, [
    { degree: null, field: null, institution: "Hanken School of Economics", start_year: "2011", end_year: "2016" },
    { degree: null, field: null, institution: "Sandbacka Gymnasieskola", start_year: "2009", end_year: "2011" },
    { degree: null, field: null, institution: "Scandinavian Aviation Academy", start_year: "2009", end_year: "2011" },
  ]);
  assertEquals(m.skills, null); // the profile has no Skills section
  assertEquals(m.source_crawled_at, "2026-11-08T06:28:27.000Z");
});

Deno.test("real fixture: text-only path yields the same experience/education as the entity path", () => {
  const r0 = real.results[0];
  const viaEntity = mapProfile(r0);
  const viaText = mapProfile({ ...r0, entities: undefined });
  assertEquals(viaText.experience, viaEntity.experience);
  assertEquals(viaText.education, viaEntity.education);
});

Deno.test("isCompanyBlurb: Exa employer blurbs vs real role text", () => {
  assert(isCompanyBlurb("SAS - Scandinavian Airlines (SAS.ST) is a Airlines and Aviation company. Scandinavian…", "SAS - Scandinavian Airlines"));
  assert(isCompanyBlurb("Acme is an IT company.", "Acme"));
  assert(isCompanyBlurb("Some org has 1,000-2,000 employees (+10% YoY). Headquartered in Oslo.", "Other"));
  assertEquals(isCompanyBlurb("Acme is where I led the data team.", "Acme"), false);
  assertEquals(isCompanyBlurb("Led a team of four running a $5M grant programme.", "Acme"), false);
  assertEquals(isCompanyBlurb("Grew the team to 40 employees.", null), false);
});

Deno.test("handler: real fixture end to end -> hit on result 0", async () => {
  const { deps, logged } = makeDeps({ exa: () => Response.json(real) });
  const r = await handle(post({ linkedinUrl: "https://www.linkedin.com/in/karl-johan-sigurdson-3133a23a/" }), deps);
  const body = await r.json();
  assertEquals([r.status, body.found, body.experience.length], [200, true, 9]);
  assertEquals(logged.map((l) => [l.outcome, l.matched_url]),
    [["hit", "https://linkedin.com/in/karl-johan-sigurdson-%F0%9F%94%B8-3133a23a"]]);
});

// ---------------------------------------------------------------- handler

const USER = "66666666-7777-4888-9999-000000000000";
const ORIGIN = "https://truenorthjobsearch.org";

function makeDeps(opts: {
  used?: number;
  exa?: () => Response | Promise<Response>;
  userId?: string | null;
  countThrows?: boolean;
} = {}) {
  const logged: AttemptRow[] = [];
  const exaCalls: { url: string; init: RequestInit }[] = [];
  const counts: string[] = [];
  const deps: Deps = {
    exaApiKey: "test-exa-key",
    getUserId: () => Promise.resolve(opts.userId === undefined ? USER : opts.userId),
    countAttemptsSince: (_u, since) => {
      counts.push(since);
      if (opts.countThrows) return Promise.reject(new Error("db down"));
      return Promise.resolve(opts.used ?? 0);
    },
    logAttempt: (row) => {
      logged.push(row);
      return Promise.resolve();
    },
    fetch: ((url: string, init: RequestInit) => {
      exaCalls.push({ url, init });
      return Promise.resolve(opts.exa ? opts.exa() : Response.json(fixture));
    }) as typeof fetch,
    now: () => new Date("2026-12-04T15:30:00Z"),
  };
  return { deps, logged, exaCalls, counts };
}

function post(body: unknown, origin = ORIGIN) {
  return new Request("http://localhost/import-linkedin", {
    method: "POST",
    headers: { "Content-Type": "application/json", Origin: origin, Authorization: "Bearer jwt" },
    body: typeof body === "string" ? body : JSON.stringify(body),
  });
}

Deno.test("handler: hit -> mapped profile, Exa called as specified, hit logged", async () => {
  const { deps, logged, exaCalls, counts } = makeDeps();
  const r = await handle(post({ linkedinUrl: "https://www.linkedin.com/in/Ada-Example-1a2b3c4d/?trk=x" }), deps);
  assertEquals(r.status, 200);
  assertEquals(r.headers.get("access-control-allow-origin"), ORIGIN);
  const body = await r.json();
  assertEquals(body.found, true);
  assertEquals(body.preview.name, "Ada Example");
  assertEquals(counts, ["2026-12-04T00:00:00.000Z"]);
  assertEquals(exaCalls.length, 1);
  assertEquals(exaCalls[0].url, "https://api.exa.ai/search");
  assertEquals((exaCalls[0].init.headers as Record<string, string>)["x-api-key"], "test-exa-key");
  assertEquals(JSON.parse(exaCalls[0].init.body as string), {
    query: "https://www.linkedin.com/in/ada-example-1a2b3c4d",
    category: "people", numResults: 3, type: "auto", contents: { text: { verbosity: "full" } },
  });
  assertEquals(logged, [{
    user_id: USER, requested_slug: "ada-example-1a2b3c4d", outcome: "hit",
    matched_url: "https://www.linkedin.com/in/ada-example-1a2b3c4d",
    source_crawled_at: "2026-10-15T00:00:00.000Z",
  }]);
});

Deno.test("handler: a user_id in the body is ignored", async () => {
  const { deps, logged } = makeDeps();
  await handle(post({ linkedinUrl: "linkedin.com/in/ada-example-1a2b3c4d", user_id: "someone-else" }), deps);
  assertEquals(logged[0].user_id, USER);
});

Deno.test("handler: zero results -> found:false not_found", async () => {
  const { deps, logged } = makeDeps({ exa: () => Response.json({ results: [] }) });
  const r = await handle(post({ linkedinUrl: "linkedin.com/in/nobody" }), deps);
  assertEquals([r.status, await r.json()], [200, { found: false, reason: "not_found" }]);
  assertEquals(logged.map((l) => [l.outcome, l.matched_url]), [["not_found", null]]);
});

Deno.test("handler: only a namesake -> found:false no_exact_match, profile not returned", async () => {
  const namesake = {
    results: [{ ...fixture.results[0], url: "https://www.linkedin.com/in/philippe-p%C3%A9pin-041a104b" }],
  };
  const { deps, logged } = makeDeps({ exa: () => Response.json(namesake) });
  const r = await handle(post({ linkedinUrl: "https://www.linkedin.com/in/philippe-pépin" }), deps);
  const body = await r.json();
  assertEquals([r.status, body], [200, { found: false, reason: "no_exact_match" }]);
  assertEquals(logged.map((l) => [l.requested_slug, l.outcome, l.matched_url]),
    [["philippe-pépin", "no_exact_match", null]]);
});

Deno.test("handler: 5 attempts today -> 429, Exa not called, rate_limited logged", async () => {
  const { deps, logged, exaCalls } = makeDeps({ used: 5 });
  const r = await handle(post({ linkedinUrl: "linkedin.com/in/ada-example-1a2b3c4d" }), deps);
  assertEquals([r.status, await r.json()], [429, { error: "rate_limited" }]);
  assertEquals(exaCalls.length, 0);
  assertEquals(logged.map((l) => l.outcome), ["rate_limited"]);
});

Deno.test("handler: 4 attempts today -> still allowed", async () => {
  const { deps, exaCalls } = makeDeps({ used: 4 });
  const r = await handle(post({ linkedinUrl: "linkedin.com/in/ada-example-1a2b3c4d" }), deps);
  assertEquals(r.status, 200);
  assertEquals(exaCalls.length, 1);
});

Deno.test("handler: attempt count fails -> 500, fail closed (no Exa call)", async () => {
  const { deps, exaCalls } = makeDeps({ countThrows: true });
  const r = await handle(post({ linkedinUrl: "linkedin.com/in/ada-example-1a2b3c4d" }), deps);
  assertEquals([r.status, await r.json()], [500, { error: "server_error" }]);
  assertEquals(exaCalls.length, 0);
});

Deno.test("handler: Exa error -> 502 lookup_failed, error logged", async () => {
  const { deps, logged } = makeDeps({ exa: () => new Response("boom", { status: 500 }) });
  const r = await handle(post({ linkedinUrl: "linkedin.com/in/ada-example-1a2b3c4d" }), deps);
  assertEquals([r.status, await r.json()], [502, { error: "lookup_failed" }]);
  assertEquals(logged.map((l) => l.outcome), ["error"]);
});

Deno.test("handler: invalid url / bad json -> 400, nothing logged or fetched", async () => {
  const { deps, logged, exaCalls } = makeDeps();
  let r = await handle(post({ linkedinUrl: "https://example.com/in/ada" }), deps);
  assertEquals([r.status, await r.json()], [400, { error: "invalid_url" }]);
  r = await handle(post({}), deps);
  assertEquals([r.status, await r.json()], [400, { error: "invalid_url" }]);
  r = await handle(post("{not json"), deps);
  assertEquals([r.status, await r.json()], [400, { error: "bad_json" }]);
  r = await handle(post("[]"), deps);
  assertEquals(r.status, 400);
  assertEquals([logged.length, exaCalls.length], [0, 0]);
});

Deno.test("handler: no user -> 401; GET -> 405; OPTIONS -> 204; no key -> 500", async () => {
  let { deps } = makeDeps({ userId: null });
  let r = await handle(post({ linkedinUrl: "linkedin.com/in/ada" }), deps);
  assertEquals(r.status, 401);
  await r.body?.cancel();
  ({ deps } = makeDeps());
  r = await handle(new Request("http://localhost/", { method: "GET" }), deps);
  assertEquals(r.status, 405);
  await r.body?.cancel();
  r = await handle(new Request("http://localhost/", { method: "OPTIONS", headers: { Origin: ORIGIN } }), deps);
  assertEquals([r.status, r.headers.get("access-control-allow-origin")], [204, ORIGIN]);
  r = await handle(post({ linkedinUrl: "linkedin.com/in/ada" }), { ...deps, exaApiKey: "" });
  assertEquals(r.status, 500);
  await r.body?.cancel();
});

Deno.test("CORS: production, www and this project's Lovable hosts only", () => {
  const allow = (o: string | null) => corsHeaders(o)["Access-Control-Allow-Origin"];
  const id = "2ffe5d10-a939-43fa-867a-41bf07ed4ef0";
  for (const ok of [
    "https://truenorthjobsearch.org",
    "https://www.truenorthjobsearch.org",
    `https://id-preview--${id}.lovable.app`,
    `https://preview--${id}.lovable.app`,
    `https://${id}.lovableproject.com`,
  ]) assertEquals(allow(ok), ok, ok);
  for (const bad of [
    "https://id-preview--11111111-2222-4333-8444-555555555555.lovable.app",
    "https://some-other-app.lovable.app",
    `https://${id}-evil.lovable.app`,
    `https://${id}.lovable.app.evil.com`,
    `https://evil.com/${id}.lovable.app`,
    `http://${id}.lovableproject.com`,
    `https://x.${id}.lovableproject.com`,
    "https://evil.example",
    null,
  ]) assertEquals(allow(bad), undefined, String(bad));
});
