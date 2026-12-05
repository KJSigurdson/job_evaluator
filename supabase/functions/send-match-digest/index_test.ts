import { assert, assertEquals } from "jsr:@std/assert@1";
import { importFunction } from "../_test_support.ts";

const mod = await importFunction<typeof import("./index.ts")>(new URL("./index.ts", import.meta.url).href);

Deno.test("buildTags: user with arm", () => {
  assertEquals(mod.buildTags(false, "shortlist_only"), [
    { name: "category", value: "match_digest" },
    { name: "audience", value: "user" },
    { name: "arm", value: "shortlist_only" },
  ]);
});

Deno.test("buildTags: admin without arm -> arm=none", () => {
  const tags = mod.buildTags(true, null);
  assertEquals(tags[1], { name: "audience", value: "admin" });
  assertEquals(tags[2], { name: "arm", value: "none" });
});

Deno.test("tagValue: only ASCII letters, digits, _ and -", () => {
  assertEquals(mod.tagValue("full"), "full");
  assertEquals(mod.tagValue("a b.c/ä"), "a_b_c__");
  assertEquals(mod.tagValue(""), "none");
  assertEquals(mod.tagValue(undefined), "none");
  assertEquals(mod.tagValue("x".repeat(300)).length, 256);
});

Deno.test("every tag value matches Resend's charset", () => {
  for (const t of [...mod.buildTags(true, "weird arm!"), ...mod.buildTags(false, undefined)]) {
    assertEquals(/^[A-Za-z0-9_-]{1,256}$/.test(t.value), true, t.value);
    assertEquals(/^[A-Za-z0-9_-]{1,256}$/.test(t.name), true, t.name);
  }
});

const baseMatch = { title: "Role", org: "Org", location: null, fit_score: 0.8, why_fits: null, url: "https://x.example/j" };

Deno.test("renderRateLinks: both links rendered, URLs escaped", () => {
  const html = mod.renderRateLinks({ ...baseMatch, rate_up_url: "https://truenorthjobsearch.org/rate?t=a&r=up", rate_down_url: "https://truenorthjobsearch.org/rate?t=a&r=down" });
  assertEquals(html.includes('href="https://truenorthjobsearch.org/rate?t=a&amp;r=up"'), true);
  assertEquals(html.includes('href="https://truenorthjobsearch.org/rate?t=a&amp;r=down"'), true);
  assertEquals(html.includes("Good match 👍") && html.includes("Not for me 👎"), true);
});

Deno.test("renderRateLinks: absent fields -> nothing rendered; job link unchanged", () => {
  assertEquals(mod.renderRateLinks(baseMatch), "");
  const html = mod.renderHtml([baseMatch], null);
  assertEquals(html.includes('href="https://x.example/j"'), true);
  assertEquals(html.includes("/rate?"), false);
});

Deno.test("renderCapNote: shown only when total_new exceeds the number sent", () => {
  assertEquals(mod.renderCapNote(3, null), "");
  assertEquals(mod.renderCapNote(3, 3), "");
  assertEquals(mod.renderCapNote(10, 10), "");
  const note = mod.renderCapNote(10, 39);
  assertEquals(note.includes("Your top 10 of 39 new matches."), true);
  assertEquals(note.includes("See all in True North →"), true);
  assertEquals(note.includes(`href="${mod.MATCHES_PAGE_URL.replace(/&/g, "&amp;")}"`), true);
});

Deno.test("renderHtml: a normal small digest is unchanged by total_new", () => {
  const without = mod.renderHtml([baseMatch], "Ana");
  assertEquals(mod.renderHtml([baseMatch], "Ana", 1), without);
  assertEquals(without.includes("See all in True North"), false);
  const capped = mod.renderHtml([baseMatch], "Ana", 5);
  assertEquals(capped.includes("Your top 1 of 5 new matches."), true);
  // Footer link untouched.
  assertEquals(capped.includes("https://truenorthjobsearch.org/preferences?utm_source=digest"), true);
});

Deno.test("buildSubject: capped digest counts total_new", () => {
  assertEquals(mod.buildSubject(10, 39), "39 new roles matched your profile");
  assertEquals(mod.buildSubject(1, 4), "4 new roles matched your profile");
});

Deno.test("buildSubject: uncapped keeps the current subject, incl. singular", () => {
  assertEquals(mod.buildSubject(1, null), "1 new role matched your profile");
  assertEquals(mod.buildSubject(1, 1), "1 new role matched your profile");
  assertEquals(mod.buildSubject(3, null), "3 new roles matched your profile");
  assertEquals(mod.buildSubject(3, 3), "3 new roles matched your profile");
  assertEquals(mod.buildSubject(3, 2), "3 new roles matched your profile");
});

Deno.test("footer: 'Manage match emails' -> /preferences, UTM params unchanged", () => {
  const html = mod.renderHtml([baseMatch], null);
  const url = "https://truenorthjobsearch.org/preferences?utm_source=digest&utm_medium=email" +
    "&utm_campaign=match_digest&utm_content=profile_unsubscribe";
  assertEquals(html.includes(`<a href="${url}">Manage match emails</a>.`), true);
  assertEquals(html.includes("Turn them off"), false);
  assertEquals(html.includes("Profile page"), false);
  assertEquals(html.includes("truenorthjobsearch.org/profile"), false);
});

Deno.test("renderHtml: shows the job summary under the title, not why_fits", () => {
  const m = { ...baseMatch, summary: "Org does X; role owns Y.", why_fits: "- Bullet one. - Bullet two." };
  const html = mod.renderHtml([m], null);
  assert(html.includes("Org does X; role owns Y."));
  assert(!html.includes("Bullet one"));
});

Deno.test("renderHtml: no summary renders no text block", () => {
  const html = mod.renderHtml([{ ...baseMatch, why_fits: "- Bullet one." }], null);
  assert(!html.includes("Bullet one"));
});

Deno.test("senderFrom: 'True North' display name, address from MATCH_EMAIL_FROM unchanged", () => {
  assertEquals(mod.senderFrom("noreply@truenorthjobsearch.org"), "True North <noreply@truenorthjobsearch.org>");
  assertEquals(mod.senderFrom("Old Name <noreply@truenorthjobsearch.org>"), "True North <noreply@truenorthjobsearch.org>");
  assertEquals(mod.REPLY_TO, "kalle@truenorthjobsearch.org");
});
