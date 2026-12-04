import { assertEquals } from "jsr:@std/assert@1";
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
