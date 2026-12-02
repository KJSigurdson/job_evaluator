import { assertEquals } from "jsr:@std/assert@1";
import { importFunction } from "../_test_support.ts";

const mod = await importFunction<typeof import("./index.ts")>(
  new URL("./index.ts", import.meta.url).href,
  {
    SUPABASE_URL: "http://localhost:54321",
    SUPABASE_SERVICE_ROLE_KEY: "test-key",
    CLICK_LINK_SECRET: "test-secret",
    APP_URL: "https://truenorthjobsearch.org",
  },
);
const { withReferralUtm } = mod;
const UTM = "utm_source=truenorthjobsearch&utm_medium=referral";

Deno.test("appends referral UTM to a bare URL", () => {
  assertEquals(withReferralUtm("https://jobs.example.com/role/42"), `https://jobs.example.com/role/42?${UTM}`);
});

Deno.test("preserves existing params byte-for-byte", () => {
  assertEquals(
    withReferralUtm("https://ats.example.com/apply?id=42&q=a%20b"),
    `https://ats.example.com/apply?id=42&q=a%20b&${UTM}`,
  );
});

Deno.test("keeps the fragment at the end", () => {
  assertEquals(withReferralUtm("https://x.example/j?id=1#apply"), `https://x.example/j?id=1&${UTM}#apply`);
});

Deno.test("trailing ? or & gets no extra separator", () => {
  assertEquals(withReferralUtm("https://x.example/j?"), `https://x.example/j?${UTM}`);
  assertEquals(withReferralUtm("https://x.example/j?a=1&"), `https://x.example/j?a=1&${UTM}`);
});

Deno.test("leaves the employer's own utm_* params alone (no duplicate, no mixing)", () => {
  const theirs = "https://x.example/j?utm_source=linkedin&id=1";
  assertEquals(withReferralUtm(theirs), theirs);
  const onlyCampaign = "https://x.example/j?UTM_CAMPAIGN=spring";
  assertEquals(withReferralUtm(onlyCampaign), onlyCampaign);
});

Deno.test("never emits the old digest/email pair", () => {
  const out = withReferralUtm("https://x.example/j");
  assertEquals(out.includes("utm_source=digest"), false);
  assertEquals(out.includes("utm_medium=email"), false);
});

Deno.test("unparseable URL returned unchanged", () => {
  assertEquals(withReferralUtm("not a url"), "not a url");
});
