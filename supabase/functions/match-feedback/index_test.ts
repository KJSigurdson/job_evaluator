import { assertEquals } from "jsr:@std/assert@1";
import { importFunction } from "../_test_support.ts";

const mod = await importFunction<typeof import("./index.ts")>(
  new URL("./index.ts", import.meta.url).href,
  {
    SUPABASE_URL: "http://localhost:54321",
    SUPABASE_SERVICE_ROLE_KEY: "test-key",
    MATCH_FEEDBACK_SECRET: "test-match-feedback-secret",
  },
);
const { verifyToken, validateBody, corsHeaders } = mod;

// Signed by src/feedback_token.py — the cross-language contract.
const fixture = JSON.parse(
  await Deno.readTextFile(new URL("../../../tests/fixtures/match_feedback_token.json", import.meta.url)),
);
const NOW = 1_800_000_000;

Deno.test("verifies the Python-signed fixture token", () => {
  assertEquals(verifyToken(fixture.token, fixture.secret, NOW), {
    ok: true, matchId: fixture.match_id, userId: fixture.user_id, exp: fixture.exp_unix,
  });
});

Deno.test("expired token -> token_expired", () => {
  assertEquals(verifyToken(fixture.token, fixture.secret, fixture.exp_unix), { ok: false, error: "token_expired" });
});

Deno.test("wrong secret -> invalid_token", () => {
  assertEquals(verifyToken(fixture.token, "other-secret", NOW), { ok: false, error: "invalid_token" });
});

Deno.test("tampered payload or signature -> invalid_token", () => {
  const [p, s] = fixture.token.split(".");
  const flip = (x: string) => (x[0] === "A" ? "B" : "A") + x.slice(1);
  assertEquals(verifyToken(`${flip(p)}.${s}`, fixture.secret, NOW).ok, false);
  assertEquals(verifyToken(`${p}.${flip(s)}`, fixture.secret, NOW).ok, false);
});

Deno.test("malformed tokens -> invalid_token", () => {
  for (const t of [undefined, 42, "", "abc", "a.b.c", "!!!.???", `${fixture.token}=`]) {
    assertEquals(verifyToken(t, fixture.secret, NOW), { ok: false, error: "invalid_token" });
  }
});

Deno.test("rating must be up/down", () => {
  assertEquals(validateBody({ rating: "meh" }), { ok: false, error: "invalid_rating" });
  assertEquals(validateBody({}), { ok: false, error: "invalid_rating" });
  assertEquals(validateBody({ rating: "up" }), { ok: true, rating: "up", reasons: null, reasonOther: null });
});

Deno.test("reasons validated against the allowed list, deduped, empty -> null", () => {
  assertEquals(validateBody({ rating: "down", reasons: ["location", "nope"] }), { ok: false, error: "invalid_reasons" });
  assertEquals(validateBody({ rating: "down", reasons: "location" }), { ok: false, error: "invalid_reasons" });
  assertEquals(validateBody({ rating: "down", reasons: [1] }), { ok: false, error: "invalid_reasons" });
  assertEquals(validateBody({ rating: "down", reasons: ["location", "location", "other"] }),
    { ok: true, rating: "down", reasons: ["location", "other"], reasonOther: null });
  assertEquals(validateBody({ rating: "down", reasons: [] }), { ok: true, rating: "down", reasons: null, reasonOther: null });
});

Deno.test("reason_other trimmed, <= 500 chars", () => {
  assertEquals(validateBody({ rating: "down", reason_other: "  too far  " }),
    { ok: true, rating: "down", reasons: null, reasonOther: "too far" });
  assertEquals(validateBody({ rating: "down", reason_other: "x".repeat(501) }), { ok: false, error: "invalid_reason_other" });
  assertEquals(validateBody({ rating: "down", reason_other: 5 }), { ok: false, error: "invalid_reason_other" });
});

Deno.test("CORS only echoes allowed origins", () => {
  assertEquals(corsHeaders("https://truenorthjobsearch.org")["Access-Control-Allow-Origin"], "https://truenorthjobsearch.org");
  assertEquals(corsHeaders("https://evil.example")["Access-Control-Allow-Origin"], undefined);
  assertEquals(corsHeaders(null)["Access-Control-Allow-Origin"], undefined);
});
