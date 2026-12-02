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
