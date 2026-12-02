// Test helper: import an Edge Function module without starting its server.
// Each index.ts calls Deno.serve() at top level (required for dashboard-paste
// deploys); tests swap it for a no-op for the duration of the import.
//
//   deno test --allow-env --allow-read supabase/functions/
export async function importFunction<T>(path: string, env: Record<string, string> = {}): Promise<T> {
  for (const [k, v] of Object.entries(env)) Deno.env.set(k, v);
  const realServe = Deno.serve;
  // deno-lint-ignore no-explicit-any
  (Deno as any).serve = () => ({ finished: Promise.resolve(), shutdown: () => Promise.resolve() });
  try {
    return await import(path) as T;
  } finally {
    // deno-lint-ignore no-explicit-any
    (Deno as any).serve = realServe;
  }
}
