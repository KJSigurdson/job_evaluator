"""One-off: send a [TEST] match digest to KJ with his 2 latest matches, via the live send-match-digest function.
Run from the repo root: .venv/bin/python scripts/send_test_digest.py"""
import os, sys, hmac, hashlib, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(sys.path[0])
from dotenv import load_dotenv; load_dotenv(".env")
logging.basicConfig(level=logging.WARNING)
base = os.environ["SUPABASE_URL"].rstrip("/")
os.environ.setdefault("MATCH_DIGEST_URL", base + "/functions/v1/send-match-digest")
from src.supabase_client import get_client
from src.notify import send_match_digest
USER = "fd5eb2df-a9cf-4a62-9907-6bd98c8c9600"
sec = os.environ["CLICK_LINK_SECRET"]
c = get_client()
rows = c.table("matches_v2").select("id, job_id, tier1_score, tier2").eq("user_id", USER).order("created_at", desc=True).limit(2).execute().data
jobs = {j["id"]: j for j in c.table("jobs").select("id, title, org, location_field, canonical_url").in_("id", [r["job_id"] for r in rows]).execute().data}
payload = []
for r in rows:
    j = jobs[r["job_id"]]
    tok = hmac.new(sec.encode(), r["id"].encode(), hashlib.sha256).hexdigest()[:32]
    payload.append({"title": "[TEST] " + (j["title"] or ""), "org": j.get("org"), "location": j.get("location_field"),
                    "fit_score": r["tier1_score"] / 100, "why_fits": (r.get("tier2") or {}).get("why_fits"),
                    "url": f"{base}/functions/v1/track-click?m={r['id']}&t={tok}"})
print("matches in payload:", len(payload))
print("sent:", send_match_digest(USER, payload))
