"""The fixed "Rather not" penalty: which jobs get it, and that the stored score has it."""
from src.job_causes import RATHER_NOT_PENALTY, org_cause_ids, rather_not_penalties
from src.models.tier1_rerank import JobScore
from src.tier1_rerank import _build_manifest, _write_verdicts


def _job(job_id, tags, org="Org"):
    return {"id": job_id, "org": org, "title": "Recruiter", "enrichment": {"cause_area": tags}, "enriched_at": "t1"}


def test_only_jobs_entirely_in_unwanted_causes_get_the_penalty():
    jobs = [
        _job("only", ["AI safety"]),
        _job("with never", ["AI safety", "nuclear weapons"]),
        _job("with an activity tag", ["AI safety", "philanthropy"]),
        _job("with a wanted cause", ["AI safety", "animal welfare"]),
        _job("with a neutral cause", ["AI safety", "climate change"]),
        _job("only never", ["nuclear weapons"]),
        _job("no cause", []),
    ]
    got = rather_not_penalties(jobs, {}, rather_not=["ai_safety"], never=["nuclear_security"])
    assert got == {k: RATHER_NOT_PENALTY for k in ("only", "with never", "with an activity tag")}


def test_an_untagged_job_takes_its_organisations_causes():
    pool = [_job("a", ["AI safety"], "Lab"), _job("b", ["AI safety"], "Lab"), _job("c", [], "Lab"), _job("d", [], "Unknown")]
    got = rather_not_penalties(pool, org_cause_ids(pool), rather_not=["ai_safety"], never=[])
    assert set(got) == {"a", "b", "c"}


def test_nobody_else_is_affected():
    assert rather_not_penalties([_job("a", ["AI safety"])], {}, rather_not=[], never=["ai_safety"]) == {}
    chunks = {"u1_0": ("u1", [_job("a", ["AI safety"])])}
    assert "score_penalties" not in _build_manifest(chunks, {"u1": {"score_penalties": {}}})["u1_0"]


def test_stored_score_has_the_penalty_and_keeps_the_models_own(fake_client):
    chunks = {"u1_0": ("u1", [_job("a", []), _job("b", []), _job("c", [])])}
    manifest = _build_manifest(chunks, {"u1": {"profile_content_hash": "h", "score_penalties": {"a": 12, "c": 12, "z": 12}}})
    assert manifest["u1_0"]["score_penalties"] == {"a": 12, "c": 12}
    fake_client.seed("batch_submissions", [{"batch_id": "b1", "manifest": manifest}])
    scores = [JobScore(job_id=i, score=n, reason="r") for i, n in (("a", 80), ("b", 80), ("c", 5))]
    assert _write_verdicts(fake_client, {"u1_0": scores}, "b1") == 3
    rows = {r["job_id"]: r for r in fake_client.table("tier1_verdicts").rows}
    assert (rows["a"]["score"], rows["b"]["score"], rows["c"]["score"]) == (68, 80, 0)
    assert rows["a"]["rationale"]["model_score"] == 80 and rows["a"]["rationale"]["rather_not_penalty"] == 12
    assert "model_score" not in rows["b"]["rationale"]
