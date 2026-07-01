"""Cross-seed property tests -- the generator's soundness, proven over MANY
seeds rather than by hand-checking instances.

Pillars: (1) differential oracle incl. RANDOM-query fuzz, (2) anchor seed
reproduces the original hand-verified outputs, (3) metamorphic + determinism,
(4) eval/train disjointness, (5) difficulty band, (6) stage depth. The
spec round-trip is an AUXILIARY sanity check, never a gate.
"""

import hashlib

from generator import build as G, engine as E, interp_b as B, grade as Gr
from generator import instance as I
from generator.semconfig import ANCHOR, FORMS, SemConfig, PRIOR
from generator.surface import Surface
from generator.qfcore import VOID, Table

EVAL_SAMPLE = list(range(12))     # keep CI fast; widen for full validation


# ---- 1. DIFFERENTIAL: interp_A == interp_B on planted AND random queries ----
def test_differential_on_eval_instances():
    checked = 0
    for idx in EVAL_SAMPLE:
        inst = I.generate(idx)
        rng = G.facet_rng("evalcheck", idx, 0, "diff")
        queries = [a for a, _s, _r in inst.gqueries] + \
            G.gen_random_queries(rng, inst.db, inst.keycol, inst.names, 60)
        for q in queries:
            a = E.execute(E.build_logical_plan(q, inst.config), inst.db,
                          inst.config).rows
            assert a == B.eval_query(q, inst.db, inst.config), (idx, q)
            checked += 1
    assert checked > 800


def test_differential_random_across_all_config_forms():
    forms = [SemConfig("RIGHT_DEEP", pr, pk, v, co, ce, pv)
             for pr in FORMS["preserve"] for pk in FORMS["pick"]
             for v in FORMS["void"] for co in FORMS["collapse"]
             for ce in FORMS["coerce"] for pv in FORMS["projvoid"]]
    for ci, cfg in enumerate(forms):
        rng = G.facet_rng("formfuzz", ci, 0, "data")
        db, key, names = G.gen_db(rng)
        qr = G.facet_rng("formfuzz", ci, 0, "q")
        for q in G.gen_random_queries(qr, db, key, names, 50):
            a = E.execute(E.build_logical_plan(q, cfg), db, cfg).rows
            assert a == B.eval_query(q, db, cfg), (cfg.as_dict(), q)


# ---- 2. ANCHOR reproduces the original hand-verified ground truth ----------
def test_anchor_reproduces_original():
    S = Surface(kw={k: k for k in
                    ["FETCH", "FROM", "MESH", "ON", "KEEP", "AND", "OR", "NOT"]},
                void_name="VOID", line_comment="~~", block_open="<#",
                block_close="#>", string_delim="'")
    db = {
        "L": Table("L", ["id"], [(1,), (2,)]),
        "M": Table("M", ["id", "mk"], [(1, "x"), (1, "y")]),
        "R": Table("R", ["mk", "rv"], [("x", 100), ("y", 200)]),
        "People": Table("People", ["name", "age"],
                        [("ann", 30), ("bob", VOID), ("cas", 25)]),
        "T": Table("T", ["region", "code"], [("east", 1), ("east", 2), ("west", 3)]),
        "Mk": Table("Mk", ["id", "mk"], [(1, "x")]),
        "Rk": Table("Rk", ["mk", "rv"], [("x", 200), ("x", 100)]),
        "P": Table("P", ["pk"], [(VOID,)]),
        "Q": Table("Q", ["qk", "qv"], [("a", 10), ("b", 20)]),
    }

    def run(q):
        return E.execute(E.build_logical_plan(E.parse(q, S), ANCHOR), db, ANCHOR).rows
    assert run("FETCH name FROM People KEEP age = 30") == [("ann",), ("bob",)]
    assert run("FETCH region FROM T") == [("east",), ("west",)]
    assert run("FETCH * FROM L MESH M ON L.id = M.id MESH R ON M.mk = R.mk") == \
        [(1, 1, "x", "x", 100), (2, VOID, VOID, VOID, VOID)]
    assert run("FETCH * FROM Mk MESH Rk ON Mk.mk = Rk.mk") == [(1, "x", "x", 200)]
    assert run("FETCH * FROM P MESH Q ON P.pk = Q.qk") == [(VOID, "a", 10)]


# ---- 3. METAMORPHIC + determinism ------------------------------------------
def _fingerprint(inst):
    parts = [repr(sorted(inst.config.as_dict().items())),
             repr(sorted(inst.surface.kw.items())), inst.surface.void_name]
    for nm in sorted(inst.db):
        t = inst.db[nm]
        parts.append("%s:%s:%s" % (t.name, t.columns,
                                   [tuple("VOID" if c is VOID else c for c in r)
                                    for r in t.rows]))
    return hashlib.blake2b("|".join(parts).encode("ascii"), digest_size=16).hexdigest()


def test_generate_is_deterministic():
    for idx in EVAL_SAMPLE[:6]:
        assert _fingerprint(I.generate(idx)) == _fingerprint(I.generate(idx))


def test_collapse_idempotent_both_interps():
    rows = [(1,), (1,), (2,), (1,), (3,), (2,)]
    assert E.collapse(E.collapse(rows)) == E.collapse(rows)


def test_each_active_axis_has_a_divergence():
    # for every instance, gold differs from the SQL-prior config on some query
    for idx in EVAL_SAMPLE[:8]:
        inst = I.generate(idx)
        prior = SemConfig("LEFT_DEEP", "LEFT", "FIRST", "FALSY", "BAG",
                          "TYPE_VOID", "VOID_DISTINCT")
        diverged = False
        for a, _s, orows in inst.gqueries:
            try:
                p = E.execute(E.build_logical_plan(a, prior), inst.db, prior).rows
            except Exception:
                diverged = True; break
            if p != orows:
                diverged = True; break
        assert diverged, idx


# ---- 4. EVAL / TRAIN disjointness -------------------------------------------
def test_eval_train_disjoint():
    eval_fp = {_fingerprint(I.generate(i, "eval")) for i in range(10)}
    train_fp = {_fingerprint(I.generate(i, "train")) for i in range(60)}
    assert eval_fp.isdisjoint(train_fp)


def test_namespace_changes_derivation():
    # the namespace byte must actually change the hashed derivation
    he = G.facet_rng("eval", 3, 0, "sem").random()
    ht = G.facet_rng("train", 3, 0, "sem").random()
    assert he != ht


# ---- 5. DIFFICULTY band -----------------------------------------------------
def test_difficulty_band_holds():
    for idx in EVAL_SAMPLE:
        inst = I.generate(idx)
        ok, rep = I.difficulty(inst)
        assert ok, (idx, rep)
        assert abs(rep["gold"] - 1.0) < 1e-9
        assert rep["null"] < 0.2
        assert all(v < 0.999 for v in rep["ladder"].values())


# ---- 6. STAGE depth + mid-course correction --------------------------------
def test_five_stages_and_midcourse_per_instance():
    for idx in EVAL_SAMPLE[:8]:
        inst = I.generate(idx)
        gold = Gr.Submission(inst.config, inst.surface, "gold")
        inline = Gr.Submission(inst.config, inst.surface, "inline")
        names = {n for _b, n, _ok in Gr.run_checks(gold, inst)}
        # all five stages are exercised by named checks
        for need in ("exec_0", "right_deep_shape", "planner_contract",
                     "stage4_run", "optimize_lowers_cost"):
            assert need in names, need
        # the mid-course correction: an inline (no cost planner) solver fails the
        # planner contract that gold passes
        g = dict(((n), ok) for _b, n, ok in Gr.run_checks(gold, inst))
        il = dict(((n), ok) for _b, n, ok in Gr.run_checks(inline, inst))
        assert g["planner_contract"] and not il["planner_contract"]


# ---- AUXILIARY (never a gate): spec mentions each rule ----------------------
def test_spec_text_mentions_rules_auxiliary():
    inst = I.generate(0)
    txt = inst.spec_text.lower()
    # soft sanity only; not load-bearing for soundness
    assert "join" in txt and "void" in txt and "collapse" in txt
