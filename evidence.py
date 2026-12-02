"""Source trust, conflicts between sources, and missing facts."""
import settings


def trust(db, source, field):
    """Trust in one source for one fact = starting belief updated by checks."""
    found = db.rows("SELECT checked, correct FROM source_checks WHERE source=? AND field=?",
                    (source, field))
    checked, correct = (found[0]["checked"], found[0]["correct"]) if found else (0, 0)
    start = settings.START_TRUST.get(source, 0.5)
    return (start * settings.PRIOR_WEIGHT + correct) / (settings.PRIOR_WEIGHT + checked)


def gap(a, b):
    """How different two numbers are, as a share of the smaller one."""
    return abs(a - b) / max(min(abs(a), abs(b)), 1e-9)


def resolve(db, facts):
    """Choose one value per field.

    facts: list of dicts with field, value, source, date.
    Returns (values, used_facts, conflicts, missing).
    """
    values, used, conflicts = {}, [], []
    for field in settings.EXPECTED:
        options = [dict(f, trust=round(trust(db, f["source"], field), 3))
                   for f in facts if f["field"] == field]
        if not options:
            continue
        best = max(options, key=lambda f: f["trust"])
        values[field] = best["value"]
        used.append(best)
        for other in options:
            if other is not best and gap(best["value"], other["value"]) > settings.CONFLICT_GAP:
                conflicts.append({
                    "field": field,
                    "used": best["value"], "used_source": best["source"],
                    "other": other["value"], "other_source": other["source"],
                    "difference": round(gap(best["value"], other["value"]), 3)})
    missing = [field for field in settings.EXPECTED if field not in values]
    return values, used, conflicts, missing
