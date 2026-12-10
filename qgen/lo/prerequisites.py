from qgen.context_builder import parse_source_refs
from qgen.config import Settings, setting_or_default
from qgen.llm.retry import generate_json

# Sections of the previous window repeated at the start of the next one, so a section at the
# border can still get its prerequisite from just before it (QGEN_PREREQ_MAX_CHARS).
PREREQ_WINDOW_OVERLAP = 20


def infer_prerequisites(lo_list, model=None, llm=None, verbose=True, document_language="sk", *, settings: Settings):
    model = setting_or_default(model, "llm_model_lo", settings)
    if not lo_list:
        return lo_list

    groups = {}
    source_signature_by_id = {}
    for obj in lo_list:
        signature = get_source_signature(obj)
        source_signature_by_id[obj.get("id")] = signature
        groups.setdefault(signature, []).append(obj)

    mapping = {}
    for signature, group in groups.items():
        if len(group) < 2:
            for obj in group:
                mapping[obj.get("id")] = []
            continue
        for context_start, start, end in prerequisite_windows(group, settings.prereq_max_chars):
            window = group[context_start:end]
            group_mapping = infer_prerequisites_for_group(
                window,
                signature=signature,
                model=model,
                llm=llm,
                verbose=verbose,
                document_language=document_language,
                settings=settings,
            )
            for obj in group[start:end]:
                mapping[obj.get("id")] = group_mapping.get(obj.get("id"), [])

    for obj in lo_list:
        pid = obj.get("id")
        allowed_signature = source_signature_by_id.get(pid, tuple())
        raw_prereq = mapping.get(pid, [])
        obj["prerekvizity"] = [
            prereq_id
            for prereq_id in raw_prereq
            if prereq_id != pid and source_signature_by_id.get(prereq_id, tuple()) == allowed_signature
        ]
    if verbose:
        print("Prerekvizity boli doplnene.")
    return lo_list


def prerequisite_windows(group, max_chars, overlap=PREREQ_WINDOW_OVERLAP):
    """[(context_start, start, end)]: one call per window group[context_start:end]; its answer
    is used for group[start:end]. Sections group[context_start:start] are the overlap with the
    previous window (only possible prerequisites). max_chars 0 or a group that fits = one call."""
    sizes = [len(_summary_line(obj, ())) for obj in group]
    if max_chars <= 0 or sum(sizes) <= max_chars:
        return [(0, 0, len(group))]
    windows = []
    start = 0
    while start < len(group):
        context_start = max(0, start - overlap) if windows else start
        size = sum(sizes[context_start:start])
        end = start
        while end < len(group) and (end == start or size + sizes[end] <= max_chars):
            size += sizes[end]
            end += 1
        windows.append((context_start, start, end))
        start = end
    return windows


def _summary_line(obj, signature):
    acts = obj.get("odporúčané_aktivity", [])
    if not isinstance(acts, (list, tuple)):
        acts = [acts]
    zadania = obj.get("odporúčané_zadania", [])
    if not isinstance(zadania, (list, tuple)):
        zadania = [zadania]
    return (
        f"id: {obj.get('id')}, vzdelávací_objekt: {obj.get('vzdelávací_objekt')}, "
        f"bloom_level: {obj.get('bloom_level')}, citovane_dokumenty: {list(signature)}, "
        f"odporucane_aktivity: {acts}, odporucane_zadania: {zadania}"
    )


def infer_prerequisites_for_group(
    group, signature, model=None, llm=None, verbose=True, document_language="sk", *, settings: Settings
):
    model = setting_or_default(model, "llm_model_lo", settings)
    summary_lines = [_summary_line(obj, signature) for obj in group]
    summary_text = "\n".join(summary_lines)

    if document_language == "en":
        prompt = f"""
You are a teacher. Infer prerequisite relationships between the following learning objectives.
All of these objectives belong to the same document group: {list(signature)}.
Return a JSON object {{"items": [...]}} where "items" is an array of objects {{"id": number, "prerekvizity": [list of ids that must come before it]}}.
Do not create cycles.
Use only ids from the list below.
Keep the JSON field name exactly as "prerekvizity".

Learning objectives:
{summary_text}
"""
    else:
        prompt = f"""
Si ucitel. Pre nasledujuci zoznam vzdelavacich cielov navrhni dopln vsetky prerekvizity medzi nimi.
Vsetky tieto ciele patria do rovnakej skupiny dokumentov: {list(signature)}.
Vrat JSON objekt {{"items": [...]}}, kde "items" je pole objektov {{"id": cislo, "prerekvizity": [zoznam id, ktore musia byt predtym]}}.
Nedavaj cykly.
Pouzivaj iba id zo zoznamu cielov, ktore su uvedene nizsie.

Zoznam cielov:
{summary_text}
"""
    # Step 6: no `except Exception: return {}` (LO silently without prerequisites);
    # LLMError propagates.
    parsed = generate_json(
        llm, prompt, role="prereq", model=model, verbose=verbose, settings=settings, items_key="items"
    )

    valid_ids = {obj.get("id") for obj in group}
    mapping = {}

    for item in parsed:
        if not isinstance(item, dict):
            continue
        item_id = item.get("id")
        if item_id not in valid_ids:
            continue
        raw_prereq = item.get("prerekvizity", [])
        if not isinstance(raw_prereq, list):
            raw_prereq = []
        mapping[item_id] = [
            prereq_id
            for prereq_id in raw_prereq
            if isinstance(prereq_id, int) and prereq_id in valid_ids and prereq_id != item_id
        ]
    return mapping


def get_source_signature(lo):
    source_ids = {
        source_id
        for source_id, _ in parse_source_refs(lo.get("citovane_zdroje", []))
        if source_id
    }
    return tuple(sorted(source_ids))
