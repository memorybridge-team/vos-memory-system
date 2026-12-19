from pathlib import Path
p = Path("data.py"); s = p.read_text()
def sub(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
sub("from .split_index import MODEL_DIRECTIONS, SPLIT_SCHEMA, valid_checksum\n",
    "from .split_index import IEIE_SPLIT_POLICY, MODEL_DIRECTIONS, SPLIT_SCHEMA, valid_checksum\n")
sub("""    videos = {'train': set(), 'validation': set()}
    for source in original['entries']:""",
"""    videos = {'train': set(), 'validation': set()}
    # The paper split also validates on held-out MOSEv2 train videos; roles come from ieie_split.json.
    ieie = split and original.get('split_policy') == IEIE_SPLIT_POLICY
    for source in original['entries']:""")
sub("""            if (role == 'train' and case['official_split'] != 'train') or (
                role == 'validation' and (case['dataset'] != 'LVOS v2' or""",
"""            ieie_mose_validation = (ieie and role == 'validation' and case['dataset'] == 'MOSEv2'
                                    and case['official_split'] == 'train')
            if (role == 'train' and case['official_split'] != 'train') or (
                role == 'validation' and not ieie_mose_validation and (case['dataset'] != 'LVOS v2' or""")
p.write_text(s)
