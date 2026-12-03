"""Input preparation for Boltz-2 affinity finetuning and inference.

Ported from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8, file get_inputs.py (the dispatcher that turns the
job form into Boltz YAML files; it is cloned at run time by the built-in tool, so it is not in any image and is
vendored here). Functions copied unchanged, under the same names:

    _CHAIN_ID_CHARS (:1411), _strip_a3m_nul (:1988), _chain_id_for_index (:2163), _a3m_query_seq (:2429),
    _ligand_key (:3009), _load_boltz_yaml (:3199), _build_affinity_complex_yaml (:4360), _AFFINITY_COUNTERIONS and
    _METALS (:4434), _affinity_binder_salt_parent (:4463), _reduce_yaml_affinity_salt (:4498)

Ported with their download calls replaced by local paths (the platform stages the files): prepare_training_set
(Inputs.boltz_affinity_finetune, :41521-41657) and build_inference_yaml (Inputs.boltz_affinity_inference, :41659-41717).
TamarindInputError is tamarind-utils' exceptions.TamarindInputError (a message shown to the customer).

Upstream trainer: molecularinformatics/Boltz2_affinity @ bc06a0bf2446b6d6ec2953bcb1606a363a31d41d (MIT).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import string
from pathlib import Path

import pandas as pd
import yaml


class TamarindInputError(ValueError):
    """An input problem the customer can fix; the message is shown as-is."""


# ---------------------------------------------------------------------------------------------------------------
# Copied unchanged from get_inputs.py (names and bodies as at the pin)
# ---------------------------------------------------------------------------------------------------------------

_CHAIN_ID_CHARS = string.ascii_uppercase + string.ascii_lowercase + string.digits


def _strip_a3m_nul(path):
    """MSA-server a3m files can end in a NUL byte, which boltz's a3m parser rejects, dropping every
    complex that uses the file."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if b"\x00" in raw:
        with open(path, "wb") as fh:
            fh.write(raw.replace(b"\x00", b""))


def _chain_id_for_index(i):
    """Return a chain ID for molecule index i, supporting >26 chains (A-Z, a-z, 0-9, then AA..ZZ)."""
    if i < len(_CHAIN_ID_CHARS):
        return _CHAIN_ID_CHARS[i]
    n = i - len(_CHAIN_ID_CHARS)
    return string.ascii_uppercase[n // 26] + string.ascii_uppercase[n % 26]


def _a3m_query_seq(path):
    """First-record (query) sequence of an a3m, letters-only + uppercased, for matching a
    precomputed a3m to a protein by sequence. Skips `#` headers; the query is ungapped."""
    started = False
    chunks = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                if started:
                    break
                started = True
                continue
            if started:
                chunks.append(line)
    return re.sub(r"[^A-Za-z]", "", "".join(chunks)).upper()


def _ligand_key(lig, explicit_type=None):
    """Boltz ligand type ('ccd' or 'smiles'). An explicit type wins — the finetune table's
    ligand_type column / the inference ligandType setting — because some CCD codes (CO, NA, NO)
    are also valid SMILES, so validity alone can't disambiguate. Without an explicit type we guess
    falling back to a heuristic when no explicit type is given."""
    if explicit_type:
        t = str(explicit_type).strip().lower()
        if t in ("ccd", "smiles"):
            return t
        raise TamarindInputError(f"Invalid ligand_type {explicit_type!r}; expected 'ccd' or 'smiles'.")
    lig = str(lig).strip()
    # Short all-caps alnum codes (CO, NA, ATP, HEM, ZN) are CCD components even when they parse as
    # SMILES, matching the legacy len<=3 default; longer/mixed-case strings go to RDKit validity.
    if len(lig) <= 3 and lig.isalnum() and lig.isupper():
        return "ccd"
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        return "smiles" if Chem.MolFromSmiles(lig) is not None else "ccd"
    except ImportError:
        return "smiles"


def _load_boltz_yaml(path):
    """Load a Boltz result.yaml keeping CCD scalars as strings. Inputs.boltz writes CCD codes unquoted,
    so plain safe_load coerces bool tokens (NO/ON/OFF/Y -> False, dropping the ligand) and int tokens
    (560 -> int; leading-zero 001/012 -> a different value, folding the wrong CCD). Strip both resolvers;
    numeric fields the converters read (position, bond index, seeds) are int()-wrapped at use."""
    import yaml
    class _CcdSafeLoader(yaml.SafeLoader):
        pass
    _CcdSafeLoader.yaml_implicit_resolvers = {
        k: [(tag, regexp) for tag, regexp in v
            if tag not in ("tag:yaml.org,2002:bool", "tag:yaml.org,2002:int")]
        for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    with open(path) as f:
        return yaml.load(f, Loader=_CcdSafeLoader) or {}


def _build_affinity_complex_yaml(protein_seqs, ligands, *, affinity_value=None,
                                 seq_to_a3m=None, binder_chain_override="", ligand_types=None):
    """Build one Boltz affinity-complex YAML dict (no dependency on self.boltz): protein chains
    (A, B, ...) then ligand chains, plus a properties.affinity block. Shared by boltz-affinity
    finetune (one per row, with a measured value) and inference (one complex, value predicted).
    Precomputed MSAs only — each protein's `msa:` comes from seq_to_a3m keyed on its normalized
    sequence, else 'empty' (single-sequence). The binder is an explicit override else the first
    ligand chain. Per-ligand type comes from ligand_types (positionally aligned with ligands) when
    given, else inferred by _ligand_key."""
    seq_to_a3m = seq_to_a3m or {}
    ligand_types = ligand_types or []
    sequences = []
    idx = 0
    for raw in protein_seqs:
        seq = re.sub(r"[^A-Za-z]", "", str(raw)).upper()
        if not seq:
            continue
        cid = _chain_id_for_index(idx)
        idx += 1
        sequences.append({"protein": {"id": cid, "sequence": seq, "msa": seq_to_a3m.get(seq, "empty")}})
    ligand_chains = []
    for li, raw in enumerate(ligands):
        lig = re.sub(r"\|.*", "", str(raw)).strip()  # drop UI display suffix, e.g. "ATP | name"
        if not lig:
            continue
        cid = _chain_id_for_index(idx)
        idx += 1
        ligand_chains.append(cid)
        ltype = ligand_types[li] if li < len(ligand_types) else None
        sequences.append({"ligand": {"id": cid, _ligand_key(lig, ltype): lig}})
    binder = (str(binder_chain_override).strip() or (ligand_chains[0] if ligand_chains else ""))
    if not binder:
        raise TamarindInputError("Affinity prediction needs a ligand (the small-molecule binder).")
    for entry in sequences:
        lig_entry = entry.get("ligand")
        if lig_entry and lig_entry["id"] == binder and "smiles" in lig_entry:
            same = [e for e in sequences if e.get("ligand", {}).get("smiles") == lig_entry["smiles"]]
            if len(same) == 1:
                lig_entry["smiles"] = _affinity_binder_salt_parent(lig_entry["smiles"], binder) or lig_entry["smiles"]
    affinity = {"binder": binder}
    if affinity_value is not None:
        affinity["value"] = affinity_value
    return {"version": 1, "sequences": sequences, "properties": [{"affinity": affinity}]}


_AFFINITY_COUNTERIONS = (
    "Cl", "Br", "I", "F", "O", "[Na+]", "[K+]", "[Li+]", "[Ca+2]", "[Mg+2]", "[Zn+2]",
    "OS(=O)(=O)O", "OP(=O)(O)O", "O=[N+]([O-])O", "OC(=O)O", "CC(=O)O", "CS(=O)(=O)O", "OC(=O)C(F)(F)F",
    "O=C(O)C(=O)O", "OC(=O)CCC(=O)O", "OC(=O)/C=C\\C(=O)O", "OC(=O)/C=C/C(=O)O", "OC(=O)C(O)C(O)C(=O)O",
    "OC(=O)CC(O)(CC(=O)O)C(=O)O", "OC(=O)CC(O)C(=O)O", "CC(O)C(=O)O", "O=S(=O)(O)c1ccccc1", "Cc1ccc(S(=O)(=O)O)cc1",
    "O=C(O)c1cc2ccccc2c(Cc2c(O)c(C(=O)O)cc3ccccc23)c1O", "CCO", "CO", "CC(C)O", "CS(C)=O", "OCC(O)CO",
)


_METALS = {3, 4, 11, 12, 13} | set(range(19, 33)) | set(range(37, 52)) | set(range(55, 85)) | set(range(87, 119))


def _affinity_binder_salt_parent(smiles, chain):
    """boltz's affinity path keeps the largest fragment of the binder SMILES, but on its RDKit that step raises on any
    multi-fragment SMILES. Returns the parent molecule when every other part is a known counterion or solvent, None when
    there is nothing to do; raises when the parts are real molecules, since keeping one would change what was asked."""
    if "." not in smiles:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem.MolStandardize import rdMolStandardize
    except ImportError:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    frags = sorted(Chem.GetMolFrags(mol, asMols=True), key=lambda f: f.GetNumHeavyAtoms(), reverse=True)
    if len(frags) < 2:
        return None
    uncharger = rdMolStandardize.Uncharger()
    # Without stereo, so L- or D-lactate, tartrate and malate match their allowlist entries.
    neutral = [Chem.MolToSmiles(uncharger.uncharge(Chem.Mol(f)), isomericSmiles=False) for f in frags]
    allowed = {Chem.MolToSmiles(uncharger.uncharge(Chem.MolFromSmiles(s)), isomericSmiles=False)
               for s in _AFFINITY_COUNTERIONS}
    parent = frags[0]
    if (neutral[0] not in allowed and all(n in allowed for n in neutral[1:])
            and parent.GetNumHeavyAtoms() > frags[1].GetNumHeavyAtoms()
            and not any(a.GetAtomicNum() in _METALS for a in parent.GetAtoms())):
        return Chem.MolToSmiles(parent)
    parts = ", ".join(Chem.MolToSmiles(f) for f in frags)
    raise TamarindInputError(
        f"The affinity binder on chain {chain} is a SMILES with {len(frags)} separate molecules ({parts}). "
        f"Binding affinity is computed for one molecule: put each molecule in its own ligand entry and choose "
        f"the binder, or remove everything but the binder from this SMILES."
    )


def _reduce_yaml_affinity_salt(path):
    """Uploaded-YAML twin of the form path's salt step. Edits the binder's SMILES in the text, block or flow style,
    since a load and re-dump would coerce unquoted scalars (CCD NO -> False), and keeps the edit only if a reload
    shows nothing else changed."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        # An alias is a shared subtree; the reload check below would copy it out once per use.
        try:
            if any(isinstance(event, yaml.AliasEvent) for event in yaml.parse(f)):
                return
        except yaml.YAMLError:
            return
    data = _load_boltz_yaml(path)
    props = data.get("properties") if isinstance(data, dict) else None
    binders = [p["affinity"].get("binder") for p in props or []
               if isinstance(p, dict) and isinstance(p.get("affinity"), dict)]
    if not binders or binders[0] is None:
        return
    binder = str(binders[0])
    smiles_values = []
    binder_smiles = None
    for entry in data.get("sequences") or []:
        lig = entry.get("ligand") if isinstance(entry, dict) else None
        if isinstance(lig, dict) and isinstance(lig.get("smiles"), str):
            smiles_values.append(lig["smiles"])
            ids = lig.get("id") if isinstance(lig.get("id"), list) else [lig.get("id")]
            if binder in [str(i) for i in ids]:
                binder_smiles = lig["smiles"]
    if binder_smiles is None or smiles_values.count(binder_smiles) != 1:
        return
    parent = _affinity_binder_salt_parent(binder_smiles, binder)
    if not parent:
        return
    with open(path) as f:
        original = f.read()
    forms = [f"'{binder_smiles}'", json.dumps(binder_smiles), binder_smiles]
    form = next((x for x in forms if original.count(x) == 1), None)
    if form is None:
        return
    edited = original.replace(form, f"'{parent}'")
    with open(path, "w") as f:
        f.write(edited)
    expected = json.loads(json.dumps(data, default=str))
    for entry in expected.get("sequences") or []:
        lig = entry.get("ligand") if isinstance(entry, dict) else None
        if isinstance(lig, dict) and lig.get("smiles") == binder_smiles:
            lig["smiles"] = parent
    if json.loads(json.dumps(_load_boltz_yaml(path), default=str)) != expected:
        with open(path, "w") as f:
            f.write(original)
        return
    print(f"[Binding Affinity] Chain {binder} SMILES is a salt; affinity and the structure use the parent molecule "
          f"{parent} without its counterion or solvent")



# ---------------------------------------------------------------------------------------------------------------
# Ported from Inputs.boltz_affinity_finetune / Inputs.boltz_affinity_inference (get_inputs.py:41521-41717)
# ---------------------------------------------------------------------------------------------------------------

REQUIRED_COLUMNS = ("protein", "ligand", "affinity")


def _norm_seq(s):
    # Letters-only + uppercase: the match key for joining a3m query <-> table protein.
    if pd.isna(s):
        return ""
    return re.sub(r"[^A-Za-z]", "", str(s)).upper()


def _cell_str(s):
    # Stripped string; "" for blank/NaN cells so missing-value checks are uniform whether
    # the cell came in as NaN (xlsx) or "" (keep_default_na=False).
    return "" if pd.isna(s) else str(s).strip()


def index_a3m_files(a3m_paths, msa_dir, log=print):
    """Index uploaded a3m files by their query sequence (a3m -> protein self-join, no id column needed).

    Copies each file into msa_dir (kept OUT of the YAML directory: `boltz predict <dir>` errors on any
    non-.fasta/.yaml file it finds there). The first a3m for a sequence wins."""
    msa_dir = Path(msa_dir)
    shutil.rmtree(msa_dir, ignore_errors=True)
    msa_dir.mkdir(parents=True, exist_ok=True)
    seq_to_a3m = {}
    for idx, source in enumerate(a3m_paths):
        local = msa_dir / f"uploaded_{idx}.a3m"
        try:
            shutil.copyfile(source, local)
        except OSError:
            log(f"[boltz-affinity] WARN: could not read a3m {str(source)!r}")
            continue
        _strip_a3m_nul(str(local))
        q = _a3m_query_seq(str(local))
        if q:
            seq_to_a3m.setdefault(q, str(local))  # first a3m for a sequence wins
        else:
            log(f"[boltz-affinity] WARN: no query sequence parsed from a3m {str(source)!r}")
    return seq_to_a3m


# Columns whose cells are identifiers or strings, never numbers: they are read as text so pandas cannot infer a numeric dtype for
# a column that happens to look numeric (an all-numeric CCD column read "001" as 1, a different ligand). The affinity column is
# left to pandas, as in the built-in. Lower-cased, matched like the required columns.
TEXT_COLUMNS = ("protein", "ligand", "ligand_type", "ligand type")


def _read_table(table_path, **kwargs):
    # keep_default_na=False so CCD codes that are also pandas NA tokens (NA = sodium) survive
    # as literal strings instead of being read as NaN and dropped; blank cells become "".
    if table_path.lower().endswith(".xlsx"):
        return pd.read_excel(table_path, keep_default_na=False, **kwargs)
    return pd.read_csv(table_path, keep_default_na=False, **kwargs)


def read_training_table(table_path):
    """The training table (csv or xlsx) as a DataFrame, plus the case/whitespace-insensitive column map.

    The one reader of every table this repo ingests: the identifier-like columns (TEXT_COLUMNS) are read as text."""
    table_path = str(table_path)
    try:
        header = _read_table(table_path, nrows=0)
        by_name = {str(c).strip().lower(): c for c in header.columns}
        df = _read_table(table_path, dtype={by_name[n]: str for n in TEXT_COLUMNS if n in by_name})
    except Exception as e:  # noqa: BLE001
        raise TamarindInputError(f"Could not read training table {os.path.basename(table_path)}: {e}")

    # Case/whitespace-insensitive column resolution.
    col_map = {str(c).strip().lower(): c for c in df.columns}
    for required in REQUIRED_COLUMNS:
        if required not in col_map:
            raise TamarindInputError(
                f"Training table is missing required column '{required}'. "
                f"Required columns: protein, ligand, affinity (optional: ligand_type). "
                f"Found: {list(df.columns)}"
            )
    return df, col_map


def prepare_training_set(table_path, a3m_paths, train_dir, msa_dir, log=print):
    """Write one Boltz YAML per usable table row into train_dir (complex_1.yaml, complex_2.yaml, ...).

    Returns (n_complexes, kept_rows) where kept_rows is a list of dicts (protein, ligand, ligand_type, affinity)
    for the rows that became a complex, in order. Rules as in the built-in tool: single protein chain per row,
    affinity within [-8, 8] as log10(IC50 in uM), blank rows skipped, protein joined to its precomputed a3m by
    query sequence (no match -> `msa: empty`, single-sequence, warned)."""
    train_dir = Path(train_dir)
    shutil.rmtree(train_dir, ignore_errors=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    if not table_path or not os.path.exists(str(table_path)):
        raise TamarindInputError(
            "No training table uploaded. Upload a .csv or .xlsx with columns "
            "protein, ligand, affinity (one row per protein-ligand complex)."
        )
    df, col_map = read_training_table(table_path)
    # Optional explicit ligand type ('ccd'/'smiles') - authoritative over the _ligand_key guess.
    lt_col = col_map.get("ligand_type") or col_map.get("ligand type")

    seq_to_a3m = index_a3m_files(a3m_paths or [], msa_dir, log=log)

    n = 0
    kept = []
    missing_msa = set()
    for ridx, row in df.iterrows():
        if ":" in str(row[col_map["protein"]]):
            raise TamarindInputError(
                "Multi-chain protein cells (':'-joined) are not supported for affinity finetuning. "
                "Use one protein chain per row."
            )
        seq = _norm_seq(row[col_map["protein"]])
        ligand = _cell_str(row[col_map["ligand"]])
        affinity_str = _cell_str(row[col_map["affinity"]])
        ltype = _cell_str(row[lt_col]) if lt_col is not None else ""
        if not seq or not ligand or not affinity_str:
            log(f"[boltz-affinity-finetune] skipping row {ridx}: missing protein/ligand/affinity")
            continue
        try:
            affinity = float(affinity_str)
        except (TypeError, ValueError):
            raise TamarindInputError(f"Row {ridx}: affinity value {affinity_str!r} is not a number.")
        # The pretrained affinity head expects the target as log10(IC50 in uM);
        # real assays span pM-mM, i.e. log10(IC50 uM) in ~[-6, 3]. A value far
        # outside this is almost always a raw nM/M IC50 or a sign flip, which
        # trains a silently miscalibrated checkpoint. Reject with a clear message.
        if not (-8.0 <= affinity <= 8.0):
            raise TamarindInputError(
                f"Row {ridx}: affinity {affinity_str} is outside the expected "
                f"log10(IC50 in uM) range [-8, 8]. The training target must be "
                f"log10(IC50 in uM) to match the pretrained affinity head, not a "
                f"raw nM/M IC50."
            )
        if seq not in seq_to_a3m:
            missing_msa.add(seq)  # single-sequence; warned below
        complex_yaml = _build_affinity_complex_yaml(
            [seq], [ligand], affinity_value=affinity, seq_to_a3m=seq_to_a3m,
            ligand_types=[ltype] if ltype else None,
        )
        with open(train_dir / f"complex_{n + 1}.yaml", "w") as f:
            yaml.dump(complex_yaml, f, default_flow_style=False, sort_keys=False)
        kept.append({"protein": seq, "ligand": ligand, "ligand_type": ltype, "affinity": affinity})
        n += 1

    if n == 0:
        raise TamarindInputError(
            "No usable rows in the training table. Each row needs a protein sequence, a ligand "
            "SMILES (or CCD code), and a numeric affinity value."
        )
    if missing_msa:
        log(f"[boltz-affinity-finetune] WARN: {len(missing_msa)} unique protein(s) had no matching "
            "uploaded a3m and will train single-sequence (msa: empty). Upload an a3m whose query "
            "line matches each protein sequence to use an MSA.")
    log(f"[boltz-affinity-finetune] generated {n} complex YAMLs in {train_dir} "
        f"({len(seq_to_a3m)} a3m uploaded, {len(missing_msa)} protein(s) single-seq)")
    return n, kept


def build_inference_yaml(settings, a3m_paths, yaml_path, work_dir, log=print):
    """Write the single-complex affinity YAML the predictor hands to `boltz predict` (result.yaml).

    settings: sequence (':'-separated chains), ligands (list or ':'-separated string), ligandType
    ('Auto-detect' | 'SMILES' | 'CCD'), binderChain. Raw-YAML input (inputFormat == "yaml" with yamlFile, an API-only
    path of the built-in tool) is not carried: the predictor takes the form fields."""
    protein_seqs = [s for s in str(settings.get("sequence", "")).split(":") if s.strip()]
    if not protein_seqs:
        raise TamarindInputError("No protein sequence provided for affinity inference.")
    # Ligands may be a list or a ':'-delimited string; flatten so "CO:ATP" isn't one ligand.
    raw_ligands = settings.get("ligands") or []
    if isinstance(raw_ligands, str):
        raw_ligands = [raw_ligands]
    ligands = [p for lig in raw_ligands for p in str(lig).split(":") if p.strip()]
    ligand_type = str(settings.get("ligandType", "")).strip().lower()
    ligand_types = [ligand_type] * len(ligands) if ligand_type in ("ccd", "smiles") else None

    seq_to_a3m = {}
    msa_dir = Path(work_dir) / "affinity_msas"
    msa_dir.mkdir(parents=True, exist_ok=True)
    for idx, source in enumerate(a3m_paths or []):
        local = msa_dir / f"affinity_msa_{idx}.a3m"
        try:
            shutil.copyfile(source, local)
        except OSError:
            log(f"[boltz-affinity-inference] WARN: could not read a3m {str(source)!r}")
            continue
        _strip_a3m_nul(str(local))
        q = _a3m_query_seq(str(local))
        if q:
            seq_to_a3m.setdefault(q, str(local))
    for raw in protein_seqs:
        if re.sub(r"[^A-Za-z]", "", str(raw)).upper() not in seq_to_a3m:
            log("[boltz-affinity-inference] WARN: a protein chain has no matching uploaded a3m; "
                "running single-sequence.")

    yaml_dict = _build_affinity_complex_yaml(
        protein_seqs, ligands, affinity_value=None, seq_to_a3m=seq_to_a3m,
        binder_chain_override=settings.get("binderChain", ""), ligand_types=ligand_types,
    )
    with open(yaml_path, "w") as f:
        yaml.safe_dump(yaml_dict, f, sort_keys=False)
    return yaml_dict
