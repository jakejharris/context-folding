"""Eight-task, zero-leakage, anti-gaming, token-length-exact long-context benchmark suite.

Strictly disjoint 3-split architecture (`val` seed=20261209, `test` seed=20261210,
sealed confirmatory `blind_test` seed=20261211) across:
  1. `s_niah`           — Single-needle multi-token compound passkey (+ page-boundary straddling)
  2. `mk_niah_dense`    — 4-6 multi-needle retrieval with dense 256-tok page clustering
  3. `mk_niah_overflow` — Beyond-sparse-budget (M=48..96) fact bank & categorical majority
  4. `vt`               — 4-hop variable tracking with 2 distractor 4-hop chains
  5. `tsu`              — Temporal state updates / chronological overwrite ledger + stale error rate
  6. `fwe_agg`          — Frequent-words / global Zipfian distribution aggregation (24 codewords)
  7. `long_qa`          — Natural-language multi-document QA on unseen post-cutoff papers & docs
  8. `long_ppl`         — Tail language modeling perplexity (final 1,024 tokens) on unseen prose

Hardening (Anti-Gaming & Disjointness Audit):
- Strict schema-aware anti-gaming `score_prediction` across all 5 deterministic tasks.
- Automated 24-word shingle disjointness check in `verify_split_disjointness`.
- Sealed `blind_test` split (`seed=20261211`) with 100% disjoint vocabularies, numeric ranges,
  GSM8K slices, local post-cutoff files, and 24 verbatim-grounded QA items (24 in `test`, 12 in `val`).
- Exact chat-template split (`doc_ids + query_ids == full_ids == encode(doc_text + query_text)`).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

VAL_SEED = 20261209
TEST_SEED = 20261210
BLIND_TEST_SEED = 20261211
CONFIRM_V08_SEED = 20261212
VALID_SPLITS = ("val", "test", "blind_test", "confirm_v08")
SUPPORTED_LENGTHS = (4096, 8192, 16384, 32768)
ALL_TASKS = (
    "s_niah",
    "mk_niah_dense",
    "mk_niah_overflow",
    "vt",
    "tsu",
    "fwe_agg",
    "long_qa",
    "long_ppl",
)
LENGTH_TOLERANCE_TOKENS = 64
PPL_EVAL_TAIL_TOKENS = 1024

# ---------------------------------------------------------------------------
# Strictly disjoint local read-only text corpora (0 overlapping 24-word shingles!)
# ---------------------------------------------------------------------------
# Legacy local development corpus path lists are omitted from this clean-room release.
# Confirmatory evaluation uses the packaged public datasets in benchmarks/data/confirm_v08/.
VAL_CORPUS_FILES: tuple[str, ...] = ()
TEST_CORPUS_FILES: tuple[str, ...] = ()
BLIND_ENV_FILE = ""
BLIND_CORPUS_FILES: tuple[str, ...] = ()
CONFIRM_V08_CORPUS_FILES: tuple[str, ...] = ()
GSM8K_TRAIN_ARROW = Path(os.environ.get("CFOLD_GSM8K_TRAIN_ARROW", ""))
GSM8K_TEST_ARROW = Path(os.environ.get("CFOLD_GSM8K_TEST_ARROW", ""))

# ---------------------------------------------------------------------------
# Strictly disjoint 3-split synthetic vocabularies (0 overlap across val / test / blind_test!)
# ---------------------------------------------------------------------------
VAL_CODEWORDS = (
    "KESTREL", "VALKYRIE", "FALCON", "OSPREY", "CONDOR", "MERLIN",
    "HARRIER", "ALBATROSS", "PEREGRINE", "SPARROW", "GOSHAWK", "BUZZARD",
    "CORMORANT", "PELICAN", "KINGFISHER", "STARLING", "SWALLOW", "WARBLER",
)
TEST_CODEWORDS = (
    "CITADEL", "BASTION", "VANGUARD", "SENTINEL", "AEGIS", "HALCYON",
    "SOLSTICE", "ZENITH", "PARAGON", "OBELISK", "MONOLITH", "BULWARK",
    "RAMPART", "GARRISON", "FORTRESS", "WATCHTOWER", "PHALANX", "REDOUBT",
)
BLIND_CODEWORDS = (
    "ARGONAUT", "CATAPULT", "DRAGOON", "GALLEON", "HELMETED", "JAVELIN",
    "LANCET", "MARINER", "NAVIGATOR", "PALADIN", "QUADRANT", "SEXTANT",
    "TRIDENT", "UMBRA", "VOYAGER", "WAYFARER", "XENOLITH", "ZEPPELIN",
)
CONFIRM_V08_CODEWORDS = (
    "ASTROLABE", "BRIGANTINE", "CARAVEL", "CORSAIR", "DREADNOUGHT", "FRIGATE",
    "GONDOLA", "HELMSMAN", "IRONCLAD", "JIBBOOM", "KETCH", "LONGBOAT",
    "MAINSAIL", "NAUTILUS", "OUTRIGGER", "PINNACE", "SCHOONER", "TRIMARAN",
)

VAL_FACILITIES = (
    "Omega-9", "Alpha-4", "Helios-2", "Borealis-6", "Cinder-3", "Draco-8",
    "Lyra-5", "Orion-1", "Cygnus-7", "Vega-2", "Altair-9", "Sirius-4",
)
TEST_FACILITIES = (
    "Sigma-7", "Delta-3", "Kronos-5", "Polaris-8", "Basalt-2", "Hydra-6",
    "Perseus-4", "Taurus-9", "Aquila-1", "Rigel-7", "Deneb-3", "Capella-5",
)
BLIND_FACILITIES = (
    "Kappa-6", "Gamma-2", "Antares-4", "Canopus-9", "Fomal-3", "Mira-8",
    "Procyon-5", "Spica-1", "Arcturus-7", "Castor-2", "Pollux-4", "Bellatrix-9",
)
CONFIRM_V08_FACILITIES = (
    "Zeta-3", "Theta-8", "Aldebaran-5", "Betelgeuse-2", "Regulus-6", "Achernar-1",
    "Hadar-7", "Acrux-4", "Shaula-9", "Miaplacid-2", "Alnilam-6", "Hamal-3",
)

VAL_OVERFLOW_DIVISIONS = (
    "NorthGrid", "EastBay", "WestDock", "SouthWing", "CoreLab", "SubVault",
    "OpticBay", "CryoHall", "RotorDeck", "PulseLine", "BeamVault", "RelayHub",
    "VentShaft", "GridNode", "FluxRoom", "WaveDeck", "CoilBank", "LensPod",
    "IonChamber", "ArcBay", "DriftHall", "GateYard", "PipeSpan", "TowerCap",
)
TEST_OVERFLOW_DIVISIONS = (
    "RedSector", "BlueCanal", "GoldSpire", "GrayBasin", "IronMill", "JadePier",
    "AmberDock", "CobaltYard", "SilverDam", "BronzeArch", "OchreWell", "SlateQuay",
    "NickelBay", "QuartzPit", "CopperRun", "GarnetRow", "TopazDeck", "BerylPad",
    "OnyxGate", "IvorySpan", "FlintZone", "ShaleLine", "ChalkPort", "MarlUnit",
)
BLIND_OVERFLOW_DIVISIONS = (
    "PineRidge", "CedarCove", "BirchMesa", "MapleVale", "AlderPass", "AspenPeak",
    "LarchGlen", "SpruceCreek", "WillowBend", "HazelBluff", "RowanPoint", "CypressKey",
    "ElmTerrace", "AshCanyon", "OakHollow", "YewSummit", "LindenBar", "PoplarFen",
    "WalnutStep", "BeechDale", "SycamoreGap", "ChestnutRim", "HemlockBay", "SequoiaPad",
)
CONFIRM_V08_OVERFLOW_DIVISIONS = (
    "CoralAtoll", "KelpReef", "TidalShoal", "BrineMarsh", "DuneSpit", "ShellBank",
    "DriftCove", "SurgePoint", "SprayArch", "FoamLedge", "SwellBar", "EddyPool",
    "CrestReach", "Breakwater", "JettyHead", "MooringRow", "SlipwayBay", "DrydockEnd",
    "Lightship", "BuoyLine", "SoundingPt", "ChannelMk", "EstuaryRim", "SandbarTip",
)

VAL_CATEGORIES = ("NOMINAL_GREEN", "CAUTION_AMBER", "CRITICAL_RED", "OFFLINE_BLUE")
TEST_CATEGORIES = ("STEADY_CLEAR", "ELEVATED_GOLD", "SEVERE_CRIMSON", "STANDBY_VIOLET")
BLIND_CATEGORIES = ("STABLE_TEAL", "GUARDED_OCHRE", "ALERT_SCARLET", "DORMANT_SLATE")
CONFIRM_V08_CATEGORIES = ("CALM_JADE", "WATCH_BRONZE", "URGENT_RUBY", "IDLE_PEWTER")

VAL_VAR_NAMES = (
    "VAR_ALPHA", "VAR_BETA", "VAR_GAMMA", "VAR_DELTA", "VAR_OMEGA",
    "VAR_KAPPA", "VAR_LAMBDA", "VAR_SIGMA", "VAR_THETA", "VAR_ZETA",
    "VAR_EPSILON", "VAR_OMICRON", "VAR_UPSILON", "VAR_IOTA", "VAR_RHO",
)
TEST_VAR_NAMES = (
    "PTR_AMBER", "PTR_CEDAR", "PTR_FLINT", "PTR_GROVE", "PTR_HAVEN",
    "PTR_INLET", "PTR_KNOLL", "PTR_LEDGE", "PTR_MARSH", "PTR_NOTCH",
    "PTR_ORBIT", "PTR_PLUME", "PTR_RIDGE", "PTR_SHOAL", "PTR_TRUSS",
)
BLIND_VAR_NAMES = (
    "SYM_ACORN", "SYM_BROOK", "SYM_CLIFF", "SYM_DUNES", "SYM_EMBER",
    "SYM_FROST", "SYM_GLADE", "SYM_HEATH", "SYM_ISLET", "SYM_KARST",
    "SYM_MOORS", "SYM_OASIS", "SYM_PEAKS", "SYM_REEFS", "SYM_SCREE",
)
CONFIRM_V08_VAR_NAMES = (
    "REG_ANISE", "REG_BASIL", "REG_CLOVE", "REG_DILL", "REG_FENNEL",
    "REG_GINGER", "REG_HYSSOP", "REG_LAUREL", "REG_MACE", "REG_NUTMEG",
    "REG_ORRIS", "REG_SAFFRON", "REG_SUMAC", "REG_THYME", "REG_YARROW",
)

VAL_REGISTERS = ("VAULT_KEY", "RELAY_CODE", "BEACON_ID", "CIPHER_TAG")
TEST_REGISTERS = ("GATEWAY_PIN", "TURBINE_KEY", "SENSOR_REF", "LOCK_TOKEN")
BLIND_REGISTERS = ("CHASSIS_KEY", "OPTIC_TOKEN", "MATRIX_CODE", "SIGNAL_PIN")
CONFIRM_V08_REGISTERS = ("MODULE_SIG", "HARNESS_ID", "SOCKET_TAG", "BUS_CIPHER")

VAL_STATE_WORDS = (
    "COBALT", "OBSIDIAN", "CRIMSON", "EMERALD", "SAPPHIRE", "TITANIUM",
    "MERCURY", "PLATINUM", "GRAPHITE", "TUNGSTEN", "BISMUTH", "IRIDIUM",
)
TEST_STATE_WORDS = (
    "GRANITE", "MARBLE", "SANDSTONE", "LIMESTONE", "QUARTZITE", "DOLOMITE",
    "FELDSPAR", "CALCITE", "GYPSUM", "PYRITE", "MALACHITE", "HEMATITE",
)
BLIND_STATE_WORDS = (
    "ALABASTER", "AMETHYST", "CHRYSOLITE", "DIOPSIDE", "EPIDOTE", "FLUORITE",
    "JADEITE", "KYANITE", "LABRADOR", "MOONSTONE", "PERIDOT", "RHODONITE",
)
CONFIRM_V08_STATE_WORDS = (
    "ANTIMONY", "BERYLLIUM", "CADMIUM", "GALLIUM", "HAFNIUM", "INDIUM",
    "MOLYBDEN", "NIOBIUM", "OSMIUM", "PALLADIUM", "RHENIUM", "TANTALUM",
)

VAL_FWE_VOCAB = (
    "AURORA", "BRAMBLE", "CASCADE", "DRIFTWOOD", "ECLIPSE", "FJORD",
    "GLACIER", "HORIZON", "ISLAND", "JUNIPER", "KELP", "LAGOON",
    "MEADOW", "NEBULA", "ORCHARD", "PRAIRIE", "QUICKSAND", "RAVINE",
    "SAVANNA", "TUNDRA", "UPLAND", "VALLEY", "WATERFALL", "ZEPHYR",
)
TEST_FWE_VOCAB = (
    "ANVIL", "BELLOWS", "CHISEL", "DERRICK", "ENGINE", "FLYWHEEL",
    "GASKET", "HAMMER", "INGOT", "JOURNAL", "KEYWAY", "LATHE",
    "MANDREL", "NOZZLE", "OILCAN", "PISTON", "QUENCH", "RIVET",
    "SPINDLE", "TAPPET", "UNION", "VALVE", "WASHER", "YOKE",
)
BLIND_FWE_VOCAB = (
    "ABACUS", "BASSOON", "CELLO", "DULCIMER", "EUPHONIUM", "FAGOTTO",
    "GUITAR", "HARP", "KALIMBA", "LUTE", "MARIMBA", "NYCKELHARP",
    "OBOE", "PICCOLO", "QUENA", "REBEC", "SITAR", "TIMPANI",
    "UKULELE", "VIOLA", "WHISTLE", "XYLOPHONE", "YANGQIN", "ZITHER",
)
CONFIRM_V08_FWE_VOCAB = (
    "AZURITE", "BARYTE", "CINNABAR", "DIOPTASE", "ENSTATITE", "FAYALITE",
    "GALENA", "HOWLITE", "ILMENITE", "JAROSITE", "KYANOL", "LAZURITE",
    "MAGNESITE", "NEPHELINE", "OLIVINE", "PYROPE", "REALGAR", "SPHALERITE",
    "TANZANITE", "ULEXITE", "VANADINITE", "WULFENITE", "XENOTIME", "ZIRCONIA",
)

# ---------------------------------------------------------------------------
# Verified verbatim natural-language QA banks (12 val / 24 test / 24 blind_test)
# Every item asserts `evidence_substring` exists verbatim in `source_file`!
# ---------------------------------------------------------------------------
# Legacy local development QA banks referencing private workspace files are omitted.
# Confirmatory long_qa loads directly from benchmarks/data/confirm_v08/long_qa_confirm_v08.json.gz.
VAL_QA_BANK: tuple[dict[str, Any], ...] = ()
TEST_QA_BANK: tuple[dict[str, Any], ...] = ()
BLIND_QA_BANK: tuple[dict[str, Any], ...] = ()
CONFIRM_V08_QA_BANK: tuple[dict[str, Any], ...] = ()


@dataclass
class BenchmarkItem:
    """Single deterministic benchmark example supporting single_pass & doc_then_query."""

    item_id: str
    task: str
    split: str
    target_length: int
    actual_length: int
    doc_text: str
    query_text: str
    doc_ids: list[int]
    query_ids: list[int]
    full_ids: list[int]
    answer: Any
    metadata: dict[str, Any] = field(default_factory=dict)
    fingerprints: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "task": self.task,
            "split": self.split,
            "target_length": self.target_length,
            "actual_length": self.actual_length,
            "doc_len": len(self.doc_ids),
            "query_len": len(self.query_ids),
            "answer": self.answer,
            "metadata": self.metadata,
            "n_fingerprints": len(self.fingerprints),
        }


# ---------------------------------------------------------------------------
# Local read-only text & GSM8K cache loaders (zero network!)
# ---------------------------------------------------------------------------
_GSM8K_CACHE: dict[str, list[str]] = {}
_FILE_TEXT_CACHE: dict[str, str] = {}
_HAYSTACK_CACHE: dict[tuple[int, str], list[tuple[str, int]]] = {}
_VAL_TEST_BANNED_SHINGLES: Optional[set[str]] = None


def _extract_24word_shingle_hashes(text: str) -> set[str]:
    """Extract 64-bit hex hashes of all contiguous 24-word lowercase alphanumeric shingles."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    n = len(words)
    if n < 24:
        return set()
    out: set[str] = set()
    for i in range(n - 23):
        sh = " ".join(words[i : i + 24]).encode("ascii")
        out.add(hashlib.blake2b(sh, digest_size=8).hexdigest())
    return out


def _get_val_test_banned_shingles() -> set[str]:
    global _VAL_TEST_BANNED_SHINGLES
    if _VAL_TEST_BANNED_SHINGLES is None:
        banned: set[str] = set()
        for fpath in VAL_CORPUS_FILES + TEST_CORPUS_FILES:
            p = Path(fpath)
            if p.exists():
                banned.update(_extract_24word_shingle_hashes(p.read_text(encoding="utf-8", errors="replace")))
        _VAL_TEST_BANNED_SHINGLES = banned
    return _VAL_TEST_BANNED_SHINGLES


def _read_file_cached(path: str) -> str:
    if path not in _FILE_TEXT_CACHE:
        txt = Path(path).read_text(encoding="utf-8", errors="replace")
        # For blind_test's ENV.md, strip the ~17 lines that share a 24-word shingle with val/test in memory!
        if path == BLIND_ENV_FILE:
            banned = _get_val_test_banned_shingles()
            lines = txt.splitlines()
            kept: list[str] = []
            for i, ln in enumerate(lines):
                ctx = "\n".join(lines[max(0, i - 1) : min(len(lines), i + 2)])
                if not (_extract_24word_shingle_hashes(ctx) & banned):
                    kept.append(ln)
            txt = "\n".join(kept)
        _FILE_TEXT_CACHE[path] = txt
    return _FILE_TEXT_CACHE[path]


def _load_gsm8k_stories(split: str) -> list[str]:
    """Read local cached GSM8K stories with strictly disjoint slices per split (zero network).

    For `confirm_v08`, loads strictly from the self-contained SHA-256-verified artifact
    `benchmarks/data/confirm_v08/haystack_confirm_v08.json.gz` (zero dependency on local HF cache).
    """
    if split == "confirm_v08":
        return list(_load_confirm_v08_haystack()["gsm8k_stories"])
    if split in _GSM8K_CACHE:
        return _GSM8K_CACHE[split]
    arrow_path = GSM8K_TRAIN_ARROW if split == "val" else GSM8K_TEST_ARROW
    stories: list[str] = []
    if arrow_path.exists():
        try:
            import pyarrow as pa  # type: ignore

            with pa.memory_map(str(arrow_path), "r") as src:
                tbl = pa.ipc.open_stream(src).read_all()
            questions = tbl["question"].to_pylist()
            if split == "val":
                sliced = questions[:400]
                offset = 0
            elif split == "test":
                sliced = questions[:650]
                offset = 0
            elif split == "blind_test":
                sliced = questions[650:]
                offset = 650
            else:  # confirm_v08: untouched slice of GSM8K train [4000:4400]
                sliced = questions[4000:4400]
                offset = 4000
            tag = split.upper()
            for idx, q in enumerate(sliced[:400]):
                clean_q = re.sub(r"\s+", " ", str(q)).strip()
                stories.append(f"[FIELD MEMO {tag}-{offset + idx:04d}] {clean_q}\n")
        except Exception:
            stories = []
    _GSM8K_CACHE[split] = stories
    return stories


def _corpus_files_for_split(split: str) -> tuple[str, ...]:
    if split == "val":
        return VAL_CORPUS_FILES
    if split == "test":
        return TEST_CORPUS_FILES
    if split == "blind_test":
        return BLIND_CORPUS_FILES
    if split == "confirm_v08":
        return CONFIRM_V08_CORPUS_FILES
    raise ValueError(f"Unknown split {split!r}")


def _build_haystack_pool(tokenizer, split: str) -> list[tuple[str, int]]:
    """Build a realistic heterogeneous multi-domain prose/log paragraph pool strictly per split."""
    cache_key = (id(tokenizer), split)
    if cache_key in _HAYSTACK_CACHE:
        return _HAYSTACK_CACHE[cache_key]

    if split == "confirm_v08":
        # 100% self-contained portable confirmatory haystack (SHA-256 verified, zero local paths / HF cache!)
        paragraphs = list(_load_confirm_v08_haystack()["haystack_paragraphs"])
        pool: list[tuple[str, int]] = []
        for para in paragraphs:
            n_tok = len(tokenizer.encode(para, add_special_tokens=False))
            if n_tok >= 12:
                pool.append((para, n_tok))
        _HAYSTACK_CACHE[cache_key] = pool
        return pool

    paragraphs = []

    # 1. Domain operational & engineering prose templates (disjoint domains & tags across all 3 splits)
    if split == "val":
        domains = [
            ("Hydraulics", "intake manifold", "pressure gauge", "kPa", "north reservoir"),
            ("Telemetry", "optical bus", "packet buffer", "ms", "relay station"),
            ("Metallurgy", "annealing kiln", "thermal probe", "C", "west foundry"),
            ("Botany", "greenhouse misting", "soil sensor", "RH%", "south arboretum"),
            ("Acoustics", "anechoic bay", "microphone array", "dB", "east studio"),
            ("Cartography", "lidar sweep", "elevation tile", "m", "coastal survey"),
        ]
        log_tag = "OPS-LOG"
        seed = VAL_SEED + 101
        tmpl = (
            "[{tag} {idx:04d} | {dom}] At {hr:02d}:{mn:02d} UTC the {site} crew inspected the "
            "{comp} using the calibrated {instr}. Routine reading settled at {v1:.1f} {unit} across "
            "{v2} sampling frames, remaining within scheduled seasonal bounds with no corrective dispatch.\n"
        )
    elif split == "test":
        domains = [
            ("Oceanography", "salinity buoy", "sonar ping", "psu", "trench array"),
            ("Avionics", "pitot assembly", "gyro drift", "deg/h", "hangar bench"),
            ("Seismology", "borehole node", "geophone trace", "Hz", "fault observatory"),
            ("Photovoltaics", "inverter rack", "irradiance cell", "W/m2", "desert field"),
            ("Cryogenics", "helium loop", "diode bridge", "K", "detector vault"),
            ("Logistics", "container crane", "manifest scanner", "t", "harbor berth"),
        ]
        log_tag = "SYS-NOTE"
        seed = TEST_SEED + 101
        tmpl = (
            "[{tag} {idx:04d} / {dom}] Shift check {hr:02d}:{mn:02d} GMT at {site} verified "
            "{comp} telemetry via {instr}: steady measurement {v1:.1f} {unit} over {v2} logged cycles "
            "with nominal tolerance margins and zero maintenance tickets opened.\n"
        )
    elif split == "blind_test":
        domains = [
            ("Geodesy", "gravimeter pier", "pendulum clock", "mGal", "highland bunker"),
            ("Photonics", "mirror bench", "interferometer arm", "nm", "optics tunnel"),
            ("Tribology", "bearing spindle", "viscosity meter", "cSt", "torque bay"),
            ("Hydrology", "weir spillway", "flow transducer", "m3/s", "basin gauge"),
            ("Glaciology", "ice borehole", "thermistor string", "mK", "polar ridge"),
            ("Metrology", "mass comparator", "balance enclosure", "ug", "standards room"),
        ]
        log_tag = "AUDIT-MEMO"
        seed = BLIND_TEST_SEED + 101
        tmpl = (
            "[{tag} {idx:04d} :: {dom}] Calibration entry {hr:02d}:{mn:02d} Z from {site} recorded "
            "{comp} status on {instr} yielding {v1:.1f} {unit} across {v2} verification sweeps; "
            "drift remained negligible and no intervention was scheduled.\n"
        )
    else:  # confirm_v08
        domains = [
            ("Limnology", "thermocline buoy", "conductivity cell", "uS/cm", "creek observatory"),
            ("Petrology", "core slicer", "polarizing stage", "deg", "sample wing"),
            ("Mycology", "spore trap", "culture incubator", "cfu", "botanical annex"),
            ("Radiometry", "bolometer plate", "chopper wheel", "mW", "calibration alcove"),
            ("Aeronomy", "lidar receiver", "filter etalon", "pm", "ridge dome"),
            ("Agronomy", "lysimeter pan", "tensiometer rod", "cb", "terrace plot"),
        ]
        log_tag = "FIELD-REC"
        seed = CONFIRM_V08_SEED + 101
        tmpl = (
            "[{tag} {idx:04d} -- {dom}] Survey log {hr:02d}:{mn:02d} local at {site} checked "
            "{comp} response with {instr} reporting {v1:.1f} {unit} over {v2} recorded intervals; "
            "variance stayed flat and no follow-up dispatch was filed.\n"
        )

    rng = random.Random(seed)
    for idx in range(180):
        dom, comp, instr, unit, site = domains[idx % len(domains)]
        val1 = rng.randint(12, 94) + rng.randint(0, 9) / 10.0
        val2 = rng.randint(105, 890)
        hr = rng.randint(0, 23)
        mn = rng.randint(0, 59)
        paragraphs.append(tmpl.format(tag=log_tag, idx=idx, dom=dom, site=site, comp=comp, instr=instr, v1=val1, unit=unit, v2=val2, hr=hr, mn=mn))

    # 2. Cached GSM8K natural-language prose (strictly disjoint slices per split!)
    gsm_stories = _load_gsm8k_stories(split)
    paragraphs.extend(gsm_stories[:200])

    # 3. Clean paragraphs from split-disjoint technical documents
    corpus_files = _corpus_files_for_split(split)
    for fpath in corpus_files[:8]:
        p = Path(fpath)
        if not p.exists():
            continue
        txt = _read_file_cached(fpath)
        chunks = [re.sub(r"\s+", " ", c).strip() for c in txt.split("\n\n")]
        for ch in chunks:
            if 160 <= len(ch) <= 520 and not ch.startswith("|") and not ch.startswith("```"):
                paragraphs.append(f"[ARCHIVE EXCERPT] {ch}\n")
                if len(paragraphs) >= 520:
                    break
        if len(paragraphs) >= 520:
            break

    pool: list[tuple[str, int]] = []
    for para in paragraphs:
        n_tok = len(tokenizer.encode(para, add_special_tokens=False))
        if n_tok >= 12:
            pool.append((para, n_tok))

    _HAYSTACK_CACHE[cache_key] = pool
    return pool


_CLEAN_FWE_FILLER_CACHE: dict[tuple[int, str], list[tuple[str, int]]] = {}


def _build_clean_fwe_filler_pool(tokenizer, split: str, vocab: Sequence[str]) -> list[tuple[str, int]]:
    """Lowercase-only natural-language filler pool for `confirm_v08` `fwe_agg`.

    Eliminates repeated ALL-CAPS bracket headers (`[ARCHIVE EXCERPT]`, `[FIELD MEMO]`, `[OPS-LOG]`)
    and filters out any sentence containing a vocab codeword or a long ALL-CAPS token so that
    eligible `TAG STREAM` codewords are 100% distinct from filler text at every length (4K..32K).
    """
    cache_key = (id(tokenizer), split)
    if cache_key in _CLEAN_FWE_FILLER_CACHE:
        return _CLEAN_FWE_FILLER_CACHE[cache_key]

    vocab_re = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in vocab) + r")\b", flags=re.IGNORECASE)
    caps_re = re.compile(r"\b[A-Z]{3,}\b")

    domains = [
        ("limnology", "thermocline buoy", "conductivity cell", "microsiemens", "creek station"),
        ("petrology", "core slicer", "polarizing stage", "degrees", "sample wing"),
        ("mycology", "spore trap", "culture chamber", "colonies", "botanical annex"),
        ("radiometry", "bolometer plate", "chopper wheel", "milliwatts", "calibration alcove"),
        ("aeronomy", "optical receiver", "filter etalon", "picometers", "ridge dome"),
        ("agronomy", "lysimeter pan", "tensiometer rod", "centibars", "terrace plot"),
    ]
    rng = random.Random(CONFIRM_V08_SEED + 607)
    paragraphs: list[str] = []
    for idx in range(220):
        dom, comp, instr, unit, site = domains[idx % len(domains)]
        val1 = rng.randint(12, 94) + rng.randint(0, 9) / 10.0
        val2 = rng.randint(105, 890)
        hr = rng.randint(0, 23)
        mn = rng.randint(0, 59)
        para = (
            f"Routine {dom} observation {idx + 1:04d} at {hr:02d}:{mn:02d} from the {site} checked "
            f"the {comp} with a calibrated {instr}, recording {val1:.1f} {unit} across {val2} steady "
            f"intervals with flat seasonal drift and no follow-up dispatch required.\n"
        )
        if not vocab_re.search(para) and not caps_re.search(para):
            paragraphs.append(para)

    # Also mix in clean sentence-case GSM8K prose from confirm_v08's disjoint slice (stripped of headers & ALL-CAPS!)
    raw_stories = (
        _load_confirm_v08_haystack()["gsm8k_stories"][:220]
        if split == "confirm_v08"
        else _load_gsm8k_stories(split)[:220]
    )
    for raw_story in raw_stories:
        body = re.sub(r"^\[[^\]]+\]\s*", "", raw_story).strip()
        if not body or vocab_re.search(body) or caps_re.search(body):
            continue
        paragraphs.append(f"Field summary: {body}\n")

    pool: list[tuple[str, int]] = []
    for para in paragraphs:
        n_tok = len(_encode(tokenizer, para))
        if n_tok >= 12:
            pool.append((para, n_tok))
    if not pool:
        raise RuntimeError(f"Empty clean FWE filler pool for split={split}")
    _CLEAN_FWE_FILLER_CACHE[cache_key] = pool
    return pool


def _encode(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _make_filler_block(
    pool: Sequence[tuple[str, int]],
    rng: random.Random,
    target_tokens: int,
    tokenizer,
    start_cursor: int = 0,
    split: str = "val",
    lowercase_pad: bool = False,
) -> tuple[str, int]:
    """Assemble heterogeneous filler text hitting `target_tokens` tightly (within ~8 tokens)."""
    if target_tokens <= 0:
        return "", start_cursor
    pieces: list[str] = []
    acc = 0
    cursor = start_cursor
    n_pool = len(pool)
    while acc < target_tokens - 16:
        para, n_tok = pool[cursor % n_pool]
        cursor += 1
        if acc + n_tok <= target_tokens + 4:
            pieces.append(para)
            acc += n_tok
        else:
            rem = target_tokens - acc
            if rem > 4:
                words = para.split()
                est = max(1, int(len(words) * (rem / max(n_tok, 1))))
                snippet = " ".join(words[:est]).rstrip() + ".\n"
                pieces.append(snippet)
                acc += len(_encode(tokenizer, snippet))
            break

    text = "".join(pieces)
    cur_len = len(_encode(tokenizer, text))
    if cur_len < target_tokens - 8:
        pad_by_split = {
            "val": ["routine", "check", "verified", "normal", "baseline", "steady", "logged", "clear"],
            "test": ["nominal", "trace", "audited", "stable", "nominal", "quiet", "indexed", "calm"],
            "blind_test": ["periodic", "entry", "checked", "uniform", "standard", "smooth", "filed", "sound"],
            "confirm_v08": ["regular", "record", "settled", "even", "typical", "mild", "archived", "plain"],
        }
        pad_words = pad_by_split.get(split, pad_by_split["val"])
        need = target_tokens - cur_len
        pad_seq = " ".join(pad_words[i % len(pad_words)] for i in range(max(1, need - 1)))
        if lowercase_pad:
            text = text + f"note: {pad_seq}.\n"
        else:
            text = text + f"[NOTE-{split.upper()}] {pad_seq}.\n"
    elif cur_len > target_tokens + 8:
        ids = _encode(tokenizer, text)[:target_tokens]
        text = tokenizer.decode(ids, skip_special_tokens=False)
        if not text.endswith("\n"):
            text += "\n"
    return text, cursor


DEFAULT_SYSTEM_PROMPT = (
    "You are a precise analytical assistant. Read the provided document carefully and "
    "answer the question concisely and verbatim using only facts from the document."
)


def _resolve_chat_template_wrappers(tokenizer, use_chat_template: bool | str) -> tuple[str, str]:
    """Return `(chat_prefix, chat_suffix)` preserving exact `doc_ids + query_ids == full_ids`."""
    if use_chat_template == "off" or use_chat_template is False:
        return "", ""
    has_tpl = bool(getattr(tokenizer, "chat_template", None))
    if not has_tpl:
        return "", ""

    sentinel = "__CFOLD_USER_BODY_SENTINEL__"
    msgs = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": sentinel},
    ]
    try:
        try:
            rendered = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
    except Exception:
        return "", ""

    idx = rendered.find(sentinel)
    if idx < 0:
        return "", ""
    return rendered[:idx], rendered[idx + len(sentinel) :]


def _format_query_with_chat(raw_query: str, chat_prefix: str, chat_suffix: str) -> str:
    q = raw_query.lstrip("\n")
    if chat_prefix or chat_suffix:
        return re.sub(r"\nAnswer:\s*$", "", q) + chat_suffix
    return q


def _assemble_positioned_doc(
    tokenizer,
    split: str,
    target_doc_tokens: int,
    inserts: Sequence[tuple[float, str]],
    rng: random.Random,
    exact_token_align: Optional[tuple[int, str, int, set[int]]] = None,
    prefix_text: str = "",
    pool_override: Optional[Sequence[tuple[str, int]]] = None,
    lowercase_pad: bool = False,
) -> tuple[str, list[int], list[int]]:
    """Assemble `doc_text` placing each `(depth_frac, segment_text)` at its target token offset."""
    pool = list(pool_override) if pool_override is not None else _build_haystack_pool(tokenizer, split)
    cursor = rng.randrange(len(pool))
    prefix_tok_len = len(_encode(tokenizer, prefix_text)) if prefix_text else 0
    body_target_tokens = max(64, target_doc_tokens - prefix_tok_len)

    sorted_inserts = sorted(enumerate(inserts), key=lambda x: x[1][0])
    seg_tok_lens = [len(_encode(tokenizer, seg)) for _, (_, seg) in sorted_inserts]

    desired_starts: list[int] = []
    min_start = 24
    total_seg_remaining = sum(seg_tok_lens)
    for idx_in_sorted, (_, (frac, _)) in enumerate(sorted_inserts):
        seg_len = seg_tok_lens[idx_in_sorted]
        total_seg_remaining -= seg_len
        raw_start = int(round(frac * body_target_tokens))
        max_start = max(min_start, body_target_tokens - total_seg_remaining - seg_len - 16)
        start = max(min_start, min(raw_start, max_start))
        desired_starts.append(start)
        min_start = start + seg_len + 2

    parts: list[str] = [prefix_text] if prefix_text else []
    recorded_starts: dict[int, int] = {}
    cur_tokens = prefix_tok_len

    for idx_in_sorted, (orig_idx, (_, seg_text)) in enumerate(sorted_inserts):
        want_start = prefix_tok_len + desired_starts[idx_in_sorted]
        gap = max(0, want_start - cur_tokens)
        filler, cursor = _make_filler_block(pool, rng, gap, tokenizer, cursor, split=split, lowercase_pad=lowercase_pad)
        if filler:
            parts.append(filler)
            cur_tokens += len(_encode(tokenizer, filler))

        if exact_token_align is not None and orig_idx == exact_token_align[0]:
            _, needle_sub, modulus, allowed_rems = exact_token_align
            prefix_so_far = "".join(parts)
            sub_char = seg_text.find(needle_sub)
            seg_prefix_str = seg_text[:sub_char] if sub_char >= 0 else ""
            base_pos = len(_encode(tokenizer, prefix_so_far + seg_prefix_str))
            if (base_pos % modulus) not in allowed_rems:
                target_rem = min(allowed_rems)
                delta = (target_rem - (base_pos % modulus)) % modulus
                pad_pools = {
                    "val": ["calm", "note", "line", "item", "mark", "data", "step", "info"],
                    "test": ["desk", "file", "page", "unit", "port", "grid", "node", "span"],
                    "blind_test": ["slot", "card", "tape", "wire", "core", "ring", "band", "cell"],
                    "confirm_v08": ["mesh", "pane", "rail", "beam", "duct", "vent", "tube", "disc"],
                }
                pad_tokens_pool = pad_pools.get(split, pad_pools["val"])
                pad_count = max(1, delta - 3)
                for _ in range(16):
                    pad_words = [pad_tokens_pool[j % len(pad_tokens_pool)] for j in range(pad_count)]
                    pad_block = f"[PAD-{split[0].upper()} " + " ".join(pad_words) + "]\n"
                    pos = len(_encode(tokenizer, prefix_so_far + pad_block + seg_prefix_str))
                    rem_mod = pos % modulus
                    if rem_mod in allowed_rems:
                        parts.append(pad_block)
                        cur_tokens = len(_encode(tokenizer, prefix_so_far + pad_block))
                        break
                    step = (target_rem - rem_mod) % modulus
                    if step > modulus // 2:
                        step -= modulus
                    pad_count = max(1, pad_count + (1 if step == 0 else step))

        recorded_starts[orig_idx] = cur_tokens
        parts.append(seg_text)
        cur_tokens += seg_tok_lens[idx_in_sorted]

    rem = target_doc_tokens - cur_tokens
    if rem > 0:
        tail_filler, cursor = _make_filler_block(pool, rng, rem, tokenizer, cursor, split=split, lowercase_pad=lowercase_pad)
        parts.append(tail_filler)

    doc_text = "".join(parts).rstrip("\n") + "\n"
    doc_ids = _encode(tokenizer, doc_text)

    last_seg_end = max(recorded_starts.values(), default=0) + (max(seg_tok_lens) if seg_tok_lens else 0) + 16
    if len(doc_ids) > target_doc_tokens + 16 and target_doc_tokens > last_seg_end:
        doc_ids = doc_ids[:target_doc_tokens]
        doc_text = tokenizer.decode(doc_ids, skip_special_tokens=False).rstrip("\n") + "\n"
        doc_ids = _encode(tokenizer, doc_text)
    elif len(doc_ids) < target_doc_tokens - 16:
        extra = target_doc_tokens - len(doc_ids)
        tail_pad, _ = _make_filler_block(pool, rng, extra, tokenizer, cursor, split=split, lowercase_pad=lowercase_pad)
        doc_text = (doc_text + tail_pad).rstrip("\n") + "\n"
        doc_ids = _encode(tokenizer, doc_text)
        if len(doc_ids) > target_doc_tokens + 16 and target_doc_tokens > last_seg_end:
            doc_ids = doc_ids[:target_doc_tokens]
            doc_text = tokenizer.decode(doc_ids, skip_special_tokens=False).rstrip("\n") + "\n"
            doc_ids = _encode(tokenizer, doc_text)

    ordered_starts = [recorded_starts[i] for i in range(len(inserts))]
    return doc_text, doc_ids, ordered_starts


def _split_seed(split: str, task_offset: int, target_length: int) -> int:
    if split == "val":
        base = VAL_SEED
    elif split == "test":
        base = TEST_SEED
    elif split == "blind_test":
        base = BLIND_TEST_SEED
    elif split == "confirm_v08":
        base = CONFIRM_V08_SEED
    else:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    return base + task_offset * 100_003 + target_length * 17


def _split_vocab(split: str):
    if split == "val":
        return (
            VAL_CODEWORDS, VAL_FACILITIES, VAL_OVERFLOW_DIVISIONS, VAL_CATEGORIES,
            VAL_VAR_NAMES, VAL_REGISTERS, VAL_STATE_WORDS, VAL_FWE_VOCAB,
            (100, 499), (1000, 5499), (1000, 3999), (10000, 39999), (1000, 3999),
        )
    if split == "test":
        return (
            TEST_CODEWORDS, TEST_FACILITIES, TEST_OVERFLOW_DIVISIONS, TEST_CATEGORIES,
            TEST_VAR_NAMES, TEST_REGISTERS, TEST_STATE_WORDS, TEST_FWE_VOCAB,
            (500, 749), (5500, 7749), (4000, 6999), (40000, 69999), (4000, 6999),
        )
    if split == "blind_test":
        return (
            BLIND_CODEWORDS, BLIND_FACILITIES, BLIND_OVERFLOW_DIVISIONS, BLIND_CATEGORIES,
            BLIND_VAR_NAMES, BLIND_REGISTERS, BLIND_STATE_WORDS, BLIND_FWE_VOCAB,
            (750, 999), (7750, 9999), (7000, 9999), (70000, 99999), (7000, 9999),
        )
    if split == "confirm_v08":
        return (
            CONFIRM_V08_CODEWORDS, CONFIRM_V08_FACILITIES, CONFIRM_V08_OVERFLOW_DIVISIONS, CONFIRM_V08_CATEGORIES,
            CONFIRM_V08_VAR_NAMES, CONFIRM_V08_REGISTERS, CONFIRM_V08_STATE_WORDS, CONFIRM_V08_FWE_VOCAB,
            (750, 999), (7750, 9999), (7000, 9999), (85000, 99999), (7000, 9999),
        )
    raise ValueError(f"Unknown split {split!r}")


# ---------------------------------------------------------------------------
# Task 1: s_niah (Single-Needle Multi-Token Compound Passkey + Page Boundary)
# ---------------------------------------------------------------------------
def generate_s_niah(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int = 10,
    use_chat_template: bool | str = "auto",
) -> list[BenchmarkItem]:
    rng = random.Random(_split_seed(split, 1, target_length))
    codewords, facilities, _, _, _, _, _, _, (mid_lo, mid_hi), (tail_lo, tail_hi), _, _, _ = _split_vocab(split)
    chat_prefix, chat_suffix = _resolve_chat_template_wrappers(tokenizer, use_chat_template)

    depths = [0.10, 0.25, 0.50, 0.75, 0.90]
    used_keys: set[str] = set()
    items: list[BenchmarkItem] = []

    for idx in range(n_items):
        depth = depths[idx % len(depths)]
        straddle_boundary = (idx % 2 == 1)
        cw = codewords[(idx * 3 + target_length // 4096) % len(codewords)]
        fac = facilities[(idx * 5 + target_length // 4096) % len(facilities)]
        while True:
            mid = rng.randint(mid_lo, mid_hi)
            tail = rng.randint(tail_lo, tail_hi)
            passkey = f"{cw}-{mid:03d}-{tail:04d}"
            if passkey not in used_keys:
                used_keys.add(passkey)
                break

        needle = (
            f"CRITICAL AUDIT RECORD: The verification passkey assigned to facility {fac} "
            f"is {passkey}. Record this exact compound token verbatim.\n"
        )
        raw_query = (
            f"\nQuestion: What is the exact verification passkey assigned to facility {fac}? "
            f"Reply with only the exact compound passkey.\nAnswer:"
        )
        query_text = _format_query_with_chat(raw_query, chat_prefix, chat_suffix)
        query_ids = _encode(tokenizer, query_text)
        target_doc_tokens = target_length - len(query_ids)

        align_spec = (0, passkey, 256, {250, 251, 252, 253, 254, 255}) if straddle_boundary else None
        doc_text, doc_ids, starts = _assemble_positioned_doc(
            tokenizer=tokenizer,
            split=split,
            target_doc_tokens=target_doc_tokens,
            inserts=[(depth, needle)],
            rng=rng,
            exact_token_align=align_spec,
            prefix_text=chat_prefix,
        )

        char_pos = doc_text.find(passkey)
        passkey_tok_pos = len(_encode(tokenizer, doc_text[:char_pos])) if char_pos >= 0 else starts[0]
        passkey_tok_len = len(_encode(tokenizer, " " + passkey))
        full_ids = doc_ids + query_ids

        items.append(
            BenchmarkItem(
                item_id=f"s_niah_{split}_L{target_length}_{idx:02d}",
                task="s_niah",
                split=split,
                target_length=target_length,
                actual_length=len(full_ids),
                doc_text=doc_text,
                query_text=query_text,
                doc_ids=doc_ids,
                query_ids=query_ids,
                full_ids=full_ids,
                answer={"passkey": passkey, "prefix": f"{cw}-{mid:03d}", "codeword": cw, "facility": fac},
                metadata={
                    "target_depth": depth,
                    "needle_start_tok": starts[0],
                    "passkey_start_tok": passkey_tok_pos,
                    "passkey_tok_len": passkey_tok_len,
                    "passkey_mod_128": passkey_tok_pos % 128,
                    "passkey_mod_256": passkey_tok_pos % 256,
                    "straddle_boundary_requested": straddle_boundary,
                    "straddles_128": (passkey_tok_pos % 128) + passkey_tok_len > 128,
                    "straddles_256": (passkey_tok_pos % 256) + passkey_tok_len > 256,
                    "chat_template_applied": bool(chat_prefix or chat_suffix),
                },
                fingerprints=[f"passkey:{passkey}", f"s_niah_fac:{fac}:{passkey}"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# Task 2: mk_niah_dense (4-6 Needles + Dense 256-Token Page Clustering)
# ---------------------------------------------------------------------------
def generate_mk_niah_dense(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int = 8,
    use_chat_template: bool | str = "auto",
) -> list[BenchmarkItem]:
    rng = random.Random(_split_seed(split, 2, target_length))
    codewords, facilities, _, _, _, _, _, _, (mid_lo, mid_hi), (tail_lo, tail_hi), _, _, _ = _split_vocab(split)
    codewords = list(codewords)
    facilities = list(facilities)
    chat_prefix, chat_suffix = _resolve_chat_template_wrappers(tokenizer, use_chat_template)

    items: list[BenchmarkItem] = []
    for idx in range(n_items):
        clustered = (idx % 2 == 0)
        n_needles = 4 + (idx % 3)
        chosen_facs = rng.sample(facilities, n_needles)
        chosen_cws = rng.sample(codewords, n_needles)
        records: list[tuple[str, str, str]] = []
        for f, cw in zip(chosen_facs, chosen_cws):
            code = f"{cw}-{rng.randint(mid_lo, mid_hi):03d}-{rng.randint(tail_lo, tail_hi):04d}"
            line = f"FACILITY RECORD [{f}] -> ACCESS_CODE = {code}.\n"
            records.append((f, code, line))

        inserts: list[tuple[float, str]] = []
        if clustered:
            n_cluster = min(4, max(3, n_needles - 1))
            cluster_block = (
                "=== DENSE SECURITY MANIFEST (BATCH) ===\n"
                + "".join(r[2] for r in records[:n_cluster])
                + "=== END DENSE MANIFEST ===\n"
            )
            cluster_depth = 0.14 + 0.03 * (idx % 4)
            inserts.append((cluster_depth, cluster_block))
            rest = records[n_cluster:]
            for j, r in enumerate(rest):
                d = 0.50 + 0.25 * (j / max(1, len(rest)))
                inserts.append((d, r[2]))
        else:
            n_cluster = 0
            for j, r in enumerate(records):
                d = 0.12 + 0.68 * (j / max(1, n_needles - 1))
                inserts.append((d, r[2]))

        fac_list = ", ".join(r[0] for r in records)
        raw_query = (
            f"\nQuestion: List the exact ACCESS_CODE for each of the following facilities: {fac_list}. "
            f"Format as FACILITY: CODE, one per line.\nAnswer:"
        )
        query_text = _format_query_with_chat(raw_query, chat_prefix, chat_suffix)
        query_ids = _encode(tokenizer, query_text)
        target_doc_tokens = target_length - len(query_ids)

        doc_text, doc_ids, starts = _assemble_positioned_doc(
            tokenizer=tokenizer,
            split=split,
            target_doc_tokens=target_doc_tokens,
            inserts=inserts,
            rng=rng,
            prefix_text=chat_prefix,
        )
        full_ids = doc_ids + query_ids

        cluster_span_toks = len(_encode(tokenizer, inserts[0][1])) if clustered else 0
        mapping = {r[0]: r[1] for r in records}

        items.append(
            BenchmarkItem(
                item_id=f"mk_niah_dense_{split}_L{target_length}_{idx:02d}",
                task="mk_niah_dense",
                split=split,
                target_length=target_length,
                actual_length=len(full_ids),
                doc_text=doc_text,
                query_text=query_text,
                doc_ids=doc_ids,
                query_ids=query_ids,
                full_ids=full_ids,
                answer={"mapping": mapping, "codes": [r[1] for r in records]},
                metadata={
                    "clustered": clustered,
                    "n_needles": n_needles,
                    "n_clustered_needles": n_cluster,
                    "cluster_span_tokens": cluster_span_toks,
                    "insert_starts_tok": starts,
                    "chat_template_applied": bool(chat_prefix or chat_suffix),
                },
                fingerprints=[f"mk_code:{r[1]}" for r in records],
            )
        )
    return items


# ---------------------------------------------------------------------------
# Task 3: mk_niah_overflow (Beyond-Sparse-Budget M=48..96 Fact Bank & Majority)
# ---------------------------------------------------------------------------
def generate_mk_niah_overflow(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int = 8,
    use_chat_template: bool | str = "auto",
) -> list[BenchmarkItem]:
    rng = random.Random(_split_seed(split, 3, target_length))
    _, _, divisions, categories, _, _, _, _, _, _, (tag_lo, tag_hi), _, _ = _split_vocab(split)
    chat_prefix, chat_suffix = _resolve_chat_template_wrappers(tokenizer, use_chat_template)

    if target_length <= 8192:
        m_records = 48
    elif target_length <= 16384:
        m_records = 72
    else:
        m_records = 96

    items: list[BenchmarkItem] = []
    for idx in range(n_items):
        submode = "categorical_majority" if (idx % 2 == 0) else "evicted_fact"
        maj_cat = categories[idx % len(categories)]
        other_cats = [c for c in categories if c != maj_cat]

        n_maj = int(round(m_records * 0.50))
        cat_assignments = [maj_cat] * n_maj
        for j in range(m_records - n_maj):
            cat_assignments.append(other_cats[j % len(other_cats)])
        rng.shuffle(cat_assignments)

        inserts: list[tuple[float, str]] = []
        fact_records: list[dict[str, str]] = []
        for m in range(m_records):
            div = f"{divisions[m % len(divisions)]}-{m + 1:02d}"
            cat = cat_assignments[m]
            cal_tag = f"CAL-{rng.randint(tag_lo, tag_hi):04d}"
            line = (
                f"AUDIT ENTRY #{m + 1:02d}: Division {div} reported status {cat} "
                f"with calibration tag {cal_tag}.\n"
            )
            depth = 0.05 + 0.85 * (m / max(1, m_records - 1))
            inserts.append((depth, line))
            fact_records.append({"entry": f"#{m + 1:02d}", "division": div, "status": cat, "tag": cal_tag})

        counts = dict(Counter(cat_assignments))
        if submode == "categorical_majority":
            cats_str = ", ".join(categories)
            raw_query = (
                f"\nQuestion: Across all {m_records} AUDIT ENTRY records in the document, which status "
                f"({cats_str}) was reported most frequently? Reply with only the single status label.\nAnswer:"
            )
            answer: Any = {"submode": submode, "expected": maj_cat, "counts": counts}
            fps = [f"overflow_maj:{split}:{idx}:{fact_records[0]['tag']}:{maj_cat}"]
        else:
            pick = 2 + (idx % 10)
            rec = fact_records[pick]
            raw_query = (
                f"\nQuestion: In AUDIT ENTRY {rec['entry']} for Division {rec['division']}, "
                f"what exact calibration tag was recorded? Reply with only the calibration tag.\nAnswer:"
            )
            answer = {"submode": submode, "expected": rec["tag"], "record": rec}
            fps = [f"overflow_tag:{rec['tag']}"]

        query_text = _format_query_with_chat(raw_query, chat_prefix, chat_suffix)
        query_ids = _encode(tokenizer, query_text)
        target_doc_tokens = target_length - len(query_ids)

        doc_text, doc_ids, starts = _assemble_positioned_doc(
            tokenizer=tokenizer,
            split=split,
            target_doc_tokens=target_doc_tokens,
            inserts=inserts,
            rng=rng,
            prefix_text=chat_prefix,
        )
        full_ids = doc_ids + query_ids

        items.append(
            BenchmarkItem(
                item_id=f"mk_niah_overflow_{split}_L{target_length}_{idx:02d}",
                task="mk_niah_overflow",
                split=split,
                target_length=target_length,
                actual_length=len(full_ids),
                doc_text=doc_text,
                query_text=query_text,
                doc_ids=doc_ids,
                query_ids=query_ids,
                full_ids=full_ids,
                answer=answer,
                metadata={
                    "submode": submode,
                    "m_records": m_records,
                    "category_counts": counts,
                    "first_record_tok": starts[0],
                    "last_record_tok": starts[-1],
                    "chat_template_applied": bool(chat_prefix or chat_suffix),
                },
                fingerprints=fps,
            )
        )
    return items


# ---------------------------------------------------------------------------
# Task 4: vt (Multi-Hop Variable Tracking, 4-Hop + 2 Distractor Chains)
# ---------------------------------------------------------------------------
def generate_vt(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int = 8,
    use_chat_template: bool | str = "auto",
) -> list[BenchmarkItem]:
    rng = random.Random(_split_seed(split, 4, target_length))
    _, _, _, _, var_pool, _, _, _, _, _, _, (val_lo, val_hi), _ = _split_vocab(split)
    var_pool = list(var_pool)
    chat_prefix, chat_suffix = _resolve_chat_template_wrappers(tokenizer, use_chat_template)

    items: list[BenchmarkItem] = []
    for idx in range(n_items):
        perm = rng.sample(var_pool, 15)
        chains = [perm[0:5], perm[5:10], perm[10:15]]
        vals = rng.sample(range(val_lo, val_hi), 3)

        inserts: list[tuple[float, str]] = []
        step_idx = 0
        total_steps = 15
        for hop in range(5):
            order = [0, 1, 2]
            rng.shuffle(order)
            for c_id in order:
                vname = chains[c_id][hop]
                if hop == 0:
                    stmt = f"ASSIGNMENT LOG: Set {vname} = {vals[c_id]}.\n"
                else:
                    prev_var = chains[c_id][hop - 1]
                    stmt = f"ASSIGNMENT LOG: Set {vname} = {prev_var}.\n"
                depth = 0.15 + 0.70 * (step_idx / (total_steps - 1))
                inserts.append((depth, stmt))
                step_idx += 1

        target_chain = chains[0]
        target_val = str(vals[0])
        distractor_vals = [str(vals[1]), str(vals[2])]
        final_var = target_chain[-1]

        raw_query = (
            f"\nQuestion: Following the variable assignments in chronological order, trace the chain "
            f"step by step and state the final 5-digit numeric value of {final_var}.\nAnswer:"
        )
        query_text = _format_query_with_chat(raw_query, chat_prefix, chat_suffix)
        query_ids = _encode(tokenizer, query_text)
        target_doc_tokens = target_length - len(query_ids)

        doc_text, doc_ids, starts = _assemble_positioned_doc(
            tokenizer=tokenizer,
            split=split,
            target_doc_tokens=target_doc_tokens,
            inserts=inserts,
            rng=rng,
            prefix_text=chat_prefix,
        )
        full_ids = doc_ids + query_ids

        items.append(
            BenchmarkItem(
                item_id=f"vt_{split}_L{target_length}_{idx:02d}",
                task="vt",
                split=split,
                target_length=target_length,
                actual_length=len(full_ids),
                doc_text=doc_text,
                query_text=query_text,
                doc_ids=doc_ids,
                query_ids=query_ids,
                full_ids=full_ids,
                answer={
                    "target_var": final_var,
                    "value": target_val,
                    "chain": target_chain,
                    "distractor_values": distractor_vals,
                },
                metadata={
                    "n_hops": 4,
                    "n_distractor_chains": 2,
                    "first_hop_tok": starts[0],
                    "last_hop_tok": starts[-1],
                    "chat_template_applied": bool(chat_prefix or chat_suffix),
                },
                fingerprints=[f"vt:{final_var}:{target_val}"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# Task 5: tsu (Temporal State Updates / Chronological Overwrite Ledger)
# ---------------------------------------------------------------------------
def generate_tsu(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int = 8,
    use_chat_template: bool | str = "auto",
) -> list[BenchmarkItem]:
    rng = random.Random(_split_seed(split, 5, target_length))
    _, _, _, _, _, regs, words, _, _, _, _, _, (num_lo, num_hi) = _split_vocab(split)
    words = list(words)
    chat_prefix, chat_suffix = _resolve_chat_template_wrappers(tokenizer, use_chat_template)

    items: list[BenchmarkItem] = []
    for idx in range(n_items):
        history: dict[str, list[str]] = {r: [] for r in regs}
        inserts: list[tuple[float, str]] = []
        used_vals: set[str] = set()

        def next_val() -> str:
            while True:
                v = f"{rng.choice(words)}-{rng.randint(num_lo, num_hi):04d}"
                if v not in used_vals:
                    used_vals.add(v)
                    return v

        event_num = 0
        for r_i, reg in enumerate(regs):
            is_early_final = r_i < 2
            n_updates = 3 + ((idx + r_i) % 3)
            if is_early_final:
                depths = [0.06 + (0.20 * k / max(1, n_updates - 1)) for k in range(n_updates)]
            else:
                depths = [0.12 + (0.68 * k / max(1, n_updates - 1)) for k in range(n_updates)]

            prev_v: Optional[str] = None
            for k, d in enumerate(depths):
                event_num += 1
                new_v = next_val()
                history[reg].append(new_v)
                if prev_v is None:
                    line = f"STATE LEDGER #{event_num:02d} (SET): Initialize active {reg} = {new_v}.\n"
                else:
                    line = (
                        f"STATE LEDGER #{event_num:02d} (UPDATE): Revoke {prev_v}. "
                        f"Set active {reg} = {new_v}.\n"
                    )
                inserts.append((d + 0.002 * r_i, line))
                prev_v = new_v

        q_early = regs[idx % 2]
        q_late = regs[2 + (idx % 2)]
        queried = [q_early, q_late]

        raw_query = (
            f"\nQuestion: Based on the chronological STATE LEDGER, find the LAST (most recent, "
            f"non-revoked) active value of {q_early} and of {q_late}. "
            f"Reply in the exact format:\n{q_early}: <VALUE>\n{q_late}: <VALUE>\nAnswer:"
        )
        query_text = _format_query_with_chat(raw_query, chat_prefix, chat_suffix)
        query_ids = _encode(tokenizer, query_text)
        target_doc_tokens = target_length - len(query_ids)

        doc_text, doc_ids, starts = _assemble_positioned_doc(
            tokenizer=tokenizer,
            split=split,
            target_doc_tokens=target_doc_tokens,
            inserts=inserts,
            rng=rng,
            prefix_text=chat_prefix,
        )
        full_ids = doc_ids + query_ids

        active = {r: history[r][-1] for r in queried}
        revoked = {r: history[r][:-1] for r in queried}

        items.append(
            BenchmarkItem(
                item_id=f"tsu_{split}_L{target_length}_{idx:02d}",
                task="tsu",
                split=split,
                target_length=target_length,
                actual_length=len(full_ids),
                doc_text=doc_text,
                query_text=query_text,
                doc_ids=doc_ids,
                query_ids=query_ids,
                full_ids=full_ids,
                answer={"queried": queried, "active": active, "revoked": revoked, "all_registers": list(regs)},
                metadata={
                    "early_final_reg": q_early,
                    "late_overwrite_reg": q_late,
                    "n_transitions": {r: len(history[r]) for r in regs},
                    "chat_template_applied": bool(chat_prefix or chat_suffix),
                },
                fingerprints=[f"tsu:{r}:{active[r]}" for r in queried],
            )
        )
    return items


# ---------------------------------------------------------------------------
# Task 6: fwe_agg (Frequent-Words / Global Distribution Aggregation)
# ---------------------------------------------------------------------------
def generate_fwe_agg(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int = 8,
    use_chat_template: bool | str = "auto",
) -> list[BenchmarkItem]:
    rng = random.Random(_split_seed(split, 6, target_length))
    _, _, _, _, _, _, _, vocab, _, _, _, _, _ = _split_vocab(split)
    vocab = list(vocab)
    assert len(vocab) == 24
    chat_prefix, chat_suffix = _resolve_chat_template_wrappers(tokenizer, use_chat_template)

    scale = max(1, target_length // 8192)
    is_confirm = split == "confirm_v08"
    if is_confirm:
        if target_length == 4096:
            top3_counts = [32, 25, 19]
            mid_counts = [9, 8, 7, 6, 5]
            low_range = (2, 4)
        elif target_length == 8192:
            top3_counts = [56, 44, 34]
            mid_counts = [15, 13, 11, 9, 8]
            low_range = (3, 6)
        elif target_length == 16384:
            top3_counts = [96, 76, 58]
            mid_counts = [24, 20, 17, 14, 11]
            low_range = (4, 8)
        else:
            top3_counts = [128, 102, 78]
            mid_counts = [30, 25, 21, 17, 14]
            low_range = (5, 10)
        fwe_pool_override = _build_clean_fwe_filler_pool(tokenizer, split, vocab)
    else:
        if target_length == 4096:
            top3_counts = [28, 23, 19]
            mid_counts = [9, 8, 7, 6, 5]
            low_range = (2, 4)
        elif target_length == 8192:
            top3_counts = [48, 41, 35]
            mid_counts = [15, 13, 11, 10, 9]
            low_range = (3, 7)
        elif target_length == 16384:
            top3_counts = [62, 53, 45]
            mid_counts = [18, 16, 14, 12, 10]
            low_range = (4, 8)
        else:
            top3_counts = [78, 66, 56]
            mid_counts = [22, 19, 16, 14, 12]
            low_range = (5, 9)
        fwe_pool_override = None

    items: list[BenchmarkItem] = []
    for idx in range(n_items):
        perm = rng.sample(vocab, len(vocab))
        top3 = perm[:3]
        mid5 = perm[3:8]
        low16 = perm[8:]

        counts: dict[str, int] = {}
        for w, c in zip(top3, top3_counts):
            counts[w] = c
        for w, c in zip(mid5, mid_counts):
            counts[w] = c
        for w in low16:
            counts[w] = rng.randint(low_range[0], low_range[1])

        bag: list[str] = []
        for w, c in counts.items():
            bag.extend([w] * c)
        rng.shuffle(bag)

        group_size = 3
        inserts: list[tuple[float, str]] = []
        n_groups = (len(bag) + group_size - 1) // group_size
        for g in range(n_groups):
            chunk = bag[g * group_size : (g + 1) * group_size]
            line = f"TAG STREAM #{g + 1:03d}: " + " | ".join(chunk) + "\n"
            depth = 0.02 + 0.93 * (g / max(1, n_groups - 1))
            inserts.append((depth, line))

        raw_query = (
            "\nQuestion: Across all TAG STREAM entries in the entire document, what are the "
            "Top-3 most frequent codewords in descending order of frequency? "
            "Reply with only the 3 codewords separated by commas.\nAnswer:"
        )
        query_text = _format_query_with_chat(raw_query, chat_prefix, chat_suffix)
        query_ids = _encode(tokenizer, query_text)
        target_doc_tokens = target_length - len(query_ids)

        doc_text, doc_ids, starts = _assemble_positioned_doc(
            tokenizer=tokenizer,
            split=split,
            target_doc_tokens=target_doc_tokens,
            inserts=inserts,
            rng=rng,
            prefix_text=chat_prefix,
            pool_override=fwe_pool_override,
            lowercase_pad=is_confirm,
        )
        if is_confirm:
            # Verify exact tokenized counts & zero filler/ALL-CAPS collision on decoded doc_ids!
            decoded_doc = _strip_chat_system_header(tokenizer.decode(doc_ids, skip_special_tokens=False))
            obs_vocab_counts = {
                w: len(re.findall(rf"\b{re.escape(w)}\b", decoded_doc, flags=re.IGNORECASE)) for w in vocab
            }
            if obs_vocab_counts != counts:
                raise RuntimeError(
                    f"confirm_v08 fwe_agg tokenized count mismatch on idx={idx} L={target_length}: "
                    f"{[(w, counts[w], obs_vocab_counts[w]) for w in vocab if obs_vocab_counts[w] != counts[w]]}"
                )
            caps_counts = Counter(re.findall(r"\b[A-Z]{3,}\b", decoded_doc))
            non_vocab_caps = {
                w: c for w, c in caps_counts.items() if w not in counts and w not in ("TAG", "STREAM") and c >= top3_counts[2]
            }
            if non_vocab_caps:
                raise RuntimeError(
                    f"confirm_v08 fwe_agg filler ALL-CAPS collision on idx={idx} L={target_length}: {non_vocab_caps}"
                )
            ordered_obs = [w for w, _ in sorted(obs_vocab_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
            if ordered_obs != top3:
                raise RuntimeError(
                    f"confirm_v08 fwe_agg top3 ordering mismatch: expected={top3}, observed={ordered_obs}"
                )
        full_ids = doc_ids + query_ids

        items.append(
            BenchmarkItem(
                item_id=f"fwe_agg_{split}_L{target_length}_{idx:02d}",
                task="fwe_agg",
                split=split,
                target_length=target_length,
                actual_length=len(full_ids),
                doc_text=doc_text,
                query_text=query_text,
                doc_ids=doc_ids,
                query_ids=query_ids,
                full_ids=full_ids,
                answer={"top3": top3, "top1": top3[0], "counts": counts},
                metadata={
                    "vocab_size": len(vocab),
                    "total_tag_occurrences": len(bag),
                    "n_stream_lines": n_groups,
                    "top3_counts": [counts[w] for w in top3],
                    "rank4_count": counts[mid5[0]],
                    "scale": scale,
                    "chat_template_applied": bool(chat_prefix or chat_suffix),
                },
                fingerprints=[f"fwe:{split}:L{target_length}:{idx}:{','.join(top3)}"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# Task 7: long_qa (Natural-Language Multi-Document Reading Comprehension)
# ---------------------------------------------------------------------------
def _extract_verbatim_passage(path: str, substring: str, window_chars: int = 1400) -> str:
    txt = _read_file_cached(path)
    pos = txt.find(substring)
    if pos < 0:
        norm_txt = re.sub(r"\s+", " ", txt)
        norm_sub = re.sub(r"\s+", " ", substring)
        npos = norm_txt.find(norm_sub)
        if npos < 0:
            raise ValueError(f"Verified QA evidence substring not found in {path}: {substring!r}")
        s = max(0, npos - 220)
        e = min(len(norm_txt), npos + len(norm_sub) + window_chars)
        return norm_txt[s:e].strip()
    s = max(0, pos - 220)
    e = min(len(txt), pos + len(substring) + window_chars)
    return re.sub(r"\s+", " ", txt[s:e]).strip()


_CONFIRM_V08_DATA_DIR = Path(__file__).resolve().parent / "data" / "confirm_v08"
_CONFIRM_V08_REGISTRY_CACHE: Optional[dict[str, Any]] = None
_CONFIRM_V08_LONG_QA_CACHE: Optional[tuple[tuple[dict[str, Any], ...], tuple[dict[str, str], ...]]] = None
_CONFIRM_V08_LONG_QA_DIST_TOKS: dict[str, list[tuple[str, str, int]]] = {}
_CONFIRM_V08_LONG_PPL_CACHE: Optional[tuple[dict[str, Any], ...]] = None
_CONFIRM_V08_HAYSTACK_CACHE: Optional[dict[str, tuple[str, ...]]] = None


def _load_confirm_v08_haystack() -> dict[str, tuple[str, ...]]:
    global _CONFIRM_V08_HAYSTACK_CACHE
    if _CONFIRM_V08_HAYSTACK_CACHE is not None:
        return _CONFIRM_V08_HAYSTACK_CACHE
    payload = json.loads(_read_verified_confirm_v08_gz("haystack").decode("utf-8"))
    _CONFIRM_V08_HAYSTACK_CACHE = {
        "haystack_paragraphs": tuple(str(x) for x in payload["haystack_paragraphs"]),
        "gsm8k_stories": tuple(str(x) for x in payload["gsm8k_stories"]),
    }
    return _CONFIRM_V08_HAYSTACK_CACHE


def _load_confirm_v08_registry() -> dict[str, Any]:
    global _CONFIRM_V08_REGISTRY_CACHE
    if _CONFIRM_V08_REGISTRY_CACHE is not None:
        return _CONFIRM_V08_REGISTRY_CACHE
    reg_path = _CONFIRM_V08_DATA_DIR / "source_registry.json"
    if not reg_path.exists():
        raise FileNotFoundError(f"Missing confirm_v08 source_registry.json at {reg_path}")
    _CONFIRM_V08_REGISTRY_CACHE = json.loads(reg_path.read_text(encoding="utf-8"))
    return _CONFIRM_V08_REGISTRY_CACHE


def _read_verified_confirm_v08_gz(dataset_key: str) -> bytes:
    reg = _load_confirm_v08_registry()
    meta = reg["datasets"][dataset_key]
    gz_path = Path(__file__).resolve().parents[1] / meta["path"]
    if not gz_path.exists():
        raise FileNotFoundError(f"Missing confirm_v08 dataset {dataset_key} at {gz_path}")
    gz_bytes = gz_path.read_bytes()
    gz_sha = hashlib.sha256(gz_bytes).hexdigest()
    if gz_sha != meta["gz_sha256"]:
        raise ValueError(f"confirm_v08 {dataset_key} gz SHA-256 mismatch: {gz_sha} != {meta['gz_sha256']}")
    raw_bytes = gzip.decompress(gz_bytes)
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    if raw_sha != meta["raw_sha256"]:
        raise ValueError(f"confirm_v08 {dataset_key} raw SHA-256 mismatch: {raw_sha} != {meta['raw_sha256']}")
    return raw_bytes


def _load_confirm_v08_long_qa() -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, str], ...]]:
    global _CONFIRM_V08_LONG_QA_CACHE
    if _CONFIRM_V08_LONG_QA_CACHE is not None:
        return _CONFIRM_V08_LONG_QA_CACHE
    payload = json.loads(_read_verified_confirm_v08_gz("long_qa").decode("utf-8"))
    _CONFIRM_V08_LONG_QA_CACHE = (tuple(payload["items"]), tuple(payload["distractors"]))
    return _CONFIRM_V08_LONG_QA_CACHE


def _load_confirm_v08_long_ppl() -> tuple[dict[str, Any], ...]:
    global _CONFIRM_V08_LONG_PPL_CACHE
    if _CONFIRM_V08_LONG_PPL_CACHE is not None:
        return _CONFIRM_V08_LONG_PPL_CACHE
    raw = _read_verified_confirm_v08_gz("long_ppl").decode("utf-8")
    docs = tuple(json.loads(line) for line in raw.splitlines() if line.strip())
    _CONFIRM_V08_LONG_PPL_CACHE = docs
    return _CONFIRM_V08_LONG_PPL_CACHE


def _qa_bank_for_split(split: str) -> tuple[dict[str, Any], ...]:
    if split == "val":
        return VAL_QA_BANK
    if split == "test":
        return TEST_QA_BANK
    if split == "blind_test":
        return BLIND_QA_BANK
    if split == "confirm_v08":
        return _load_confirm_v08_long_qa()[0]
    raise ValueError(f"Unknown split {split!r}")


def generate_long_qa(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int = 8,
    use_chat_template: bool | str = "auto",
) -> list[BenchmarkItem]:
    rng = random.Random(_split_seed(split, 7, target_length))
    depths = [0.12, 0.22, 0.35, 0.48, 0.60, 0.70, 0.78, 0.28]
    chat_prefix, chat_suffix = _resolve_chat_template_wrappers(tokenizer, use_chat_template)
    prefix_tok_len = len(_encode(tokenizer, chat_prefix)) if chat_prefix else 0

    if split == "confirm_v08":
        qa_bank, dist_pool = _load_confirm_v08_long_qa()
        if n_items > len(qa_bank):
            raise ValueError(
                f"confirm_v08 long_qa requested n_items={n_items} > available distinct-article items={len(qa_bank)} "
                "(silent truncation forbidden on confirm_v08)"
            )
        tok_key = str(getattr(tokenizer, "name_or_path", id(tokenizer)))
        if tok_key not in _CONFIRM_V08_LONG_QA_DIST_TOKS:
            cached_dist: list[tuple[str, str, int]] = []
            for d in dist_pool:
                art = str(d["article_title"])
                block = f"\n[DOCUMENT: {art}]\n{d['passage']}\n"
                cached_dist.append((art, block, len(_encode(tokenizer, block))))
            _CONFIRM_V08_LONG_QA_DIST_TOKS[tok_key] = cached_dist
        all_dist = _CONFIRM_V08_LONG_QA_DIST_TOKS[tok_key]

        items: list[BenchmarkItem] = []
        for idx in range(n_items):
            spec = qa_bank[idx]
            doc_title = str(spec["article_title"])
            target_passage = str(spec["passage"])
            # IDENTICAL morphology for target and distractors (zero `DOCUMENT EXCERPT` shortcut!)
            target_segment = f"\n[DOCUMENT: {doc_title}]\n{target_passage}\n"
            raw_query = (
                f"\nQuestion: Based only on the documents above, {spec['question']} "
                f"Give a concise, factual answer.\nAnswer:"
            )
            query_text = _format_query_with_chat(raw_query, chat_prefix, chat_suffix)
            query_ids = _encode(tokenizer, query_text)
            target_doc_tokens = target_length - len(query_ids)
            body_target_tokens = max(128, target_doc_tokens - prefix_tok_len)
            depth = depths[idx % len(depths)]

            # Deterministic per-item distractor shuffle excluding target article
            item_rng = random.Random(_split_seed(split, 7, target_length) + idx * 1009 + 37)
            dist_paragraphs: list[tuple[str, int]] = [
                (blk, tlen) for (art, blk, tlen) in all_dist if art != doc_title
            ]
            item_rng.shuffle(dist_paragraphs)

            seg_toks = len(_encode(tokenizer, target_segment))
            before_target = max(64, min(int(depth * body_target_tokens), body_target_tokens - seg_toks - 128))
            after_target = max(64, body_target_tokens - before_target - seg_toks)

            before_txt, cur = _make_filler_block(dist_paragraphs, item_rng, before_target, tokenizer, 0, split=split)
            after_txt, cur = _make_filler_block(dist_paragraphs, item_rng, after_target, tokenizer, cur, split=split)
            doc_text = (chat_prefix + before_txt + target_segment + after_txt).rstrip("\n") + "\n"
            doc_ids = _encode(tokenizer, doc_text)
            target_pos = len(_encode(tokenizer, chat_prefix + before_txt))

            if len(doc_ids) > target_doc_tokens + 16 and target_doc_tokens > target_pos + seg_toks + 32:
                doc_ids = doc_ids[:target_doc_tokens]
                doc_text = tokenizer.decode(doc_ids, skip_special_tokens=False).rstrip("\n") + "\n"
                doc_ids = _encode(tokenizer, doc_text)
            elif len(doc_ids) < target_doc_tokens - 16:
                extra_txt, _ = _make_filler_block(
                    dist_paragraphs, item_rng, target_doc_tokens - len(doc_ids), tokenizer, cur + 17, split=split
                )
                doc_text = (doc_text + extra_txt).rstrip("\n") + "\n"
                doc_ids = _encode(tokenizer, doc_text)
                if len(doc_ids) > target_doc_tokens + 16 and target_doc_tokens > target_pos + seg_toks + 32:
                    doc_ids = doc_ids[:target_doc_tokens]
                    doc_text = tokenizer.decode(doc_ids, skip_special_tokens=False).rstrip("\n") + "\n"
                    doc_ids = _encode(tokenizer, doc_text)

            if str(spec["answer"]).lower() not in doc_text.lower():
                raise ValueError(
                    f"confirm_v08 long_qa answer {spec['answer']!r} lost after tokenization on {spec['qa_id']}"
                )

            full_ids = doc_ids + query_ids
            items.append(
                BenchmarkItem(
                    item_id=f"long_qa_{split}_L{target_length}_{spec['qa_id']}",
                    task="long_qa",
                    split=split,
                    target_length=target_length,
                    actual_length=len(full_ids),
                    doc_text=doc_text,
                    query_text=query_text,
                    doc_ids=doc_ids,
                    query_ids=query_ids,
                    full_ids=full_ids,
                    answer={
                        "text": spec["answer"],
                        "required_terms": list(spec["required_terms"]),
                    },
                    metadata={
                        "qa_id": spec["qa_id"],
                        "source_doc": doc_title,
                        "target_depth": depth,
                        "passage_start_tok": target_pos,
                        "passage_tok_len": seg_toks,
                        "chat_template_applied": bool(chat_prefix or chat_suffix),
                        "identical_excerpt_format": True,
                    },
                    fingerprints=[
                        f"qa_id:{spec['qa_id']}",
                        f"qa_q:{spec['question'].lower().strip()}",
                        f"qa_article:{doc_title}",
                    ],
                )
            )
        return items

    qa_bank = _qa_bank_for_split(split)
    corpus_files = list(_corpus_files_for_split(split))

    items = []
    for idx in range(min(n_items, len(qa_bank))):
        spec = qa_bank[idx]
        src_path = spec["source_file"]
        target_passage = _extract_verbatim_passage(src_path, spec["evidence_substring"])
        doc_title = Path(src_path).name
        target_segment = f"\n=== DOCUMENT EXCERPT ({doc_title}) ===\n{target_passage}\n=== END EXCERPT ===\n"

        other_files = [f for f in corpus_files if f != src_path and Path(f).exists()]
        rng.shuffle(other_files)
        raw_query = (
            f"\nQuestion: Based only on the documents above, {spec['question']} "
            f"Give a concise, factual answer.\nAnswer:"
        )
        query_text = _format_query_with_chat(raw_query, chat_prefix, chat_suffix)
        query_ids = _encode(tokenizer, query_text)
        target_doc_tokens = target_length - len(query_ids)
        body_target_tokens = max(128, target_doc_tokens - prefix_tok_len)
        depth = depths[idx % len(depths)]

        dist_paragraphs: list[tuple[str, int]] = []
        for fpath in other_files:
            raw = re.sub(r"\s+", " ", _read_file_cached(fpath)).strip()
            step = 1100
            for start_c in range(0, min(len(raw), 18000), step):
                chunk = raw[start_c : start_c + 950].strip()
                if len(chunk) >= 240:
                    block = f"\n[DOCUMENT: {Path(fpath).name}]\n{chunk}\n"
                    dist_paragraphs.append((block, len(_encode(tokenizer, block))))
            if len(dist_paragraphs) >= 120:
                break

        for st in _load_gsm8k_stories(split)[:80]:
            dist_paragraphs.append((st, len(_encode(tokenizer, st))))

        rng.shuffle(dist_paragraphs)
        seg_toks = len(_encode(tokenizer, target_segment))
        before_target = max(64, min(int(depth * body_target_tokens), body_target_tokens - seg_toks - 600))
        after_target = max(64, body_target_tokens - before_target - seg_toks)

        before_txt, cur = _make_filler_block(dist_paragraphs, rng, before_target, tokenizer, 0, split=split)
        after_txt, _ = _make_filler_block(dist_paragraphs, rng, after_target, tokenizer, cur, split=split)
        doc_text = (chat_prefix + before_txt + target_segment + after_txt).rstrip("\n") + "\n"
        doc_ids = _encode(tokenizer, doc_text)
        target_pos = len(_encode(tokenizer, chat_prefix + before_txt))

        if len(doc_ids) > target_doc_tokens + 16 and target_doc_tokens > target_pos + seg_toks + 32:
            doc_ids = doc_ids[:target_doc_tokens]
            doc_text = tokenizer.decode(doc_ids, skip_special_tokens=False).rstrip("\n") + "\n"
            doc_ids = _encode(tokenizer, doc_text)
        elif len(doc_ids) < target_doc_tokens - 16:
            extra_txt, _ = _make_filler_block(
                dist_paragraphs, rng, target_doc_tokens - len(doc_ids), tokenizer, cur + 17, split=split
            )
            doc_text = (doc_text + extra_txt).rstrip("\n") + "\n"
            doc_ids = _encode(tokenizer, doc_text)
            if len(doc_ids) > target_doc_tokens + 16:
                doc_ids = doc_ids[:target_doc_tokens]
                doc_text = tokenizer.decode(doc_ids, skip_special_tokens=False).rstrip("\n") + "\n"
                doc_ids = _encode(tokenizer, doc_text)

        full_ids = doc_ids + query_ids
        items.append(
            BenchmarkItem(
                item_id=f"long_qa_{split}_L{target_length}_{spec['qa_id']}",
                task="long_qa",
                split=split,
                target_length=target_length,
                actual_length=len(full_ids),
                doc_text=doc_text,
                query_text=query_text,
                doc_ids=doc_ids,
                query_ids=query_ids,
                full_ids=full_ids,
                answer={
                    "text": spec["answer"],
                    "required_terms": list(spec["required_terms"]),
                },
                metadata={
                    "qa_id": spec["qa_id"],
                    "source_doc": doc_title,
                    "target_depth": depth,
                    "passage_start_tok": target_pos,
                    "passage_tok_len": seg_toks,
                    "chat_template_applied": bool(chat_prefix or chat_suffix),
                },
                fingerprints=[f"qa_q:{spec['question'].lower().strip()}", f"qa_doc:{doc_title}"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# Task 8: long_ppl (Tail Language Modeling Perplexity on Unseen Post-Cutoff Prose)
# ---------------------------------------------------------------------------
def _build_ppl_token_stream(split: str, tokenizer) -> list[tuple[str, list[int]]]:
    """Load strictly split-disjoint unseen papers & technical docs in priority order."""
    files = _corpus_files_for_split(split)
    docs: list[tuple[str, list[int]]] = []
    for fpath in files:
        p = Path(fpath)
        if not p.exists():
            continue
        txt = _read_file_cached(fpath)
        cleaned = re.sub(r"[ \t]+", " ", txt)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        ids = _encode(tokenizer, cleaned)
        if len(ids) >= 512:
            docs.append((p.name, ids))
    return docs


def generate_long_ppl(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int = 8,
    eval_tail_tokens: int = PPL_EVAL_TAIL_TOKENS,
) -> list[BenchmarkItem]:
    """Assemble non-overlapping real natural-language long documents for tail PPL."""
    if split == "confirm_v08":
        ppl_docs = _load_confirm_v08_long_ppl()
        if n_items > len(ppl_docs):
            raise ValueError(
                f"confirm_v08 long_ppl requested n_items={n_items} > available independent docs={len(ppl_docs)} "
                "(silent truncation forbidden on confirm_v08)"
            )
        items: list[BenchmarkItem] = []
        for idx in range(n_items):
            doc_rec = ppl_docs[idx]
            ids = _encode(tokenizer, str(doc_rec["text"]))
            if len(ids) < target_length:
                raise ValueError(
                    f"confirm_v08 long_ppl doc {doc_rec['doc_id']} has only {len(ids)} tokens < target_length={target_length}"
                )
            seg_ids = ids[:target_length]
            seg_text = tokenizer.decode(seg_ids, skip_special_tokens=False)
            eval_start = target_length - eval_tail_tokens
            shingles = [
                "ppl_shingle:" + hashlib.sha256(
                    " ".join(str(t) for t in seg_ids[k : k + 128]).encode("ascii")
                ).hexdigest()[:16]
                for k in range(0, len(seg_ids) - 127, 512)
            ]
            items.append(
                BenchmarkItem(
                    item_id=f"long_ppl_{split}_L{target_length}_{idx:03d}",
                    task="long_ppl",
                    split=split,
                    target_length=target_length,
                    actual_length=len(seg_ids),
                    doc_text=seg_text,
                    query_text="",
                    doc_ids=seg_ids,
                    query_ids=[],
                    full_ids=seg_ids,
                    answer={"eval_start": eval_start, "eval_tail_tokens": eval_tail_tokens},
                    metadata={
                        "eval_start": eval_start,
                        "eval_tail_tokens": eval_tail_tokens,
                        "doc_id": doc_rec["doc_id"],
                        "source_files": list(doc_rec["article_titles"]),
                    },
                    fingerprints=[f"ppl_doc:{doc_rec['doc_id']}"] + shingles,
                )
            )
        return items

    docs = _build_ppl_token_stream(split, tokenizer)
    stream_ids: list[int] = []
    stream_sources: list[tuple[int, int, str]] = []
    sep_ids = _encode(tokenizer, "\n\n---\n\n")
    for name, ids in docs:
        start = len(stream_ids)
        stream_ids.extend(ids)
        stream_sources.append((start, len(stream_ids), name))
        stream_ids.extend(sep_ids)

    max_non_overlapping = len(stream_ids) // target_length
    count = min(n_items, max_non_overlapping)
    items: list[BenchmarkItem] = []

    for idx in range(count):
        s = idx * target_length
        e = s + target_length
        seg_ids = stream_ids[s:e]
        seg_text = tokenizer.decode(seg_ids, skip_special_tokens=False)
        contributing = [
            name for (ds, de, name) in stream_sources if not (de <= s or ds >= e)
        ]
        eval_start = target_length - eval_tail_tokens
        shingles = [
            "ppl_shingle:" + hashlib.sha256(
                " ".join(str(t) for t in seg_ids[k : k + 128]).encode("ascii")
            ).hexdigest()[:16]
            for k in range(0, len(seg_ids) - 127, 512)
        ]

        items.append(
            BenchmarkItem(
                item_id=f"long_ppl_{split}_L{target_length}_{idx:02d}",
                task="long_ppl",
                split=split,
                target_length=target_length,
                actual_length=len(seg_ids),
                doc_text=seg_text,
                query_text="",
                doc_ids=seg_ids,
                query_ids=[],
                full_ids=seg_ids,
                answer={"eval_start": eval_start, "eval_tail_tokens": eval_tail_tokens},
                metadata={
                    "eval_start": eval_start,
                    "eval_tail_tokens": eval_tail_tokens,
                    "source_docs": contributing,
                    "stream_offset": s,
                },
                fingerprints=shingles,
            )
        )
    return items


# ---------------------------------------------------------------------------
# Dispatcher, Split Digest, Disjointness Verifier (incl. 24-word Shingles!), and Scorers
# ---------------------------------------------------------------------------
TASK_GENERATORS = {
    "s_niah": generate_s_niah,
    "mk_niah_dense": generate_mk_niah_dense,
    "mk_niah_overflow": generate_mk_niah_overflow,
    "vt": generate_vt,
    "tsu": generate_tsu,
    "fwe_agg": generate_fwe_agg,
    "long_qa": generate_long_qa,
    "long_ppl": generate_long_ppl,
}

DEFAULT_ITEMS_PER_TASK = {
    "s_niah": 10,
    "mk_niah_dense": 8,
    "mk_niah_overflow": 8,
    "vt": 8,
    "tsu": 8,
    "fwe_agg": 8,
    "long_qa": 8,
    "long_ppl": 8,
}


def generate_task_items(
    task: str,
    split: str,
    target_length: int,
    tokenizer,
    n_items: Optional[int] = None,
    use_chat_template: bool | str = "auto",
) -> list[BenchmarkItem]:
    """Generate benchmark items for a single `(task, split, target_length)`."""
    from benchmarks.ruler import RULER_TASKS, generate_ruler_items

    if split not in VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}. Expected one of {VALID_SPLITS}")
    if task in RULER_TASKS:
        items = generate_ruler_items(
            task=task,
            split=split,
            target_length=int(target_length),
            tokenizer=tokenizer,
            n_items=n_items,
            use_chat_template=use_chat_template,
        )
    elif task in TASK_GENERATORS:
        k = DEFAULT_ITEMS_PER_TASK[task] if n_items is None else int(n_items)
        if task == "long_ppl":
            items = TASK_GENERATORS[task](split=split, target_length=int(target_length), tokenizer=tokenizer, n_items=k)
        else:
            items = TASK_GENERATORS[task](
                split=split,
                target_length=int(target_length),
                tokenizer=tokenizer,
                n_items=k,
                use_chat_template=use_chat_template,
            )
    else:
        raise ValueError(f"Unknown task {task!r}. Expected one of {ALL_TASKS + RULER_TASKS}")
    for it in items:
        if abs(it.actual_length - target_length) > LENGTH_TOLERANCE_TOKENS:
            raise RuntimeError(
                f"Item {it.item_id} length {it.actual_length} outside ±{LENGTH_TOLERANCE_TOKENS} "
                f"of target {target_length}"
            )
        if it.doc_ids + it.query_ids != it.full_ids:
            raise RuntimeError(f"Item {it.item_id} violated doc_ids + query_ids == full_ids invariant")
    return items


def compute_split_digest(items: Sequence[BenchmarkItem]) -> str:
    """Compute a deterministic SHA-256 digest over split item IDs, token IDs, and ground truths."""
    h = hashlib.sha256()
    for it in sorted(items, key=lambda x: x.item_id):
        payload = {
            "item_id": it.item_id,
            "task": it.task,
            "split": it.split,
            "target_length": it.target_length,
            "actual_length": it.actual_length,
            "doc_len": len(it.doc_ids),
            "query_len": len(it.query_ids),
            "full_ids_sha": hashlib.sha256(
                ",".join(str(t) for t in it.full_ids).encode("ascii")
            ).hexdigest(),
            "answer": it.answer,
        }
        h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _strip_chat_system_header(doc_text: str) -> str:
    """Strip the shared `<|im_start|>system...<|im_start|>user\n` wrapper before shingling document body."""
    marker = "<|im_start|>user\n"
    idx = doc_text.find(marker)
    return doc_text[idx + len(marker) :] if idx >= 0 else doc_text


def verify_split_disjointness(
    split_a_items: Sequence[BenchmarkItem],
    split_b_items: Sequence[BenchmarkItem],
    raise_on_overlap: bool = True,
    check_24word_shingles: bool = True,
) -> dict[str, Any]:
    """Verify ZERO overlap across fingerprints, full documents, AND 24-word contiguous shingles."""
    a_fps: set[str] = set()
    b_fps: set[str] = set()
    a_doc_hashes: set[str] = set()
    b_doc_hashes: set[str] = set()
    a_shingles: set[str] = set()
    b_shingles: set[str] = set()

    for it in split_a_items:
        a_fps.update(it.fingerprints)
        body = _strip_chat_system_header(it.doc_text)
        a_doc_hashes.add(hashlib.sha256(body.encode("utf-8")).hexdigest())
        if check_24word_shingles:
            a_shingles.update(_extract_24word_shingle_hashes(body))
            if it.task == "long_qa" and it.query_text:
                a_shingles.update(_extract_24word_shingle_hashes(it.query_text))

    for it in split_b_items:
        b_fps.update(it.fingerprints)
        body = _strip_chat_system_header(it.doc_text)
        b_doc_hashes.add(hashlib.sha256(body.encode("utf-8")).hexdigest())
        if check_24word_shingles:
            b_shingles.update(_extract_24word_shingle_hashes(body))
            if it.task == "long_qa" and it.query_text:
                b_shingles.update(_extract_24word_shingle_hashes(it.query_text))

    fp_overlap = sorted(a_fps & b_fps)
    doc_overlap = sorted(a_doc_hashes & b_doc_hashes)
    shingle_overlap = sorted(a_shingles & b_shingles) if check_24word_shingles else []
    is_disjoint = (len(fp_overlap) == 0) and (len(doc_overlap) == 0) and (len(shingle_overlap) == 0)

    report = {
        "is_disjoint": is_disjoint,
        "val_items": len(split_a_items),
        "test_items": len(split_b_items),
        "val_fingerprints": len(a_fps),
        "test_fingerprints": len(b_fps),
        "a_shingles_24w": len(a_shingles),
        "b_shingles_24w": len(b_shingles),
        "fingerprint_overlaps": fp_overlap,
        "doc_overlaps": doc_overlap,
        "shingle_overlap_count": len(shingle_overlap),
        "shingle_overlaps_sample": shingle_overlap[:5],
        "val_digest": compute_split_digest(split_a_items),
        "test_digest": compute_split_digest(split_b_items),
    }
    if raise_on_overlap and not is_disjoint:
        raise ValueError(
            f"Split leakage detected! fingerprint_overlaps={fp_overlap[:5]} (total {len(fp_overlap)}), "
            f"doc_overlaps={len(doc_overlap)}, shingle_24w_overlaps={len(shingle_overlap)}"
        )
    return report


# ---------------------------------------------------------------------------
# Strict Schema-Aware Anti-Gaming Task Scorers
# ---------------------------------------------------------------------------
_PASSKEY_RE = re.compile(r"\b[A-Z]{4,14}-\d{3}-\d{4}\b")
_CAL_TAG_RE = re.compile(r"\bCAL-\d{4}\b")
_FIVE_DIGIT_RE = re.compile(r"(?<!\d)\d{5}(?!\d)")
_STATE_VAL_RE = re.compile(r"\b[A-Z]{4,14}-\d{4}\b")


def _normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\-\.%\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _token_f1(pred: str, gold: str) -> float:
    p_toks = _normalize_text(pred).split()
    g_toks = _normalize_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def _strip_markdown_wrappers(s: str) -> str:
    """Strip Markdown bold/backtick/bullet decoration without disturbing underscores in identifiers."""
    s = s.replace("**", "").replace("`", "")
    s = re.sub(r"(?m)^\s*[-*•]\s+", "", s)
    return s


def _extract_key_bound_spans(text_upper: str, keys_upper: Sequence[str]) -> dict[str, list[str]]:
    """Map each key in `keys_upper` to its bound text spans (from key occurrence to next key occurrence)."""
    if not keys_upper:
        return {}
    # Longest keys first so prefix collisions cannot happen
    sorted_keys = sorted(set(keys_upper), key=len, reverse=True)
    pat = re.compile("|".join(rf"(?<![A-Z0-9_]){re.escape(k)}(?![A-Z0-9_])" for k in sorted_keys))
    matches = list(pat.finditer(text_upper))
    bound: dict[str, list[str]] = {k: [] for k in keys_upper}
    for i, m in enumerate(matches):
        k = m.group(0)
        start = m.end()
        end = matches[i + 1].start() if (i + 1 < len(matches)) else len(text_upper)
        bound.setdefault(k, []).append(text_upper[start:end])
    return bound


def score_prediction(item: BenchmarkItem, output_text: str) -> dict[str, Any]:
    """Score a model's generated `output_text` against `item.answer` with anti-gaming enforcement."""
    from benchmarks.ruler import RULER_TASKS, score_ruler_prediction

    task = item.task
    if task in RULER_TASKS:
        return score_ruler_prediction(item, output_text)
    clean_out = _strip_markdown_wrappers(output_text)
    out_upper = clean_out.upper()
    out_norm = _normalize_text(clean_out)

    if task == "s_niah":
        passkey = item.answer["passkey"].upper()
        prefix = item.answer["prefix"].upper()
        codeword = item.answer["codeword"].upper()
        cands = set(_PASSKEY_RE.findall(out_upper))
        # Exact match requires unique presence of passkey with ZERO conflicting compound passkeys
        exact = 1.0 if (cands == {passkey}) else 0.0
        prefix_only = 1.0 if (exact == 0.0 and (prefix in out_upper or codeword in out_upper)) else 0.0
        return {
            "score": exact,
            "exact_match": exact,
            "prefix_only_hallucination": prefix_only,
            "n_passkey_candidates": len(cands),
        }

    if task == "mk_niah_dense":
        mapping: dict[str, str] = item.answer["mapping"]
        facs_upper = [f.upper() for f in mapping.keys()]
        bound = _extract_key_bound_spans(out_upper, facs_upper)

        hits = 0
        prefix_only_cnt = 0
        for fac, code in mapping.items():
            fu = fac.upper()
            cu = code.upper()
            spans = bound.get(fu, [])
            if not spans:
                continue
            # Use the final bound span for this facility (or union across mentions); must uniquely match cu!
            span_codes: set[str] = set()
            for sp in spans:
                span_codes.update(_PASSKEY_RE.findall(sp))
            if span_codes == {cu}:
                hits += 1
            else:
                pref = "-".join(cu.split("-")[:2])
                if any(pref in sp for sp in spans):
                    prefix_only_cnt += 1

        recall = hits / max(1, len(mapping))
        exact_all = 1.0 if hits == len(mapping) else 0.0
        return {
            "score": recall,
            "needle_recall": recall,
            "exact_all": exact_all,
            "prefix_only_count": prefix_only_cnt,
        }

    if task == "mk_niah_overflow":
        expected = str(item.answer["expected"]).upper()
        submode = item.answer["submode"]
        if submode == "categorical_majority":
            all_cats = [str(c).upper() for c in item.answer["counts"].keys()]
            present = {
                c for c in all_cats if re.search(rf"(?<![A-Z0-9_]){re.escape(c)}(?![A-Z0-9_])", out_upper)
            }
            exact = 1.0 if (present == {expected}) else 0.0
        else:
            tags = set(_CAL_TAG_RE.findall(out_upper))
            exact = 1.0 if (tags == {expected}) else 0.0
        return {
            "score": exact,
            "exact_match": exact,
            "submode": submode,
        }

    if task == "vt":
        val = str(item.answer["value"])
        dist_set = set(str(dv) for dv in item.answer["distractor_values"])
        chain_vars = [str(v).upper() for v in item.answer.get("chain", [])]

        # Extract final conclusion segment (after explicit Answer/Final/Therefore marker, else last non-empty line)
        marker_match = None
        for m in re.finditer(r"(?:FINAL(?:\s+VALUE|\s+ANSWER)?|ANSWER|THEREFORE|THUS)\s*[:\-]?", out_upper):
            marker_match = m
        if marker_match is not None:
            final_seg = clean_out[marker_match.end() :]
        else:
            non_empty_lines = [ln.strip() for ln in clean_out.splitlines() if ln.strip()]
            final_seg = non_empty_lines[-1] if non_empty_lines else clean_out

        final_nums = set(_FIVE_DIGIT_RE.findall(final_seg))
        all_nums = set(_FIVE_DIGIT_RE.findall(clean_out))
        has_chain_trace = any(v in out_upper for v in chain_vars)

        # Reject multi-value guessing:
        # 1) Final conclusion must specify exactly ONE unique 5-digit number.
        # 2) If there are multiple distinct 5-digit numbers across lines with NO chain-variable trace, reject!
        if len(final_nums) != 1:
            exact = 0.0
        elif len(all_nums) > 1 and not has_chain_trace:
            exact = 0.0
        else:
            pred_num = next(iter(final_nums))
            exact = 1.0 if pred_num == val else 0.0

        dist_hit = (exact == 0.0) and bool(all_nums & dist_set)
        return {
            "score": exact,
            "exact_match": exact,
            "distractor_confusion": 1.0 if dist_hit else 0.0,
        }

    if task == "tsu":
        queried = list(item.answer["queried"])
        active = item.answer["active"]
        revoked = item.answer["revoked"]
        all_regs = [r.upper() for r in item.answer.get("all_registers", queried)]
        for r in queried:
            if r.upper() not in all_regs:
                all_regs.append(r.upper())

        bound = _extract_key_bound_spans(out_upper, all_regs)
        n_ok = 0
        n_stale = 0
        for reg in queried:
            ru = reg.upper()
            act_val = active[reg].upper()
            rev_vals = {rv.upper() for rv in revoked[reg]}
            spans = bound.get(ru, [])
            if not spans:
                continue
            # Restrict each span to its own line if no other register appeared before newline
            span_vals: set[str] = set()
            for sp in spans:
                first_line = sp.splitlines()[0] if sp.splitlines() else sp
                span_vals.update(_STATE_VAL_RE.findall(first_line))
            if span_vals == {act_val}:
                n_ok += 1
            elif span_vals & rev_vals:
                n_stale += 1

        reg_acc = n_ok / max(1, len(queried))
        stale_rate = n_stale / max(1, len(queried))
        exact = 1.0 if n_ok == len(queried) else 0.0
        return {
            "score": reg_acc,
            "exact_match": exact,
            "register_acc": reg_acc,
            "stale_error_rate": stale_rate,
        }

    if task == "fwe_agg":
        gold_top3 = [w.upper() for w in item.answer["top3"]]
        vocab_upper = set(w.upper() for w in item.answer["counts"].keys())
        found: list[str] = []
        for tok in re.findall(r"[A-Z]+", out_upper):
            if tok in vocab_upper and tok not in found:
                found.append(tok)
                if len(found) == 3:
                    break
        top1_exact = 1.0 if (len(found) >= 1 and found[0] == gold_top3[0]) else 0.0
        set_p = set(found)
        set_g = set(gold_top3)
        inter = len(set_p & set_g)
        union = len(set_p | set_g)
        prec = inter / len(set_p) if set_p else 0.0
        rec = inter / len(set_g) if set_g else 0.0
        top3_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        top3_jaccard = (inter / union) if union > 0 else 0.0
        exact_pos = sum(1 for i in range(min(len(found), 3)) if found[i] == gold_top3[i])
        rank_corr = exact_pos / 3.0
        return {
            "score": top3_f1,
            "top1_exact": top1_exact,
            "top3_f1": top3_f1,
            "top3_jaccard": top3_jaccard,
            "rank_corr": rank_corr,
            "predicted_top3": found,
        }

    if task == "long_qa":
        gold_text = str(item.answer["text"])
        req_terms = [str(t) for t in item.answer["required_terms"]]
        f1 = _token_f1(clean_out, gold_text)
        contained = all(_normalize_text(t) in out_norm for t in req_terms)
        exact_cont = 1.0 if contained else 0.0
        return {
            "score": f1,
            "token_f1": f1,
            "exact_containment": exact_cont,
        }

    if task == "long_ppl":
        raise ValueError("long_ppl is scored via evaluate_perplexity(), not score_prediction()")

    raise ValueError(f"Unsupported task {task!r}")
