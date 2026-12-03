from dataclasses import dataclass, asdict
import random
from pathlib import Path
from citemem.runtime.checkpoint_io import read, dump, file_sha, digest


@dataclass(frozen=True)
class SplitRegistry:
    exploratory_150: list
    dev_100: list
    smoke_5: list
    confirm_250: list


def freeze_aligned_splits(
    lme_cleaned_path,
    pilot150_manifest_path,
    nat100_manifest_path,
    output_dir,
    smoke_seed=20261202,
):
    if "oracle" in Path(lme_cleaned_path).name.lower():
        raise ValueError("Oracle histories cannot be used for streaming")
    raw = read(lme_cleaned_path)
    by_id = {r["question_id"]: r["question_type"] for r in raw}
    pilot = read(pilot150_manifest_path)
    hashes = {
        str(p): file_sha(p)
        for p in (lme_cleaned_path, pilot150_manifest_path, nat100_manifest_path)
    }
    exp = pilot.get("question_ids")
    natural = read(nat100_manifest_path)
    if (
        natural.get("source_sha256", hashes[str(lme_cleaned_path)])
        != hashes[str(lme_cleaned_path)]
    ):
        raise ValueError("Natural sample refers to different source")
    if exp is None:
        companion = Path(pilot150_manifest_path).with_name("LME_RUN_MANIFEST.json")
        run = read(companion)
        if run["sample_manifest_sha256"] != file_sha(pilot150_manifest_path):
            raise ValueError("Unmatched pilot manifest")
        exp = [k.removeprefix("longmemeval:") for k in run["length_bin_by_group"]]
        hashes[str(companion)] = file_sha(companion)
    if (
        natural.get("pilot_sample_manifest_sha256", hashes[str(pilot150_manifest_path)])
        != hashes[str(pilot150_manifest_path)]
    ):
        raise ValueError("Development and pilot manifests refer to different samples")
    dev = natural["question_ids"]
    a, b = set(exp), set(dev)
    if not (
        len(raw) == len(by_id) == 500
        and len(exp) == len(a) == 150
        and len(dev) == len(b) == 100
        and not a & b
        and (a | b) <= by_id.keys()
    ):
        raise ValueError("Frozen sets have unexpected membership or overlap")
    rng = random.Random(smoke_seed)
    kinds = sorted({by_id[q] for q in b if not q.endswith("_abs")})
    if len(kinds) != 6:
        raise ValueError("Six answerable question types required")
    smoke = [
        rng.choice(sorted(q for q in b if by_id[q] == k and not q.endswith("_abs")))
        for k in kinds[:4]
    ]
    smoke.append(rng.choice(sorted(q for q in b if q.endswith("_abs"))))
    registry = SplitRegistry(sorted(a), sorted(b), smoke, sorted(by_id.keys() - a - b))
    out = Path(output_dir)
    dump(out / "longmemeval_splits_v2.json", asdict(registry))
    dump(
        out / "SPLIT_FINGERPRINT.json",
        dict(
            inputs=hashes,
            registry_sha256=file_sha(out / "longmemeval_splits_v2.json"),
            membership_sha256=digest(registry),
            smoke_seed=smoke_seed,
        ),
    )
    return registry


def freeze_mab(source, out):
    import pyarrow.parquet as pq

    expected = {
        "Accurate_Retrieval": 22,
        "Conflict_Resolution": 8,
        "Long_Range_Understanding": 110,
        "Test_Time_Learning": 6,
    }
    manifest, hashes = [], {}
    for p in sorted(Path(source).glob("*.parquet")):
        kind = p.name.split("-")[0]
        pf = pq.ParquetFile(p)
        if pf.metadata.num_rows != expected.pop(kind):
            raise ValueError(f"Unexpected history count in {kind}")
        hashes[p.name] = file_sha(p)
        for i, r in enumerate(pf.read(columns=["questions"]).to_pylist()):
            cid = f"{kind}_{i:03d}"
            manifest.append(
                dict(
                    conversation_id=cid,
                    capability=kind,
                    file=p.name,
                    row=i,
                    question_ids=[
                        f"{cid}::q{j:04d}" for j in range(len(r["questions"]))
                    ],
                )
            )
    if expected:
        raise ValueError(f"Missing capabilities {sorted(expected)}")
    dest = Path(out) / "mab_manifest_v2.json"
    dump(dest, dict(files=hashes, histories=manifest))
    fp = Path(out) / "SPLIT_FINGERPRINT.json"
    dump(fp, {**read(fp), "mab_sha256": file_sha(dest)})
    return manifest
