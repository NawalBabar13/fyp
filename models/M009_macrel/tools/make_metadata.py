#!/usr/bin/env python3
"""
metadata.yaml -> metadata.ttl (RDF, BioModels qualifiers) + metadata.json (DOME summary)

Usage:  pip install pyyaml
        python make_metadata.py metadata/metadata.yaml [--outdir metadata/]

Refuses to write while any <placeholder> is left, and checks CURIE syntax.
Qualifier mapping follows common BioModels practice; confirm with Dr. Sheriff
before the first submission.
"""
import argparse, json, re, sys
from pathlib import Path
import yaml

OBO = "http://purl.obolibrary.org/obo/"
PREFIX_URI = {
    "EDAM": lambda local: f"http://edamontology.org/{local}",
    "GO": lambda l: f"{OBO}GO_{l}",
    "NCIT": lambda l: f"{OBO}NCIT_{l}",
    "UBERON": lambda l: f"{OBO}UBERON_{l}",
    "CL": lambda l: f"{OBO}CL_{l}",
    "NCBITaxon": lambda l: f"{OBO}NCBITaxon_{l}",
}
QUALIFIER = {            # annotation field -> BioModels qualifier
    "edam_topic": "bqbiol:hasProperty",
    "edam_operation": "bqbiol:hasProperty",
    "edam_data": "bqbiol:hasProperty",
    "edam_format": "bqbiol:hasProperty",
    "go": "bqbiol:isVersionOf",
    "ncit": "bqbiol:hasProperty",
    "uberon": "bqbiol:occursIn",
    "cl": "bqbiol:occursIn",
    "ncbitaxon": "bqbiol:hasTaxon",
}
CURIE_RE = re.compile(r"^(EDAM|GO|NCIT|UBERON|CL|NCBITaxon):([A-Za-z_]*\d+|C\d+)$")


def find_placeholders(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from find_placeholders(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from find_placeholders(v, f"{path}[{i}]")
    elif isinstance(obj, str) and re.search(r"<[^>]+>", obj):
        yield path


def esc(s):
    return str(s).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def curie_to_uri(c):
    m = CURIE_RE.match(c.strip())
    if not m:
        raise ValueError(f"bad CURIE: {c!r} (expected e.g. EDAM:topic_0121, GO:0008150, NCBITaxon:9606)")
    return PREFIX_URI[m.group(1)](m.group(2))


def build_ttl(md):
    m, pub = md["model"], md["publication"]
    subj = f"<#{m['id']}>"
    lines = [
        "@prefix bqbiol: <http://biomodels.net/biology-qualifiers/> .",
        "@prefix bqmodel: <http://biomodels.net/model-qualifiers/> .",
        "@prefix dcterms: <http://purl.org/dc/terms/> .",
        "",
        f"{subj}",
        f'    dcterms:title "{esc(m["name"])}" ;',
        f'    dcterms:description "{esc(m["description"])}" ;',
        f'    dcterms:license "{esc(m["licence"])}" ;',
        f'    dcterms:creator "{esc(", ".join(md["curation"]["curators"]))}" ;',
        f'    dcterms:created "{esc(md["curation"]["date"])}" ;',
        f"    bqmodel:isDescribedBy <https://doi.org/{pub['doi']}> ;",
        f"    bqmodel:isDerivedFrom <{m['repository']}> ;",
    ]
    for field, terms in (md.get("annotations") or {}).items():
        for t in terms or []:
            lines.append(f"    {QUALIFIER[field]} <{curie_to_uri(t)}> ;")
    lines[-1] = lines[-1].rstrip(" ;") + " ."
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml_file", type=Path)
    ap.add_argument("--outdir", type=Path)
    a = ap.parse_args()
    md = yaml.safe_load(a.yaml_file.read_text(encoding="utf-8"))

    left = list(find_placeholders(md))
    if left:
        sys.exit("Fill these first:\n  " + "\n  ".join(left))

    outdir = a.outdir or a.yaml_file.parent
    try:
        ttl = build_ttl(md)
    except (ValueError, KeyError) as e:
        sys.exit(f"error: {e}")
    (outdir / "metadata.ttl").write_text(ttl, encoding="utf-8")
    (outdir / "metadata.json").write_text(json.dumps(md, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {outdir/'metadata.ttl'} and {outdir/'metadata.json'}")


if __name__ == "__main__":
    main()
