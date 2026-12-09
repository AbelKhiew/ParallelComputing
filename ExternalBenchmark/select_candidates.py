"""Select a reproducible shortlist from the public SuiteSparse SPD catalogue."""
import argparse
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("catalogue_html", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.catalogue_html.read_text(encoding="utf-8")
    candidates = []
    for row in re.findall(r"<tr>(.*?)</tr>", source, flags=re.S):
        name = re.search(r"""column-name['"]><a href="/([^"]+)">""", row)
        url = re.search(r'href="(https://[^"]+/MM/[^"]+\.tar\.gz)"', row)
        n = re.search(r"""column-num_rows['"]>([\d,]+)""", row)
        nnz = re.search(r"""column-nonzeros['"]>([\d,]+)""", row)
        if not all((name, url, n, nnz)):
            continue
        count = int(nnz[1].replace(",", ""))
        if 0 < count <= 80_000_000:
            candidates.append({
                "id": name[1], "source_page": "https://sparse.tamu.edu/" + name[1],
                "source_archive": url[1], "catalogue_rows": int(n[1].replace(",", "")),
                "catalogue_nonzeros": count,
            })
    candidates.sort(key=lambda item: (item["catalogue_nonzeros"], item["id"]))
    assert len(candidates) >= 100 and len({item["id"] for item in candidates}) == len(candidates)
    chosen = [candidates[round(i * (len(candidates) - 1) / 99)] for i in range(100)]
    with args.output.open("w", encoding="utf-8") as output:
        json.dump(chosen, output, indent=2)
        output.write("\n")
    print(f"Selected 100 of {len(candidates)} catalogue candidates.")


if __name__ == "__main__":
    main()
