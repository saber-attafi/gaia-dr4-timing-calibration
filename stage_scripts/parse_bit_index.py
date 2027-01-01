#!/usr/bin/env python3
"""Parse all solution_type parameter orders from the live GDR4 ssec_dm_nss_two_body_orbit.html."""
import json
import os
import re
from bs4 import BeautifulSoup

BASE_DIR = "/home/antigravity/dr4_timing_cal"
HTML_PATH = os.path.join(BASE_DIR, "downloads", "ssec_dm_nss_two_body_orbit.html")
OUT_JSON = os.path.join(BASE_DIR, "bit_index_params.json")


def parse_all_solution_types(html_path):
    with open(html_path, encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    start = raw.find('id="nss_two_body_orbit-bit_index"')
    end = raw.find('id="nss_two_body_orbit-obj_func_value"', start)
    if start == -1 or end == -1:
        raise RuntimeError("Could not locate bit_index section anchors in HTML.")
    sub = raw[start:end]

    # Locate every solution_type = <NAME> occurrence in order
    matches = list(re.finditer(r'solution_type(?:</span>)?\s*=\s*([A-Za-z0-9_]+)', sub))
    params_by_type = {}
    meta_by_type = {}

    for i, m in enumerate(matches):
        st = m.group(1)
        pos = m.start()
        next_pos = matches[i + 1].start() if i + 1 < len(matches) else len(sub)
        block = sub[pos:next_pos]

        ul_idx = block.find("<ul")
        tbl_idx = block.find("<table")

        if ul_idx != -1 and (tbl_idx == -1 or ul_idx < tbl_idx):
            ul_end = block.find("</ul>", ul_idx)
            ul_html = block[ul_idx : ul_end + 5]
            soup = BeautifulSoup(ul_html, "html.parser")
            params = [li.get_text(" ", strip=True).lstrip("•").strip() for li in soup.find_all("li")]
            params = [p for p in params if p]
            # Extract fixed bit_index if stated
            bm = re.search(r'bit_index(?:</span>)?\s*=\s*(\d+)', block[:ul_idx])
            bit_fixed = int(bm.group(1)) if bm else None
            params_by_type[st] = params
            meta_by_type[st] = {
                "source": "ul_itemize",
                "n_params": len(params),
                "expected_corr_len": len(params) * (len(params) - 1) // 2,
                "fixed_bit_index": bit_fixed,
            }
        elif tbl_idx != -1:
            tbl_end = block.find("</table>", tbl_idx)
            tbl_html = block[tbl_idx : tbl_end + 8]
            soup = BeautifulSoup(tbl_html, "html.parser")
            first_tr = soup.find("tr")
            cells = [c.get_text(" ", strip=True) for c in first_tr.find_all(["th", "td"])]
            params = [c for c in cells if c and c.lower() not in ("bit_index", "subtype", "description")]
            # Also collect distinct bit_index values shown in table rows
            bit_vals = []
            for tr in soup.find_all("tr")[1:]:
                tds = tr.find_all(["th", "td"])
                if tds:
                    txt = tds[0].get_text(" ", strip=True)
                    if txt.isdigit():
                        bit_vals.append(int(txt))
            params_by_type[st] = params
            meta_by_type[st] = {
                "source": "table_header",
                "n_params": len(params),
                "expected_corr_len": len(params) * (len(params) - 1) // 2,
                "table_bit_indices": bit_vals,
            }
        else:
            raise RuntimeError(f"Could not find <ul> or <table> for solution_type={st}")

    return params_by_type, meta_by_type


def main():
    params_by_type, meta_by_type = parse_all_solution_types(HTML_PATH)
    with open(OUT_JSON, "w") as f:
        json.dump(params_by_type, f, indent=2)
    with open(os.path.join(BASE_DIR, "bit_index_meta.json"), "w") as f:
        json.dump(meta_by_type, f, indent=2)

    print(f"Parsed {len(params_by_type)} solution_types into {OUT_JSON}:")
    for st in sorted(params_by_type):
        m = meta_by_type[st]
        print(f"  {st:26s} M={m['n_params']:2d} clen={m['expected_corr_len']:3d} src={m['source']:12s} params={params_by_type[st]}")

    # Explicit SB2 verification
    sb2 = params_by_type["SB2"]
    print("\nSB2 explicit order check:")
    print(f"  fixed_bit_index = {meta_by_type['SB2']['fixed_bit_index']}")
    print(f"  index of center_of_mass_velocity = {sb2.index('center_of_mass_velocity')}")
    print(f"  index of period = {sb2.index('period')}")
    assert sb2.index("center_of_mass_velocity") < sb2.index("period"), "SB2 order assertion failed!"
    print("  VERIFIED: center_of_mass_velocity precedes period.")


if __name__ == "__main__":
    main()
