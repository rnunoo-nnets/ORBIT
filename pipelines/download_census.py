"""Download LODES8, ACS 5-year table-based summary files and Census cartographic county boundaries.
All are US Census Bureau public data. Files are cached under data/raw with a manifest of URLs and retrieval times."""
import json, datetime as dt, sys
from concurrent.futures import ThreadPoolExecutor
import httpx
from config import RAW, STATES

LODES = "https://lehd.ces.census.gov/data/lodes/LODES8"
ACS = "https://www2.census.gov/programs-surveys/acs/summary_file/{v}/table-based-SF/data/5YRData/acsdt5y{v}-{t}.dat"
ACS_TABLES = ["b01003", "b11001", "b19013", "b19001", "b25003", "b25044", "b23025", "b25077", "b01002"]
ACS_VINTAGES = [2024]
LODES_YEARS = list(range(2012, 2025))
OD_YEARS = [2012, 2023]
COUNTY_SHP = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_county_500k.zip"


def jobs():
    out = [(COUNTY_SHP, RAW / "census" / "cb_2023_us_county_500k.zip")]
    for st in STATES.values():
        out.append((f"{LODES}/{st}/{st}_xwalk.csv.gz", RAW / "lodes" / f"{st}_xwalk.csv.gz"))
        for y in LODES_YEARS:
            for kind in ("rac", "wac"):
                f = f"{st}_{kind}_S000_JT00_{y}.csv.gz"
                out.append((f"{LODES}/{st}/{kind}/{f}", RAW / "lodes" / f))
        for y in OD_YEARS:
            for part in ("main", "aux"):
                f = f"{st}_od_{part}_JT00_{y}.csv.gz"
                out.append((f"{LODES}/{st}/od/{f}", RAW / "lodes" / f))
    for v in ACS_VINTAGES:
        for t in ACS_TABLES:
            out.append((ACS.format(v=v, t=t), RAW / "acs" / f"acsdt5y{v}-{t}.dat"))
    return out


def get(job):
    url, path = job
    if path.exists() and path.stat().st_size > 0:
        return url, "cached", path.stat().st_size
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with httpx.stream("GET", url, timeout=300, follow_redirects=True) as r:
            if r.status_code != 200:
                return url, f"HTTP {r.status_code}", 0
            tmp = path.with_suffix(path.suffix + ".part")
            with open(tmp, "wb") as fh:
                for chunk in r.iter_bytes(1 << 20):
                    fh.write(chunk)
            tmp.rename(path)
        return url, "ok", path.stat().st_size
    except Exception as e:  # noqa
        return url, f"error {e}", 0


if __name__ == "__main__":
    manifest = []
    with ThreadPoolExecutor(3) as ex:
        for url, status, size in ex.map(get, jobs()):
            manifest.append({"url": url, "status": status, "bytes": size, "retrieved": dt.datetime.now(dt.UTC).isoformat()})
            if status not in ("ok", "cached"):
                print(url, status, file=sys.stderr)
    (RAW / "census_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(sum(m["status"] in ("ok", "cached") for m in manifest), "of", len(manifest), "files ok")
