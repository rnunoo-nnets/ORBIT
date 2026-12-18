"""Study-area and source configuration for the ORBIT Chicago vertical slice."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REFERENCE = ROOT / "data" / "reference"
ARTIFACTS = ROOT / "artifacts"
for p in (RAW, PROCESSED, REFERENCE, ARTIFACTS):
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:  # read-only serving image
        pass

MARKET_ID = "chicago"
MARKET_NAME = "Chicago metro (IL/IN portion of CBSA 16980)"
# Illinois and Indiana counties of the Chicago-Naperville-Elgin CBSA (Kenosha, WI excluded in this slice).
COUNTIES = {
    "17031": "Cook, IL", "17037": "DeKalb, IL", "17043": "DuPage, IL", "17063": "Grundy, IL",
    "17089": "Kane, IL", "17093": "Kendall, IL", "17097": "Lake, IL", "17111": "McHenry, IL",
    "17197": "Will, IL", "18073": "Jasper, IN", "18089": "Lake, IN", "18111": "Newton, IN",
    "18127": "Porter, IN",
}
STATES = {"17": "il", "18": "in"}
SOD_YEARS = list(range(2012, 2027))
H3_RES = 9
SEED = 20261218
