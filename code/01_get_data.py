"""Download the raw data for the interest-rate / vacancy project.

Sources (all free, no key needed):
  * FSO vacant dwellings by canton, number of rooms and type, 1995-2026
    (stats.swiss data flow DF_LWZ_1)
  * FSO dwelling stock by canton and number of rooms, 2010-2025
    (stats.swiss data flow DF_GWS_REG5) - the denominator of the vacancy rate
  * FSO average rent by canton and number of rooms, 2010-2024 (Excel table
    je-d-09.03.03.01, one sheet per year)
  * SNB data portal: money-market rates (SARON), Confederation bond yields and
    banks' new-business mortgage rates (cubes zimoma, rendoblim, zikrepro)

Run from the project folder:  python code/01_get_data.py   (under a minute)

The files used in the paper were downloaded with this script on 21 October 2026
and are committed in data/raw/. Running it again overwrites them with the
current versions, which the data providers may have revised since.

Drafted with Claude (claude.ai, Anthropic), asked for a script that downloads
these six files; see the declaration in the paper's appendix.
"""

import time
from datetime import date
from pathlib import Path

import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

CANTONS = ["ZH", "BE", "LU", "UR", "SZ", "OW", "NW", "GL", "ZG", "FR", "SO", "BS", "BL",
           "SH", "AR", "AI", "SG", "GR", "AG", "TG", "TI", "VD", "VS", "NE", "GE", "JU"]
GEOS = "+".join(["8100"] + CANTONS)  # 8100 = Switzerland
ROOMS = "1+2+3+4+5+6+_T"
MOUTIER = "700"  # moved from canton Bern to canton Jura on 1 Jan 2026; the stock data use 2025 boundaries

FSO = "https://disseminate.stats.swiss/rest/data"
SDMX_CSV = {"Accept": "application/vnd.sdmx.data+csv;version=1.0.0"}
SNB = "https://data.snb.ch/api/cube/{}/data/csv/en"

SOURCES = {
    # dims: geography . rooms . vacancy type (_T = all, 4 = for rent) . measure . frequency
    "fso_vacancy.csv": (f"{FSO}/CH1.LWZ,DF_LWZ_1,1.1.0/{GEOS}.{ROOMS}._T+4.OBS+RATE.A", SDMX_CSV),
    # dims: frequency . construction period . building category . rooms . geography
    "fso_dwelling_stock.csv": (f"{FSO}/CH1.GWS,DF_GWS_REG5,1.1.0/A._T._T.{ROOMS}.{GEOS}+{MOUTIER}", SDMX_CSV),
    "fso_rents_canton_rooms.xlsx": ("https://dam-api.bfs.admin.ch/hub/api/dam/assets/36398431/master", {}),
    "snb_zimoma.csv": (SNB.format("zimoma"), {}),        # SARON
    "snb_rendoblim.csv": (SNB.format("rendoblim"), {}),  # Confederation bond yields
    "snb_zikrepro.csv": (SNB.format("zikrepro"), {}),    # new-business mortgage rates
}


def download(url: str, dest: Path, headers: dict, retries: int = 3) -> None:
    headers = {"User-Agent": "Mozilla/5.0 (research project)", **headers}
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, headers=headers, timeout=120)
            r.raise_for_status()
            dest.write_bytes(r.content)
            print(f"  saved {dest.name} ({len(r.content) / 1e3:.0f} kB)")
            return
        except requests.RequestException as err:
            print(f"  attempt {attempt} failed: {err}")
            time.sleep(3 * attempt)
    raise RuntimeError(f"could not download {url}")


def main() -> None:
    print("Downloading raw data into data/raw/")
    for name, (url, headers) in SOURCES.items():
        download(url, RAW / name, headers)
    lines = [f"Downloaded on {date.today().isoformat()}"] + [f"{n}: {u}" for n, (u, _) in SOURCES.items()]
    (RAW / "download_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
