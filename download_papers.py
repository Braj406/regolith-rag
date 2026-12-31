"""Download the project's NASA papers into the papers folder.

Run this once on a new computer. Papers you already have are skipped.
Every paper listed here is marked by NASA as open for public use.
"""

import urllib.request
from pathlib import Path

BASE_URL = "https://ntrs.nasa.gov/api/citations"

# file name to save as -> NASA record number
PAPERS = {
    "atmosphere_module.pdf": "20170008840",
    "atmosphere_capture.pdf": "20170001808",
    "mars_consumables.pdf": "20150016009",
}


def download_paper(name, record, folder):
    """Download one paper, unless it is already there.

    Parameters:
        name: file name to save the paper as
        record: the paper's NASA record number
        folder: the folder to save it in, as a Path

    Variables:
        url: web address of the PDF
        data: the downloaded file's contents

    Returns:
        a short message saying what happened
    """
    path = folder / name
    if path.exists():
        return "already here"

    url = f"{BASE_URL}/{record}/downloads/{record}.pdf"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()

    if not data.startswith(b"%PDF"):   # every real PDF starts with these letters
        return "failed: that wasn't a PDF"
    path.write_bytes(data)
    return f"downloaded ({len(data) // 1000} KB)"


if __name__ == "__main__":
    folder = Path("papers")
    folder.mkdir(exist_ok=True)
    for name, record in PAPERS.items():
        try:
            print(f"{name}: {download_paper(name, record, folder)}")
        except Exception as error:
            print(f"{name}: failed: {error}")
