"""Download the project's papers into the papers folder.

Before saving a paper, this checks that its record allows reuse. Anything
unclear is skipped with a reason, so you can look at it by hand.
Papers you already have are skipped. Safe to run again at any time.
Run it from the project folder with: python scripts/download_papers.py
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

NASA_URL = "https://ntrs.nasa.gov"
PMC_URL = "https://pmc-oa-opendata.s3.amazonaws.com"   # PMC's official download service

# file name to save as -> NASA record number
NASA_PAPERS = {
    "20170001421.pdf": "20170001421",
    "MIP-AIAA_Ascend_2020-final rev.pdf": "20205008149",
    "atmosphere_module.pdf": "20170008840",
    "atmosphere_capture.pdf": "20170001808",
    "mars_consumables.pdf": "20150016009",
    "water_rich_mission.pdf": "20170000379",
    "rodwell_experiment.pdf": "20205011353",
    "solar_vs_fission.pdf": "20160002628",
    "water_supply_transit.pdf": "20160014539",
    "water_systems_bases.pdf": "20160001260",
    "radiation_protection.pdf": "19910008686",
    "dust_and_health.pdf": "20250000969",
    "space_crops.pdf": "20240002669",
}

# file name to save as -> PubMed Central article number
PMC_PAPERS = {
    "moxie.pdf": "PMC9432831",
    "health_risks.pdf": "PMC7645687",
    "starship_architecture.pdf": "PMC9527650",
    "starship_feasibility.pdf": "PMC11116405",
    "mars_intercropping.pdf": "PMC11062560",
}

NASA_ALLOWED = {"GOV_PUBLIC_USE_PERMITTED", "PUBLIC_USE_PERMITTED"}


def fetch(url):
    """Download a web address and return its contents as bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": "regolith-rag student project"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def nasa_problem(record):
    """Return why a NASA record can't be used, or None if it can.

    Parameters:
        record: the record's details, as a dictionary from NASA's API
    """
    rights = record.get("copyright") or {}
    if record.get("distribution") != "PUBLIC":
        return "not marked public"
    if not record.get("downloadsAvailable"):
        return "no file to download"
    if rights.get("determinationType") not in NASA_ALLOWED:
        return f"rights are {rights.get('determinationType')}"
    if rights.get("containsThirdPartyMaterial") is not False:
        return "may contain someone else's material"
    return None


def nasa_pdf_url(number):
    """Check a NASA record's rights and return the address of its PDF."""
    record = json.loads(fetch(f"{NASA_URL}/api/citations/{number}"))
    problem = nasa_problem(record)
    if problem:
        raise ValueError(problem)
    for download in record.get("downloads", []):
        links = download.get("links", {})
        link = links.get("pdf") or links.get("original")
        if link:
            # quote() makes spaces safe in a web address
            return urllib.parse.urljoin(NASA_URL, urllib.parse.quote(link, safe="/:?=&%"))
    raise ValueError("no PDF link in the record")


def pmc_pdf_url(number):
    """Find an article's newest version, check its license and return its PDF address."""
    # An article can have several versions, and version 1 may be missing
    for version in range(5, 0, -1):
        name = f"{number}.{version}"
        try:
            details = json.loads(fetch(f"{PMC_URL}/metadata/{name}.json"))
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):   # this version doesn't exist
                continue
            raise
        license_code = str(details.get("license_code", "")).lower()
        if details.get("is_retracted"):
            raise ValueError("this article was retracted")
        if not license_code.startswith(("cc0", "cc_by", "cc by", "cc-by")):
            raise ValueError(f"license is {license_code or 'missing'}")
        return f"{PMC_URL}/{name}/{name}.pdf"
    raise ValueError("article not found")


def save_paper(name, number, find_url, folder):
    """Download one paper, unless it is already there.

    Parameters:
        name: file name to save the paper as
        number: the paper's record number
        find_url: function that checks the rights and returns the PDF address
        folder: the folder to save it in, as a Path

    Returns:
        a short message saying what happened
    """
    path = folder / name
    if path.exists():
        return "already here"
    data = fetch(find_url(number))
    if not data.startswith(b"%PDF"):   # real PDFs start with these letters
        raise ValueError("the file wasn't a PDF")
    path.write_bytes(data)
    time.sleep(1)   # be polite to the servers
    return f"downloaded ({len(data) // 1000} KB)"


if __name__ == "__main__":
    folder = Path("papers")
    folder.mkdir(exist_ok=True)
    jobs = [(name, number, pmc_pdf_url) for name, number in PMC_PAPERS.items()]
    jobs += [(name, number, nasa_pdf_url) for name, number in NASA_PAPERS.items()]
    for name, number, find_url in jobs:
        # flush=True shows the name right away, so you can see it's working
        print(f"{name}: ", end="", flush=True)
        try:
            print(save_paper(name, number, find_url, folder))
        except Exception as error:
            print(f"SKIPPED, {error}")
