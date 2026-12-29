import os
import requests

NVD_BASE = "https://services.nvd.nist.gov/rest/json/cves/2.0"


def lookup_cve(cve_id: str) -> dict:
    """Look up a single CVE by ID, e.g. 'CVE-2021-44228' (Log4Shell)."""
    headers = {}
    api_key = os.getenv("NVD_API_KEY")
    if api_key:
        headers["apiKey"] = api_key

    resp = requests.get(NVD_BASE, params={"cveId": cve_id}, headers=headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    vulns = data.get("vulnerabilities", [])
    if not vulns:
        return {"error": f"No CVE found for {cve_id}"}

    cve = vulns[0]["cve"]
    descriptions = cve.get("descriptions", [])
    description = next((d["value"] for d in descriptions if d["lang"] == "en"), "")

    metrics = cve.get("metrics", {})
    cvss = None
    for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        if key in metrics:
            cvss = metr
