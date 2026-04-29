"""
fetch_arxiv.py
download recent arxiv papers in ml/cs categories.
saves metadata as json and pdfs to data/raw/.
run: python backend/fetch_arxiv.py
"""
import json
import time
from pathlib import Path

import arxiv
import requests
from tqdm import tqdm

from config import (
    ARXIV_CATEGORIES,
    PAPERS_PER_CATEGORY,
    PDF_DIR,
    META_DIR,
)


def safe_filename(arxiv_id: str) -> str:
    """arxiv ids look like '2401.12345v2'. strip version, replace dots."""
    base = arxiv_id.split("v")[0]
    return base.replace(".", "_").replace("/", "_")


def fetch_category(category: str, max_results: int) -> list[dict]:
    """fetch latest papers in a category, return metadata list."""
    print(f"\nfetching {max_results} papers from {category}...")
    search = arxiv.Search(
        query=f"cat:{category}",
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )
    client = arxiv.Client(page_size=50, delay_seconds=3, num_retries=3)

    papers = []
    for result in tqdm(client.results(search), total=max_results, desc=category):
        papers.append({
            "id": result.entry_id.split("/")[-1],
            "title": result.title.strip().replace("\n", " "),
            "authors": [a.name for a in result.authors],
            "abstract": result.summary.strip().replace("\n", " "),
            "published": result.published.isoformat(),
            "category": category,
            "primary_category": result.primary_category,
            "pdf_url": result.pdf_url,
            "arxiv_url": result.entry_id,
        })
    return papers


def download_pdf(url: str, dest: Path) -> bool:
    """download pdf if not already present. return True if file is on disk."""
    if dest.exists() and dest.stat().st_size > 1024:
        return True
    try:
        r = requests.get(url, timeout=60, stream=True)
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        time.sleep(1)  # be polite to arxiv
        return True
    except Exception as e:
        print(f"  failed {url}: {e}")
        if dest.exists():
            dest.unlink()
        return False


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    all_papers = []
    for category in ARXIV_CATEGORIES:
        papers = fetch_category(category, PAPERS_PER_CATEGORY)
        all_papers.extend(papers)

    # de-duplicate (papers in cs.LG often also in cs.AI)
    seen = set()
    unique = []
    for p in all_papers:
        if p["id"] not in seen:
            seen.add(p["id"])
            unique.append(p)
    print(f"\ntotal unique papers: {len(unique)}")

    # save full metadata
    meta_file = META_DIR / "papers.json"
    with open(meta_file, "w") as f:
        json.dump(unique, f, indent=2)
    print(f"saved metadata: {meta_file}")

    # download pdfs
    print(f"\ndownloading {len(unique)} pdfs (this takes a while)...")
    success = 0
    for paper in tqdm(unique, desc="pdfs"):
        fname = safe_filename(paper["id"]) + ".pdf"
        dest = PDF_DIR / fname
        if download_pdf(paper["pdf_url"], dest):
            paper["local_pdf"] = str(dest)
            success += 1
        else:
            paper["local_pdf"] = None

    # re-save metadata with local paths
    with open(meta_file, "w") as f:
        json.dump(unique, f, indent=2)

    print(f"\ndownloaded {success} / {len(unique)} pdfs")
    print(f"pdf dir: {PDF_DIR}")
    print(f"metadata: {meta_file}")


if __name__ == "__main__":
    main()