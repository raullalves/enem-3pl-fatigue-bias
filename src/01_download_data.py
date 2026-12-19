"""Download ENEM 2018-2023 participant microdata and official ITENS_PROVA tables from Zenodo."""
import os
import urllib.request

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

YEARS = [2018, 2019, 2020, 2021, 2022, 2023]
UA = "Mozilla/5.0 (compatible; ENEM-3PL-Replication/1.0)"

def download(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        print(f"[skip] {dest} already exists")
        return
    print(f"[get ] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

if __name__ == "__main__":
    for y in YEARS:
        itens_fname = f"{y}%20ITENS%20PROVAS%20ENEM.csv" if y == 2023 else f"{y}%20ITENS%20PROVA%20ENEM.csv"
        download(
            f"https://zenodo.org/api/records/18801899/files/{itens_fname}/content",
            os.path.join(DATA_DIR, f"ITENS_PROVA_{y}.csv"),
        )
        download(
            f"https://zenodo.org/api/records/20130840/files/PARTICIPANTES_{y}.zip/content",
            os.path.join(DATA_DIR, f"PARTICIPANTES_{y}.zip"),
        )
    download(
        "https://huggingface.co/datasets/maritaca-ai/enem/resolve/main/2023.jsonl",
        os.path.join(DATA_DIR, "enem_2023_texts.jsonl"),
    )
    print("All datasets downloaded to data/.")
