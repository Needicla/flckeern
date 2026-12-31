"""Builds the site into _site/: the page plus one encrypted file with every film's ratings.

Needs MDBLIST_API_KEY and SITE_PASSWORD in the environment, and `pip install cryptography`.
Runs daily on GitHub (.github/workflows/update.yml) and uses about 275 MDBList requests.
"""
import gzip
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_site"
# IMDb is the only source that publishes a full list of films, so it decides which films to
# look up. The bar is low so that films popular elsewhere are not left out.
MIN_IMDB_VOTES = 1000
# IMDb files TV films (Duel) and straight-to-video films (The Animatrix) separately.
FILM_TYPES = {b"movie", b"tvMovie", b"video"}
BATCH = 200          # the most MDBList allows; a batch counts as one request
MAX_REQUESTS = 450   # safety limit per run; the free tier allows 1,000 a day
ITERATIONS = 600_000  # must match index.html
SOURCES = {"tomatoes": "rt", "metacritic": "mc", "imdb": "imdb", "letterboxd": "lb"}


class BuildError(Exception):
    pass


# ---------- IMDb ----------

def download(name, folder):
    path = Path(folder) / name
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"https://datasets.imdbws.com/{name}", timeout=60) as r, \
                    open(path, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
                expected = r.headers.get("Content-Length")
            if not expected or path.stat().st_size == int(expected):
                return path
        except OSError:
            pass
        time.sleep(5 * (attempt + 1))
    raise BuildError(f"IMDb's {name} could not be downloaded.")


def list_films(ratings, basics):
    """IDs of every film with enough votes, most voted first."""
    votes = {}
    with gzip.open(ratings, "rb") as f:
        next(f)
        for line in f:
            imdb_id, _, count = line.split(b"\t")
            if int(count) >= MIN_IMDB_VOTES:
                votes[imdb_id] = int(count)
    films = []
    with gzip.open(basics, "rb") as f:
        for line in f:
            imdb_id, kind, _ = line.split(b"\t", 2)
            if kind in FILM_TYPES and imdb_id in votes:
                films.append(imdb_id)
    return [i.decode() for i in sorted(films, key=lambda i: -votes[i])]


def writer_rank(role):
    """0 for whoever wrote the script, 2 for source material such as a novel, 1 for the rest."""
    role = role.lower()
    if re.match(r"based|from |inspired|suggested|earlier", role):
        return 2
    if re.search(r"screenplay|written|writer|script|scenario|teleplay|adapt", role) and "additional" not in role:
        return 0
    if re.search(r"novel|book|comic|manga|character|short story|\bplay\b|series|creator|memoir|article", role):
        return 2
    return 1


def list_people(ids, principals, crew, names_file):
    """film id -> (directors, actors, writers), in IMDb's billing order. The page shows only the first few."""
    wanted = {i.encode() for i in ids}
    credits, needed, ranks = {}, set(), {}
    last = None, 1  # film and rank of the previous writer
    with gzip.open(principals, "rb") as f:
        for line in f:
            imdb_id, _, person, job, details = line.split(b"\t", 4)
            if imdb_id not in wanted:
                continue
            directors, actors, _ = credits.setdefault(imdb_id.decode(), ([], [], []))
            if job == b"director":
                directors.append(person)
            elif job in (b"actor", b"actress"):
                actors.append(person)
            elif job == b"writer":
                role = details.split(b"\t")[0].decode()
                # "with" and "and" continue the credit above them.
                if role not in ("with", "and") or last[0] != imdb_id:
                    last = imdb_id, writer_rank(role)
                ranks[imdb_id, person] = last[1]
                continue
            else:
                continue
            needed.add(person)
    # The cast file leaves out some writers; the crew file has them all.
    with gzip.open(crew, "rb") as f:
        for line in f:
            imdb_id, _, writers = line.rstrip(b"\n").split(b"\t")
            if imdb_id in wanted and writers != b"\\N":
                people = sorted(writers.split(b","), key=lambda p: ranks.get((imdb_id, p), 1))
                credits.setdefault(imdb_id.decode(), ([], [], []))[2].extend(people)
                needed.update(people)
    names = {}
    with gzip.open(names_file, "rb") as f:
        for line in f:
            person, name, _ = line.split(b"\t", 2)
            if person in needed:
                names[person] = name.decode()
    return {i: tuple([names[p] for p in group if p in names] for group in groups)
            for i, groups in credits.items()}


# ---------- MDBList ----------

requests_left = MAX_REQUESTS


def fetch_batch(ids):
    global requests_left
    url = "https://api.mdblist.com/imdb/movie?" + urllib.parse.urlencode(
        {"apikey": os.environ["MDBLIST_API_KEY"]})
    request = urllib.request.Request(url, data=json.dumps({"ids": ids}).encode(), headers={
        "User-Agent": "film-ratings/1.0", "Content-Type": "application/json"})
    problem = "MDBList could not be reached."
    # Errors never include the URL, because it contains the key and build logs are public.
    for attempt in range(4):
        if requests_left <= 0:
            raise BuildError("Stopped at this build's MDBList request limit.")
        requests_left -= 1
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                items = json.load(response)
            if isinstance(items, list):
                return items
            problem = "MDBList sent an unexpected response."
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise BuildError("MDBList rejected the API key.") from None
            if e.code == 429:
                raise BuildError("MDBList's request limit was reached.") from None
            problem = f"MDBList returned HTTP {e.code}."
        except (OSError, ValueError):
            pass
        time.sleep(5 * (attempt + 1))
    raise BuildError(problem)


# ---------- output ----------

class Table:
    """Stores repeated text once and refers to it by number."""

    def __init__(self):
        self.items, self.index = [], {}

    def add(self, text):
        if text not in self.index:
            self.index[text] = len(self.items)
            self.items.append(text)
        return self.index[text]


def path_of(value):
    return value if isinstance(value, str) and value.startswith("/") else None


def pack(items, people):
    """Turn MDBList's records into compact rows. index.html reads them in the same order."""
    genres, names, rows, seen = Table(), Table(), [], set()
    for item in items:
        imdb_id = (item.get("ids") or {}).get("imdb")
        if not imdb_id or imdb_id in seen:
            continue
        seen.add(imdb_id)
        scores, urls = {}, {}
        for rating in item.get("ratings") or []:
            name = SOURCES.get(rating.get("source"))
            # `score` is always 0-100; `value` changes scale between endpoints.
            if name and rating.get("score"):
                scores[name], scores[name + "_n"] = round(rating["score"]), rating.get("votes")
                urls[name] = path_of(rating.get("url"))
        poster, trailer = item.get("poster") or "", item.get("trailer") or ""
        directors, actors, writers = people.get(imdb_id, ([], [], []))
        rows.append([
            imdb_id, item.get("title") or "Untitled", item.get("year"), item.get("released"),
            item.get("runtime"), [genres.add(g["title"]) for g in item.get("genres") or []],
            item.get("language"), item.get("description"),
            poster.rsplit("/", 1)[-1] if "image.tmdb.org" in poster else None,
            trailer.split("v=", 1)[1] if trailer.startswith("https://www.youtube.com/watch?v=") else None,
            *(scores.get(k) for k in ("rt", "mc", "imdb", "lb", "rt_n", "mc_n", "imdb_n", "lb_n")),
            urls.get("rt"), urls.get("mc"), urls.get("lb"),
            *([names.add(n) for n in group] for group in (directors, actors, writers))])
    return {"built": int(time.time()), "genres": genres.items, "people": names.items, "films": rows}


def encrypt(content, password):
    """Layout: 4-byte marker, 16-byte salt, 12-byte nonce, AES-256-GCM of the gzipped JSON."""
    salt, nonce = os.urandom(16), os.urandom(12)
    key = PBKDF2HMAC(hashes.SHA256(), 32, salt, ITERATIONS).derive(password.encode())
    packed = gzip.compress(json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode(), 9)
    return b"FLK1" + salt + nonce + AESGCM(key).encrypt(nonce, packed, None)


def write_site(content, password):
    OUT.mkdir(exist_ok=True)
    shutil.copy(ROOT / "index.html", OUT / "index.html")
    (OUT / "films.bin").write_bytes(encrypt(content, password))


def main():
    password = os.environ.get("SITE_PASSWORD", "").strip()
    if not password:
        raise BuildError("SITE_PASSWORD is not set.")
    if not os.environ.get("MDBLIST_API_KEY"):
        raise BuildError("MDBLIST_API_KEY is not set.")
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(4) as pool:
        ratings, basics, principals, crew, names = pool.map(lambda n: download(n, folder), (
            "title.ratings.tsv.gz", "title.basics.tsv.gz",
            "title.principals.tsv.gz", "title.crew.tsv.gz", "name.basics.tsv.gz"))
        ids = list_films(ratings, basics)
        batches = [ids[i:i + BATCH] for i in range(0, len(ids), BATCH)]
        print(f"{len(ids):,} films to look up in {len(batches)} requests", flush=True)
        jobs = [pool.submit(fetch_batch, b) for b in batches]
        try:
            items = [item for job in jobs for item in job.result()]
        except BuildError:
            pool.shutdown(cancel_futures=True)
            raise
        people = list_people(ids, principals, crew, names)
    content = pack(items, people)
    # Rather than publish a half-empty site, fail and leave yesterday's version up.
    if len(content["films"]) < 0.9 * len(ids):
        raise BuildError(f"Only {len(content['films']):,} of {len(ids):,} films came back.")
    write_site(content, password)
    size = (OUT / "films.bin").stat().st_size / 1e6
    print(f"Built {len(content['films']):,} films ({size:.1f} MB), "
          f"using {MAX_REQUESTS - requests_left} requests")


if __name__ == "__main__":
    try:
        main()
    except BuildError as e:
        sys.exit(f"Build failed: {e}")
