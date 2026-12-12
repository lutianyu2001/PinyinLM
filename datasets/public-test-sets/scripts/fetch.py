"""Downloads the source files the locator tables were made on, each at the commit sources.tsv names, and checks
their size and SHA-256. A file already there and right is kept, so a stopped run is started again as it is.

LMSYS-Chat-1M is gated: accept its licence on its page of the Hugging Face Hub first, and give a token of that
account in HF_TOKEN (or log in with hf, whose token file is read).

usage: python fetch.py <LOCATORS_DIR> <OUT_DIR> [--sources fineweb2,wildchat,lccc,lmsys]
writes <OUT_DIR>/<source>/<file>
"""
import argparse
import os
import shutil
import ssl
import sys
import urllib.request

import extract


def token():
    path = os.path.expanduser(os.environ.get("HF_TOKEN_PATH", "~/.cache/huggingface/token"))
    return os.environ.get("HF_TOKEN") or (open(path).read().strip() if os.path.exists(path) else "")


def certificates():
    """The default certificates, or, for a Python that finds none (conda's without ca-certificates), certifi's or
    the system's."""
    ctx = ssl.create_default_context()
    if not ctx.cert_store_stats()["x509_ca"] and not os.path.isdir(ssl.get_default_verify_paths().capath or ""):
        try:
            import certifi
            ctx.load_verify_locations(certifi.where())
        except ImportError:
            for bundle in ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/cert.pem"):
                if os.path.exists(bundle):
                    ctx.load_verify_locations(bundle)
                    break
    return ctx


def right(path, r):
    return os.path.exists(path) and os.path.getsize(path) == int(r["bytes"]) and extract.sha256(path) == r["sha256"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("locators")
    ap.add_argument("out")
    ap.add_argument("--sources", default="fineweb2,wildchat,lccc,lmsys")
    o = ap.parse_args()
    wanted = o.sources.split(",")
    for r in extract.read_table(f"{o.locators}/sources.tsv"):
        if r["source"] not in wanted:
            continue
        path = f"{o.out}/{r['source']}/{r['file']}"
        if right(path, r):
            print(f"kept \"{path}\"")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = f"https://huggingface.co/datasets/{r['repo']}/resolve/{r['revision']}/{r['path']}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token()}"} if token() else {})
        try:
            with urllib.request.urlopen(req, context=certificates()) as got, open(path + ".part", "wb") as f:
                shutil.copyfileobj(got, f, 1 << 24)
        except urllib.error.HTTPError as e:
            sys.exit(f"{url}: {e} (a gated dataset needs its licence accepted and a token, see `--help`)")
        os.replace(path + ".part", path)
        if not right(path, r):
            sys.exit(f"\"{path}\" is not the file sources.tsv names (size or SHA-256 differs)")
        print(f"fetched \"{path}\"")


if __name__ == "__main__":
    main()
