"""Download exact public rating tables. No account, credentials or private data."""
from pathlib import Path
import hashlib,zipfile,urllib.request,subprocess,sys
from study_paths import ARTIFACT as ROOT, DATA as DATA_ROOT
DATA={
 'ml-100k':('https://files.grouplens.org/datasets/movielens/ml-100k.zip','ml-100k/u.data','06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490'),
 'ml-1m':('https://files.grouplens.org/datasets/movielens/ml-1m.zip','ml-1m/ratings.dat','506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f'),
}
def check(p,sha):
    if not p.exists():return False
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    if h!=sha:raise SystemExit(f'Data checksum mismatch: {p}; retain the exact research source.')
    return True
def main():
    for name,(url,member,sha) in DATA.items():
        p=DATA_ROOT/member
        if check(p,sha):continue
        p.parent.mkdir(parents=True,exist_ok=True)
        tmp=p.parent/'download.zip'
        urllib.request.urlretrieve(url,tmp)
        with zipfile.ZipFile(tmp) as z:p.write_bytes(z.read(member))
        check(p,sha);tmp.unlink()
    p=DATA_ROOT/'bookcrossing_case/ratings_raw.tsv';p.parent.mkdir(parents=True,exist_ok=True)
    sha='703c6efadfee9bd790354b230fe948c61f246ba5e3642c67ace96501de6667b3'
    if not check(p,sha):
        urllib.request.urlretrieve('https://raw.githubusercontent.com/rnaster/Matrix-factorization-techniques-for-recommender-systems/7ef19febb284ccfa64812d569148697ed6525d06/data/book_ratings.dat',p)
        check(p,sha)
    subprocess.run([sys.executable,str(ROOT/'scripts/prepare_bookcrossing.py')],check=True)
if __name__=='__main__':main()
