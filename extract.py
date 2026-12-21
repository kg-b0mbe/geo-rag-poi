#!/usr/bin/env python3
"""Overture Maps Places から対象 bbox 内の POI を抽出し、ローカル DuckDB に保存する。

データソース: Overture Maps Foundation の公開 Parquet リリース (S3, 署名不要)
  s3://overturemaps-us-west-2/release/<RELEASE>/theme=places/type=place/*

使い方:
  python extract.py                # デフォルト bbox (周防大島周辺) で抽出
  python extract.py 131.9 33.85 132.4 34.15

注意 (プロキシ環境):
  この VM は認証付き HTTP プロキシ経由でしか外に出られない。
  DuckDB の httpfs は環境変数のプロキシ URL (user:pass@host 形式) をパースできないため、
  duckdb インポート前に環境変数を host:port のみに書き換え、
  認証情報は DuckDB の http_proxy_username / http_proxy_password 設定で渡す。
  また並列リクエストでプロキシが切断することがあるため、ファイルは1つずつ順に処理する。
"""
import os
import sys
from urllib.parse import urlparse


def sanitize_proxy_env() -> dict:
    """DuckDB がパースできる形にプロキシ環境変数を書き換え、認証情報を返す。"""
    raw = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
    if not raw:
        return {}
    p = urlparse(raw)
    if not p.username:
        return {}
    clean = f"http://{p.hostname}:{p.port}"
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
              "all_proxy", "ALL_PROXY"):
        if k in os.environ:
            os.environ[k] = clean
    return {"hostport": f"{p.hostname}:{p.port}",
            "username": p.username, "password": p.password}


PROXY = sanitize_proxy_env()

import duckdb  # noqa: E402

RELEASE = "2026-11-18.0"
BUCKET = "overturemaps-us-west-2"
BASE = f"s3://{BUCKET}/release/{RELEASE}/theme=places/type=place"
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pois.duckdb")

# 対象 bbox: 周防大島と周辺 (柳井・岩国・光・田布施・平生・上関あたり)
DEFAULT_BBOX = (131.9, 33.85, 132.4, 34.15)  # min_lon, min_lat, max_lon, max_lat


def list_part_files(con) -> list[str]:
    """S3 の ListObjects API で part ファイル一覧を取得する (curl 経由が確実)。"""
    import subprocess
    import re
    url = (f"https://{BUCKET}.s3.us-west-2.amazonaws.com/?list-type=2"
           f"&prefix=release/{RELEASE}/theme=places/type=place/&max-keys=200")
    xml = subprocess.run(["curl", "-s", "--max-time", "60", url],
                         capture_output=True, text=True, check=True).stdout
    keys = re.findall(r"<Key>([^<]+)</Key>", xml)
    return [f"s3://{BUCKET}/{k}" for k in keys if k.endswith(".parquet")]


def connect_remote() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("SET s3_region='us-west-2';")
    if PROXY:
        con.execute(f"SET http_proxy='{PROXY['hostport']}';")
        con.execute(f"SET http_proxy_username='{PROXY['username']}';")
        con.execute(f"SET http_proxy_password='{PROXY['password']}';")
    con.execute("SET threads=2;")
    con.execute("SET http_retries=5; SET http_retry_wait_ms=2000;")
    return con


def main() -> None:
    bbox = DEFAULT_BBOX
    if len(sys.argv) == 5:
        bbox = tuple(float(x) for x in sys.argv[1:5])
    min_lon, min_lat, max_lon, max_lat = bbox

    remote = connect_remote()
    files = list_part_files(remote)
    print(f"release={RELEASE}  part files={len(files)}  bbox={bbox}")

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    local = duckdb.connect(DB_PATH)
    local.execute("""
        CREATE TABLE pois (
            id VARCHAR, name VARCHAR, category VARCHAR, basic_category VARCHAR,
            hierarchy VARCHAR, locality VARCHAR, address VARCHAR, postcode VARCHAR,
            lat DOUBLE, lon DOUBLE, confidence DOUBLE, operating_status VARCHAR
        )
    """)

    total = 0
    for i, f in enumerate(files):
        # places は点データなので bbox の中心 ≒ 座標として使える
        rows = remote.execute(f"""
            SELECT
                id,
                names.primary AS name,
                taxonomy.primary AS category,
                basic_category,
                array_to_string(taxonomy.hierarchy, ' > ') AS hierarchy,
                CASE WHEN len(addresses) > 0 THEN addresses[1].locality END AS locality,
                CASE WHEN len(addresses) > 0 THEN addresses[1].freeform END AS address,
                CASE WHEN len(addresses) > 0 THEN addresses[1].postcode END AS postcode,
                (bbox.ymin + bbox.ymax) / 2 AS lat,
                (bbox.xmin + bbox.xmax) / 2 AS lon,
                confidence,
                operating_status
            FROM read_parquet('{f}')
            WHERE bbox.xmin BETWEEN {min_lon} AND {max_lon}
              AND bbox.ymin BETWEEN {min_lat} AND {max_lat}
              AND names.primary IS NOT NULL
        """).fetchall()
        if rows:
            local.executemany("INSERT INTO pois VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        total += len(rows)
        print(f"[{i+1}/{len(files)}] {f.split('/')[-1][:20]}... rows={len(rows)} total={total}")

    n = local.execute("SELECT count(*) FROM pois").fetchone()[0]
    jp = local.execute(
        "SELECT count(DISTINCT locality) FROM pois").fetchone()[0]
    print(f"\nDONE: {n} POIs saved to {DB_PATH} (distinct localities: {jp})")
    local.close()


if __name__ == "__main__":
    main()
