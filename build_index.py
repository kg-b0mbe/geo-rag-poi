#!/usr/bin/env python3
"""POI のテキストを埋め込みベクトル化し、ローカルに保存する。

モデル: intfloat/multilingual-e5-small (多言語対応, 384次元)
  - e5 系モデルは文書に "passage: "、クエリに "query: " の接頭辞を付けるのが公式作法。
保存物:
  data/embeddings.npy  … (N, 384) float32, L2 正規化済み
  data/index_meta.json … embeddings の行と対応する POI id の順序リスト
"""
import json
import os

import duckdb
import numpy as np
from sentence_transformers import SentenceTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "data", "pois.duckdb")
EMB_PATH = os.path.join(HERE, "data", "embeddings.npy")
META_PATH = os.path.join(HERE, "data", "index_meta.json")
_LOCAL_MODEL = os.path.join(HERE, "models", "multilingual-e5-small")
MODEL_NAME = _LOCAL_MODEL if os.path.isdir(_LOCAL_MODEL) else \
    "intfloat/multilingual-e5-small"


def doc_text(row: dict) -> str:
    """POI 1件を埋め込み用の1文書にする。検索で効かせたい属性を並べる。"""
    parts = [f"名前: {row['name']}"]
    if row.get("category"):
        parts.append(f"カテゴリ: {row['category']}")
    if row.get("hierarchy"):
        parts.append(f"分類: {row['hierarchy']}")
    loc = " ".join(x for x in [row.get("locality"), row.get("address")] if x)
    if loc:
        parts.append(f"所在地: {loc}")
    return " | ".join(parts)


def load_pois() -> list[dict]:
    con = duckdb.connect(DB_PATH, read_only=True)
    cols = [d[0] for d in con.execute("SELECT * FROM pois LIMIT 0").description]
    rows = con.execute("SELECT * FROM pois ORDER BY id").fetchall()
    con.close()
    return [dict(zip(cols, r)) for r in rows]


def main() -> None:
    pois = load_pois()
    print(f"POIs: {len(pois)}")
    model = SentenceTransformer(MODEL_NAME)
    docs = ["passage: " + doc_text(p) for p in pois]
    emb = model.encode(docs, batch_size=64, show_progress_bar=True,
                       normalize_embeddings=True)
    emb = np.asarray(emb, dtype=np.float32)
    np.save(EMB_PATH, emb)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL_NAME,
                   "ids": [p["id"] for p in pois]}, f, ensure_ascii=False)
    print(f"saved {EMB_PATH} shape={emb.shape}")


if __name__ == "__main__":
    main()
