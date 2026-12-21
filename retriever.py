#!/usr/bin/env python3
"""ハイブリッド検索: 埋め込みベクトル検索 + キーワードマッチ。

- ベクトル検索: multilingual-e5-small でクエリを埋め込み、コサイン類似度でランキング。
- キーワード検索: 店名・カテゴリ・地名への部分一致 + 日本語→英語カテゴリの同義語辞書。
  Overture のカテゴリは英語 (例: seafood_restaurant) なので、日本語クエリの語を
  英語カテゴリ名へ寄せる辞書がキーワード側の要になる。
- 最終スコア = 0.65 * vector + 0.35 * keyword (キーワードは 0..1 に正規化)。
- クエリに地名 (locality) が含まれれば、その地域の POI を優遇し、
  距離計算の基準点をその地域の POI 重心に切り替える。含まれなければ
  周防大島町役場を基準点にする。
"""
import json
import math
import os
import re

import duckdb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "data", "pois.duckdb")
EMB_PATH = os.path.join(HERE, "data", "embeddings.npy")
META_PATH = os.path.join(HERE, "data", "index_meta.json")
_LOCAL_MODEL = os.path.join(HERE, "models", "multilingual-e5-small")
MODEL_NAME = _LOCAL_MODEL if os.path.isdir(_LOCAL_MODEL) else \
    "intfloat/multilingual-e5-small"

# デフォルト基準点: 周防大島町役場 (久賀) 付近
DEFAULT_REF = ("周防大島町役場", 33.9268, 132.1896)

W_VECTOR = 0.65
W_KEYWORD = 0.35

# 日本語の語 → Overture の英語カテゴリに含まれる部分文字列
SYNONYMS = {
    "海鮮": ["seafood"], "魚料理": ["seafood"], "刺身": ["seafood", "sushi"],
    "寿司": ["sushi"], "鮨": ["sushi"],
    "ラーメン": ["ramen", "noodle"], "らーめん": ["ramen", "noodle"],
    "うどん": ["udon", "noodle"], "そば": ["soba", "noodle"],
    "カフェ": ["cafe", "coffee"], "喫茶": ["cafe", "coffee"],
    "コーヒー": ["coffee", "cafe"],
    "パン": ["bakery"], "ベーカリー": ["bakery"],
    "ケーキ": ["dessert", "bakery", "cake"], "スイーツ": ["dessert", "bakery"],
    "焼肉": ["barbecue", "grill"], "居酒屋": ["izakaya", "pub", "bar"],
    "温泉": ["onsen", "hot_spring", "spa", "bath"],
    "神社": ["shrine"], "寺": ["temple", "buddhist"], "お寺": ["temple", "buddhist"],
    "教会": ["church"], "公園": ["park"],
    "海水浴": ["beach"], "ビーチ": ["beach"], "浜": ["beach"],
    "道の駅": ["rest_area", "rest_stop"], "ホテル": ["hotel"],
    "旅館": ["ryokan", "inn", "hotel"], "民宿": ["guest_house", "inn"],
    "宿": ["hotel", "inn", "lodging"],
    "病院": ["hospital"], "医院": ["clinic", "doctor"], "クリニック": ["clinic"],
    "歯科": ["dentist"], "薬局": ["pharmacy"],
    "コンビニ": ["convenience"], "スーパー": ["supermarket", "grocery"],
    "ガソリンスタンド": ["gas_station", "fuel"], "給油": ["gas_station", "fuel"],
    "駅": ["station"], "港": ["port", "ferry", "marina"],
    "フェリー": ["ferry"], "学校": ["school"],
    "幼稚園": ["kindergarten"], "保育園": ["childcare", "kindergarten"],
    "図書館": ["library"], "役場": ["city_hall", "government"],
    "郵便局": ["post_office"], "銀行": ["bank"], "ATM": ["atm"],
    "みかん": ["orchard", "farm", "citrus"], "柑橘": ["orchard", "farm"],
    "農園": ["farm", "orchard"], "直売": ["farm", "market"],
    "博物館": ["museum"], "水族館": ["aquarium"],
    "キャンプ": ["campground", "camping"], "ゴルフ": ["golf"],
    "釣り": ["fishing"], "マリーナ": ["marina"],
    "観光": ["attraction", "landmark"], "名所": ["attraction", "landmark"],
    "展望": ["viewpoint", "observation"], "神社仏閣": ["shrine", "temple"],
    "食事": ["restaurant"], "ご飯": ["restaurant"], "食べ": ["restaurant"],
    "レストラン": ["restaurant"], "食堂": ["restaurant"],
    "買い物": ["shop", "store"], "土産": ["souvenir", "gift"],
}


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class PoiRetriever:
    def __init__(self):
        con = duckdb.connect(DB_PATH, read_only=True)
        cols = [d[0] for d in con.execute("SELECT * FROM pois LIMIT 0").description]
        rows = con.execute("SELECT * FROM pois ORDER BY id").fetchall()
        con.close()
        self.pois = [dict(zip(cols, r)) for r in rows]
        self.by_id = {p["id"]: p for p in self.pois}

        with open(META_PATH, encoding="utf-8") as f:
            meta = json.load(f)
        self.emb = np.load(EMB_PATH)
        self.emb_ids = meta["ids"]
        assert len(self.emb_ids) == len(self.emb)
        self.localities = sorted({p["locality"] for p in self.pois if p["locality"]},
                                 key=len, reverse=True)
        self._model = None

    def _matched_localities(self, query: str) -> list[str]:
        """クエリに直接含まれる地名を返す (self.localities は長い順)。

        POI 側の locality が「大島郡周防大島町」のように郡付きでも、
        クエリ側の「周防大島町」と endswith で対応付けられる。
        """
        return [loc for loc in self.localities if loc in query]

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(MODEL_NAME)
        return self._model

    # ---- keyword side -------------------------------------------------
    def _keyword_score(self, query: str, poi: dict) -> float:
        q = query.lower()
        hay = " ".join(str(poi.get(k) or "") for k in
                       ("name", "category", "basic_category", "hierarchy",
                        "locality", "address")).lower()
        cat_hay = " ".join(str(poi.get(k) or "") for k in
                           ("category", "basic_category", "hierarchy")).lower()
        score = 0.0
        # 同義語辞書: 日本語の語 → 英語カテゴリ
        for ja, targets in SYNONYMS.items():
            if ja in query:
                if any(t in cat_hay for t in targets):
                    score += 1.0
        # 地名の一致 (「大島郡周防大島町」のような郡付き表記も末尾一致で拾う)
        loc = poi.get("locality") or ""
        if loc and any(loc == m or loc.endswith(m) for m in self._matched_localities(query)):
            score += 0.8
        # 店名への部分一致 (クエリを助詞・記号で割った断片と、2-gram)
        frags = [t for t in re.split(r"[はがをにのへでや、。\s?？!！]+", query) if len(t) >= 2]
        name = (poi.get("name") or "").lower()
        for t in frags:
            if t.lower() in name:
                score += 1.2
            elif t.lower() in hay:
                score += 0.3
        return min(score / 3.0, 1.0)

    # ---- main search ---------------------------------------------------
    def search(self, query: str, top_k: int = 5) -> dict:
        q_emb = self.model.encode(["query: " + query],
                                  normalize_embeddings=True)[0]
        vec_scores = self.emb @ q_emb  # コサイン類似度 (正規化済み)
        kw_scores = np.array([self._keyword_score(query, self.by_id[i])
                              for i in self.emb_ids], dtype=np.float32)
        final = W_VECTOR * vec_scores + W_KEYWORD * kw_scores

        # 基準点: クエリに含まれる地名があればその重心、なければ町役場
        ref_name, ref_lat, ref_lon = DEFAULT_REF
        for loc in self._matched_localities(query):
            pts = [p for p in self.pois
                   if p["locality"] == loc or (p["locality"] or "").endswith(loc)]
            if pts:
                ref_name = loc
                ref_lat = sum(p["lat"] for p in pts) / len(pts)
                ref_lon = sum(p["lon"] for p in pts) / len(pts)
            break

        order = np.argsort(-final)[:top_k]
        results = []
        for idx in order:
            poi = dict(self.by_id[self.emb_ids[idx]])
            poi["score"] = float(final[idx])
            poi["vector_score"] = float(vec_scores[idx])
            poi["keyword_score"] = float(kw_scores[idx])
            poi["distance_km"] = haversine_km(ref_lat, ref_lon,
                                              poi["lat"], poi["lon"])
            results.append(poi)
        return {"query": query,
                "reference": {"name": ref_name, "lat": ref_lat, "lon": ref_lon},
                "results": results}
