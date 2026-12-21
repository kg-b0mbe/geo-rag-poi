#!/usr/bin/env python3
"""POI 検索 CLI: 自然文の質問 → ハイブリッド検索 → 実在 POI だけの根拠付き回答。

使い方:
  python ask.py "周防大島町で海鮮が食べられる店は？"
  python ask.py "柳井市で泊まれる宿は？" 8

回答は検索でヒットした実レコードからのみ組み立てる (生成 LLM は使わない)。
見つかった POI の名前・カテゴリ・所在地・座標・基準点からの距離をそのまま出す。
"""
import sys

from retriever import PoiRetriever


def format_answer(out: dict) -> str:
    ref = out["reference"]
    lines = []
    lines.append(f"質問: {out['query']}")
    lines.append(f"基準点: {ref['name']} (緯度 {ref['lat']:.4f}, 経度 {ref['lon']:.4f})")
    lines.append("")
    if not out["results"]:
        lines.append("該当するスポットは見つかりませんでした。")
        return "\n".join(lines)
    lines.append(f"見つかったスポット ({len(out['results'])} 件):")
    for i, r in enumerate(out["results"], 1):
        loc = " ".join(x for x in [r.get("locality"), r.get("address")] if x)
        lines.append(f"{i}. {r['name']}")
        lines.append(f"   カテゴリ: {r.get('category') or '-'}"
                     f"（分類: {r.get('hierarchy') or '-'}）")
        lines.append(f"   所在地: {loc or '-'}")
        lines.append(f"   座標: 緯度 {r['lat']:.5f}, 経度 {r['lon']:.5f}"
                     f" / 基準点から約 {r['distance_km']:.1f} km")
        lines.append(f"   スコア: {r['score']:.3f}"
                     f"（ベクトル {r['vector_score']:.3f} / キーワード {r['keyword_score']:.3f}）")
    lines.append("")
    lines.append("※ データ出典: Overture Maps (release 2026-11-18.0)。"
                 "上記はすべてデータベースに実在する POI です。")
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    query = sys.argv[1]
    top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    retriever = PoiRetriever()
    print(format_answer(retriever.search(query, top_k=top_k)))


if __name__ == "__main__":
    main()
