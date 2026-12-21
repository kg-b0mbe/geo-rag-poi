#!/usr/bin/env python3
"""最小 MCP サーバー: POI ハイブリッド検索を `search_places` ツールとして公開する。

地理空間 AI 基盤が MCP (Model Context Protocol) で
外部ツール/データソースと接続する構成を、手元で再現するための実装。
stdio トランスポートで起動し、MCP クライアント (Claude 等) から呼び出せる。

起動:
  python mcp_server.py          # stdio で待受
"""
import json

# mcp 2.x では FastMCP が MCPServer に改名された
from mcp.server.mcpserver import MCPServer

from retriever import PoiRetriever

mcp = MCPServer("geo-rag-poi")
_retriever = None


def get_retriever() -> PoiRetriever:
    global _retriever
    if _retriever is None:
        _retriever = PoiRetriever()
    return _retriever


@mcp.tool()
def search_places(query: str, top_k: int = 5) -> str:
    """山口県・周防大島周辺の POI (店・施設・観光地) を自然文で検索する。

    埋め込みベクトル検索 + キーワード検索のハイブリッドで、
    Overture Maps 由来の実在 POI だけを返す。

    Args:
        query: 例「周防大島町で海鮮が食べられる店は？」
        top_k: 返す件数 (デフォルト 5)
    """
    out = get_retriever().search(query, top_k=top_k)
    slim = {
        "query": out["query"],
        "reference": out["reference"],
        "results": [
            {k: r.get(k) for k in
             ("name", "category", "hierarchy", "locality", "address",
              "lat", "lon", "distance_km", "score")}
            for r in out["results"]
        ],
    }
    return json.dumps(slim, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    mcp.run()
