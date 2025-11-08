import os
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from services.groq_service import ask_groq, llm_for_tools

# Weaviate and embedding imports
from sentence_transformers import SentenceTransformer
import requests
from typing import List

load_dotenv()

# Configuration (from env or defaults)
WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY", None)  # optional
WEAVIATE_CLASS = os.getenv("WEAVIATE_CLASS", "Document")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Helper to build headers for REST calls
def _weaviate_headers() -> dict:
    headers = {"Content-Type": "application/json"}
    if WEAVIATE_API_KEY:
        # include common header forms (some deployments accept one or the other)
        headers["Authorization"] = f"Bearer {WEAVIATE_API_KEY}"
        headers["X-OpenAI-Api-Key"] = WEAVIATE_API_KEY
    return headers

def _graphql_endpoint() -> str:
    base = WEAVIATE_URL.rstrip("/")
    return f"{base}/v1/graphql"

def _embed_texts(texts: List[str]) -> List[List[float]]:
    embedder = SentenceTransformer(EMBED_MODEL)
    vectors = embedder.encode(texts, show_progress_bar=False)
    # ensure python lists
    return [v.tolist() if hasattr(v, "tolist") else list(v) for v in vectors]

# def _semantic_search_weaviate(query: str, top_k: int = 2) -> List[str]:
#     """
#     Embed the query, call Weaviate GraphQL nearVector, and return a list of text chunks.
#     Uses REST GraphQL endpoint for compatibility across Weaviate client versions.
#     """
#     try:
#         # 1) embed the query
#         embedder = SentenceTransformer(EMBED_MODEL)
#         vec = embedder.encode([query], show_progress_bar=False)[0]
#         try:
#             vec_list = vec.tolist()
#         except Exception:
#             vec_list = list(vec)

#         # 2) build GraphQL query and variables
#         graphql_query = (
#             "query ($nearVector: NearVectorInput!, $limit: Int!) {"
#             "  Get {"
#             f"    {WEAVIATE_CLASS}(nearVector: $nearVector, limit: $limit) {{"
#             "      text"
#             "      source"
#             "    }"
#             "  }"
#             "}"
#         )
#         variables = {"nearVector": {"vector": vec_list}, "limit": top_k}
#         payload = {"query": graphql_query, "variables": variables}

#         # 3) call Weaviate GraphQL endpoint
#         endpoint = _graphql_endpoint()
#         headers = _weaviate_headers()
#         resp = requests.post(endpoint, headers=headers, json=payload, timeout=15)
#         if resp.status_code != 200:
#             # raise informative error so caller can fallback if desired
#             raise RuntimeError(f"Weaviate GraphQL query failed: {resp.status_code} {resp.text}")

#         resp_json = resp.json()
#         # handle GraphQL errors
#         if "errors" in resp_json:
#             raise RuntimeError(f"Weaviate GraphQL errors: {resp_json['errors']}")

#         data = resp_json.get("data", {})
#         get_block = data.get("Get", {})
#         class_hits = get_block.get(WEAVIATE_CLASS, []) if isinstance(get_block, dict) else []

#         hits: List[str] = []
#         for hit in class_hits:
#             # handle different shapes safely
#             if isinstance(hit, dict):
#                 # ideal: { "text": "...", "source": "..." }
#                 text = hit.get("text")
#                 if not text:
#                     # sometimes nested under properties or _additional
#                     text = hit.get("properties", {}).get("text") or hit.get("_additional", {}).get("properties", {}).get("text")
#                 if text:
#                     hits.append(text)
#         return hits
#     except Exception as e:
#         print(e)

import json
from typing import List

def _semantic_search_weaviate(query: str, top_k: int = 2) -> List[str]:
    """
    Embed the query, call Weaviate GraphQL nearVector (vector inlined), and return a list of text chunks.
    This avoids GraphQL variable-type mismatches across Weaviate versions.
    Always returns a list (empty on error).
    """
    try:
        # 1) embed the query
        embedder = SentenceTransformer(EMBED_MODEL)
        vec = embedder.encode([query], show_progress_bar=False)[0]
        try:
            vec_list = vec.tolist()
        except Exception:
            vec_list = list(vec)

        # 2) build GraphQL query with the vector inlined to avoid type/variable issues
        # We inline the JSON array for the vector using json.dumps(vec_list)
        vec_json = json.dumps(vec_list)
        # Example produced query:
        # { Get { Document(nearVector: { vector: [0.123, ...] }, limit: 2) { text source } } }
        graphql_query = (
            "{ Get { "
            f"{WEAVIATE_CLASS}(nearVector: {{ vector: {vec_json} }}, limit: {top_k}) "
            "{ text source } "
            "} }"
        )

        payload = {"query": graphql_query}

        # 3) call Weaviate GraphQL endpoint
        endpoint = _graphql_endpoint()
        headers = _weaviate_headers()
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=15)
        if resp.status_code != 200:
            print(f"Weaviate GraphQL query failed: {resp.status_code} {resp.text}")
            return []

        resp_json = resp.json()
        if "errors" in resp_json:
            print(f"Weaviate GraphQL returned errors: {resp_json['errors']}")
            return []

        data = resp_json.get("data", {}) or {}
        get_block = data.get("Get", {}) or {}
        class_hits = get_block.get(WEAVIATE_CLASS, []) if isinstance(get_block, dict) else []

        hits: List[str] = []
        for hit in class_hits:
            if not isinstance(hit, dict):
                continue
            text = hit.get("text")
            if not text:
                text = (hit.get("properties") or {}).get("text") or (hit.get("_additional") or {}).get("properties", {}).get("text")
            if text:
                hits.append(text)
        return hits

    except Exception as e:
        print(f"_semantic_search_weaviate: unexpected error: {e}")
        return []

@tool
def casual_response(message: str) -> str:
    """
    Uses Weaviate + Groq LLM to answer general or context-based questions.
    Falls back to calling the Groq LLM directly if Weaviate fails.
    """
    try:
        # print(top_chunks,"toppppppppppp")
        print("Message",message)
        top_chunks = _semantic_search_weaviate(message, top_k=2)
        print(top_chunks,"toppppppppppp")
        context = "\n\n".join(top_chunks) if top_chunks else "No specific context found."
        prompt = f"""
You are a friendly assistant. Use the provided context to answer naturally.

Context:
{context}

User question: {message}
Answer:
"""
        return ask_groq(prompt).strip()
    except Exception as e:
        # fallback to using Groq LLM directly (existing behavior)
        system_prompt = SystemMessage(content="You are a friendly assistant. Use the provided context to answer naturally.")
        human_message = HumanMessage(content=message)
        response = llm_for_tools.invoke([system_prompt, human_message])
        print(response, "response")
        return response.content
