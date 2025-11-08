# ingest_data.py
import os
from dotenv import load_dotenv
from urllib.parse import urlparse
from typing import List
import requests
import time
import math
import json

# Weaviate v4 client + auth helpers
import weaviate
from weaviate import WeaviateClient  # type: ignore
# Sentence transformer + PDF reader
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# Load environment variables (WEAVIATE_URL, WEAVIATE_API_KEY optional)
load_dotenv()
WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY", None)
COLLECTION_CLASS = os.getenv("COLLECTION_CLASS", "Document")
PDF_PATH = os.getenv("PDF_PATH", "clinic.pdf")


# ---- Text extraction and slicing ----
def extract_text_from_pdf(path: str) -> List[str]:
    """Return list of page texts from a PDF file."""
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    return pages


def slice_texts(pages: List[str], chunk_size=1000, overlap=200) -> List[str]:
    """Slice page texts into overlapping chunks."""
    chunks: List[str] = []
    for page in pages:
        start = 0
        while start < len(page):
            end = start + chunk_size
            chunks.append(page[start:end])
            start += chunk_size - overlap
    return chunks


# ---- Vectorization (external embedder) ----
def get_vectors(items: List[str], model_name="sentence-transformers/all-MiniLM-L6-v2"):
    """
    Convert list of texts into numeric vectors.
    Replace model_name with another if you want a different embedder.
    """
    embedder = SentenceTransformer(model_name)
    vectors = embedder.encode(items, show_progress_bar=True)
    return vectors


# ---- Weaviate helpers (v4 client) ----
def get_weaviate_client(url: str, api_key: str | None = None) -> WeaviateClient:
    """
    Create and return a Weaviate v4 client using the recommended connection helpers.
    """
    raw = url
    if "://" not in raw:
        raw = "http://" + raw

    parsed = urlparse(raw)
    host = parsed.hostname
    port = parsed.port
    scheme = parsed.scheme or "http"
    is_secure = scheme == "https"

    if not host:
        raise ValueError(f"Could not parse host from WEAVIATE_URL='{url}'")

    if host in ("127.0.0.1", "localhost") and api_key is None:
        http_port = port or 8080
        print(f"Connecting to local Weaviate at {host}:{http_port} (no auth)...")
        client = weaviate.connect_to_local(host=host, port=http_port)
        return client

    http_host = host
    http_port = port or (443 if is_secure else 80)

    auth_credentials = None
    if api_key:
        try:
            from weaviate.classes.init import Auth  # type: ignore
            auth_credentials = Auth.api_key(api_key)
        except Exception:
            auth_credentials = {"apiKey": api_key}

    print(
        f"Connecting to Weaviate at {http_host}:{http_port} (http_secure={is_secure}), auth={'yes' if api_key else 'no'}..."
    )

    client = weaviate.connect_to_custom(
        http_host=http_host,
        http_port=http_port,
        http_secure=is_secure,
        grpc_host=http_host,
        grpc_port=http_port,
        grpc_secure=is_secure,
        auth_credentials=auth_credentials,
    )

    return client


def ensure_schema_via_rest(weaviate_url: str, class_name: str, vector_dim: int, api_key: str | None = None):
    """
    Ensure the class exists by calling the Weaviate REST schema endpoints directly.
    """
    base = weaviate_url.rstrip("/")
    schema_url = f"{base}/v1/schema"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-OpenAI-Api-Key"] = api_key

    resp = requests.get(schema_url, headers=headers, timeout=10)
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to fetch schema from Weaviate: {resp.status_code} {resp.text}")

    existing = resp.json()
    classes = [c.get("class") for c in existing.get("classes", [])]
    if class_name in classes:
        print(f"Class '{class_name}' already exists in Weaviate schema (REST check).")
        return

    class_obj = {
        "class": class_name,
        "description": "Storage for text chunks with externally provided vectors.",
        "vectorizer": "none",
        "properties": [
            {"name": "text", "dataType": ["text"], "description": "Original text chunk"},
            {"name": "source", "dataType": ["string"], "description": "Optional source or filename"},
        ],
    }

    create_resp = requests.post(schema_url, headers=headers, json=class_obj, timeout=10)
    if create_resp.status_code not in (200, 201, 202):
        raise RuntimeError(f"Failed to create class '{class_name}': {create_resp.status_code} {create_resp.text}")

    print(f"Created class '{class_name}' with external vectors (dim={vector_dim}) via REST.")


def _try_batch_endpoint_with_methods(batch_url: str, payload: dict, headers: dict, methods: List[str]):
    """
    Try a list of HTTP methods against batch_url until one succeeds.
    Returns (method_used, response) on success, otherwise raises RuntimeError with last response.
    """
    last_resp = None
    for method in methods:
        try:
            if method.upper() == "POST":
                resp = requests.post(batch_url, headers=headers, json=payload, timeout=60)
            elif method.upper() == "PUT":
                resp = requests.put(batch_url, headers=headers, json=payload, timeout=60)
            elif method.upper() == "PATCH":
                resp = requests.patch(batch_url, headers=headers, json=payload, timeout=60)
            else:
                # try generic request
                resp = requests.request(method.upper(), batch_url, headers=headers, json=payload, timeout=60)
        except Exception as exc:
            last_resp = exc
            continue

        if resp.status_code in (200, 201, 202):
            return method.upper(), resp
        # save last response for error reporting
        last_resp = resp

        # if server explicitly rejects method 405, try the next method
        if resp.status_code == 405:
            continue
        # other 4xx/5xx may be fatal; still try other endpoints/methods but keep last response
    raise RuntimeError(f"Batch upload attempts failed. Last response: {getattr(last_resp, 'status_code', str(last_resp))} {getattr(last_resp, 'text', str(last_resp))}")


def upload_to_weaviate_rest(weaviate_url: str, class_name: str, chunks: List[str], vectors, batch_size=64, source_label=None, api_key: str | None = None):
    """
    Upload chunks and vectors to Weaviate using REST batch endpoint with method/path fallbacks.
    """
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must be same length")

    base = weaviate_url.rstrip("/")
    candidate_endpoints = [
        f"{base}/v1/objects/batch",
        f"{base}/v1/batch/objects",
        f"{base}/v1/objects"
    ]
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-OpenAI-Api-Key"] = api_key

    total = len(chunks)
    sent = 0
    num_batches = math.ceil(total / batch_size)
    for b in range(num_batches):
        start = b * batch_size
        end = min(start + batch_size, total)
        objs = []
        for text, vec in zip(chunks[start:end], vectors[start:end]):
            try:
                vector_for_weaviate = vec.tolist()
            except Exception:
                vector_for_weaviate = list(vec)
            props = {"text": text}
            if source_label:
                props["source"] = source_label
            objs.append({
                "class": class_name,
                "properties": props,
                "vector": vector_for_weaviate,
            })
        payload = {"objects": objs}

        last_error = None
        # try the candidate endpoints with a few common methods; stop on first success
        for endpoint in candidate_endpoints:
            try:
                method_used, resp = _try_batch_endpoint_with_methods(endpoint, payload, headers, methods=["POST", "PUT"])
                print(f"Uploaded batch {b+1}/{num_batches} to {endpoint} using {method_used} — objects {start + 1}..{end}")
                sent += len(objs)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                # try next endpoint
                continue

        if last_error:
            # none of the endpoints/methods worked for this batch
            raise RuntimeError(f"REST batch upload failed for batch {b+1}/{num_batches}: {last_error}")

        time.sleep(0.1)

    print(f"Uploaded total {sent} objects to class '{class_name}' via REST batch.")


# ---- Main pipeline ----
def ingest_pdf_to_weaviate(
    pdf_path: str,
    weaviate_url: str = WEAVIATE_URL,
    weaviate_api_key: str | None = WEAVIATE_API_KEY,
    class_name: str = COLLECTION_CLASS,
):
    print("1) Extracting text from PDF...")
    pages = extract_text_from_pdf(pdf_path)
    print(f"   extracted {len(pages)} pages")

    print("2) Slicing text into chunks...")
    chunks = slice_texts(pages)
    print(f"   created {len(chunks)} chunks")

    if not chunks:
        print("No text chunks to process. Exiting.")
        return

    print("3) Generating numeric vectors for chunks...")
    vectors = get_vectors(chunks)
    try:
        dim = vectors.shape[1]
    except Exception:
        dim = len(vectors[0]) if vectors else 0
    print(f"   vector dimension: {dim}")

    print("4) Connecting to Weaviate (v4 client)...")
    try:
        client = get_weaviate_client(weaviate_url, weaviate_api_key)
    except Exception as exc:
        print("Failed to create Weaviate client:", exc)
        return

    # basic connectivity check
    try:
        ready = client.is_ready()
        if not ready:
            print("Weaviate client is not ready (is_ready returned False).")
            client.close()
            return
    except Exception as exc:
        print("Error connecting to Weaviate:", exc)
        try:
            client.close()
        except Exception:
            pass
        return

    print("5) Ensuring schema/class exists (via REST)...")
    try:
        ensure_schema_via_rest(weaviate_url, class_name, dim, api_key=weaviate_api_key)
    except Exception as exc:
        print("Failed to ensure schema via REST:", exc)
        try:
            client.close()
        except Exception:
            pass
        return

    print("6) Uploading chunks and vectors (via REST batch) ...")
    try:
        upload_to_weaviate_rest(weaviate_url, class_name, chunks, vectors, batch_size=64, source_label=os.path.basename(pdf_path), api_key=weaviate_api_key)
    except Exception as exc:
        print("Error uploading objects to Weaviate (REST):", exc)
        try:
            client.close()
        except Exception:
            pass
        return

    try:
        client.close()
    except Exception:
        pass

    print("Done. Data is available in Weaviate.")


# ---- CLI entrypoint ----
if __name__ == "__main__":
    ingest_pdf_to_weaviate(PDF_PATH)
