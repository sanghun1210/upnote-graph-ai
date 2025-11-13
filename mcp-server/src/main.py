"""
UpNote RAG MCP Server

FastAPI 기반 MCP 서버
로컬 stdio 및 HTTP/SSE 모두 지원
"""

import os
import sys
import json
import asyncio
from pathlib import Path
from typing import Dict, Any, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel

# 환경 변수 로드
from dotenv import load_dotenv
load_dotenv()

# 로컬 모듈
from .mcp.server import MCPServer
from .rag.retriever import RAGRetriever


# 전역 변수
retriever: Optional[RAGRetriever] = None
mcp_server: Optional[MCPServer] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """앱 시작/종료 시 실행"""
    global retriever, mcp_server

    print("\n🚀 Starting UpNote RAG MCP Server...")
    print("="*60)

    # 인덱스 경로 설정
    data_dir = Path(__file__).parent.parent.parent / 'data'
    index_path = data_dir / 'index' / 'upnote.index'
    metadata_path = data_dir / 'index' / 'metadata.json'

    # RAG Retriever 초기화
    try:
        if index_path.exists() and metadata_path.exists():
            print(f"\n📂 Loading index from local files...")
            retriever = RAGRetriever(
                index_path=str(index_path),
                metadata_path=str(metadata_path),
                use_bedrock=False  # 로컬 모델 사용
            )
            print("✓ RAG Retriever initialized")
        else:
            print(f"\n⚠ Index files not found at {index_path}")
            print("Please run scripts to build the index first:")
            print("  1. python scripts/01_extract_texts.py")
            print("  2. python scripts/02_chunk_documents.py")
            print("  3. python scripts/03_generate_embeddings.py")
            print("  4. python scripts/04_build_faiss_index.py")

    except Exception as e:
        print(f"\n❌ Failed to initialize RAG Retriever: {e}")
        retriever = None

    # MCP Server 초기화
    mcp_server = MCPServer(retriever=retriever)
    print("✓ MCP Server initialized")

    print("\n" + "="*60)
    print("✅ Server ready!")
    print("="*60 + "\n")

    yield

    # 종료 시 정리
    print("\n👋 Shutting down...")


# FastAPI 앱 생성
app = FastAPI(
    title="UpNote RAG MCP Server",
    description="Model Context Protocol server for UpNote knowledge base",
    version="0.1.0",
    lifespan=lifespan
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic 모델
class MCPRequest(BaseModel):
    """MCP 요청 모델"""
    jsonrpc: str = "2.0"
    id: Optional[int] = None
    method: str
    params: Optional[Dict[str, Any]] = None


class MCPResponse(BaseModel):
    """MCP 응답 모델"""
    jsonrpc: str = "2.0"
    id: Optional[int] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None


# Health Check
@app.get("/health")
async def health_check():
    """헬스 체크 엔드포인트"""
    if retriever:
        stats = retriever.get_stats()
        return {
            "status": "healthy",
            "retriever": "initialized",
            "index_stats": stats
        }
    else:
        return {
            "status": "degraded",
            "retriever": "not_initialized",
            "message": "Index not loaded"
        }


# MCP Endpoints

@app.post("/mcp")
async def mcp_endpoint(request: MCPRequest):
    """
    MCP 메시지 처리 (HTTP POST)

    Claude Desktop HTTP transport용
    """
    if not mcp_server:
        raise HTTPException(500, "MCP Server not initialized")

    request_dict = {
        "jsonrpc": request.jsonrpc,
        "id": request.id,
        "method": request.method,
        "params": request.params or {}
    }

    # MCP 서버에서 처리
    result = await mcp_server.handle_request(request_dict)

    return MCPResponse(
        jsonrpc="2.0",
        id=request.id,
        result=result if "error" not in result else None,
        error=result.get("error")
    )


@app.post("/sse")
async def sse_endpoint(x_api_key: str = Header(None)):
    """
    SSE 엔드포인트 (향후 ECS 배포용)

    현재는 기본 구현만 제공
    """
    # API 키 검증 (선택)
    expected_key = os.getenv("MCP_API_KEY", "local-dev-key")
    if x_api_key and x_api_key != expected_key:
        raise HTTPException(401, "Invalid API key")

    async def event_generator():
        """SSE 이벤트 생성"""
        # 초기화 메시지
        yield {
            "event": "message",
            "data": json.dumps({
                "type": "server_info",
                "server": "upnote-rag-mcp",
                "version": "0.1.0"
            })
        }

        # 실제 구현은 MCP SDK 사용 시 추가
        # 현재는 플레이스홀더

    return EventSourceResponse(event_generator())


# 개발용: stdin/stdout MCP 서버
async def stdio_server():
    """
    Stdio 기반 MCP 서버

    Claude Desktop stdio transport용
    """
    global mcp_server

    print("🔧 Running in stdio mode", file=sys.stderr)

    # 인덱스 로드
    data_dir = Path(__file__).parent.parent.parent / 'data'
    index_path = data_dir / 'index' / 'upnote.index'
    metadata_path = data_dir / 'index' / 'metadata.json'

    if index_path.exists() and metadata_path.exists():
        retriever = RAGRetriever(
            index_path=str(index_path),
            metadata_path=str(metadata_path),
            use_bedrock=False
        )
        mcp_server = MCPServer(retriever=retriever)
        print("✓ MCP Server initialized", file=sys.stderr)
    else:
        print("❌ Index not found", file=sys.stderr)
        sys.exit(1)

    # stdin에서 메시지 읽기
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break

            request = json.loads(line)
            result = await mcp_server.handle_request(request)

            # stdout으로 응답
            response = {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "result": result if "error" not in result else None,
                "error": result.get("error")
            }

            print(json.dumps(response), flush=True)

        except json.JSONDecodeError as e:
            print(f"Invalid JSON: {e}", file=sys.stderr)
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)


# 메인 실행
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="UpNote RAG MCP Server")
    parser.add_argument(
        "--mode",
        choices=["http", "stdio"],
        default="http",
        help="Server mode (default: http)"
    )
    parser.add_argument(
        "--host",
        default=os.getenv("MCP_SERVER_HOST", "0.0.0.0"),
        help="HTTP server host"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("MCP_SERVER_PORT", 8000)),
        help="HTTP server port"
    )

    args = parser.parse_args()

    if args.mode == "stdio":
        # Stdio 모드
        asyncio.run(stdio_server())
    else:
        # HTTP 모드
        import uvicorn
        uvicorn.run(
            "src.main:app",
            host=args.host,
            port=args.port,
            reload=True
        )
