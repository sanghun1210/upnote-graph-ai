"""
MCP Server Implementation

Model Context Protocol 서버 구현
"""

from typing import Dict, Any, List, Optional
from ..rag.retriever import RAGRetriever


class MCPServer:
    """MCP 프로토콜 서버"""

    def __init__(self, retriever: Optional[RAGRetriever] = None):
        self.retriever = retriever
        self.server_info = {
            "name": "upnote-rag-server",
            "version": "0.1.0",
            "protocolVersion": "2024-11-05"
        }

    async def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        MCP 요청 처리

        Args:
            request: MCP 요청 메시지

        Returns:
            MCP 응답 메시지
        """
        method = request.get("method")
        params = request.get("params", {})

        # 메서드 라우팅
        if method == "initialize":
            return await self.handle_initialize(params)
        elif method == "tools/list":
            return await self.handle_tools_list()
        elif method == "tools/call":
            return await self.handle_tools_call(params)
        elif method == "resources/list":
            return await self.handle_resources_list()
        elif method == "resources/read":
            return await self.handle_resources_read(params)
        elif method == "prompts/list":
            return await self.handle_prompts_list()
        else:
            return {
                "error": {
                    "code": -32601,
                    "message": f"Method not found: {method}"
                }
            }

    async def handle_initialize(self, params: Dict) -> Dict:
        """Initialize 메서드"""
        return {
            "protocolVersion": self.server_info["protocolVersion"],
            "capabilities": {
                "tools": {},
                "resources": {},
                "prompts": {}
            },
            "serverInfo": {
                "name": self.server_info["name"],
                "version": self.server_info["version"]
            }
        }

    async def handle_tools_list(self) -> Dict:
        """사용 가능한 도구 목록 반환"""
        return {
            "tools": [
                {
                    "name": "search_notes",
                    "description": "UpNote에서 관련 노트를 검색합니다. 질문이나 키워드를 입력하면 관련된 노트를 찾아줍니다.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "검색 쿼리 (질문, 키워드 등)"
                            },
                            "top_k": {
                                "type": "integer",
                                "description": "반환할 결과 개수 (기본값: 5)",
                                "default": 5
                            }
                        },
                        "required": ["query"]
                    }
                },
                {
                    "name": "get_note_content",
                    "description": "특정 노트의 전체 내용을 가져옵니다.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "file_id": {
                                "type": "string",
                                "description": "노트 파일 ID"
                            }
                        },
                        "required": ["file_id"]
                    }
                },
                {
                    "name": "list_all_notes",
                    "description": "모든 노트 파일 목록을 가져옵니다.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {}
                    }
                },
                {
                    "name": "get_index_stats",
                    "description": "RAG 인덱스 통계 정보를 가져옵니다.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {}
                    }
                }
            ]
        }

    async def handle_tools_call(self, params: Dict) -> Dict:
        """도구 실행"""
        if not self.retriever:
            return {
                "error": {
                    "code": -32603,
                    "message": "RAG retriever not initialized"
                }
            }

        tool_name = params.get("name")
        arguments = params.get("arguments", {})

        try:
            if tool_name == "search_notes":
                return await self.tool_search_notes(**arguments)
            elif tool_name == "get_note_content":
                return await self.tool_get_note_content(**arguments)
            elif tool_name == "list_all_notes":
                return await self.tool_list_all_notes()
            elif tool_name == "get_index_stats":
                return await self.tool_get_index_stats()
            else:
                return {
                    "error": {
                        "code": -32602,
                        "message": f"Unknown tool: {tool_name}"
                    }
                }
        except Exception as e:
            return {
                "error": {
                    "code": -32603,
                    "message": f"Tool execution failed: {str(e)}"
                }
            }

    async def tool_search_notes(self, query: str, top_k: int = 5) -> Dict:
        """노트 검색 도구"""
        results = await self.retriever.search(query, top_k)

        if not results:
            return {
                "content": [
                    {
                        "type": "text",
                        "text": f"'{query}'에 대한 검색 결과가 없습니다."
                    }
                ]
            }

        # 결과 포맷팅
        response_text = f"**검색 결과: '{query}'**\n\n"
        response_text += f"총 {len(results)}개의 관련 노트를 찾았습니다.\n\n"
        response_text += "---\n\n"

        for i, result in enumerate(results, 1):
            filename = result.get('filename', 'Unknown')
            score = result.get('score', 0)
            text = result.get('text', '')
            chunk_pos = result.get('metadata', {}).get('chunk_position', '')

            response_text += f"### {i}. {filename}\n\n"
            response_text += f"**관련도:** {score:.2%} | **위치:** {chunk_pos}\n\n"

            # 텍스트 미리보기 (처음 300자)
            preview = text[:300]
            if len(text) > 300:
                preview += "..."

            response_text += f"{preview}\n\n"
            response_text += f"**파일 ID:** `{result.get('file_id')}`\n\n"
            response_text += "---\n\n"

        return {
            "content": [
                {
                    "type": "text",
                    "text": response_text
                }
            ]
        }

    async def tool_get_note_content(self, file_id: str) -> Dict:
        """노트 전체 내용 조회 도구"""
        doc = await self.retriever.get_full_document(file_id)

        if "error" in doc:
            return {
                "content": [
                    {
                        "type": "text",
                        "text": f"❌ {doc['error']}"
                    }
                ]
            }

        # 포맷팅
        response_text = f"# {doc['filename']}\n\n"
        response_text += f"**파일 타입:** {doc['file_type']}\n"
        response_text += f"**소스:** `{doc['source']}`\n"
        response_text += f"**청크 수:** {doc['total_chunks']}\n\n"
        response_text += "---\n\n"
        response_text += doc['text']

        return {
            "content": [
                {
                    "type": "text",
                    "text": response_text
                }
            ]
        }

    async def tool_list_all_notes(self) -> Dict:
        """모든 노트 목록 조회 도구"""
        files = await self.retriever.list_all_files()

        response_text = f"**전체 노트 목록**\n\n"
        response_text += f"총 {len(files)}개의 노트 파일이 있습니다.\n\n"
        response_text += "---\n\n"

        # 파일 타입별로 그룹화
        by_type = {}
        for file in files:
            file_type = file.get('file_type', 'unknown')
            if file_type not in by_type:
                by_type[file_type] = []
            by_type[file_type].append(file)

        # 타입별로 출력
        for file_type, type_files in sorted(by_type.items()):
            response_text += f"### {file_type.upper()} 파일 ({len(type_files)}개)\n\n"

            for file in sorted(type_files, key=lambda x: x.get('filename', '')):
                filename = file.get('filename', 'Unknown')
                file_id = file.get('file_id')
                chunk_count = file.get('chunk_count', 0)

                response_text += f"- **{filename}**\n"
                response_text += f"  - ID: `{file_id}`\n"
                response_text += f"  - 청크 수: {chunk_count}\n\n"

            response_text += "\n"

        return {
            "content": [
                {
                    "type": "text",
                    "text": response_text
                }
            ]
        }

    async def tool_get_index_stats(self) -> Dict:
        """인덱스 통계 조회 도구"""
        stats = self.retriever.get_stats()

        response_text = "**RAG 인덱스 통계**\n\n"
        response_text += f"- 총 벡터 수: {stats['total_vectors']:,}\n"
        response_text += f"- 총 청크 수: {stats['total_chunks']:,}\n"
        response_text += f"- 임베딩 차원: {stats['index_dimension']}\n"
        response_text += f"- 임베딩 모델: {stats['embedding_model']}\n"
        response_text += f"- Bedrock 사용: {'예' if stats['use_bedrock'] else '아니오'}\n"

        return {
            "content": [
                {
                    "type": "text",
                    "text": response_text
                }
            ]
        }

    async def handle_resources_list(self) -> Dict:
        """리소스 목록 (추후 구현)"""
        return {
            "resources": []
        }

    async def handle_resources_read(self, params: Dict) -> Dict:
        """리소스 읽기 (추후 구현)"""
        return {
            "contents": []
        }

    async def handle_prompts_list(self) -> Dict:
        """프롬프트 목록 (추후 구현)"""
        return {
            "prompts": []
        }
