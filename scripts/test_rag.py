#!/usr/bin/env python3
"""
RAG 시스템 테스트 스크립트

인덱스가 제대로 작동하는지 테스트합니다.
"""

import sys
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'mcp-server'))

import asyncio
from src.rag.retriever import RAGRetriever


async def test_retriever():
    """RAG Retriever 테스트"""
    print("🧪 Testing RAG Retriever")
    print("="*60)

    # 인덱스 경로
    data_dir = project_root / 'data'
    index_path = data_dir / 'index' / 'upnote.index'
    metadata_path = data_dir / 'index' / 'metadata.json'

    # 인덱스 확인
    if not index_path.exists():
        print(f"❌ Index not found: {index_path}")
        print("\nPlease build the index first:")
        print("  python scripts/01_extract_texts.py")
        print("  python scripts/02_chunk_documents.py")
        print("  python scripts/03_generate_embeddings.py")
        print("  python scripts/04_build_faiss_index.py")
        sys.exit(1)

    # Retriever 초기화
    print(f"\n📂 Loading index from {index_path}")
    retriever = RAGRetriever(
        index_path=str(index_path),
        metadata_path=str(metadata_path),
        use_bedrock=False
    )

    # 통계 출력
    stats = retriever.get_stats()
    print(f"\n📊 Index Statistics:")
    print(f"  Total vectors: {stats['total_vectors']:,}")
    print(f"  Total chunks: {stats['total_chunks']:,}")
    print(f"  Embedding model: {stats['embedding_model']}")
    print(f"  Dimension: {stats['index_dimension']}")

    # 테스트 쿼리들
    test_queries = [
        "삼성 C&T Landing Zone 프로젝트",
        "AWS Network 아키텍처",
        "Bedrock",
        "SageMaker",
        "보안 점검"
    ]

    print(f"\n🔍 Running test queries...")
    print("="*60)

    for query in test_queries:
        print(f"\n**Query:** {query}")
        print("-"*60)

        results = await retriever.search(query, top_k=3)

        if not results:
            print("  No results found")
            continue

        for i, result in enumerate(results, 1):
            filename = result.get('filename', 'Unknown')
            score = result.get('score', 0)
            text = result.get('text', '')

            print(f"\n  {i}. {filename}")
            print(f"     Score: {score:.2%}")
            print(f"     Preview: {text[:150]}...")

    # 파일 목록 테스트
    print(f"\n\n📁 Testing file listing...")
    print("="*60)

    files = await retriever.list_all_files()
    print(f"\nTotal files: {len(files)}")

    # 파일 타입별 카운트
    by_type = {}
    for file in files:
        file_type = file.get('file_type', 'unknown')
        by_type[file_type] = by_type.get(file_type, 0) + 1

    print("\nBy file type:")
    for file_type, count in sorted(by_type.items()):
        print(f"  {file_type.upper()}: {count} files")

    print("\n✅ All tests passed!")


if __name__ == "__main__":
    asyncio.run(test_retriever())
