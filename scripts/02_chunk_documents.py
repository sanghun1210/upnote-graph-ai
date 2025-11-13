#!/usr/bin/env python3
"""
문서 청킹 스크립트

추출된 텍스트를 작은 청크로 분할하여
임베딩 및 검색에 최적화합니다.
"""

import os
import sys
import json
import boto3
from pathlib import Path
from typing import List, Dict
from datetime import datetime
import re

from dotenv import load_dotenv
load_dotenv()

# AWS 설정
S3_BUCKET = os.getenv('S3_BUCKET', 'upnote-knowledge-lake-767397789722')
AWS_REGION = os.getenv('AWS_REGION', 'ap-northeast-2')

# 청킹 설정
CHUNK_SIZE = int(os.getenv('CHUNK_SIZE', 1000))  # 단어 수
CHUNK_OVERLAP = int(os.getenv('CHUNK_OVERLAP', 200))  # 겹치는 단어 수

# 로컬 경로
DATA_DIR = Path(__file__).parent.parent / 'data'
TEXTS_DIR = DATA_DIR / 'texts'
CHUNKS_DIR = DATA_DIR / 'chunks'
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)


class DocumentChunker:
    """문서 청킹 클래스"""

    def __init__(self, bucket_name: str, chunk_size: int, chunk_overlap: int):
        self.s3 = boto3.client('s3', region_name=AWS_REGION)
        self.bucket = bucket_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """
        텍스트를 겹치는 청크로 분할

        Args:
            text: 원본 텍스트
            chunk_size: 청크 크기 (단어 수)
            overlap: 겹치는 단어 수

        Returns:
            청크 리스트
        """
        # 텍스트를 단어로 분할
        words = text.split()

        if len(words) <= chunk_size:
            # 청크 크기보다 작으면 전체를 하나의 청크로
            return [text] if text.strip() else []

        chunks = []
        start = 0

        while start < len(words):
            # 청크 추출
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text = ' '.join(chunk_words)

            # 너무 짧은 청크는 제외 (최소 100단어)
            if len(chunk_words) >= 100 or (start == 0 and len(chunk_words) >= 50):
                chunks.append(chunk_text)

            # 다음 시작 위치 (겹침 고려)
            start += chunk_size - overlap

            # 마지막 청크에 도달했으면 종료
            if end >= len(words):
                break

        return chunks

    def extract_metadata_from_text(self, text: str) -> Dict:
        """
        텍스트에서 메타데이터 추출

        Markdown 헤더에서 파일 정보 추출
        """
        lines = text.split('\n')
        metadata = {}

        for line in lines[:10]:  # 처음 10줄만 확인
            if line.startswith('**Type:**'):
                metadata['type'] = line.replace('**Type:**', '').strip()
            elif line.startswith('**Source:**'):
                source = line.replace('**Source:**', '').strip('` ')
                metadata['source'] = source

        return metadata

    def chunk_document(self, file_id: str, text: str, metadata: Dict) -> List[Dict]:
        """
        단일 문서를 청크로 분할

        Args:
            file_id: 파일 ID
            text: 문서 텍스트
            metadata: 파일 메타데이터

        Returns:
            청크 정보 리스트
        """
        # Markdown 헤더 제거 (실제 내용만 청킹)
        # "---" 이후의 내용만 사용
        if '---' in text:
            parts = text.split('---', 2)
            if len(parts) >= 3:
                text = parts[2].strip()

        # 텍스트 청킹
        chunks = self.chunk_text(text, self.chunk_size, self.chunk_overlap)

        # 청크 정보 생성
        chunk_infos = []
        for i, chunk in enumerate(chunks):
            chunk_info = {
                "chunk_index": i,
                "file_id": file_id,
                "filename": metadata.get('filename', 'unknown'),
                "source": metadata.get('source', ''),
                "file_type": metadata.get('type', 'unknown'),
                "text": chunk,
                "word_count": len(chunk.split()),
                "char_count": len(chunk),
                "total_chunks": len(chunks),
                "metadata": {
                    "chunk_position": f"{i+1}/{len(chunks)}",
                    "extracted_at": metadata.get('extracted_at', ''),
                }
            }
            chunk_infos.append(chunk_info)

        return chunk_infos

    def load_texts_from_local(self) -> List[Dict]:
        """로컬에서 텍스트 파일 로드"""
        print(f"📂 Loading texts from {TEXTS_DIR}")

        # metadata.json 로드
        metadata_file = TEXTS_DIR / 'metadata.json'
        if not metadata_file.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {metadata_file}\n"
                "Please run 01_extract_texts.py first."
            )

        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        texts = []
        for file_info in metadata['files']:
            file_id = file_info['file_id']
            text_file = TEXTS_DIR / f"{file_id}.md"

            if text_file.exists():
                text = text_file.read_text(encoding='utf-8')
                texts.append({
                    'file_id': file_id,
                    'text': text,
                    'metadata': file_info
                })

        print(f"✓ Loaded {len(texts)} text files")
        return texts

    def run(self, save_to_s3: bool = True) -> List[Dict]:
        """전체 파이프라인 실행"""
        print(f"\n🚀 Starting document chunking")
        print(f"{'='*60}\n")
        print(f"Chunk size: {self.chunk_size} words")
        print(f"Chunk overlap: {self.chunk_overlap} words")
        print(f"{'='*60}\n")

        # 텍스트 로드
        texts = self.load_texts_from_local()

        # 청킹
        all_chunks = []
        chunk_id = 0

        for doc in texts:
            file_id = doc['file_id']
            filename = doc['metadata']['filename']

            print(f"Processing: {filename}")

            chunks = self.chunk_document(file_id, doc['text'], doc['metadata'])

            # chunk_id 할당
            for chunk in chunks:
                chunk['chunk_id'] = chunk_id
                all_chunks.append(chunk)
                chunk_id += 1

            print(f"  ✓ Created {len(chunks)} chunks")

        # 메타데이터 저장
        self._save_chunks(all_chunks, save_to_s3)

        # 요약 출력
        self._print_summary(all_chunks)

        return all_chunks

    def _save_chunks(self, chunks: List[Dict], save_to_s3: bool) -> None:
        """청크 저장"""
        # 로컬 저장
        chunks_file = CHUNKS_DIR / 'chunks.json'
        chunks_file.write_text(
            json.dumps(chunks, indent=2, ensure_ascii=False),
            encoding='utf-8'
        )
        print(f"\n✓ Saved chunks to {chunks_file}")

        # 통계 파일 저장
        stats = self._calculate_stats(chunks)
        stats_file = CHUNKS_DIR / 'stats.json'
        stats_file.write_text(
            json.dumps(stats, indent=2, ensure_ascii=False),
            encoding='utf-8'
        )
        print(f"✓ Saved statistics to {stats_file}")

        # S3 저장
        if save_to_s3:
            self.s3.put_object(
                Bucket=self.bucket,
                Key='03-chunks/chunks.json',
                Body=json.dumps(chunks, indent=2, ensure_ascii=False).encode('utf-8'),
                ContentType='application/json'
            )
            print(f"✓ Saved chunks to s3://{self.bucket}/03-chunks/chunks.json")

            self.s3.put_object(
                Bucket=self.bucket,
                Key='03-chunks/stats.json',
                Body=json.dumps(stats, indent=2, ensure_ascii=False).encode('utf-8'),
                ContentType='application/json'
            )

    def _calculate_stats(self, chunks: List[Dict]) -> Dict:
        """청크 통계 계산"""
        if not chunks:
            return {}

        word_counts = [c['word_count'] for c in chunks]
        char_counts = [c['char_count'] for c in chunks]

        # 파일별 청크 수
        file_chunk_counts = {}
        for chunk in chunks:
            file_id = chunk['file_id']
            file_chunk_counts[file_id] = file_chunk_counts.get(file_id, 0) + 1

        return {
            "generated_at": datetime.now().isoformat(),
            "total_chunks": len(chunks),
            "total_files": len(file_chunk_counts),
            "word_count_stats": {
                "min": min(word_counts),
                "max": max(word_counts),
                "avg": sum(word_counts) / len(word_counts),
                "total": sum(word_counts)
            },
            "char_count_stats": {
                "min": min(char_counts),
                "max": max(char_counts),
                "avg": sum(char_counts) / len(char_counts),
                "total": sum(char_counts)
            },
            "chunks_per_file": {
                "min": min(file_chunk_counts.values()),
                "max": max(file_chunk_counts.values()),
                "avg": sum(file_chunk_counts.values()) / len(file_chunk_counts)
            }
        }

    def _print_summary(self, chunks: List[Dict]) -> None:
        """요약 출력"""
        stats = self._calculate_stats(chunks)

        print(f"\n{'='*60}")
        print("📊 CHUNKING SUMMARY")
        print(f"{'='*60}\n")

        print(f"Total chunks: {stats['total_chunks']:,}")
        print(f"Total files: {stats['total_files']}")

        print(f"\nWord count statistics:")
        print(f"  Min: {stats['word_count_stats']['min']:,}")
        print(f"  Max: {stats['word_count_stats']['max']:,}")
        print(f"  Avg: {stats['word_count_stats']['avg']:,.0f}")
        print(f"  Total: {stats['word_count_stats']['total']:,}")

        print(f"\nChunks per file:")
        print(f"  Min: {stats['chunks_per_file']['min']:.0f}")
        print(f"  Max: {stats['chunks_per_file']['max']:.0f}")
        print(f"  Avg: {stats['chunks_per_file']['avg']:.1f}")

        print(f"\n{'='*60}\n")


def main():
    """메인 함수"""
    import argparse

    parser = argparse.ArgumentParser(description='Chunk documents for embedding')
    parser.add_argument('--chunk-size', type=int, default=CHUNK_SIZE,
                        help='Chunk size in words')
    parser.add_argument('--overlap', type=int, default=CHUNK_OVERLAP,
                        help='Overlap size in words')
    parser.add_argument('--no-s3', action='store_true',
                        help='Do not save to S3 (local only)')

    args = parser.parse_args()

    try:
        chunker = DocumentChunker(
            S3_BUCKET,
            args.chunk_size,
            args.overlap
        )
        chunker.run(save_to_s3=not args.no_s3)

        print("✅ Document chunking completed successfully!")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
