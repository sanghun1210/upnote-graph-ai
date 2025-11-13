#!/usr/bin/env python3
"""
UpNote 텍스트 추출 스크립트

S3에서 Markdown, PDF, PPTX, DOCX 파일을 읽어서 텍스트를 추출하고
로컬 및 S3에 저장합니다.
"""

import os
import sys
import json
import boto3
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import io
import hashlib

# PDF 추출
try:
    import pypdf
except ImportError:
    print("Warning: pypdf not installed. Install with: pip install pypdf")
    pypdf = None

# PPTX 추출
try:
    from pptx import Presentation
except ImportError:
    print("Warning: python-pptx not installed. Install with: pip install python-pptx")
    Presentation = None

# DOCX 추출
try:
    from docx import Document
except ImportError:
    print("Warning: python-docx not installed. Install with: pip install python-docx")
    Document = None

# 환경 변수 로드
from dotenv import load_dotenv
load_dotenv()

# AWS 설정
S3_BUCKET = os.getenv('S3_BUCKET', 'upnote-knowledge-lake-767397789722')
AWS_REGION = os.getenv('AWS_REGION', 'ap-northeast-2')

# 로컬 경로
DATA_DIR = Path(__file__).parent.parent / 'data'
TEXTS_DIR = DATA_DIR / 'texts'
TEXTS_DIR.mkdir(parents=True, exist_ok=True)


class TextExtractor:
    """텍스트 추출기"""

    def __init__(self, bucket_name: str):
        self.s3 = boto3.client('s3', region_name=AWS_REGION)
        self.bucket = bucket_name
        self.extracted_count = 0
        self.failed_count = 0

    @staticmethod
    def _sanitize_filename(filename: str, max_length: int = 200) -> str:
        """
        파일명을 파일 시스템에 안전하게 만듦

        Args:
            filename: 원본 파일명
            max_length: 최대 길이

        Returns:
            안전한 파일명
        """
        # 파일명이 너무 길면 truncate + hash suffix
        if len(filename) > max_length:
            # 파일명의 MD5 해시 (8자)
            hash_suffix = hashlib.md5(filename.encode()).hexdigest()[:8]

            # 확장자 추출
            ext = Path(filename).suffix

            # 파일명 truncate (확장자 제외)
            stem = Path(filename).stem
            max_stem_length = max_length - len(ext) - len(hash_suffix) - 1  # -1 for underscore

            if max_stem_length > 0:
                safe_stem = stem[:max_stem_length]
            else:
                # 너무 짧으면 hash만 사용
                safe_stem = hash_suffix
                hash_suffix = ""

            if hash_suffix:
                safe_filename = f"{safe_stem}_{hash_suffix}{ext}"
            else:
                safe_filename = f"{safe_stem}{ext}"

            return safe_filename

        return filename

    def extract_pdf(self, s3_key: str) -> Optional[Dict]:
        """PDF에서 텍스트 추출"""
        if pypdf is None:
            print(f"⚠ Skipping PDF (pypdf not installed): {s3_key}")
            return None

        try:
            # S3에서 파일 읽기
            obj = self.s3.get_object(Bucket=self.bucket, Key=s3_key)
            pdf_file = io.BytesIO(obj['Body'].read())

            # PDF 읽기
            reader = pypdf.PdfReader(pdf_file)

            # 텍스트 추출
            text = ""
            for page_num, page in enumerate(reader.pages, 1):
                text += f"\n{'='*60}\n"
                text += f"Page {page_num}\n"
                text += f"{'='*60}\n\n"
                page_text = page.extract_text()
                if page_text:
                    text += page_text

            return {
                "file_id": Path(s3_key).stem,
                "filename": Path(s3_key).name,
                "s3_key": s3_key,
                "type": "pdf",
                "page_count": len(reader.pages),
                "text": text,
                "metadata": {
                    "size": obj['ContentLength'],
                    "last_modified": obj['LastModified'].isoformat(),
                    "extracted_at": datetime.now().isoformat()
                }
            }
        except Exception as e:
            print(f"✗ Failed to extract PDF {s3_key}: {e}")
            return None

    def extract_pptx(self, s3_key: str) -> Optional[Dict]:
        """PPTX에서 텍스트 추출"""
        if Presentation is None:
            print(f"⚠ Skipping PPTX (python-pptx not installed): {s3_key}")
            return None

        try:
            # S3에서 파일 읽기
            obj = self.s3.get_object(Bucket=self.bucket, Key=s3_key)
            pptx_file = io.BytesIO(obj['Body'].read())

            # PPTX 읽기
            prs = Presentation(pptx_file)

            # 텍스트 추출
            text = ""
            for slide_num, slide in enumerate(prs.slides, 1):
                text += f"\n{'='*60}\n"
                text += f"Slide {slide_num}\n"
                text += f"{'='*60}\n\n"

                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text:
                        text += shape.text + "\n"

            return {
                "file_id": Path(s3_key).stem,
                "filename": Path(s3_key).name,
                "s3_key": s3_key,
                "type": "pptx",
                "slide_count": len(prs.slides),
                "text": text,
                "metadata": {
                    "size": obj['ContentLength'],
                    "last_modified": obj['LastModified'].isoformat(),
                    "extracted_at": datetime.now().isoformat()
                }
            }
        except Exception as e:
            print(f"✗ Failed to extract PPTX {s3_key}: {e}")
            return None

    def extract_docx(self, s3_key: str) -> Optional[Dict]:
        """DOCX에서 텍스트 추출"""
        if Document is None:
            print(f"⚠ Skipping DOCX (python-docx not installed): {s3_key}")
            return None

        try:
            # S3에서 파일 읽기
            obj = self.s3.get_object(Bucket=self.bucket, Key=s3_key)
            docx_file = io.BytesIO(obj['Body'].read())

            # DOCX 읽기
            doc = Document(docx_file)

            # 텍스트 추출
            text = ""
            for para in doc.paragraphs:
                if para.text:
                    text += para.text + "\n"

            return {
                "file_id": Path(s3_key).stem,
                "filename": Path(s3_key).name,
                "s3_key": s3_key,
                "type": "docx",
                "paragraph_count": len(doc.paragraphs),
                "text": text,
                "metadata": {
                    "size": obj['ContentLength'],
                    "last_modified": obj['LastModified'].isoformat(),
                    "extracted_at": datetime.now().isoformat()
                }
            }
        except Exception as e:
            print(f"✗ Failed to extract DOCX {s3_key}: {e}")
            return None

    def extract_md(self, s3_key: str) -> Optional[Dict]:
        """Markdown에서 텍스트 추출 (이미 텍스트이므로 바로 읽기)"""
        try:
            # S3에서 파일 읽기
            obj = self.s3.get_object(Bucket=self.bucket, Key=s3_key)
            text = obj['Body'].read().decode('utf-8')

            return {
                "file_id": Path(s3_key).stem,
                "filename": Path(s3_key).name,
                "s3_key": s3_key,
                "type": "markdown",
                "text": text,
                "metadata": {
                    "size": obj['ContentLength'],
                    "last_modified": obj['LastModified'].isoformat(),
                    "extracted_at": datetime.now().isoformat()
                }
            }
        except Exception as e:
            print(f"✗ Failed to extract Markdown {s3_key}: {e}")
            return None

    def list_files(self, prefixes: List[str] = None) -> List[str]:
        """S3에서 파일 목록 가져오기"""
        if prefixes is None:
            prefixes = ['', 'Files/']  # 루트 + Files/ 폴더

        print(f"\n📂 Listing files in s3://{self.bucket}/")

        paginator = self.s3.get_paginator('list_objects_v2')
        files = []

        for prefix in prefixes:
            print(f"  Scanning: {prefix or '(root)'}")
            pages = paginator.paginate(Bucket=self.bucket, Prefix=prefix)

            for page in pages:
                for obj in page.get('Contents', []):
                    key = obj['Key']

                    # 디렉토리 자체는 제외
                    if key.endswith('/'):
                        continue

                    # 02-texts/ 폴더는 제외 (이미 처리된 결과물)
                    if key.startswith('02-texts/') or key.startswith('03-chunks/') or key.startswith('04-embeddings/'):
                        continue

                    ext = Path(key).suffix.lower()
                    if ext in ['.md', '.pdf', '.pptx', '.docx']:
                        files.append(key)

        print(f"✓ Found {len(files)} files")

        # 파일 타입별 카운트 출력
        by_type = {}
        for f in files:
            ext = Path(f).suffix.lower()[1:]  # .md -> md
            by_type[ext] = by_type.get(ext, 0) + 1

        print(f"  By type: {dict(sorted(by_type.items()))}")

        return files

    def extract_file(self, s3_key: str) -> Optional[Dict]:
        """파일 타입에 따라 텍스트 추출"""
        ext = Path(s3_key).suffix.lower()

        if ext == '.md':
            return self.extract_md(s3_key)
        elif ext == '.pdf':
            return self.extract_pdf(s3_key)
        elif ext == '.pptx':
            return self.extract_pptx(s3_key)
        elif ext == '.docx':
            return self.extract_docx(s3_key)
        else:
            print(f"⚠ Unsupported file type: {s3_key}")
            return None

    def save_text_local(self, result: Dict) -> None:
        """로컬에 텍스트 파일 저장"""
        file_id = result['file_id']
        # 파일명 sanitize (파일 시스템 제한 대응)
        safe_filename = self._sanitize_filename(f"{file_id}.md")
        text_file = TEXTS_DIR / safe_filename

        # Markdown 형식으로 저장
        content = f"# {result['filename']}\n\n"
        content += f"**Type:** {result['type']}\n"
        content += f"**Source:** `{result['s3_key']}`\n"
        content += f"**Extracted:** {result['metadata']['extracted_at']}\n\n"
        content += "---\n\n"
        content += result['text']

        text_file.write_text(content, encoding='utf-8')

    def save_text_s3(self, result: Dict) -> None:
        """S3에 텍스트 파일 저장"""
        file_id = result['file_id']
        # 파일명 sanitize (S3는 제한이 덜하지만 일관성을 위해)
        safe_filename = self._sanitize_filename(f"{file_id}.md")
        s3_key = f"02-texts/{safe_filename}"

        # Markdown 형식으로 저장
        content = f"# {result['filename']}\n\n"
        content += f"**Type:** {result['type']}\n"
        content += f"**Source:** `{result['s3_key']}`\n"
        content += f"**Extracted:** {result['metadata']['extracted_at']}\n\n"
        content += "---\n\n"
        content += result['text']

        self.s3.put_object(
            Bucket=self.bucket,
            Key=s3_key,
            Body=content.encode('utf-8'),
            ContentType='text/markdown'
        )

    def run(self, limit: Optional[int] = None, save_to_s3: bool = True) -> List[Dict]:
        """전체 파이프라인 실행"""
        print(f"\n🚀 Starting text extraction from S3 bucket: {self.bucket}")
        print(f"{'='*60}\n")

        # 파일 목록 가져오기
        files = self.list_files()

        if limit:
            files = files[:limit]
            print(f"⚠ Limiting to first {limit} files")

        # 텍스트 추출
        extracted_texts = []

        for i, s3_key in enumerate(files, 1):
            print(f"\n[{i}/{len(files)}] Processing: {Path(s3_key).name}")

            result = self.extract_file(s3_key)

            if result:
                # 로컬 저장
                self.save_text_local(result)

                # S3 저장 (옵션)
                if save_to_s3:
                    self.save_text_s3(result)

                extracted_texts.append(result)
                self.extracted_count += 1

                # 텍스트 길이 출력
                text_len = len(result['text'])
                print(f"  ✓ Extracted {text_len:,} characters")
            else:
                self.failed_count += 1

        # 메타데이터 저장
        self._save_metadata(extracted_texts, save_to_s3)

        # 요약 출력
        self._print_summary(extracted_texts)

        return extracted_texts

    def _save_metadata(self, extracted_texts: List[Dict], save_to_s3: bool) -> None:
        """메타데이터 저장"""
        metadata = {
            "extracted_at": datetime.now().isoformat(),
            "total_files": len(extracted_texts),
            "files": [
                {
                    "file_id": item['file_id'],
                    "filename": item['filename'],
                    "s3_key": item['s3_key'],
                    "type": item['type'],
                    "text_length": len(item['text']),
                    "metadata": item['metadata']
                }
                for item in extracted_texts
            ]
        }

        # 로컬 저장
        metadata_file = TEXTS_DIR / 'metadata.json'
        metadata_file.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding='utf-8'
        )
        print(f"\n✓ Saved metadata to {metadata_file}")

        # S3 저장
        if save_to_s3:
            self.s3.put_object(
                Bucket=self.bucket,
                Key='02-texts/metadata.json',
                Body=json.dumps(metadata, indent=2, ensure_ascii=False).encode('utf-8'),
                ContentType='application/json'
            )
            print(f"✓ Saved metadata to s3://{self.bucket}/02-texts/metadata.json")

    def _print_summary(self, extracted_texts: List[Dict]) -> None:
        """요약 출력"""
        print(f"\n{'='*60}")
        print("📊 EXTRACTION SUMMARY")
        print(f"{'='*60}\n")

        print(f"Total files processed: {self.extracted_count + self.failed_count}")
        print(f"  ✓ Successfully extracted: {self.extracted_count}")
        print(f"  ✗ Failed: {self.failed_count}")

        if extracted_texts:
            total_chars = sum(len(item['text']) for item in extracted_texts)
            avg_chars = total_chars / len(extracted_texts)

            print(f"\nText statistics:")
            print(f"  Total characters: {total_chars:,}")
            print(f"  Average characters per file: {avg_chars:,.0f}")

            # 파일 타입별 통계
            type_counts = {}
            for item in extracted_texts:
                file_type = item['type']
                type_counts[file_type] = type_counts.get(file_type, 0) + 1

            print(f"\nBy file type:")
            for file_type, count in sorted(type_counts.items()):
                print(f"  {file_type.upper()}: {count} files")

        print(f"\n{'='*60}\n")


def main():
    """메인 함수"""
    import argparse

    parser = argparse.ArgumentParser(description='Extract text from UpNote files in S3')
    parser.add_argument('--limit', type=int, help='Limit number of files to process')
    parser.add_argument('--no-s3', action='store_true', help='Do not save to S3 (local only)')

    args = parser.parse_args()

    try:
        extractor = TextExtractor(S3_BUCKET)
        extractor.run(limit=args.limit, save_to_s3=not args.no_s3)

        print("✅ Text extraction completed successfully!")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
