import os
import sys
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass


from pipeline_service import process_document, PROCESSED_DIR, UPLOADS_DIR
from dedup.duplicate_detector import _load_registry

def populate():
    registry = _load_registry()
    print(f"Loaded {len(registry)} documents from registry.")
    
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    for doc in registry:
        doc_id = doc["document_id"]
        filename = doc["document_name"]
        stored_path = doc.get("stored_path")
        
        target_json = os.path.join(PROCESSED_DIR, f"{doc_id}.json")
        if os.path.exists(target_json):
            print(f"Already exists: {filename}")
            continue
            
        if not stored_path:
            print(f"No stored path for: {filename}")
            continue
            
        # Resolve paths dynamically to handle archived/moved folders
        base_name = os.path.basename(stored_path)
        actual_path = os.path.join(UPLOADS_DIR, base_name)
        
        if not os.path.exists(actual_path):
            print(f"File not found on disk: {actual_path}")
            continue
            
        print(f"Processing: {filename}...")
        try:
            with open(actual_path, "rb") as fp:
                file_bytes = fp.read()
            
            result = process_document(
                filename=filename,
                file_bytes=file_bytes,
                chunking_strategies=["fixed_size", "recursive", "semantic"],
                document_id=doc_id,
                save_file=False
            )
            
            with open(target_json, "w", encoding="utf-8") as fp:
                json.dump(result, fp, indent=2, ensure_ascii=False)
                
            print(f"  Saved processed json: {filename}")
        except Exception as e:
            print(f"  Error processing {filename}: {e}")

if __name__ == "__main__":
    populate()
