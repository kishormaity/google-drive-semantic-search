# drive_loader.py
import os
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from langchain_google_community import GoogleDriveLoader
from auth import authenticate_drive

def list_drive_files(user_id="default"):
    """List all files in Google Drive for the user."""
    print(f"Listing all files in Google Drive for user: {user_id}")
    
    try:
        creds = authenticate_drive(user_id)
        service = build('drive', 'v3', credentials=creds)
        
        # Get all files from all accessible locations
        all_files = []
        
        # 1. Personal Drive files (with pagination)
        try:
            page_token = None
            while True:
                personal_files = service.files().list(
                    pageSize=1000,
                    pageToken=page_token,
                    fields="nextPageToken, files(id, name, mimeType, parents, size, modifiedTime, webViewLink)"
                ).execute()
                all_files.extend(personal_files.get('files', []))
                page_token = personal_files.get('nextPageToken')
                if not page_token:
                    break
        except Exception as e:
            print(f"Error accessing personal drive: {e}")
        
        # 2. Shared Drive files (with pagination)
        try:
            shared_drives = service.drives().list(pageSize=100).execute()
            for drive in shared_drives.get('drives', []):
                try:
                    page_token = None
                    while True:
                        drive_files = service.files().list(
                            pageSize=1000,
                            pageToken=page_token,
                            corpora='drive',
                            driveId=drive['id'],
                            includeItemsFromAllDrives=True,
                            supportsAllDrives=True,
                            fields="nextPageToken, files(id, name, mimeType, parents, size, modifiedTime, webViewLink)"
                        ).execute()
                        all_files.extend(drive_files.get('files', []))
                        page_token = drive_files.get('nextPageToken')
                        if not page_token:
                            break
                except Exception as e:
                    print(f"Error accessing shared drive {drive['name']}: {e}")
        except Exception as e:
            print(f"Error listing shared drives: {e}")
        
        if not all_files:
            print("No files found in any accessible Google Drive location")
            return []
        
        # Filter for supported file types
        supported_types = [
            'application/vnd.google-apps.document',
            'application/vnd.google-apps.spreadsheet',
            'application/vnd.google-apps.presentation',
            'application/pdf',
            'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            'application/vnd.openxmlformats-officedocument.presentationml.presentation'
        ]
        
        supported_files = [f for f in all_files if f.get('mimeType') in supported_types]
        print(f"[DRIVE_LIST] total_discovered={len(all_files)}, supported={len(supported_files)}, unsupported={len(all_files) - len(supported_files)}")
        
        # Group files by type
        files_by_type = {}
        for file in supported_files:
            mime_type = file.get('mimeType', 'unknown')
            if mime_type not in files_by_type:
                files_by_type[mime_type] = []
            files_by_type[mime_type].append(file)
        
        # Print summary by file type
        print("\nFile Summary by Type:")
        for mime_type, files in files_by_type.items():
            type_name = mime_type.split('.')[-1].upper()
            print(f"  {type_name}: {len(files)} files")
            for file in files[:3]:  # Show first 3 files of each type
                print(f"    - {file.get('name', 'Unknown')}")
            if len(files) > 3:
                print(f"    ... and {len(files) - 3} more")
        
        # Group files by source (personal vs shared drives)
        personal_files = [f for f in supported_files if not f.get('parents') or 'drive' not in f.get('parents', [''])[0]]
        shared_files = [f for f in supported_files if f not in personal_files]
        
        print("\nFile Summary by Source:")
        print(f"  Personal Drive: {len(personal_files)} files")
        print(f"  Shared Drives: {len(shared_files)} files")
        
        print(f"\nSupported files for loading: {len(supported_files)}")
        
        if supported_files:
            print("Supported files:")
            for file in supported_files[:10]:  # Show first 10 files
                print(f"  - {file.get('name', 'Unknown')} ({file.get('mimeType', 'unknown')})")
            if len(supported_files) > 10:
                print(f"  ... and {len(supported_files) - 10} more")
        
        return supported_files
        
    except HttpError as error:
        print(f"Google Drive API error: {error}")
        return []
    except Exception as e:
        print(f"Error listing files: {e}")
        return []

def load_documents(user_id="default"):
    print(f"Loading Google Drive documents for user: {user_id}")
    creds = authenticate_drive(user_id)
    
    # First, let's see what files are available
    print("Checking available files first...")
    available_files = list_drive_files(user_id)
    
    # Initialize the loader
    loader = GoogleDriveLoader(credentials=creds, folder_id="root")
    
    try:
        print("Scanning ALL accessible Google Drive locations...")
        print("   - Personal Drive")
        print("   - Shared Drives")
        print("   - Shared Folders")
        print("   - All Subfolders")

        docs = []
        total_files = len(available_files)
        print(f"\nStarting to load {total_files} files from Google Drive...")
        
        for idx, file in enumerate(available_files, 1):
            file_id = file.get('id')
            file_name = file.get('name')
            mime_type = file.get('mimeType', 'unknown')
            print(f"[{idx}/{total_files}] Loading '{file_name}' ({mime_type})...")
            
            try:
                if mime_type in ["application/vnd.google-apps.document", "application/vnd.google-apps.presentation"]:
                    # Google Docs and Slides are converted to text plain
                    file_docs = [loader._load_document_from_id(file_id)]
                elif mime_type == "application/vnd.google-apps.spreadsheet":
                    # Google Sheets are parsed tab by tab
                    file_docs = loader._load_sheet_from_id(file_id)
                else:
                    # PDF, DOCX, XLSX, etc. are loaded as binary files
                    file_docs = loader._load_file_from_id(file_id)
                
                # Filter out any None or empty values
                file_docs = [d for d in file_docs if d is not None]
                
                # Enrich metadata of individual chunks for accurate summarizing
                for doc in file_docs:
                    if hasattr(doc, 'metadata'):
                        doc.metadata['file_name'] = file_name
                        doc.metadata['file_type'] = mime_type
                        doc.metadata['file_id'] = file_id
                        if file.get('webViewLink'):
                            doc.metadata['source_url'] = file.get('webViewLink')
                        if file.get('modifiedTime'):
                            doc.metadata['modified_time'] = file.get('modifiedTime')
                        
                docs.extend(file_docs)
            except Exception as e:
                print(f"  Error loading '{file_name}': {e}")
                
        # Detailed logging of what was found
        print(f"\nTotal documents loaded: {len(docs)}")
        if docs:
            # Group documents by type and source
            doc_types = {}
            doc_sources = {}
            total_size = 0
            loaded_files = []
            seen_files = set()
            
            for doc in docs:
                file_type = "unknown"
                file_name = "unknown"
                file_size = len(doc.page_content) if doc.page_content else 0
                file_source = "unknown"
                file_id = "unknown"
                
                if hasattr(doc, 'metadata'):
                    file_type = doc.metadata.get('file_type', 'unknown')
                    file_name = doc.metadata.get('file_name', 'unknown')
                    file_id = doc.metadata.get('file_id', 'unknown')
                    if doc.metadata.get('drive_id'):
                        file_source = f"Shared Drive: {doc.metadata.get('drive_id')}"
                    elif doc.metadata.get('parents'):
                        file_source = "Personal Drive"
                    else:
                        file_source = "Personal Drive"
                
                total_size += file_size
                
                if file_id not in seen_files:
                    seen_files.add(file_id)
                    loaded_files.append({
                        'name': file_name,
                        'type': file_type,
                        'source': file_source,
                        'size': file_size,
                        'id': file_id
                    })
                    if file_type not in doc_types:
                        doc_types[file_type] = []
                    doc_types[file_type].append(file_name)
                    if file_source not in doc_sources:
                        doc_sources[file_source] = []
                    doc_sources[file_source].append(file_name)
            
            print("\nDocument Summary by Type:")
            for doc_type, files in doc_types.items():
                print(f"  {doc_type.upper()}: {len(files)} files")
                for file_name in files[:3]:
                    print(f"    - {file_name}")
                if len(files) > 3:
                    print(f"    ... and {len(files) - 3} more")
            
            print("\nDocument Summary by Source:")
            for source, files in doc_sources.items():
                print(f"  {source}: {len(files)} files")
                for file_name in files[:3]:
                    print(f"    - {file_name}")
                if len(files) > 3:
                    print(f"    ... and {len(files) - 3} more")
            print(f"\nTotal content size: {total_size:,} characters")
            
            if available_files:
                print(f"\nComparison with available files:")
                print(f"  Available supported files: {len(available_files)}")
                print(f"  Actually loaded: {len(loaded_files)}")
                
                if len(loaded_files) < len(available_files):
                    print(f"  {len(available_files) - len(loaded_files)} files were not loaded!")
                    loaded_names = [f['name'] for f in loaded_files]
                    missing_files = [f for f in available_files if f['name'] not in loaded_names]
                    if missing_files:
                        print("  Missing files:")
                        for file_info in missing_files[:5]:
                            print(f"    - {file_info['name']} ({file_info.get('mimeType', 'unknown')})")
                        if len(missing_files) > 5:
                            print(f"    ... and {len(missing_files) - 5} more")
                else:
                    print("All available files were loaded successfully!")
            
            if len(docs) == 0:
                print("No documents found. Check file formats and permissions.")
        else:
            print("No documents loaded from Google Drive")
        
    except Exception as e:
        print(f"Error loading documents: {e}")

    return docs

def test_comprehensive_loading(user_id="default"):
    """Test comprehensive loading to ensure all files are captured."""
    print(f"Testing comprehensive loading for user: {user_id}")
    creds = authenticate_drive(user_id)
    
    configs = [
        {
            "name": "Standard Loader",
            "config": {
                "folder_id": "root",
                "recursive": True,
                "file_types": ["document", "sheet", "pdf", "presentation"],
                "supports_shared_drives": True,
                "include_items_from_all_drives": True,
                "drive_id": None
            }
        }
    ]
    
    all_docs = []
    
    for config in configs:
        try:
            print(f"\nTesting {config['name']}...")
            loader_config = config['config']
            if isinstance(loader_config, dict):
                loader = GoogleDriveLoader(
                    credentials=creds,
                    **loader_config
                )
            
            docs = loader.load()
            print(f"Loaded {len(docs)} documents")
            
            for doc in docs:
                if hasattr(doc, 'metadata'):
                    doc.metadata['loader_config'] = config['name']
                all_docs.append(doc)
                
        except Exception as e:
            print(f"Failed: {config['name']} - {e}")
    
    seen_contents = set()
    unique_docs = []
    for doc in all_docs:
        content_hash = hash(doc.page_content[:200])
        if content_hash not in seen_contents:
            seen_contents.add(content_hash)
            unique_docs.append(doc)
    
    print(f"\nComprehensive loading results:")
    print(f"  Total documents found: {len(unique_docs)}")
    print(f"  Duplicates removed: {len(all_docs) - len(unique_docs)}")
    
    return unique_docs
