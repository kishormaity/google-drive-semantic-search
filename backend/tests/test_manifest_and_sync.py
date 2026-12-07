from sync_manager import load_manifest, reconcile_and_sync


def test_incremental_sync_lifecycle(tmp_path, fake_embeddings):
    idx_dir = str(tmp_path / "sync_idx")
    contents = {
        "f1": "Initial content of document one.",
        "f2": "Initial content of document two.",
    }
    drive_files = [
        {"id": "f1", "name": "doc1.md", "mimeType": "text/markdown", "modifiedTime": "2026-11-01T10:00:00Z"},
        {"id": "f2", "name": "doc2.md", "mimeType": "text/markdown", "modifiedTime": "2026-11-01T10:00:00Z"},
    ]
    fetch_calls = []

    def fetch_fn(fmeta):
        fetch_calls.append(fmeta["id"])
        return contents.get(fmeta["id"])

    # 1. Initial sync
    vs, s1 = reconcile_and_sync(drive_files, fetch_fn, idx_dir, fake_embeddings)
    assert s1["new_files"] == 2
    assert s1["embedding_calls"] == 2
    assert s1["final_document_count"] == 2

    # 2. Unchanged sync -> 0 embedding calls
    fetch_calls.clear()
    vs, s2 = reconcile_and_sync(drive_files, fetch_fn, idx_dir, fake_embeddings)
    assert s2["unchanged_files"] == 2
    assert s2["embedding_calls"] == 0
    assert s2["status"] == "no_changes"
    assert fetch_calls == []

    # 3. Modify f1, add f3, delete f2
    contents["f1"] = "Updated content of document one."
    contents["f3"] = "Brand new document three."
    drive_files_2 = [
        {"id": "f1", "name": "doc1.md", "mimeType": "text/markdown", "modifiedTime": "2026-11-02T10:00:00Z"},
        {"id": "f3", "name": "doc3.md", "mimeType": "text/markdown", "modifiedTime": "2026-11-02T10:00:00Z"},
    ]
    vs, s3 = reconcile_and_sync(drive_files_2, fetch_fn, idx_dir, fake_embeddings)
    assert s3["modified_files"] == 1
    assert s3["new_files"] == 1
    assert s3["deleted_files"] == 1
    assert s3["final_document_count"] == 2

    # 4. Partial listing failure must NOT delete f1 or f3
    vs, s4 = reconcile_and_sync([drive_files_2[0]], fetch_fn, idx_dir, fake_embeddings, listing_complete=False)
    assert s4["deleted_files"] == 0
    assert s4["final_document_count"] == 2
    assert load_manifest(str(tmp_path / "sync_idx" / "index_manifest.json")) is not None
