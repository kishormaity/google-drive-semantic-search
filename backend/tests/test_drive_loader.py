from unittest.mock import MagicMock, patch
from googleapiclient.errors import HttpError
import drive_loader


def _make_mock_service(personal_pages, shared_drives=None):
    service = MagicMock()
    files_resource = MagicMock()
    service.files.return_value = files_resource

    # Build side_effect for files().list().execute()
    list_calls = []
    for page in personal_pages:
        resp = MagicMock()
        resp.execute.return_value = page
        list_calls.append(resp)
    files_resource.list.side_effect = list_calls

    drives_resource = MagicMock()
    service.drives.return_value = drives_resource
    drives_resp = MagicMock()
    drives_resp.execute.return_value = {"drives": shared_drives or []}
    drives_resource.list.return_value = drives_resp
    return service


def test_pagination_multiple_pages_and_empty_intermediate():
    pages = [
        {
            "files": [{"id": "1", "name": "Doc1", "mimeType": "application/vnd.google-apps.document", "webViewLink": "https://drive/1"}],
            "nextPageToken": "tok1",
        },
        {
            "files": [],  # Empty intermediate page with continuation token
            "nextPageToken": "tok2",
        },
        {
            "files": [{"id": "2", "name": "Slides1", "mimeType": "application/vnd.google-apps.presentation", "webViewLink": "https://drive/2"}],
        },
    ]
    mock_service = _make_mock_service(pages)
    with patch("drive_loader.authenticate_drive", return_value=MagicMock()), \
         patch("drive_loader.build", return_value=mock_service):
        files = drive_loader.list_drive_files("test_user")

    assert len(files) == 2
    assert files[0]["id"] == "1"
    assert files[1]["id"] == "2"
    assert files[1]["mimeType"] == "application/vnd.google-apps.presentation"


def test_list_drive_files_api_error_returns_empty():
    with patch("drive_loader.authenticate_drive", side_effect=HttpError(MagicMock(status=403), b"Forbidden")):
        files = drive_loader.list_drive_files("test_user")
    assert files == []
