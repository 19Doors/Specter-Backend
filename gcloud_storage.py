from pydantic import BaseModel
import base64

from google.cloud import storage

class DocumentUploadWithCoverID(BaseModel):
    user_id: str
    conv_id: str
    file_name: str
    base64_data: str
    mime_type: str

class CloudStorageManager:
    def __init__(self):
        self.bucket_name="specter19"

    def get_documents(self,user_id: str, conversation_id: str):
        storage_client = storage.Client()
        prefix=f"users/{user_id}/{conversation_id}"

        bucket = storage_client.bucket("specter19")
        blobs = bucket.list_blobs(prefix=prefix)

        base={}

        for blob in blobs:
            if blob.name == prefix:
                continue

            files_bytes = blob.download_as_bytes()
            print(type(files_bytes))

            encoded = base64.b64encode(files_bytes).decode('utf-8')

            filename = blob.name.split('/')[-1]
            base[filename] = encoded

        return base

    def upload_document_with_converID(self, q: DocumentUploadWithCoverID):
        try:
            storage_client = storage.Client()
            user_id = q['user_id']
            conv_id = q['conv_id']
            file_name = q['file_name']
            base64_data = q['base64_data']
            mime_type=q['mime_type']

            bucket = storage_client.bucket("specter19")
            object_name=f"users/{user_id}/{conv_id}/{file_name}"
            blob = bucket.blob(object_name)

            file_bytes = base64.b64decode(base64_data)
            blob.upload_from_string(file_bytes, content_type=mime_type)

            return {
                'success': True,
                'file_path': object_name,
                'gcs_url': f"gs://{self.bucket_name}/{object_name}",
                'size_bytes': len(file_bytes)
            }

        except Exception as e:
            return {'success': False, 'error': str(e)}

