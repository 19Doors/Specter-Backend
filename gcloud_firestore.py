from google.cloud import firestore
from models import LegalDocumentSummary
from typing import Any

project_id = "spector-472204"
db = firestore.Client(project=project_id, database="specter")

def store_summary(summary: Any, user_id: str, conv_id: str):
    user_ref = db.collection("users").document(user_id)
    conv_ref = user_ref.collection("conversations").document(conv_id)
    conv_ref.set({"summary": summary});
    return {"success": True}

def get_conversation_ids(user_id: str):
    user_ref = db.collection("users").document(user_id)
    conv_ids = user_ref.collection("conversations").list_documents()
    conv = []
    for i in conv_ids:
        conv.append(i.id)

    return conv

def get_conversation(user_id: str, conversation_id: str):
    user_ref = db.collection("users").document(user_id)
    conv = user_ref.collection("conversations").document(conversation_id).get()

    return conv.to_dict()
