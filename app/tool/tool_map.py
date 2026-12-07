from .event import save_event
from .user import save_user_information

# Danh sách LangChain tools cho agent chính và background memory worker
LOCAL_TOOLS = [save_event]
MEMORY_TOOLS = [save_user_information]