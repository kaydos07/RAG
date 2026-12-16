from .event import save_event
from .user import (
    save_user_information, 
    get_user_information, 
    get_all_user_information, 
    update_user_information
)
# Danh sách LangChain tools cho agent chính và background memory worker
LOCAL_TOOLS = [save_event, get_user_information]
MEMORY_TOOLS = [save_user_information, get_all_user_information, update_user_information]