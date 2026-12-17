# from .event import save_event
from .user import (
    save_user_information, 
    get_user_information, 
    get_all_user_information, 
    update_user_information
)
# Local tool and background memory tool
LOCAL_TOOLS = [get_user_information, update_user_information]
MEMORY_TOOLS = [get_user_information, save_user_information, get_all_user_information, update_user_information]