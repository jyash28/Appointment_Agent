from langchain_core.messages import ToolMessage

def extract_messages(messages, last_index):
    """Extract new messages since last_index."""
    new_messages = messages[last_index:]
    if not new_messages:
        return None, None, last_index
    
    ai_message, tool_result = None, None
    
    for msg in new_messages:
        if msg.__class__.__name__ == "AIMessage":
            ai_message = msg.content.strip()
        elif isinstance(msg, ToolMessage):
            tool_result = msg.content.strip()
    
    return ai_message, tool_result, len(messages)
