from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
from langchain_core.messages.base import validate_message_sequence
from langchain_core.messages.tool import ToolCall
import pytest

def test_valid_message_sequence():
    """Test that a valid message sequence passes validation."""
    messages = [
        HumanMessage(content="Hello"),
        AIMessage(
            content="I'll help you with that",
            tool_calls=[
                ToolCall(name="search", args={"query": "test"}, id="call_123")
            ]
        ),
        ToolMessage(content="Search results: ...", tool_call_id="call_123")
    ]
    
    # This should not raise an error
    validate_message_sequence(messages)

def test_invalid_message_sequence_no_ai_message():
    """Test that a tool message without a preceding AI message raises an error."""
    messages = [
        HumanMessage(content="Hello"),
        ToolMessage(content="Search results: ...", tool_call_id="call_123")
    ]
    
    with pytest.raises(ValueError) as excinfo:
        validate_message_sequence(messages)
    
    assert "role为'tool'的messages必须响应前置带'tool_calls'的消息" in str(excinfo.value)

def test_invalid_message_sequence_wrong_tool_call_id():
    """Test that a tool message with a wrong tool_call_id raises an error."""
    messages = [
        HumanMessage(content="Hello"),
        AIMessage(
            content="I'll help you with that",
            tool_calls=[
                ToolCall(name="search", args={"query": "test"}, id="call_123")
            ]
        ),
        ToolMessage(content="Search results: ...", tool_call_id="call_456")  # Wrong ID
    ]
    
    with pytest.raises(ValueError) as excinfo:
        validate_message_sequence(messages)
    
    assert "role为'tool'的messages必须响应前置带'tool_calls'的消息" in str(excinfo.value)

def test_valid_message_sequence_multiple_tool_calls():
    """Test that multiple tool calls in sequence pass validation."""
    messages = [
        HumanMessage(content="Hello"),
        AIMessage(
            content="I'll help you with that",
            tool_calls=[
                ToolCall(name="search", args={"query": "test"}, id="call_123"),
                ToolCall(name="calculate", args={"expression": "1+2"}, id="call_456")
            ]
        ),
        ToolMessage(content="Search results: ...", tool_call_id="call_123"),
        ToolMessage(content="Calculation result: 3", tool_call_id="call_456")
    ]
    
    # This should not raise an error
    validate_message_sequence(messages)

def test_invalid_message_sequence_empty_tool_call_id():
    """Test that a tool message without tool_call_id raises an error."""
    messages = [
        HumanMessage(content="Hello"),
        AIMessage(
            content="I'll help you with that",
            tool_calls=[
                ToolCall(name="search", args={"query": "test"}, id="call_123")
            ]
        ),
        ToolMessage(content="Search results: ...", tool_call_id="")  # Empty ID
    ]
    
    with pytest.raises(ValueError) as excinfo:
        validate_message_sequence(messages)
    
    assert "Tool message must have a tool_call_id" in str(excinfo.value)

def test_valid_message_sequence_multiple_ai_messages():
    """Test that multiple AI messages with tool calls pass validation."""
    messages = [
        HumanMessage(content="Hello"),
        AIMessage(
            content="Let me search for that",
            tool_calls=[
                ToolCall(name="search", args={"query": "test"}, id="call_123")
            ]
        ),
        ToolMessage(content="Search results: ...", tool_call_id="call_123"),
        AIMessage(
            content="Now let me calculate",
            tool_calls=[
                ToolCall(name="calculate", args={"expression": "1+2"}, id="call_456")
            ]
        ),
        ToolMessage(content="Calculation result: 3", tool_call_id="call_456")
    ]
    
    # This should not raise an error
    validate_message_sequence(messages)