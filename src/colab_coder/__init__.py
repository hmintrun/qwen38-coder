"""ColabCoder: Distill DeepSeek-V4.1-Flash-1214 into Qwen3.8-27B for Colab Ultra -> Pro 5TB."""

from colab_coder.schema import (
    BASE_STUDENT_MODEL,
    CODING_AGENT_TOOLS,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_TEACHER_MODEL,
    DRIVE_ROOT_DEFAULT,
    MAX_SEQ_LENGTH_DEFAULT,
    SERVED_MODEL_NAME,
    SUPPORTED_LANGUAGES,
    SYSTEM_PROMPT_CODER,
    TOOL_NAMES,
    ChatMessage,
    RunMode,
    ToolCallItem,
    ToolFunctionCall,
    TrainingRunConfig,
    TrajectoryRecord,
    estimate_trajectory_tokens,
    format_message_with_think_tags,
)

__version__ = "3.0.0"

__all__ = [
    "__version__",
    "BASE_STUDENT_MODEL",
    "CODING_AGENT_TOOLS",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_TEACHER_MODEL",
    "DRIVE_ROOT_DEFAULT",
    "MAX_SEQ_LENGTH_DEFAULT",
    "SERVED_MODEL_NAME",
    "SUPPORTED_LANGUAGES",
    "SYSTEM_PROMPT_CODER",
    "TOOL_NAMES",
    "ChatMessage",
    "RunMode",
    "ToolCallItem",
    "ToolFunctionCall",
    "TrainingRunConfig",
    "TrajectoryRecord",
    "estimate_trajectory_tokens",
    "format_message_with_think_tags",
]
