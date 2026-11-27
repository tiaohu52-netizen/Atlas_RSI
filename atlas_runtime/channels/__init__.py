"""Component protocol channel primitives（形状全部镜像 Rust 声明，见 protocol.py 模块说明）。"""
from .protocol import (
    CAPABILITY_CLAIM_KIND,
    COMPONENT_ERROR_KIND,
    CapabilityClaim,
    ChannelMessage,
    ComponentEnvelope,
    ComponentError,
    EvidenceReceipt,
    Port,
    TypedValue,
    ValueEnvelope,
    SCHEMA_CHANNEL_MESSAGE,
    SCHEMA_COMPONENT_ENVELOPE,
    SCHEMA_EVIDENCE_RECEIPT,
    SCHEMA_VALUE_ENVELOPE,
    VALUE_STATES,
    backend_request_profile,
    backend_result_profile,
    dumps,
    loads,
    validate,
)

__all__ = [
    "CAPABILITY_CLAIM_KIND", "COMPONENT_ERROR_KIND", "CapabilityClaim", "ChannelMessage",
    "ComponentEnvelope", "ComponentError", "EvidenceReceipt", "Port", "TypedValue",
    "ValueEnvelope", "SCHEMA_CHANNEL_MESSAGE", "SCHEMA_COMPONENT_ENVELOPE",
    "SCHEMA_EVIDENCE_RECEIPT", "SCHEMA_VALUE_ENVELOPE", "VALUE_STATES",
    "backend_request_profile", "backend_result_profile", "dumps", "loads", "validate",
]
