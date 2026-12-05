//! 信封动作表：每个动作的名字、必填字段与合法样例。

use super::*;

const RESEARCH_ACTION: envelope::Action = envelope::Action {
    name: "research",
    required: &[],
    optional: &[
        "schema",
        "id",
        "goal",
        "budget",
        "workspace",
        "store",
        "solve",
        "auto_promote",
        "hooks",
        "steps",
        "model",
        "device",
        "trials",
        "experiment",
        "derive",
        "investigate",
        "internal",
    ],
    note: "按请求形状决定（derive / explore / investigate / internal / program）",
    example: r#"{"action":"research","model":"<模型路径或 hf:名>","trials":24}"#,
    contract: "atlas.agent_research_request/1",
    strict: false,
};

const EVOLVE_ACTION: envelope::Action = envelope::Action {
    name: "evolve",
    required: &[
        "schema",
        "id",
        "goal",
        "session",
        "expected_revision",
        "expected_position",
        "rounds",
        "max_forwards",
        "max_backwards",
    ],
    optional: &["save_patches", "store"],
    note: "",
    example: r#"{"action":"evolve","schema":"atlas.cooperative_edit_cycle/1","id":"e1","goal":"试算并采用候选权重","session":"<驻留会话>","expected_revision":0,"expected_position":0,"rounds":[],"max_forwards":8,"max_backwards":2}"#,
    contract: "atlas.cooperative_edit_cycle/1",
    strict: true,
};

const VALIDATE_ACTION: envelope::Action = envelope::Action {
    name: "validate",
    required: &["request"],
    optional: &[],
    note: "",
    example: r#"{"action":"validate","request":{"schema":"atlas.agent_task_request/1","id":"t1","goal":"目标","budget":1,"steps":[]}}"#,
    contract: "atlas.agent_task_request/1",
    strict: true,
};

const CREATE_ACTION: envelope::Action = envelope::Action {
    name: "create",
    required: &["request"],
    optional: &[],
    note: "",
    example: r#"{"action":"create","request":{"schema":"atlas.agent_task_request/1","id":"t1","goal":"目标","budget":1,"steps":[]}}"#,
    contract: "atlas.agent_task_request/1",
    strict: true,
};

const QUEUE_ACTION: envelope::Action = envelope::Action {
    name: "queue",
    required: &["id", "step"],
    optional: &[],
    note: "",
    example: r#"{"action":"queue","id":"t1","step":{"id":"s1","kind":"invoke","invocation":{"operation":"explore.delta","inputs":{}}}}"#,
    contract: "atlas.agent_step_request/1",
    strict: true,
};

const RUN_ACTION: envelope::Action = envelope::Action {
    name: "run",
    required: &["id"],
    optional: &["step", "next", "resume", "parallel"],
    note: "",
    example: r#"{"action":"run","id":"t1"}"#,
    contract: "atlas.agent_task_request/1",
    strict: true,
};

const PAUSE_ACTION: envelope::Action = envelope::Action {
    name: "pause",
    required: &["id"],
    optional: &[],
    note: "",
    example: r#"{"action":"pause","id":"t1"}"#,
    contract: "atlas.agent_task_request/1",
    strict: true,
};

const RESUME_ACTION: envelope::Action = envelope::Action {
    name: "resume",
    required: &["id"],
    optional: &[],
    note: "",
    example: r#"{"action":"resume","id":"t1"}"#,
    contract: "atlas.agent_task_request/1",
    strict: true,
};

const RETRY_ACTION: envelope::Action = envelope::Action {
    name: "retry",
    required: &["id", "step"],
    optional: &["request"],
    note: "",
    example: r#"{"action":"retry","id":"t1","step":"s1"}"#,
    contract: "atlas.agent_step_request/1",
    strict: true,
};

const SHOW_ACTION: envelope::Action = envelope::Action {
    name: "show",
    required: &["id"],
    optional: &[],
    note: "",
    example: r#"{"action":"show","id":"t1"}"#,
    contract: "atlas.agent_task_request/1",
    strict: true,
};

const LIST_ACTION: envelope::Action = envelope::Action {
    name: "list",
    required: &[],
    optional: &[],
    note: "",
    example: r#"{"action":"list"}"#,
    contract: "atlas.agent_task_request/1",
    strict: true,
};

const RESULT_ACTION: envelope::Action = envelope::Action {
    name: "result",
    required: &["id", "step"],
    optional: &["attempt", "part"],
    note: "",
    example: r#"{"action":"result","id":"t1","step":"s1","part":"value"}"#,
    contract: "atlas.agent_task_request/1",
    strict: true,
};

pub(super) const TASK_ACTIONS: &[envelope::Action] = &[
    RESEARCH_ACTION,
    EVOLVE_ACTION,
    VALIDATE_ACTION,
    CREATE_ACTION,
    QUEUE_ACTION,
    RUN_ACTION,
    PAUSE_ACTION,
    RESUME_ACTION,
    RETRY_ACTION,
    SHOW_ACTION,
    LIST_ACTION,
    RESULT_ACTION,
];

pub(super) const PIPELINE_ACTIONS: &[envelope::Action] = &[
    VALIDATE_ACTION,
    CREATE_ACTION,
    QUEUE_ACTION,
    RUN_ACTION,
    PAUSE_ACTION,
    RESUME_ACTION,
    RETRY_ACTION,
    SHOW_ACTION,
    LIST_ACTION,
    RESULT_ACTION,
];

pub(super) const RESEARCH_ACTIONS: &[envelope::Action] = &[RESEARCH_ACTION];

pub(super) const EVOLVE_ACTIONS: &[envelope::Action] = &[EVOLVE_ACTION];

pub(super) const LIVE_ACTIONS: &[envelope::Action] = &[
    envelope::Action {
        name: "list",
        required: &[],
        optional: &[],
        note: "",
        example: r#"{"action":"list"}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "open",
        required: &["model", "input_ids"],
        optional: &[
            "device",
            "eos_token_id",
            "use_cache",
            "fingerprint_chunk_bytes",
            "observe",
        ],
        note: "",
        example: r#"{"action":"open","model":"<模型路径>","input_ids":[1,2,3]}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "status",
        required: &["session"],
        optional: &[],
        note: "",
        example: r#"{"action":"status","session":"<会话>"}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "parameters",
        required: &["session"],
        optional: &[],
        note: "",
        example: r#"{"action":"parameters","session":"<会话>"}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "peek",
        required: &["session", "expected_revision", "expected_position"],
        optional: &[
            "expected_readout_revision",
            "include_logits",
            "reference_token",
            "hash_logits",
            "distribution_reference",
        ],
        note: "",
        example: r#"{"action":"peek","session":"<会话>","expected_revision":0,"expected_position":0}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "research",
        required: &["session", "expected_revision", "expected_position", "study"],
        optional: &[],
        note: "",
        example: r#"{"action":"research","session":"<会话>","expected_revision":0,"expected_position":0,"study":{}}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "probe",
        required: &["session", "expected_revision", "expected_position", "probe"],
        optional: &[],
        note: "",
        example: r#"{"action":"probe","session":"<会话>","expected_revision":0,"expected_position":0,"probe":{}}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "step",
        required: &["session", "expected_revision", "expected_position"],
        optional: &[
            "expected_readout_revision",
            "include_logits",
            "reference_token",
            "hash_logits",
        ],
        note: "",
        example: r#"{"action":"step","session":"<会话>","expected_revision":0,"expected_position":0}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "handoff",
        required: &["session", "expected_revision", "expected_position", "program"],
        optional: &[],
        note: "",
        example: r#"{"action":"handoff","session":"<会话>","expected_revision":0,"expected_position":0,"program":null}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "edit",
        required: &[
            "session",
            "expected_revision",
            "expected_position",
            "edits",
            "metric_inline_limit",
        ],
        optional: &["journal_chunk_bytes"],
        note: "",
        example: r#"{"action":"edit","session":"<会话>","expected_revision":0,"expected_position":0,"edits":[],"metric_inline_limit":1024}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "cooperate",
        required: &["session", "expected_revision", "expected_position", "study"],
        optional: &[],
        note: "",
        example: r#"{"action":"cooperate","session":"<会话>","expected_revision":0,"expected_position":0,"study":{}}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "adopt",
        required: &[
            "session",
            "expected_revision",
            "expected_position",
            "proposal",
        ],
        optional: &["save_patch"],
        note: "",
        example: r#"{"action":"adopt","session":"<会话>","expected_revision":0,"expected_position":0,"proposal":"<提案>"}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "restore",
        required: &[
            "session",
            "expected_revision",
            "expected_position",
            "patch",
            "max_bytes",
        ],
        optional: &[],
        note: "",
        example: r#"{"action":"restore","session":"<会话>","expected_revision":0,"expected_position":0,"patch":{},"max_bytes":1024}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
    envelope::Action {
        name: "close",
        required: &["session", "expected_revision", "expected_position"],
        optional: &[],
        note: "",
        example: r#"{"action":"close","session":"<会话>","expected_revision":0,"expected_position":0}"#,
        contract: "atlas.agent_live_call/1",
        strict: true,
    },
];
