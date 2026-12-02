"""The hoton-agent project-chat tools Laya predicts, and the questions asked about them.

Source: HoTon-LmR hoton-agent/backend (crates/core/src/descriptions/*.md `use_for`, server/src/ai/chat/
tool_groups.rs). Left out: the 8 file tools sent in every turn (a request needing only those is `none`),
the sub-agent internals (list_agents, send_message, spawn_search_agent, subagent_handback) and MCP tools.
`deep_research` has no group in the backend; it is counted under `web` here, and the tracking tools get
a group of their own (`track`).
"""
import laya_ask

# One short line per tool: laya keeps 48 tokens per choice option.
TOOLS = {
    "web": {
        "web_search": "search the web for recent or current information",
        "web_fetch": "read one web page at a given URL",
        "deep_research": "compare several web sources and write a report with sources",
    },
    "data": {
        "data_import": "load a csv or xlsx into queryable tables",
        "data_query": "filter, count, sum or group table rows with SELECT",
        "data_write": "create or change result tables with SQL",
        "data_export": "save a result table as a csv file",
        "data_embed": "prepare a text column for matching by meaning",
        "data_match": "find rows whose text is closest in meaning to a phrase",
        "data_match_join": "match every row of a table to a reference table by meaning",
        "doc_index": "build a search index of docx, pdf or text documents",
        "doc_search": "find passages in documents that answer a question",
    },
    "code": {
        "bash": "run a short command: build, test, git, compute",
        "monitor": "run a command and watch output until a line appears or timeout",
        "run_project": "start the app or install dependencies on the user's computer",
        "run_status": "check the state and logs of the running app",
        "lsp": "find definitions, references and type errors in code",
    },
    "agent": {
        "ask_user_question": "ask the user to choose between options",
        "update_plan": "keep a plan or checklist of steps",
        "skill": "load a saved step-by-step procedure",
        "workflow": "run or list saved workflows",
        "agent": "delegate parallel investigation to sub-agents",
        "for_each": "repeat one tool over many files or items",
    },
    "track": {
        "subscribe_topic": "start tracking a number or subject over time",
        "unsubscribe_topic": "stop tracking a topic",
        "save_data_point": "record a value for a tracked topic",
        "get_data_trend": "read the history and trend of a tracked topic",
        "list_tracked_topics": "list the topics being tracked",
    },
}
GROUP_OF = {tool: group for group, tools in TOOLS.items() for tool in tools}

GROUPS = dict(laya_ask.GROUPS)
GROUPS["track"] = ("Does this request need the `track` tool group? Track a number or subject over time, "
                   "record values, read its trend, list or stop tracked topics.")
CHOICE = {
    "type": "choice",
    "instructions": "Which tool must be opened to handle the user's request?",
    "criteria": {**{t: d for tools in TOOLS.values() for t, d in tools.items()},
                 "none": "no extra tool: chat, explanation, translation, reading or editing files"},
}


def questions():
    asked = {g: {"type": "noul", "instructions": q} for g, q in GROUPS.items()}
    asked["tool"] = CHOICE
    return asked
